"""Side-balanced native matches, content-addressed caching and meta-strategies."""

from collections import defaultdict
from contextlib import ExitStack, closing
from itertools import combinations
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path

import numpy as np
import torch

from .core.psro_solver import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash
from .core.trainer import device_generator, initialized, take_fields, verify_policy
from .games.cr.catalog import CLASSIC6, CLASSIC_DECKS
from .games.cr.parallel import opening_plan
from .games.base import MatchResult
from .provenance import digest, digest_stream, load, read_json, write_json


def load_entrant(adapter, entrant):
    if isinstance(entrant, str) and entrant.startswith("bot:"):
        name = entrant.removeprefix("bot:")
        if name not in adapter.bots:
            raise ValueError(f"Unknown CR bot {name!r}. Choices: {', '.join(adapter.bots)}")
        return name
    checkpoint = entrant if isinstance(entrant, dict) else load(Path(entrant))
    source = verify_policy(checkpoint, adapter, evaluation=True)
    model = initialized(adapter, 0, lambda: adapter.model(source))
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False)


def _cache_entrant(entrant, files):
    if isinstance(entrant, str) and entrant.startswith("bot:"):
        module = {"bot:ScriptedBot": "crforge_env.scripted", "bot:PekkaBot": "crrl.games.cr.pekka_bot"}.get(entrant)
        if module is None:
            raise ValueError(f"Unknown CR bot {entrant!r}")
        return f"{entrant}:{digest(Path(find_spec(module).origin))}", entrant
    if isinstance(entrant, dict):
        return None, entrant
    # Keep hashing and loading on the same inode when latest.pt is atomically replaced.
    stream = files.enter_context(Path(entrant).open("rb"))
    fingerprint = digest_stream(stream)
    stream.seek(0)
    return fingerprint, stream


@torch.inference_mode()
def match(adapter, left, right, *, pairs: int, seed: int, temperature: float = 1.0,
          cache: Path | None = None) -> MatchResult:
    if pairs <= 0 or seed < 0 or not np.isfinite(temperature) or temperature < 0:
        raise ValueError("Expected positive pairs, a nonnegative seed and a finite nonnegative temperature")
    opening = opening_plan(adapter, pairs, seed)
    cache_file = None
    reverse_cache = False
    entrants = (left, right)
    if cache is not None:
        with ExitStack() as files:
            block, sources = zip(*(_cache_entrant(entrant, files) for entrant in entrants), strict=True)
            if all(block):
                reverse_cache = block[0] > block[1]
                identity = dict(entrants=sorted(block), runtime=adapter.evaluation_identity(), pairs=pairs,
                                seed=seed, temperature=temperature, opening=vars(opening), version=5)
                key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                cache_file = cache / f"{key}.json"
                if cache_file.is_file():
                    result = MatchResult(**read_json(cache_file))
                    return result.reversed() if reverse_cache else result
            entrants = tuple(torch.load(source, map_location="cpu", weights_only=True) if hasattr(source, "read")
                             else source for source in sources)
    previous_graphs = getattr(adapter, "_use_graphs", None)
    if previous_graphs is not None:
        adapter._use_graphs = False
    models = []
    legs = []
    start = None
    try:
        for entrant in entrants:
            models.append(load_entrant(adapter, entrant))
        for reverse in (False, True):
            with closing(adapter.session(pairs, seed, opening=opening)) as arena:
                fingerprint = arena.opening_fingerprint()
                if start is not None and fingerprint != start:
                    raise RuntimeError("Paired CR openings differ after switching policy seats")
                start = fingerprint
                done = np.zeros(pairs, dtype=bool)
                score = np.zeros(pairs, dtype=float)
                generators = [device_generator(seed + i + 1) for i in range(2)]
                for _ in range(adapter.max_steps):
                    public = arena.observe().public
                    orders = np.zeros((pairs * 2, len(adapter.head_names)), dtype=np.int64)
                    games = np.flatnonzero(~done)
                    for i, model in enumerate(models):
                        seat = i ^ reverse
                        seats = 2 * games + seat
                        obs = take_fields(public, seats)
                        if isinstance(model, str):
                            orders[seats] = arena.bot(model, obs, seats)
                        else:
                            out = adapter.act(model, obs, generators[seat], temperature)
                            orders[seats] = out.actions.cpu().numpy()
                    step = arena.step(orders)
                    fresh = ~done & step.done
                    score[fresh] = 1 - step.score[fresh] if reverse else step.score[fresh]
                    done |= fresh
                    if done.all():
                        break
                else:
                    raise RuntimeError(f"Match ended with {int((~done).sum())} missing verdicts")
                if not np.isin(score, [0, 0.5, 1]).all():
                    raise RuntimeError("Match produced a score outside win/draw/loss")
                legs.append(score)
    finally:
        if previous_graphs is not None:
            adapter._use_graphs = previous_graphs
        adapter.drop_actors(models)
        models.clear()
        model = out = None
        if adapter.device.type == "cuda":
            torch.cuda.empty_cache()
    scores = np.stack(legs)
    counts = _outcomes(scores)
    breakdown = None
    if adapter.config.environment.deck == "classic6":
        names = {CLASSIC_DECKS[name]: name for name in CLASSIC6}
        by_matchup = defaultdict(list)
        for (seat0, seat1), leg0, leg1 in zip(opening.decks, *legs, strict=True):
            a, b = names[seat0], names[seat1]
            by_matchup[f"{a}/{b}"].append(leg0)
            by_matchup[f"{b}/{a}"].append(leg1)
        breakdown = {key: _outcomes(np.asarray(by_matchup[key])) for key in sorted(by_matchup)}
    result = MatchResult(**counts, matchup_results=breakdown)
    if cache_file is not None:
        write_json(cache_file, (result.reversed() if reverse_cache else result).as_dict())
    return result


def _outcomes(scores):
    return dict(wins=int((scores == 1).sum()), draws=int((scores == .5).sum()),
                losses=int((scores == 0).sum()))


def summarize(labels, results, *, exploration=0.4, prior_games=2.0, complete=True):
    count = len(labels)
    wins, games = np.zeros((count, count)), np.zeros((count, count), dtype=int)
    rates = np.full((count, count), .5)
    records = []
    for i, j, result in results:
        points = result.wins + .5 * result.draws
        wins[i, j], wins[j, i] = points, result.games - points
        games[i, j] = games[j, i] = result.games
        rates[i, j], rates[j, i] = result.score, 1 - result.score
        records.append(dict(left=labels[i], right=labels[j], **result.as_dict()))
    report = dict(entrants=labels, pairs=records, elo=bradley_terry_elo(wins, games, prior_games=prior_games).tolist())
    if complete:
        if np.any(games[np.triu_indices(count, 1)] == 0):
            raise ValueError("Population solvers require a complete cross-play matrix")
        report.update(win_rates=rates.tolist(),
                      prd=solve_projected_replicator_dynamics(rates, exploration_gamma=exploration).as_dict(),
                      nash=solve_symmetric_nash(rates).as_dict())
    return report


def tournament(adapter, entrants, *, pairs=8, seed=7301, temperature=1.0, cache=None,
               exploration=0.4, prior_games=2.0):
    if not entrants:
        raise ValueError("Tournament needs at least one entrant")
    results = [(i, j, match(adapter, left, right, pairs=pairs, seed=seed, temperature=temperature, cache=cache))
               for (i, left), (j, right) in combinations(enumerate(entrants.values()), 2)]
    return summarize(list(entrants), results, exploration=exploration, prior_games=prior_games)
