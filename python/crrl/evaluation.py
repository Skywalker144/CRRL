"""Side-balanced native matches, content-addressed caching and meta-strategies."""

from collections import defaultdict
from contextlib import ExitStack, closing, nullcontext
from itertools import combinations
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path

import numpy as np
import torch

from .core.psro_solver import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash
from .core.trainer import device_generator, initialized, take_fields, verify_policy
from .games.cr.adapter import initial_frame_state, observation_contract
from .games.cr.catalog import CLASSIC6, CLASSIC_DECKS
from .games.cr.parallel import OpeningPlan, opening_plan
from .games.base import MatchResult
from .provenance import load, read_json, write_json

MATCH_CACHE_VERSION = 8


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


def digest_stream(stream):
    """Hash an open evaluation input through EOF."""
    full = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        full.update(block)
    return full.hexdigest()


def _cache_entrant(entrant, files):
    if isinstance(entrant, str) and entrant.startswith("bot:"):
        module = {"bot:ScriptedBot": "crforge_env.scripted", "bot:PekkaBot": "crrl.games.cr.pekka_bot"}.get(entrant)
        if module is None:
            raise ValueError(f"Unknown CR bot {entrant!r}")
        fingerprint = hashlib.sha256(Path(find_spec(module).origin).read_bytes()).hexdigest()
        return f"{entrant}:{fingerprint}", entrant
    if isinstance(entrant, dict):
        return None, entrant
    # Keep hashing and loading on the same inode when latest.pt is atomically replaced.
    stream = files.enter_context(Path(entrant).open("rb"))
    fingerprint = digest_stream(stream)
    stream.seek(0)
    return fingerprint, stream


class MatchSeries:
    """Own at most two evaluation policies and one native session for a fixed left entrant."""

    def __init__(self, adapter, left):
        self.adapter, self.left = adapter, left
        self.files = ExitStack()
        self.left_source = self.left_model = self.opponent = self.signature = self.arena = None

    def close(self):
        self.files.close()
        if self.arena is not None:
            self.arena.close()
            self.arena = None
        models = [m for m in (self.left_model, self.opponent) if m is not None]
        if models:
            self.adapter.drop_actors(models)
            self.left_model = self.opponent = None
            models.clear()
            if self.adapter.device.type == "cuda":
                torch.cuda.empty_cache()

    def models(self, left, right):
        if self.left_model is None:
            self.left_model = load_entrant(self.adapter, _checkpoint(left))
        checkpoint = _checkpoint(right)
        signature = checkpoint.get("signature") if isinstance(checkpoint, dict) else None
        if signature is not None and signature == self.signature:
            verify_policy(checkpoint, self.adapter, evaluation=True)
            self.opponent.load_state_dict(checkpoint["model"])
            opponent = self.opponent
        else:
            if self.opponent is not None:
                self.adapter.drop_actors([self.opponent])
            opponent = self.opponent = load_entrant(self.adapter, checkpoint)
            self.signature = signature
        return self.left_model, opponent

    def reset(self, opening, seed):
        paired = OpeningPlan(opening.seeds * 2, opening.decks * 2)
        if self.arena is not None and len(self.arena.seeds) != len(paired.seeds):
            self.arena.close()
            self.arena = None
        if self.arena is None:
            self.arena = self.adapter.session(len(paired.seeds), seed, opening=paired)
        else:
            self.arena.reset_episode(seed, shaping=False, opening=paired)
        self.arena.check_paired_opening()
        return self.arena


def _checkpoint(source):
    if hasattr(source, "read"):
        source.seek(0)
        return torch.load(source, map_location="cpu", weights_only=True)
    return source


def _play(adapter, models, arena, pairs, seed, temperature):
    streams = [[device_generator(seed + seat + 1) for seat in range(2)] for _ in range(2)]
    done = np.zeros(2 * pairs, dtype=bool)
    scores = np.empty(2 * pairs)
    orders = np.zeros((4 * pairs, len(adapter.head_names)), dtype=np.int64)
    contracts = tuple(observation_contract(model) for model in models)
    memory = [initial_frame_state(model, len(orders), adapter.device)
              if getattr(model, "frame_hidden", None) is not None else None for model in models]
    for _ in range(adapter.max_steps):
        if hasattr(arena, "observe_views"):
            views = arena.observe_views(contracts)
        else:
            views = {key: arena.observe().public for key in dict.fromkeys(contracts)}
        live = (np.flatnonzero(~done[:pairs]), pairs + np.flatnonzero(~done[pairs:]))
        orders.fill(0)
        for i, model in enumerate(models):
            # Blue rows first, then red. A policy sees the same row order when
            # entrants exchange names. Each leg keeps its own physical-seat RNG.
            blue, red = 2 * live[i], 2 * live[1 - i] + 1
            seats = np.concatenate((blue, red))
            obs = take_fields(views[contracts[i]], seats)
            if isinstance(model, str):
                orders[seats] = arena.bot(model, obs, seats)
            else:
                uniforms = torch.cat([torch.rand((len(rows), 2), device="cpu", generator=generator)
                                      for rows, generator in ((blue, streams[i][0]), (red, streams[1 - i][1]))])
                capacity = min(2 * pairs, 16) if len(seats) <= 16 else 2 * pairs
                state = memory[i]
                options = {"frame_state": state[seats]} if state is not None else {}
                out = adapter.act(model, obs, None, temperature, uniforms=uniforms, graph_rows=capacity, **options)
                orders[seats] = out.actions.cpu().numpy()
                if state is not None:
                    state[seats] = out.frame_state
        step = arena.step(orders)
        fresh = ~done & step.done
        scores[fresh] = step.score[fresh]
        if fresh.any():
            for state in memory:
                if state is not None:
                    state[fresh.repeat(2)] = 0
        done |= fresh
        if done.all():
            break
    else:
        raise RuntimeError(f"Match ended with {int((~done).sum())} missing verdicts")
    if not np.isin(scores, [0, .5, 1]).all():
        raise RuntimeError("Match produced a score outside win/draw/loss")
    scores[pairs:] = 1 - scores[pairs:]
    return scores.reshape(2, pairs)


@torch.inference_mode()
def match(adapter, left, right, *, pairs: int, seed: int, temperature: float = 1.0,
          cache: Path | None = None, series=None) -> MatchResult:
    if pairs <= 0 or seed < 0 or not np.isfinite(temperature) or temperature < 0:
        raise ValueError("Expected positive pairs, a nonnegative seed and a finite nonnegative temperature")
    opening = opening_plan(adapter, pairs, seed)
    cache_file = None
    reverse_cache = False
    with closing(MatchSeries(adapter, left)) if series is None else nullcontext(series) as resources:
        same_path = isinstance(left, (Path, str)) and left == resources.left
        if resources.adapter is not adapter or (resources.left is not left and not same_path):
            raise ValueError("Match series belongs to a different adapter or entrant")
        with ExitStack() as files:
            if cache is not None:
                if resources.left_source is None:
                    resources.left_source = _cache_entrant(left, resources.files)
                left_hash, left = resources.left_source
                right_hash, right = _cache_entrant(right, files)
                if left_hash and right_hash:
                    reverse_cache = left_hash > right_hash
                    identity = dict(entrants=sorted((left_hash, right_hash)), runtime=adapter.evaluation_identity(),
                                    pairs=pairs, seed=seed, temperature=temperature, opening=vars(opening),
                                    version=MATCH_CACHE_VERSION)
                    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    cache_file = cache / f"{key}.json"
                    if cache_file.is_file():
                        result = MatchResult(**read_json(cache_file))
                        return result.reversed() if reverse_cache else result
            legs = _play(adapter, resources.models(left, right), resources.reset(opening, seed),
                         pairs, seed, temperature)
    counts = _outcomes(legs)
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
