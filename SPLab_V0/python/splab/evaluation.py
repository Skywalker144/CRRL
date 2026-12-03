"""Side-balanced native matches, content-addressed caching and meta-strategies."""

from contextlib import closing
from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .core.psro_solver import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash
from .core.trainer import device_generator, initialized, take_fields, verify_policy
from .games import get_adapter
from .games.base import MatchResult
from .provenance import digest, load, read_json, write_json


def load_entrant(adapter, entrant):
    if isinstance(entrant, str) and entrant.startswith("bot:"):
        name = entrant.removeprefix("bot:")
        if name not in adapter.bots:
            raise ValueError(f"Unknown {adapter.config.game} bot {name!r}. Choices: {', '.join(adapter.bots)}")
        return name
    checkpoint = entrant if isinstance(entrant, dict) else load(Path(entrant))
    if checkpoint["identity"] != adapter.identity():
        raise ValueError("Match checkpoint environment does not match the configured game and rules")
    builder = adapter
    if checkpoint["signature"] != adapter.config.signature():
        builder = get_adapter(adapter.config.game)(Config.from_dict(checkpoint["config"]), adapter.device)
    verify_policy(checkpoint, builder)
    model = initialized(builder, 0, builder.model)
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False)


def _fingerprint(entrant):
    if isinstance(entrant, str) and entrant.startswith("bot:"):
        return entrant
    if isinstance(entrant, dict):
        return None
    return digest(Path(entrant))


@torch.inference_mode()
def match(adapter, left, right, *, pairs: int, seed: int, temperature: float = 1.0,
          cache: Path | None = None) -> MatchResult:
    if pairs <= 0 or seed < 0 or not np.isfinite(temperature) or temperature < 0:
        raise ValueError("Expected positive pairs, a nonnegative seed and a finite nonnegative temperature")
    cache_file = None
    if cache is not None:
        block = (_fingerprint(left), _fingerprint(right))
        if all(block):
            identity = dict(entrants=block, environment=adapter.identity(), pairs=pairs, seed=seed,
                            temperature=temperature, device=str(adapter.device),
                            bf16=adapter.config.train.bf16, version=1)
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            cache_file = cache / f"{key}.json"
            if cache_file.is_file():
                return MatchResult(**read_json(cache_file))
    previous_graphs = getattr(adapter, "_use_graphs", None)
    if previous_graphs is not None:
        adapter._use_graphs = False
    models = []
    result = MatchResult(0, 0, 0)
    try:
        for entrant in (left, right):
            models.append(load_entrant(adapter, entrant))
        for reverse in (False, True):
            with closing(adapter.session(pairs, seed)) as arena:
                done = np.zeros(pairs, dtype=bool)
                score = np.zeros(pairs, dtype=float)
                generators = [device_generator(adapter, seed + i + 1) for i in range(2)]
                states = [adapter.initial(model, pairs, adapter.device) if not isinstance(model, str) else None
                          for model in models]
                for _ in range(adapter.max_steps):
                    public = arena.observe().public
                    orders = np.zeros((pairs * 2, len(adapter.head_names)), dtype=np.int64)
                    games = np.flatnonzero(~done)
                    for i, model in enumerate(models):
                        seats = 2 * games + (i ^ reverse)
                        obs = take_fields(public, seats)
                        if isinstance(model, str):
                            orders[seats] = arena.bot(model, obs, seats)
                        else:
                            state = states[i][:, :, games] if states[i] is not None else None
                            out = adapter.act(model, obs, state, generators[i], temperature)
                            orders[seats] = out.actions.cpu().numpy()
                            if state is not None:
                                states[i][:, :, games] = out.state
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
                result += MatchResult(int((score == 1).sum()), int((score == .5).sum()), int((score == 0).sum()))
    finally:
        if previous_graphs is not None:
            adapter._use_graphs = previous_graphs
        if not adapter.recurrent:
            adapter.drop_actors(models)
            models.clear()
            model = out = None
            if adapter.device.type == "cuda":
                torch.cuda.empty_cache()
    if cache_file is not None:
        write_json(cache_file, vars(result))
    return result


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
        records.append(dict(left=labels[i], right=labels[j], **vars(result)))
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
