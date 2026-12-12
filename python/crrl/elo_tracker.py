"""Incremental ratings and population diagnostics from paired checkpoint matches."""

from contextlib import closing, nullcontext

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .autoelo import checkpoints
from .core.psro_solver import solve_symmetric_nash
from .evaluation import MatchSeries, match
from .provenance import read_json, write_json

EVAL_SEED = 0xE10


def select_stratified_history(prior_updates, max_opponents=8):
    """Keep the baseline and recent opponents, with denser sampling early on."""
    prior = list(prior_updates)
    if len(prior) <= max_opponents:
        return prior
    if max_opponents < 3:
        raise ValueError("Stratified history needs at least three opponent slots")
    interior = prior[1:-2]
    slots = max_opponents - 3
    if not slots:
        return [prior[0], *prior[-2:]]
    # Reserve one index per stratum before allocating excess indices geometrically.
    edges = np.arange(slots + 1) + np.floor(
        np.expm1(np.linspace(0, np.log1p(len(interior) - slots), slots + 1)) + 1e-9
    ).astype(int)
    indices = (edges[:-1] + edges[1:] - 1) // 2
    return [prior[0], *(interior[i] for i in indices), *prior[-2:]]


def history_path(output):
    return output / "evaluation" / "elo_history.json"


def _read_history(output):
    path = history_path(output)
    return read_json(path) if path.is_file() else dict(updates=[], matches={}, elo_by_update={}, timeline=[])


def _fit_sparse_bt_elo(wins, games, *, center=1000.0, l2=0.5):
    a, b = np.triu_indices(len(games), 1)
    played = games[a, b] > 0
    if not played.any():
        return np.full(len(games), center, dtype=float)
    a, b = a[played], b[played]
    counts, actual = games[a, b], wins[a, b]

    def loss(weights):
        diff = weights[a] - weights[b]
        residual = counts * expit(diff) - actual
        grad = l2 * weights
        np.add.at(grad, a, residual)
        np.add.at(grad, b, -residual)
        value = (np.dot(counts, np.logaddexp(0.0, diff)) - np.dot(actual, diff)
                 + 0.5 * l2 * np.dot(weights, weights))
        return value, grad

    fit = minimize(loss, np.zeros(len(games)), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Bradley–Terry fit failed: {fit.message}")
    return center + (400.0 / np.log(10)) * (fit.x - fit.x[0])


def _fit(updates, matches):
    index = {update: i for i, update in enumerate(updates)}
    wins = np.zeros((len(updates), len(updates)))
    games = np.zeros_like(wins, dtype=int)
    for (hi, lo), result in matches.items():
        if hi not in index:
            continue
        i, j = index[hi], index[lo]
        wins[i, j] = result["wins"] + 0.5 * result["draws"]
        wins[j, i] = result["games"] - wins[i, j]
        games[i, j] = games[j, i] = result["games"]
    elo = _fit_sparse_bt_elo(wins, games)

    i, j = np.triu_indices(len(elo), 1)
    empirical = games[i, j] > 0
    probabilities = expit((elo[i] - elo[j]) * (np.log(10) / 400))
    probabilities[empirical] = wins[i[empirical], j[empirical]] / games[i[empirical], j[empirical]]
    rates = np.full_like(wins, 0.5)
    rates[i, j], rates[j, i] = probabilities, 1 - probabilities
    return elo, rates


def _diagnostics(update, rates, opponents):
    lowest = min(opponents, key=opponents.get, default=None)
    return dict(update=update, hist_mean_score=float(np.mean(list(opponents.values()))) if opponents else None,
                hist_min_score=opponents.get(lowest), hardest_update=lowest,
                evaluated_opponents=len(opponents),
                empirical_worst_response_adv=(max(0., .5 - opponents[lowest]) if opponents else None),
                restricted_gap=solve_symmetric_nash(rates).duality_gap,
                worst_response_adv=float(max(0.0, np.max(0.5 - rates[-1, :]))))


def update_elo_history(trainer, output, update, policy, *, played=None, series=None):
    """Evaluate one checkpoint and atomically publish its updated rating graph."""
    report = _read_history(output)
    entries = {entry["update"]: entry for entry in report["timeline"]}
    if update in entries and entries[update].get("evaluated", True):
        return False

    snapshots = dict(checkpoints(output))
    selected = select_stratified_history(u for u in snapshots if u < update)
    left = snapshots.get(update, policy)
    played = played or {}
    scores = {}
    with closing(MatchSeries(trainer.adapter, left)) if series is None else nullcontext(series) as series:
        for lo in selected:
            opponent = snapshots[lo]
            key = f"{update}:{lo}"
            if key not in report["matches"]:
                result = played.get(opponent.resolve())
                if result is None:
                    result = match(trainer.adapter, left, opponent, pairs=trainer.config.run.eval_pairs,
                                   seed=EVAL_SEED, cache=output / "match-cache", series=series)
                report["matches"][key] = dict(result.as_dict(), games=result.games)
            counts = report["matches"][key]
            scores[lo] = (counts["wins"] + 0.5 * counts["draws"]) / counts["games"]

    updates = sorted(set(report["updates"]) | {update, *selected})
    matches = {tuple(map(int, key.split(":"))): result for key, result in report["matches"].items()}
    elo, rates = _fit(updates, matches)
    ratings = dict(zip(updates, map(float, elo)))
    baseline = updates[0]
    if baseline not in entries:
        entries[baseline] = dict(_diagnostics(baseline, np.full((1, 1), 0.5), {}), evaluated=False)

    for i, hi in enumerate(updates):
        previous = entries.get(hi)
        if hi < update or (hi != update and (previous is None or not previous.get("evaluated", True))):
            continue
        prefix_rates = rates if i == len(updates) - 1 else _fit(updates[:i + 1], matches)[1]
        if hi == update:
            entries[hi] = _diagnostics(hi, prefix_rates, scores)
        else:
            # Filling a hole changes the population available at later evaluations.
            later_scores = {lo: (result["wins"] + 0.5 * result["draws"]) / result["games"]
                            for (upper, lo), result in matches.items() if upper == hi}
            entries[hi] = _diagnostics(hi, prefix_rates, later_scores)

    report.update(updates=updates, elo_by_update=ratings,
                  timeline=[dict(entries[hi], global_elo=ratings[hi]) for hi in sorted(entries)])
    write_json(history_path(output), report)
    return True


def backfill_elo_history(trainer, output, committed_update):
    """Replay missing scheduled evaluations from committed snapshots in update order."""
    interval = trainer.config.run.eval_every
    if not interval:
        return False
    done = {r["update"] for r in _read_history(output)["timeline"] if r.get("evaluated", True)}
    changed = False
    for update, path in checkpoints(output):
        if 0 < update <= committed_update and update % interval == 0 and update not in done:
            changed |= update_elo_history(trainer, output, update, path)
    return changed
