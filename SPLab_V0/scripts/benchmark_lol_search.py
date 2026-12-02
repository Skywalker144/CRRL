"""Paired Aatrox checkpoint match and synchronized decision latency for M vs 0."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from splab.config import Config
from splab.core.trainer import device_generator, take_fields
from splab.evaluation import load_entrant
from splab.games.lol.adapter import Adapter
from splab.provenance import digest, load


@torch.inference_mode()
def benchmark(checkpoint, pairs, seed, sims):
    payload = load(checkpoint)
    config = Config.from_dict(payload["config"])
    adapter = Adapter(config, "cuda")
    model = load_entrant(adapter, payload)
    games, seconds = [], np.zeros(2)
    match_seconds = 0.0
    for pair in range(pairs):
        game_seed = seed + pair
        for search_seat in (0, 1):
            rng = np.random.default_rng(game_seed)
            generator = device_generator(adapter, game_seed)
            hidden = adapter.initial(model, 2, adapter.device)
            with closing(adapter.session(1, game_seed)) as session:
                for step in range(1, adapter.max_steps + 1):
                    turn_start = perf_counter()
                    public = session.observe().public
                    orders = np.empty((2, 3), dtype=np.int64)
                    next_hidden = hidden.clone()
                    for budget, side in enumerate((1 - search_seat, search_seat)):
                        torch.cuda.synchronize()
                        start = perf_counter()
                        if budget:
                            result, _, memory = adapter.search(session.native.duel(0), (model, model), hidden, sims, rng)
                            next_hidden[:, :, side] = memory[:, :, side]
                            sigma = result.policy[side]
                            orders[side] = result.candidates[side][rng.choice(len(sigma), p=sigma)]
                        else:
                            obs = take_fields(public, slice(side, side + 1))
                            out = adapter.act(model, obs, hidden[:, :, side:side + 1], generator)
                            next_hidden[:, :, side:side + 1] = out.state
                            orders[side] = out.actions[0].cpu().numpy()
                        torch.cuda.synchronize()
                        seconds[budget] += perf_counter() - start
                    hidden = next_hidden
                    transition = session.step(orders)
                    match_seconds += perf_counter() - turn_start
                    if transition.done[0]:
                        score = float(transition.score[0])
                        games.append(dict(seed=game_seed, search_seat=search_seat, steps=step,
                                          score=1 - score if search_seat else score))
                        break
                else:
                    raise RuntimeError("Duel exceeded its configured duration")
    scores = [game["score"] for game in games]
    steps = sum(game["steps"] for game in games)
    return dict(checkpoint=str(checkpoint.resolve()), sha256=digest(checkpoint), gpu=torch.cuda.get_device_name(),
                simulations=sims, candidates=config.selfplay.search_candidates, games=games, steps=steps,
                wins=scores.count(1), draws=scores.count(.5), losses=scores.count(0),
                win_rate=scores.count(1)/len(scores), mean_score=float(np.mean(scores)),
                match_ms_per_step=1000 * match_seconds / steps,
                decision_ms=dict(raw=1000*seconds[0]/steps, search=1000*seconds[1]/steps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=9137)
    parser.add_argument("--sims", type=int, default=32)
    options = parser.parse_args()
    if min(options.pairs, options.sims) < 1:
        parser.error("pairs and sims must be positive")
    print(json.dumps(benchmark(options.checkpoint, options.pairs, options.seed, options.sims), indent=2))
