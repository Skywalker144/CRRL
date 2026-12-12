"""Replay two V5 policies on the same self-play observations. No optimizer steps."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from crrl.config import Config
from crrl.core.action_space import categorical_kl, chosen
from crrl.core.surrogates import objective
from crrl.core.trainer import Trainer, verify_policy
from crrl.games.cr.adapter import hand_ids
from crrl.games.cr.privileged_critic import VALUE_CONTRACT
from crrl.provenance import load


def summarize(pr):
    tp, predicted, positives = map(int, pr)
    return dict(positive=positives, predicted=predicted, true_positive=tp,
                precision=tp / predicted if predicted else None, recall=tp / positives if positives else None)


def counts(mask, truth):
    return np.stack([(mask & truth).sum((0, 2)), mask.sum((0, 2)), truth.sum((0, 2))], axis=1)


@torch.no_grad()
def diagnose(trainer, reference, candidate, thresholds, critic=None):
    adapter, device = trainer.adapter, trainer.device
    trainer.reset("diagnostic", trainer.config.run.seed, reference, reuse_initial=True)
    # reset prepares the schedule for u0. Use the deployed model buffers for replay.
    trainer.update = reference["update"]
    trainer.net.load_state_dict(reference["model"])
    if critic is not None:
        if critic.get("version") != VALUE_CONTRACT:
            raise ValueError("Incompatible reference Critic")
        trainer.privileged_critic.load_state_dict(critic["model"])
    trainer.net.eval()
    verify_policy(candidate, adapter, initialization=True)
    trainer.ema.load_state_dict(candidate["model"])
    rollout, targets = trainer.collect()
    spatial = {f"p>={p}": np.zeros((6, 3), np.int64) for p in thresholds}
    spatial["persist"] = np.zeros((6, 3), np.int64)
    samples = []
    for index in trainer.batches(rollout):
        obs, _ = adapter.rows(rollout.frames, *index, device)
        old = adapter.forward(trainer.net, obs).policy
        pred = adapter.forward(trainer.ema, obs, auxiliary=True)
        actions = torch.as_tensor(rollout.actions[index], device=device)
        cmd = actions[:, 0]
        card = chosen(hand_ids(obs), (cmd - 1).clamp_min(0))
        terms = torch.as_tensor(rollout.logp[index], device=device)
        adv = torch.as_tensor(rollout.advantage[index], device=device)
        obj = objective(trainer.config.selfplay, pred.policy, actions, terms, adv)
        kl = categorical_kl(pred.policy.heads[0].logits, old.heads[0].logits)
        sampled = torch.stack((card, terms[:, 1].exp(), chosen(kl, cmd), obj.clipped, obj.directional), 1)
        samples.append(sampled[cmd > 0].cpu().numpy())

        # Target t-20 is the current privileged occupancy. Compare on common support.
        t, seat = index
        valid = (t >= 20) & targets["aux_future_spatial_valid"][index]
        heat = targets["aux_future_spatial"]
        truth = np.unpackbits(heat[t[valid], seat[valid]], axis=-1, bitorder="little").astype(bool)
        now = np.unpackbits(heat[t[valid] - 20, seat[valid]], axis=-1, bitorder="little").astype(bool)
        spatial["persist"] += counts(now, truth)
        probabilities = pred.aux.spatial.sigmoid().cpu().numpy()[valid]
        for p in thresholds:
            spatial[f"p>={p}"] += counts(probabilities >= p, truth)

    cards, prob, kl, outside, stopped = np.concatenate(samples).T

    def group(mask):
        row = dict(plays=int(mask.sum()), pos_kl=float(kl[mask].mean()),
                   out_of_bounds=float(outside[mask].mean()))
        if critic is not None:
            row["directional"] = float(stopped[mask].mean())
        return row

    edges = [0., .001, .01, .1, 1.01]
    names = [f"{side}_{kind}" for side in ("own", "enemy") for kind in ("building", "air", "ground")]
    return dict(episodes=rollout.stats["episodes"], reference=reference["update"], candidate=candidate["update"],
                reference_critic=critic is not None,
                by_card={adapter._card_names[int(i)]: group(cards == i) for i in np.unique(cards)},
                by_old_pos_prob={f"[{a},{b})": group(mask) for a, b in zip(edges, edges[1:])
                                 if (mask := (prob >= a) & (prob < b)).any()},
                spatial={k: {name: summarize(r) for name, r in zip(names, rows)} for k, rows in spatial.items()})


def policy(payload):
    if "policy" not in payload:
        return payload
    # Learner weights and private value estimates share the same update.
    if payload["policy"]["update"] != payload["update"]:
        raise ValueError("Checkpoint policy and learner updates differ")
    return dict(payload["policy"], model=payload["network"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[.01, .1, .5])
    args = parser.parse_args()
    payload = load(args.reference)
    reference = policy(payload)
    candidate = policy(load(args.candidate)) if args.candidate else reference
    cfg = Config.from_dict(reference["config"])
    if (cfg.network.arch != "battlenet_v5" or cfg.network.memory_mode == "frame_lstm"
            or not cfg.network.auxiliary or cfg.selfplay.surrogate == "neurd"):
        parser.error("Requires V5 stateless/event_lstm with auxiliary heads and PPO or RIPO")
    if args.games < 1 or any(not 0 < p < 1 for p in args.thresholds):
        parser.error("Expected positive games and thresholds in (0, 1)")
    cfg = replace(cfg, environment=replace(cfg.environment, games=args.games),
                  train=replace(cfg.train, auxiliary_weight=cfg.train.auxiliary_weight or 1.),
                  run=replace(cfg.run, device=args.device))
    with TemporaryDirectory() as folder, closing(Trainer(cfg, Path(folder))) as trainer:
        result = diagnose(trainer, reference, candidate, args.thresholds, payload.get("privileged_critic"))
        print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
