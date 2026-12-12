"""CPU regression checks for the reference training and rating math."""

from contextlib import closing
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrl.config import Config
from crrl.core import returns
from crrl.core.action_space import ActionTree
from crrl.core.trainer import Trainer
from crrl.elo_tracker import _fit, _fit_sparse_bt_elo
from crrl.games.base import Observation, PolicyOutput, Prediction, Transition, frame_rows
from crrl.profiles import load_profile


def test_event_lambdas_returns_and_config():
    config, _ = load_profile("configs/cr_xbow_emagnet")
    assert config.train.event_lambdas == (0.997, 0.93)
    assert Config.from_dict(config.serializable()) == config
    previous = replace(config, train=replace(config.train, event_lambdas=()))
    assert previous.serializable()["train"]["event_lambdas"] == []
    assert Config.from_dict(previous.serializable()) == previous
    assert config.signature() == previous.signature()
    for invalid in [(0.9,), (0.9, 1.1)]:
        with pytest.raises(ValueError, match="event_lambdas"):
            replace(config, train=replace(config.train, event_lambdas=invalid)).validate()

    actions = np.array([[0, 1], [1, 0], [1, 0]])
    lam = np.where(actions == 0, *config.train.event_lambdas).astype(np.float32)
    values = np.array([[0.1, 0.2], [0.4, 0.5], [0.6, 0.7], [0.9, 0.8]], dtype=np.float32)
    rewards = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    done = np.array([[False, False], [True, False], [False, True]])
    gamma = 0.998
    expected = [
        [gamma * (0.003 * 0.4 + 0.997), gamma * (0.07 * 0.5 + 0.93 * gamma * (0.003 * 0.7 + 0.997))],
        [1, gamma * (0.003 * 0.7 + 0.997)],
        [gamma * 0.9, 1],
    ]
    np.testing.assert_allclose(returns.lambda_returns(values, rewards, done, lam, gamma=gamma), expected)
    np.testing.assert_allclose(returns.gae(values, rewards, done, lam, gamma=gamma),
                               expected - values[:-1], atol=1e-7)


class _ChoiceSession:
    def __init__(self, forced_wait):
        self.step_number = 0
        self.force = forced_wait

    def reset_episode(self, seed, *, shaping):
        self.step_number = 0

    def record_targets(self, frame):
        pass

    def observe(self, *, training, defer_targets=False):
        t = self.step_number
        packed = np.zeros((2, 288), dtype=np.uint8)
        if not self.force.forced_wait:
            packed[t, -1] = 128
        action = np.array([[int(t == 0 and not self.force.forced_wait)], [0]])
        return Observation({"mask": packed, "action": action}, {})

    def step(self, actions):
        self.step_number += 1
        return Transition(np.array([self.step_number == 2]), np.array([1.0]), np.array([0.2, -0.2], np.float32))

    def close(self):
        pass


def test_cr_forced_wait_does_not_dilute_policy_statistics(tmp_path, monkeypatch):
    from crrl.games.cr.adapter import Adapter

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.tensor(0.25))

    class ChoiceAdapter:
        device = torch.device("cpu")
        head_names = ("cmd",)
        mask_unselectable = True
        shape_event_lambdas = Adapter.shape_event_lambdas
        forced_wait = False
        max_steps = 2
        model = Actor
        rows = staticmethod(frame_rows)
        idle = staticmethod(Adapter.idle)
        selectable_mask = staticmethod(Adapter.selectable_mask)

        def critic(self):
            return None

        def clear_actors(self, keep):
            pass

        def initial(self, model, rows, device):
            return None

        def training_session(self, games, seed, *, shaping):
            return _ChoiceSession(self)

        def forward(self, model, obs, *, auxiliary=False, with_command_features=False):
            choices = obs["mask"].bool().any(-1)
            logits = torch.stack((torch.zeros_like(model.logit), model.logit)).expand(len(choices), -1)
            tree = ActionTree.from_logits(logits, torch.stack((torch.ones_like(choices), choices), -1))
            value = model.logit.expand(len(choices))
            return Prediction(tree, value, shape=value)

        def act(self, model, obs, generator, temperature):
            fields = {key: torch.from_numpy(value) for key, value in obs.items()}
            pred = self.forward(model, fields)
            return PolicyOutput(fields["action"], pred.policy.selected(fields["action"])[0], pred.value.sigmoid(),
                                shape=pred.shape)

    base, _ = load_profile("configs/cr_xbow_emagnet")
    config = replace(base, environment=replace(base.environment, games=1), run=replace(base.run, device="cpu"),
                     selfplay=replace(base.selfplay, surrogate="ppo", prior_mode="none", magnet_mode="uniform",
                                      magnet_warmup=0),
                     train=replace(base.train, lr=0.5, epochs=2, minibatch=4,
                                   auxiliary_weight=0, shape_weight=0, value_weight=0, kl_limit=0.0))
    with (closing(Trainer(config, tmp_path / "masked", ChoiceAdapter())) as masked,
          closing(Trainer(config, tmp_path / "choices_only", ChoiceAdapter())) as choices_only):
        rollout, _ = masked.collect()
        choice = np.stack([Adapter.selectable_mask(obs.public) for obs in rollout.frames])
        assert rollout.targets[0, 0] == pytest.approx(0.005 * rollout.values[1, 0] + 0.995)
        np.testing.assert_allclose(rollout.advantage[choice], [1.0, -1.0])
        assert not np.isclose(rollout.advantage[0, 0], rollout.advantage[1, 0])

        collect = choices_only.collect

        def filtered(*args, **kwargs):
            sample, aux = collect(*args, **kwargs)
            sample.active &= choice
            return sample, aux

        monkeypatch.setattr(choices_only, "collect", filtered)
        actual, expected = masked.train(), choices_only.train()
        assert actual["anchor_kl"] > 0
        assert actual["magnet_loss"] > 0
        for key in ("policy_loss", "anchor_kl", "magnet_loss", "clip_fraction", "clip_idle", "clip_active",
                    "cond_entropy_cmd"):
            assert actual[key] == pytest.approx(expected[key], abs=1e-7)

    shaped = replace(config, train=replace(config.train, shape_weight=0.2, kl_limit=0.025))
    with closing(Trainer(shaped, tmp_path / "shaped", ChoiceAdapter())) as trainer:
        rollout, _ = trainer.collect()
        # Seat zero played and seat one waited at t=0.
        reward = np.array([0.2, -0.2])
        lam = np.array([0.92, 0.995])
        np.testing.assert_allclose(rollout.shape_targets[0], reward + 0.998 * ((1 - lam) * 0.25 + lam * reward))
        np.testing.assert_allclose(rollout.shape_targets[1], reward)
        trainer.adapter.forced_wait = True
        trainer.lr.factor = 0.5
        result = trainer.train()
        assert not ({"policy_loss", "anchor_kl", "magnet_loss"} & result.keys())
        assert result["clip_fraction"] == 0
        assert "cond_entropy_cmd" not in result
        assert trainer.lr.factor == 0.5
        assert result["value_bce"] > 0

        trainer.adapter.forced_wait = False
        collect = trainer.collect

        def capped(*args, **kwargs):
            sample, aux = collect(*args, **kwargs)
            sample.stats["at_cap"] = 0.58
            return sample, aux

        monkeypatch.setattr(trainer, "collect", capped)
        trainer.config = replace(shaped, train=replace(shaped.train, lr=1e-5))
        result = trainer.train()
        assert result["anchor_kl"] < shaped.train.kl_target_low
        assert trainer.lr.factor == pytest.approx(0.5 * shaped.train.kl_lr_up)

    vtrace = replace(shaped, train=replace(shaped.train, use_vtrace=True))
    baseline = replace(vtrace, train=replace(vtrace.train, shape_weight=0))
    with (closing(Trainer(vtrace, tmp_path / "trace-shaped", ChoiceAdapter())) as trainer,
          closing(Trainer(baseline, tmp_path / "trace-terminal", ChoiceAdapter())) as plain):
        sample, _ = trainer.collect()
        terminal, _ = plain.collect()
        # With on-policy ratios, the shaping correction bootstraps from v_{t+1}.
        r = np.tile(np.array([0.2, -0.2], dtype=np.float32), (2, 1))
        expected = r - 0.25
        expected[0] += vtrace.train.shape_gamma * sample.shape_targets[1]
        np.testing.assert_allclose(sample.advantage, terminal.advantage + 0.2 * expected, atol=1e-7)
        assert ((0 <= sample.targets) & (sample.targets <= 1)).all()


def test_cr_auxiliary_reference_weights_and_spatial_bce():
    from crrl.games.cr.targets import auxiliary

    resource = torch.zeros((1, 3), requires_grad=True)
    classes = [0, 0, 0, 0, 1, 2, 3, 4]
    cycle = torch.nn.functional.pad(torch.nn.functional.one_hot(torch.tensor([classes]), 5).float(), (1, 0))
    cycle.requires_grad_()
    towers = torch.zeros((1, 1, 2), requires_grad=True)
    spatial = torch.zeros((1, 1, 8), requires_grad=True)
    prediction = SimpleNamespace(aux=(resource, cycle, towers, spatial))
    targets = dict(aux_resource_diff=np.array([[0.1, 0, 0.1]], np.float32),
                   aux_resource_future_valid=np.array([True]),
                   aux_enemy_cycle=np.array([[classes]]), aux_enemy_revealed=np.array([[np.arange(1, 9)]]),
                   enemy_deck_columns=np.arange(8)[None, :],
                   aux_future_lanes=np.full((1, 1, 2), 0.1, np.float32),
                   aux_future_lanes_valid=np.ones((1, 1), bool), aux_future_spatial=np.array([[[1]]], np.uint8),
                   aux_future_spatial_valid=np.ones(1, bool))
    metrics = {}
    targets = {key: val[:, None] if key not in {"enemy_deck_columns", "aux_enemy_cycle", "aux_enemy_revealed"}
               else val for key, val in targets.items()}
    index = np.array([0]), np.array([0])
    loss = auxiliary(prediction, targets, index, slice(None), "cpu", torch.arange(1, 9),
                     torch.ones(8, dtype=torch.bool), metrics=metrics)
    expected = (0.070 * (0.1 / 3) + 0.019 * math.log1p(4 / math.e)
                + 0.074 * 0.05 + 0.018 * (15 / 8) * math.log(2))
    assert loss.item() == pytest.approx(expected)
    assert 0.01 < loss.item() < 0.05
    assert metrics["aux_hand_acc_rev4"].support == 1
    assert metrics["aux_cycle_acc_rev8"].support == 8
    assert not metrics["aux_elixir_mae"].requires_grad
    loss.backward()
    assert all(tensor.grad.abs().sum() > 0 for tensor in prediction.aux)
    assert spatial.grad[0, 0, 0].item() == pytest.approx(-0.018 * 8 / 16)
    assert spatial.grad[0, 0, 1].item() == pytest.approx(0.018 / 16)




def test_sparse_bt_elo_rises_with_transitive_chain():
    empty = np.zeros((2, 2))
    np.testing.assert_array_equal(_fit_sparse_bt_elo(empty, empty), [1000.0, 1000.0])
    np.testing.assert_array_equal(_fit_sparse_bt_elo(empty[:1, :1], empty[:1, :1]), [1000.0])

    # At most four earlier and four later opponents per snapshot. A 0.47
    # log-odds step implies about 78% average win rates across these matchups.
    matches = {(hi, lo): dict(games=512, wins=round(512 / (1 + math.exp(-0.47 * (hi - lo)))), draws=0)
               for hi in range(30) for lo in range(max(0, hi - 4), hi)}
    peaks = []
    for n in (10, 20, 30):
        elo, rates = _fit(range(n), matches)
        assert elo[0] == 1000.0
        assert (np.diff(elo) > 0).all()
        assert rates[1, 0] == matches[1, 0]["wins"] / matches[1, 0]["games"]
        peaks.append(elo[-1])
    assert peaks[0] < peaks[1] < peaks[2]
    assert peaks[2] > 2500


