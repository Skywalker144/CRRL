"""CPU regression checks for the reference training and rating math."""

from contextlib import closing
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splab.config import Config
from splab.core import returns
from splab.core.action_space import ActionTree
from splab.core.trainer import Trainer
from splab.elo_tracker import _fit, _fit_sparse_bt_elo
from splab.games.base import Observation, PolicyOutput, Prediction, Transition, frame_rows
from splab.profiles import load_profile


def test_event_lambdas_returns_and_config():
    config, _ = load_profile("configs/cr_xbow_emagnet")
    assert config.train.event_lambdas == (0.997, 0.93)
    assert Config.from_dict(config.serializable()) == config
    previous = replace(config, train=replace(config.train, event_lambdas=()))
    assert "event_lambdas" not in previous.serializable()["train"]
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
        self.forced_wait = forced_wait

    def observe(self, *, training):
        t = self.step_number
        packed = np.zeros((2, 288), dtype=np.uint8)
        if not self.forced_wait:
            packed[t, -1] = 128
        action = np.array([[int(t == 0 and not self.forced_wait)], [0]])
        return Observation({"mask": packed, "action": action}, {})

    def step(self, actions):
        self.step_number += 1
        return Transition(np.array([self.step_number == 2]), np.array([1.0]), np.array([0.2, -0.2], np.float32))

    def close(self):
        pass


def test_cr_forced_wait_does_not_dilute_policy_statistics(tmp_path, monkeypatch):
    from splab.games.cr.adapter import Adapter

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.tensor(0.25))

    class ChoiceAdapter:
        device = torch.device("cpu")
        head_names = ("cmd",)
        recurrent = False
        fixed_episode_batch = True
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

        def session(self, games, seed, *, training):
            return _ChoiceSession(self.forced_wait)

        def forward(self, model, obs, state, *, auxiliary=False):
            choices = obs["mask"].bool().any(-1)
            logits = torch.stack((torch.zeros_like(model.logit), model.logit)).expand(len(choices), -1)
            tree = ActionTree.from_logits(logits, torch.stack((torch.ones_like(choices), choices), -1))
            value = model.logit.expand(len(choices))
            return Prediction(tree, value, shape=value)

        def act(self, model, obs, state, generator, temperature):
            fields = {key: torch.from_numpy(value) for key, value in obs.items()}
            pred = self.forward(model, fields, state)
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
        for key in ("policy_loss", "anchor_kl", "magnet_loss", "clip_fraction", "clip_idle", "clip_active"):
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
        result = trainer.train()
        assert (result["policy_loss"], result["anchor_kl"], result["magnet_loss"], result["clip_fraction"]) == (0,) * 4
        assert result["value_bce"] > 0


def test_cr_auxiliary_reference_weights_and_spatial_bce():
    from splab.games.cr.targets import auxiliary

    resource = torch.zeros((1, 3), requires_grad=True)
    classes = [0, 0, 0, 0, 1, 2, 3, 4]
    cycle = torch.nn.functional.one_hot(torch.tensor([classes]), 5).float().requires_grad_()
    play = torch.zeros((1, 9), requires_grad=True)
    lane = torch.zeros(1, requires_grad=True)
    towers = torch.zeros((1, 1, 2), requires_grad=True)
    spatial = torch.zeros((1, 1, 8), requires_grad=True)
    prediction = SimpleNamespace(aux=(resource, cycle, play, lane, towers, spatial))
    targets = dict(aux_resource_diff=np.array([[0.1, 0, 0.1]], np.float32),
                   aux_resource_future_valid=np.array([True]),
                   aux_enemy_cycle=np.array([classes]),
                   aux_enemy_next_play=np.array([1]), aux_enemy_next_lane=np.array([1]),
                   aux_future_lanes=np.full((1, 1, 2), 0.1, np.float32),
                   aux_future_lanes_valid=np.ones((1, 1), bool), aux_spatial=np.array([[[1]]], np.uint8),
                   aux_spatial_valid=np.ones(1, bool))
    metrics = {}
    loss = auxiliary(prediction, targets, [0], torch.tensor([True]), "cpu", metrics=metrics)
    expected = (0.070 * (0.1 / 3) + 0.019 * math.log1p(4 / math.e)
                + 0.074 * 0.05 + 0.018 * (15 / 8) * math.log(2))
    assert loss.item() == pytest.approx(expected)
    assert 0.01 < loss.item() < 0.05
    assert set(metrics) == {"aux_cycle_acc", "aux_hand_acc", "aux_elixir_mae"}
    assert all(not metric.requires_grad for metric in metrics.values())
    loss.backward()
    assert play.grad is None and lane.grad is None
    assert spatial.grad[0, 0, 0].item() == pytest.approx(-0.018 * 8 / 16)
    assert spatial.grad[0, 0, 1].item() == pytest.approx(0.018 / 16)


@pytest.mark.native_lol
def test_lol_refresh_and_independent_critic_optimizer(tmp_path, monkeypatch):
    base, _ = load_profile("configs/checks/lol_smoke")
    config = replace(base, run=replace(base.run, device="cpu"),
                     network=replace(base.network, privileged_critic=True),
                     environment=replace(base.environment, limit=1.0),
                     train=replace(base.train, auxiliary_weight=0))
    clip = torch.nn.utils.clip_grad_norm_
    clipped = []

    def track(params, *args, **kwargs):
        params = tuple(params)
        clipped.append(set(map(id, params)))
        return clip(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", track)
    with closing(Trainer(config, tmp_path)) as trainer:
        actor_params = set(map(id, trainer.net.parameters()))
        critic_params = set(map(id, trainer.critic.parameters()))
        assert not actor_params & critic_params
        critic_before = [p.detach().clone() for p in trainer.critic.parameters()]
        collect = trainer.collect
        stale = []

        def track_collection(*args, **kwargs):
            rollout = collect(*args, **kwargs)
            stale.append(trainer._streams[trainer.scope].hidden.clone())
            return rollout

        monkeypatch.setattr(trainer, "collect", track_collection)
        result = trainer.train()
        assert clipped == [actor_params, critic_params] * result["sgd_steps"]
        assert any(not torch.equal(a, b) for a, b in zip(critic_before, trainer.critic.parameters()))
        stream = trainer._streams[trainer.scope]
        assert np.all(stream.age == config.train.rollout_steps)
        assert not torch.equal(stream.hidden, stale[0])
        for model, state, prefix in ((trainer.net, stream.hidden, stream.prefix_public),
                                     (trainer.critic, stream.critic_state, stream.prefix_private)):
            obs = {key: torch.from_numpy(value[:, :stream.age[0]].swapaxes(0, 1)) for key, value in prefix.items()}
            with torch.no_grad():
                expected = model.rehydrate(obs, torch.from_numpy(stream.age))
            torch.testing.assert_close(state, expected, atol=0, rtol=0)

        payload = trainer.state()
        trainer.restore(payload)
        assert trainer.optimizer.state and trainer.critic_optimizer.state
        combined = torch.optim.AdamW([*trainer.net.parameters(), *trainer.critic.parameters()])
        legacy = dict(payload, optimizer=combined.state_dict())
        del legacy["critic_optimizer"]
        trainer.restore(legacy)
        assert not trainer.optimizer.state and not trainer.critic_optimizer.state
        assert trainer.update == payload["update"]
        trainer.restore(dict(legacy, critic_optimizer=payload["critic_optimizer"]))
        assert not trainer.optimizer.state and not trainer.critic_optimizer.state

        for _ in range(trainer.adapter.max_steps):
            hidden, critic, age = stream.hidden.clone(), stream.critic_state.clone(), stream.age.copy()
            rollout, _ = collect()
            torch.testing.assert_close(rollout.init_hidden, hidden, atol=0, rtol=0)
            torch.testing.assert_close(rollout.init_critic, critic, atol=0, rtol=0)
            if rollout.done.any():
                for seat in range(len(age)):
                    finished = np.flatnonzero(rollout.done[:, seat])
                    expected = len(rollout.done) - 1 - finished[-1] if len(finished) else age[seat] + len(rollout.done)
                    assert stream.age[seat] == expected
                break
        else:
            pytest.fail("LoL episodes did not reset")

    with closing(Trainer(config, tmp_path)) as resumed:
        resumed.restore(payload)
        rollout, _ = resumed.collect()
        assert torch.count_nonzero(rollout.init_hidden) == 0
        assert torch.count_nonzero(rollout.init_critic) == 0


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
