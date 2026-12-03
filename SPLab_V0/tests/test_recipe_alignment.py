"""Calibration and numerical behavior of the two Scheme A recipes."""

from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from splab.config import Config, Environment, Network, Run, SelfPlay, Train
from splab.core.action_space import ActionTree, Head
from splab.core.schedules import KLAdaptiveLR
from splab.core.trainer import Trainer
from splab.games.base import Observation, Prediction, RolloutBatch
from splab.profiles import load_profile


def test_calibrated_profiles():
    lol, _ = load_profile("configs/lol_aatrox_emagnet")
    cr, _ = load_profile("configs/cr_xbow_emagnet")
    recipes = (
        (lol, dict(timeout_value=0.0, kill_time_bonus=0.05),
         dict(surrogate="ripo_factored", ripo_delta=0.02, magnet_mode="emagnet_rev", exploration="entropy_barrier",
              prior_mode="game_default", league_mode="stratified_pfsp",
              magnet_head_scales=(1.0, 0.2, 0.27), magnet_warmup_uniform=True),
         dict(kl_target=0.0, kl_target_low=0.002, kl_target_high=0.012, kl_lr_up=1.03,
              kl_lr_down=0.95, lr_scale_min=0.15, lr_scale_max=1.2, anchor_beta=0.06, ema_warmup=True)),
        (cr, {},
         dict(surrogate="ripo", magnet_mode="emagnet_rev", exploration="none",
              prior_mode="game_default", league_mode="stratified_pfsp", ripo_epsilon_max=1.5,
              magnet_alpha=0.02, magnet_warmup=150, prior_decay_updates=800,
              historical_ratio=0.35, active_opponents=4, pfsp_epsilon=0.05),
         dict(lr_schedule="constant", kl_target=0.0, event_lambdas=(0.997, 0.93),
              shape_weight=0.20, shape_gamma=0.998, shape_hold_updates=100,
              shape_decay_updates=300, epochs=2, minibatch=512, ema_warmup=True)),
    )
    for cfg, env, selfplay, train in recipes:
        assert Config.from_dict(cfg.serializable()) == cfg
        assert cfg.selfplay.magnet_ema_interval == cfg.train.policy_ema_interval == "update"
        assert cfg.selfplay.magnet_tau == SelfPlay().magnet_tau
        assert cfg.train.policy_ema == Train().policy_ema
        for section, settings in (("environment", env), ("selfplay", selfplay), ("train", train)):
            part = getattr(cfg, section)
            assert {key: getattr(part, key) for key in settings} == settings
    original = replace(lol, environment=replace(lol.environment, timeout_value=-1.0, kill_time_bonus=0.0))
    assert original.signature() == lol.signature()
    assert "timeout_value" not in original.serializable()["environment"]
    assert "kl_lr_up" not in lol.serializable()["train"]
    assert "magnet_warmup_uniform" not in cr.serializable()["selfplay"]
    assert 0 < cr.train.kl_target_low < cr.train.kl_target_high < cr.train.kl_limit
    assert cr.train.anchor_beta > 0


@pytest.mark.parametrize("section,changes,error", [
    ("train", {"policy_ema_interval": "epoch"}, "policy_ema_interval"),
    ("train", {"policy_ema": 1.1}, "training fractions"),
    ("train", {"kl_target_low": 0.02, "kl_target_high": 0.01}, "Invalid KL targets"),
    ("train", {"kl_target": 0.01, "kl_target_low": 0.005, "kl_target_high": 0.02}, "cannot be combined"),
    ("selfplay", {"magnet_ema_interval": "epoch"}, "magnet_ema_interval"),
    ("selfplay", {"pfsp_ema_alpha": 0}, "pfsp_ema_alpha"),
    ("selfplay", {"pfsp_ema_alpha": 1.1}, "pfsp_ema_alpha"),
    ("selfplay", {"slot_kl_tail": 0.03}, "slot_kl_tail"),
    ("selfplay", {"prior_decay_updates": 0}, "scheduled CR game prior"),
])
def test_recipe_configuration_validation(section, changes, error):
    cfg, _ = load_profile("configs/cr_xbow_emagnet")
    with pytest.raises(ValueError, match=error):
        replace(cfg, **{section: replace(getattr(cfg, section), **changes)}).validate()


@pytest.mark.native_lol
def test_lol_terminal_rewards_keep_raw_match_scores():
    from splab.games.lol.adapter import ArenaSession, METRICS

    cfg, _ = load_profile("configs/lol_aatrox_emagnet")
    done = np.array([True, True, True, True])
    raw = np.array([0.5, 1.0, 1.0, 0.0], dtype=np.float32)
    stats = np.zeros((4, len(METRICS)), dtype=np.float32)
    stats[:, METRICS.index("kill")] = [0, 1, 1, 0]
    stats[:, METRICS.index("duration")] = [20, 4, 16, 20]
    session = object.__new__(ArenaSession)
    session.adapter = SimpleNamespace(config=cfg, limit=20.0)
    session.native = SimpleNamespace(advance=lambda _: (done, raw, stats))
    session.games, session.turn, session.capture_aux = 4, 0, False
    session.training = True
    orders = np.zeros((8, 3), dtype=np.int32)
    result = session.step(orders)
    np.testing.assert_array_equal(result.score, [0.5, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(result.terminal, [[0, 0], [0.99, 0], [0.96, 0], [0, 0]])
    session.training = False
    assert session.step(orders).terminal is None


@pytest.mark.native_lol
def test_lol_entropy_barrier_splits_direction_and_uses_sampled_distance():
    from splab.games.lol.adapter import Adapter, Cmd

    adapter = object.__new__(Adapter)
    move, skill = int(Cmd.MOVE), int(Cmd.MOVE) + 1
    cmd = torch.zeros(1, skill + 1, requires_grad=True)
    legal = torch.zeros_like(cmd, dtype=torch.bool)
    legal[:, [move, skill]] = True
    directions = torch.zeros(1, skill + 1, 2)
    directions[:, move] = torch.tensor([0.0, -torch.inf])
    distance_active = legal.clone()
    distance_active[:, move] = False
    distances = torch.zeros(1, skill + 1, 2, 2)
    distances[:, skill, 0] = torch.tensor([0.0, -torch.inf])
    tree = ActionTree.from_logits(cmd, legal, Head(directions, legal),
                                  Head(distances, distance_active, parent=0))
    base = 0.5 * 0.45**2
    move_loss = adapter.entropy_barrier(tree, 1.0, actions=torch.tensor([[move, 0, 0]]))
    skill_loss = adapter.entropy_barrier(tree, 1.0, actions=torch.tensor([[skill, 0, 0]]))
    assert move_loss.item() == pytest.approx(base)
    assert skill_loss.item() == pytest.approx(base + 0.15**2)
    move_loss.backward()
    torch.testing.assert_close(cmd.grad, torch.zeros_like(cmd))


def test_kl_lr_deadband_and_direction_guards():
    lr = KLAdaptiveLR(low=0.002, high=0.012, min_scale=0.95, max_scale=1.03)
    for kl, up in ((0.002, True), (0.012, True), (0.001, False)):
        lr.observe(kl, allow_up=up)
        assert lr.factor == 1.0
    lr.observe(0.001)
    assert lr.factor == pytest.approx(1.03)
    lr.observe(0.013)
    assert lr.factor == pytest.approx(1.03 * 0.95)
    lr.observe(0.001, early_stopped=True)
    assert lr.factor == pytest.approx(0.95)
    single_target = KLAdaptiveLR(0.01)
    single_target.observe(0.02)
    assert single_target.factor == pytest.approx(1 / 1.5)
    single_target.observe(0.0)
    assert single_target.factor == pytest.approx(1.0)


class _ToyAdapter:
    recurrent = fixed_episode_batch = False
    device = "cpu"
    head_names = ("cmd",)

    def __init__(self, config):
        self.config = config

    def identity(self):
        return {"game": "lol"}

    def model(self):
        return nn.ParameterList([nn.Parameter(torch.tensor(0.4))])

    def critic(self):
        return None

    def clear_actors(self, keep):
        pass

    def rows(self, frames, times, seats, device):
        return len(times), None

    def forward(self, model, rows, state, *, auxiliary=False):
        logit = model[0].expand(rows)
        cmd = torch.stack((logit, torch.zeros_like(logit)), -1)
        return Prediction(ActionTree.from_logits(cmd, torch.ones_like(cmd, dtype=torch.bool)), logit)

    def idle(self, actions):
        return actions[:, 0] == 0


def _toy_trainer(folder, *, selfplay=SelfPlay(), **overrides):
    train = Train(lr=0.1, minibatch=1, epochs=2, value_weight=0, weight_decay=0, **overrides)
    cfg = Config(Environment(games=2), Network(), selfplay, train, Run(device="cpu"))
    adapter = _ToyAdapter(cfg)
    trainer = Trainer(cfg, folder, adapter)
    active = np.ones((1, 4), dtype=bool)
    policy = adapter.forward(trainer.net, 4, None).policy
    logp = policy.cmd[:, :1].detach().numpy()[None, ...]
    rollout = RolloutBatch([Observation({}, {})], np.zeros((1, 4, 1), dtype=np.int64), logp,
                           np.zeros((2, 4), dtype=np.float32), active.astype(np.float32),
                           active.astype(np.float32), np.zeros_like(active), active, {})
    trainer.collect = lambda *args, **kwargs: (rollout, None)
    return trainer


def test_anchor_beta_contributes_reverse_kl_gradient(tmp_path):
    baseline = _toy_trainer(tmp_path)
    anchored = _toy_trainer(tmp_path, anchor_beta=0.4)
    paths = []
    for trainer in (baseline, anchored):
        steps = []
        trainer.net[0].register_hook(
            lambda grad, trainer=trainer, steps=steps: steps.append((trainer.net[0].item(), grad.item())))
        trainer.train()
        paths.append(steps)
    plain, regularized = paths
    assert plain[0] == regularized[0]
    theta, grad = plain[1]
    p = 1 / (1 + math.exp(-theta))
    assert regularized[1][0] == theta
    assert regularized[1][1] - grad == pytest.approx(0.4 * p * (1 - p) * (theta - plain[0][0]), abs=1e-7)


def test_projected_kl_stops_both_loops_and_decays_lr(tmp_path):
    trainer = _toy_trainer(tmp_path, kl_limit=1e-5, kl_target_low=0.006, kl_target_high=0.015)
    result = trainer.train()
    assert result["kl_early_stopped"] == 1.0
    assert result["sgd_steps"] == trainer.grad_steps == 1
    assert result["lr_factor"] == pytest.approx(0.95)


@pytest.mark.parametrize("kl_limit,steps", [(0, 8), (1e-5, 1)])
def test_update_averages_use_final_weights_once(tmp_path, kl_limit, steps):
    selfplay = replace(SelfPlay(), magnet_mode="emagnet_rev", magnet_tau=0.25)
    trainer = _toy_trainer(tmp_path, selfplay=selfplay, kl_limit=kl_limit, policy_ema=0.75, ema_warmup=False)
    initial = trainer.net[0].item()
    assert trainer.train()["sgd_steps"] == steps
    expected = 0.75 * initial + 0.25 * trainer.net[0].item()
    assert trainer.ema[0].item() == pytest.approx(expected)
    assert trainer.magnet.anchor[0].item() == pytest.approx(expected)


@pytest.mark.parametrize("interval", ["update", "step"])
def test_policy_ema_warmup_and_resume(tmp_path, interval):
    train_options = dict(policy_ema=0.6, policy_ema_interval=interval)
    trainer = _toy_trainer(tmp_path, **train_options)
    samples = []
    if interval == "step":
        trainer.optimizer.register_step_post_hook(lambda *_: samples.append(trainer.net[0].item()))
    for _ in range(2):
        trainer.train()
        if interval == "update":
            samples.append(trainer.net[0].item())
    expected = sum(samples[:2]) / 2
    for value in samples[2:]:
        expected = 0.6 * expected + 0.4 * value
    assert trainer.ema[0].item() == pytest.approx(expected)
    resumed = _toy_trainer(tmp_path, **train_options)
    resumed.restore(trainer.state())
    assert resumed.update == trainer.update == 2
    assert resumed.grad_steps == trainer.grad_steps == 16
    torch.testing.assert_close(resumed.ema[0], trainer.ema[0], rtol=0, atol=0)
    trainer.train()
    resumed.train()
    torch.testing.assert_close(resumed.ema[0], trainer.ema[0], rtol=0, atol=0)
    if interval == "update":
        assert trainer.ema[0].item() == pytest.approx(0.6 * expected + 0.4 * trainer.net[0].item())


def test_uniform_magnet_warmup_and_shaping_schedule(tmp_path):
    cfg = SelfPlay(magnet_mode="emagnet_rev", magnet_alpha=0.3, magnet_head_scales=(0.5,),
                   magnet_warmup=2, magnet_warmup_uniform=True, exploration="entropy_barrier")
    trainer = _toy_trainer(tmp_path, selfplay=cfg, shape_weight=0.2, shape_hold_updates=100,
                           shape_decay_updates=300, kl_limit=1e-5, kl_target_low=0.009)
    result = trainer.train()
    p = 1 / (1 + math.exp(-0.4))
    assert result["magnet_loss"] == pytest.approx(0.15 * (p * math.log(2 * p)
                                                         + (1 - p) * math.log(2 * (1 - p))), abs=1e-8)
    for update, expected in ((0, 0.2), (100, 0.2), (250, 0.1), (400, 0.0), (800, 0.0)):
        trainer.update = update
        assert trainer._shape_weight() == pytest.approx(expected)


def test_cr_prior_and_slot_floor_anneal():
    from splab.games.cr.adapter import Adapter
    from splab.games.cr.battle import BattleNet

    adapter = object.__new__(Adapter)
    adapter.config, _ = load_profile("configs/cr_xbow_emagnet")
    net = BattleNet(8, 9, 16, 1, 4, 8, game_prior=True)
    ema = BattleNet(8, 9, 16, 1, 4, 8, game_prior=True)
    assert dict(net.named_buffers())["slot_floor"] is net.slot_floor
    assert net.slot_floor.shape == torch.Size([]) and net.slot_floor.dtype == torch.float32
    address = net.slot_floor.data_ptr()
    cmd = torch.tensor([[0.6, 0.3, 0.1], [1.0, 0.0, 0.0]], dtype=torch.float64).log()
    pos = torch.tensor([[[0.75, 0.25], [1, 0]], [[1, 0], [1, 0]]], dtype=torch.float64).log()
    mask = torch.tensor([[[1, 1], [1, 0]], [[0, 0], [0, 0]]], dtype=torch.bool)
    tree = adapter.distribution(cmd.requires_grad_(), pos.requires_grad_(), mask)
    timing = 0.6 * math.log(0.6 / 0.93) + 0.4 * math.log(0.4 / 0.07)
    slots = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    position = 0.3 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5)) / math.log(2)
    tail = adapter.config.selfplay.slot_kl_tail
    assert 0 < tail < 0.025
    for update, floor, position_scale in ((0, 0.02, 1.0), (250, None, 0.5), (400, 0.01, None),
                                          (800, 0, 0), (1200, 0, 0)):
        adapter.prepare_update(net, update)
        adapter.prepare_update(ema, update)
        main_scale = (1 + math.cos(math.pi * min(update, 800) / 800)) / 2
        if position_scale is None:
            position_scale = (1 + math.cos(math.pi * update / 500)) / 2
        assert net.slot_floor.data_ptr() == address
        assert net.slot_floor.item() == pytest.approx(0.02 * main_scale if floor is None else floor)
        torch.testing.assert_close(net.slot_floor, ema.slot_floor)
        prior = adapter.prior(net, tree, tree, update=update)
        assert prior.item() == pytest.approx(main_scale * (0.015 * timing + 0.025 * slots)
                                             + (1 - main_scale) * tail * slots
                                             + position_scale * 0.010 * position)
        if update == 0:
            prior.backward()
            assert torch.isfinite(cmd.grad).all() and torch.isfinite(pos.grad).all()
    cmd.grad = pos.grad = None
    tree = adapter.distribution(cmd, pos, mask)
    adapter.prior(net, tree, tree, update=800).backward()
    # The conditioning removes the WAIT gradient and raises the rarer legal card's logit.
    torch.testing.assert_close(cmd.grad[0], tail * torch.tensor([0., 0.25, -0.25], dtype=cmd.dtype))
    torch.testing.assert_close(cmd.grad[1], torch.zeros_like(cmd.grad[1]))
    torch.testing.assert_close(pos.grad, torch.zeros_like(pos.grad))
