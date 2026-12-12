from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from crrl.config import SelfPlay
from crrl.core.action_space import ActionTree, Head, chain_kl, mixture_kl
from crrl.core.magnets import Magnet, loss
from crrl.core.psro_solver import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash
from crrl.core.regularizers import entropy_barrier, entropy_floor
from crrl.core.returns import gae, lambda_returns
from crrl.core.surrogates import adaptive_epsilon, clipped_objective, objective

pytestmark = pytest.mark.filterwarnings("error")


def t(values):
    return torch.tensor(values, dtype=torch.float64)


def policy(cmd, direction, distance=None, *, dependent=False, mask=None):
    cmd, direction = t(cmd), t(direction)
    legal = torch.ones_like(cmd, dtype=torch.bool) if mask is None else torch.as_tensor(mask)
    active = torch.tensor([False, True, True])
    heads = [Head(direction.log(), active)]
    if distance is not None:
        heads.append(Head(t(distance).log(), active, parent=0 if dependent else None))
    return ActionTree.from_logits(cmd.log(), legal, *heads)


def enumerate_joint(tree):
    p = tree.cmd.exp()
    d, r = [h.logits.exp() for h in tree.heads]
    return p[:, None, None] * d[:, :, None] * (r if r.ndim == 3 else r[:, None, :])


def direct(source, target):
    mask = source > 0
    return (source[mask] * (source[mask].log() - target[mask].log())).sum()


@pytest.mark.parametrize("dependent", [False, True])
def test_exact_three_head_chain_and_arithmetic_mixture(dependent):
    direction = [[.5, .5], [.8, .2], [.3, .7]]
    distance = [[.5, .5], [.8, .2], [.7, .3]]
    other_dist = [[.5, .5], [.2, .8], [.4, .6]]
    if dependent:
        distance = [[x, x[::-1]] for x in distance]
        other_dist = [[x, x[::-1]] for x in other_dist]
    ref0 = policy([.4, .1, .5], direction, distance, dependent=dependent, mask=[True, True, False])
    ref1 = policy([.1, .8, .1], [x[::-1] for x in direction], other_dist,
                  dependent=dependent, mask=[True, True, False])
    current = policy([.3, .6, .1], direction, other_dist, dependent=dependent, mask=[True, True, False])
    p, a, b = map(enumerate_joint, (current, ref0, ref1))
    torch.testing.assert_close(sum(chain_kl(current, ref0)), direct(p, a), atol=1e-5, rtol=0)
    torch.testing.assert_close(sum(chain_kl(ref0, current)), direct(a, p), atol=1e-5, rtol=0)
    torch.testing.assert_close(mixture_kl(current, (ref0, ref1), (.2, .8)), direct(p, .2 * a + .8 * b),
                               atol=1e-5, rtol=0)


def test_exact_two_level_mixture_and_wait():
    a = policy([.2, .3, .5], [[.4, .6], [.9, .1], [.8, .2]])
    b = policy([.5, .1, .4], [[.4, .6], [.2, .8], [.3, .7]])
    p = policy([.3, .4, .3], [[.4, .6], [.4, .6], [.5, .5]])
    def joint(x):
        return x.cmd.exp()[:, None] * x.heads[0].logits.exp()
    ideal = direct(joint(p), .5 * (joint(a) + joint(b)))
    torch.testing.assert_close(mixture_kl(p, (a, b)), ideal)
    torch.testing.assert_close(mixture_kl(p, (a, b), joint=False), ideal)
    terms, active = p.selected(torch.tensor([0, 0]))
    assert active.tolist() == [True, False]
    assert terms[1].item() == 0


def test_mixture_backward_finite_with_unreachable_leaves():
    x = torch.randn(3, dtype=torch.float64, requires_grad=True)
    y = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    active = torch.tensor([False, True, False])
    legal = torch.tensor([True, True, False])
    model = ActionTree.from_logits(x, legal, Head(y, active))
    result = mixture_kl(model, (model.uniforms(), model.detach()), (0.3, 0.7))
    result.backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()
    assert torch.count_nonzero(y.grad[~active]) == 0


def test_joint_and_marginal_mixture_differ_on_coupled_heads():
    a = policy([.01, .98, .01], [[.5, .5], [.99, .01], [.5, .5]],
               [[.5, .5], [.99, .01], [.5, .5]])
    b = policy([.01, .98, .01], [[.5, .5], [.01, .99], [.5, .5]],
               [[.5, .5], [.01, .99], [.5, .5]])
    independent = policy([.01, .98, .01], [[.5, .5]] * 3, [[.5, .5]] * 3)
    assert mixture_kl(a, (a, b)) < mixture_kl(a, (a, b), joint=False)
    assert mixture_kl(independent, (a, b)) > mixture_kl(independent, (a, b), joint=False)


def test_surrogate_clipping_and_neurd_gating():
    logits = t([[-3., 3.], [3., -3.]]).requires_grad_()
    tree = ActionTree.from_logits(logits, torch.ones_like(logits, dtype=torch.bool))
    actions = torch.tensor([[1], [1]])
    old = t([[.5], [.5]]).log()
    advantage = t([1., -1.])
    base = SelfPlay()
    ppo = objective(base, tree, actions, old, advantage)
    torch.testing.assert_close(ppo.loss, t([-1.2, .8]))
    assert ppo.clipped.tolist() == [True, True]
    eps = adaptive_epsilon(t([.9, .01, .000001]).log(), .01, 2)
    assert eps[0] < eps[1] < eps[2] == 2
    ripo = objective(replace(base, surrogate="ripo"), tree, actions, old, advantage)
    torch.testing.assert_close(ripo.loss, t([-1 - np.sqrt(.02), 1 - np.sqrt(.02)]))
    neurd = objective(replace(base, surrogate="neurd"), tree, actions, old, advantage)
    neurd.loss.mean().backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_neurd_ungated_gradient_is_log_softmax():
    logits = t([.7, .2, .1]).log().requires_grad_()
    tree = ActionTree.from_logits(logits, torch.ones_like(logits, dtype=torch.bool))
    action = torch.tensor([1])
    old, _ = tree.selected(action)
    objective(replace(SelfPlay(), surrogate="neurd"), tree, action, old, t(1.)).loss.backward()
    torch.testing.assert_close(logits.grad, t([.7, -.8, .1]))


@pytest.mark.parametrize("mask", [[1., 0.], [0., 0.]])
def test_conditional_entropy_masks_forced_wait(mask):
    h = t([.279, 0.]).requires_grad_()
    w = t(mask)
    barrier = entropy_barrier((h,), (torch.ones_like(h),), (.22,), 1., mask=w)
    torch.testing.assert_close(barrier, t(0.))
    floor = entropy_floor((h,), 1., mask=w)
    torch.testing.assert_close(floor, t(-.279 * mask[0]))
    (barrier + floor).backward()
    torch.testing.assert_close(h.grad, -w)


def test_factored_ripo_inactive_head():
    model = policy([.2, .3, .5], [[.4, .6], [.9, .1], [.8, .2]])
    cfg = replace(SelfPlay(), surrogate="ripo_factored")
    action = torch.tensor([0, 0])
    terms, _ = model.selected(action)
    assert objective(cfg, model, action, terms, t(1)).loss.item() == -1


def test_surrogate_clips_before_exponentiating_extreme_likelihood_ratios():
    logp = torch.zeros(5, requires_grad=True)
    old = torch.tensor([-1000., -1000., 1000., -100., 1000.])
    advantage = torch.tensor([1., 0., -1., -1e-40, -1.])
    epsilon = torch.tensor([.2, .2, .2, .2, 1.5])
    result = clipped_objective(logp, old, advantage, epsilon)
    large_ratio_loss = np.exp(100 + np.log(float(-advantage[3])))
    torch.testing.assert_close(result.loss, logp.new_tensor([-1.2, 0., .8, large_ratio_loss, 0.]))
    assert result.clipped.tolist() == [True, True, True, True, False]
    assert result.directional.tolist() == [True, False, True, False, False]
    result.loss.sum().backward()
    torch.testing.assert_close(logp.grad, logp.new_tensor([0., 0., 0., large_ratio_loss, 0.]))


def test_factored_partial_stop_and_neurd_ratio_cap():
    tree = policy([.2, .3, .5], [[.4, .6], [.9, .1], [.8, .2]])
    action = torch.tensor([1, 0])
    old = t([.01, .9]).log()
    result = objective(replace(SelfPlay(), surrogate="ripo_factored"), tree, action, old, t(1))
    assert result.branch_stops.tolist() == [True, False]
    assert result.clipped and not result.directional
    result = objective(replace(SelfPlay(), surrogate="neurd", beta_neurd=20.), tree, action, old, t(1))
    assert result.directional is None and result.ratio_capped and not result.branch_stops.any()


def test_cr_branch_chain_rule_and_support():
    from crrl.games.cr.adapter import Adapter

    mask = torch.tensor([[True, True, True], [True, False, False]])
    def tree(cmd, pos):
        return policy([cmd, [1., 0., 0.]], [[[1., 0.], pos, [.1, .9]]] * 2, mask=mask)

    current = tree([.6, .1, .3], [.2, .8])
    old = tree([.5, .25, .25], [.4, .6])
    parts = chain_kl(current, old)
    entropy, shares = current.entropy()
    measured = Adapter.branch_metrics(current, old, parts, entropy, shares, t([1., 0.]))
    def mean(key):
        metric = measured[key]
        return metric.numerator / metric.support

    torch.testing.assert_close(mean("policy_play_prob"), t(.4))
    torch.testing.assert_close(sum(mean(f"anchor_kl_{head}") for head in ("gate", "slot", "pos")),
                               sum(parts)[0])
    torch.testing.assert_close(mean("cond_entropy_gate") + .4 * mean("cond_entropy_slot"), entropy[0][0])
    for head in ("slot", "pos"):
        torch.testing.assert_close(mean(f"cond_kl_{head}") * .4, mean(f"anchor_kl_{head}"))


def test_entropy_barrier_one_sided_and_branch_weight():
    h = t([.8, .3]).requires_grad_()
    share = t([.5, .5]).requires_grad_()
    calc = entropy_barrier((h[0], h[1] * .5), (t(1), share), (.8, .5), 2.)
    torch.testing.assert_close(calc, t(.04))
    calc.backward()
    torch.testing.assert_close(h.grad, t([0, -.4]))
    assert share.grad is None


def test_magnet_warmup_blend_and_directions(tmp_path):
    cfg = replace(SelfPlay(), magnet_mode="emagnet_rev", magnet_warmup=1, magnet_tau=.25)
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2)
    tracker = Magnet(cfg, tmp_path, lambda: nn.Linear(1, 1, bias=False))
    assert tracker.begin(model, 0) == ()
    ref, = tracker.begin(model, 1)
    with torch.no_grad():
        model.weight.fill_(6)
    for _ in range(5):
        tracker.advance(model, "step")
    assert ref.weight.item() == 2
    tracker.advance(model, "update")
    assert ref.weight.item() == 3
    a = policy([.2, .3, .5], [[.4, .6], [.9, .1], [.8, .2]])
    b = a.uniforms()
    torch.testing.assert_close(loss(cfg, a, (b,), 2), 2 * sum(chain_kl(a, b)))
    torch.testing.assert_close(loss(replace(cfg, magnet_mode="emagnet_fwd"), a, (b,), 2),
                               2 * sum(chain_kl(b, a)))


def test_lambda_return_resets_at_done():
    values = np.array([[.4], [.5], [.6], [.9]])
    rewards = np.array([[0.], [1.], [0.]])
    done = np.array([[False], [True], [False]])
    np.testing.assert_allclose(lambda_returns(values, rewards, done, .5).ravel(), [.75, 1., .9])
    np.testing.assert_allclose(gae(values, rewards, done, .5).ravel(), [.35, .5, .3], atol=1e-7)


def test_prd_nash_and_bt():
    rps = np.array([[.5, 0, 1], [1, .5, 0], [0, 1, .5]])
    exact = solve_symmetric_nash(rps)
    np.testing.assert_allclose(exact.weights, 1 / 3)
    assert exact.duality_gap < 1e-7
    dominant = [[.5, .8], [.2, .5]]
    prd = solve_projected_replicator_dynamics(dominant, exploration_gamma=.4)
    assert prd.weights[0] > prd.weights[1] >= .2
    np.testing.assert_allclose(solve_symmetric_nash(dominant).weights, [1., 0.])
    with pytest.raises(ValueError, match="complementary"):
        solve_symmetric_nash([[.5, .6], [.7, .5]])
    wins, games = [[0, 7], [3, 0]], [[0, 10], [10, 0]]
    elo = bradley_terry_elo(wins, games)
    assert elo[0] > 1000 > elo[1]
    np.testing.assert_allclose(bradley_terry_elo(wins, games, center=1200) - elo, 200)


def test_stateless_trainer_resumes_optimizer_and_rng(tmp_path):
    from crrl.config import Config, Environment, Network, Run, Train
    from crrl.core.trainer import Trainer
    from crrl.games.base import Observation, PolicyOutput, Prediction, Transition
    from crrl.provenance import load, save

    class Session:
        def __init__(self, games, seed):
            self.x = np.random.default_rng(seed).normal(size=(2 * games, 1)).astype(np.float32)
            self.games = games
            self.tick = 0

        def reset_episode(self, seed, *, shaping):
            self.__init__(self.games, seed)

        def record_targets(self, frame):
            pass

        def observe(self, *, training=False, defer_targets=False):
            return Observation({"x": self.x + self.tick / 3}, {})

        def step(self, actions):
            self.tick += 1
            done = np.full(self.games, self.tick == 3)
            score = .5 + .5 * (actions[::2, 0] - actions[1::2, 0])
            return Transition(done, score, np.zeros(2 * self.games, dtype=np.float32))

        def close(self):
            pass

    class Adapter:
        device = torch.device("cpu")
        head_names = ("cmd",)
        max_steps = 3

        def __init__(self, config):
            self.config = config

        def identity(self):
            return dict(model=self.model_identity(), deck=self.config.environment.deck, pool=self.config.environment.pool)

        def model_identity(self):
            return {"test": 1}

        def model(self):
            return nn.Linear(1, 3)

        def critic(self):
            return None

        def training_session(self, games, seed, *, shaping):
            return Session(games, seed)

        def initial(self, model, rows, device):
            return None

        def clear_actors(self, keep):
            pass

        def forward(self, model, public, *, auxiliary=False, with_command_features=False):
            y = model(public["x"])
            cmd = y[:, :2]
            return Prediction(ActionTree.from_logits(cmd, torch.ones_like(cmd, dtype=torch.bool)), y[:, 2])

        def act(self, model, obs, generator, temperature=1.0):
            pred = self.forward(model, {"x": torch.from_numpy(obs["x"])})
            action = pred.policy.sample(generator, temperature)
            return PolicyOutput(action, pred.policy.selected(action)[0], pred.value.sigmoid())

        def rows(self, frames, times, seats, device):
            x = np.stack([frames[k].public["x"][i] for k, i in zip(times, seats)])
            return {"x": torch.as_tensor(x, device=device)}, {}

        def idle(self, action):
            return action[..., 0] == 0

    cfg = Config(Environment(games=2), Network(),
                 SelfPlay(surrogate="ripo", magnet_mode="emagnet_rev", magnet_alpha=0.02),
                 Train(epochs=2, minibatch=4, kl_target_low=0.006, kl_target_high=0.015), Run(device="cpu"))
    original = Trainer(cfg, tmp_path, Adapter(cfg))
    assert original.train()["episodes"] == 2
    save(tmp_path / "resume.pt", original.state())
    restored = Trainer(cfg, tmp_path, Adapter(cfg))
    restored.restore(load(tmp_path / "resume.pt"))
    expected, actual = original.train(), restored.train()
    assert expected["update"] == actual["update"] == 2
    assert expected["loss"] == actual["loss"]
    assert expected["lr_factor"] == actual["lr_factor"] > 1
    assert original.rng.bit_generator.state == restored.rng.bit_generator.state
    assert torch.equal(original.generator.get_state(), restored.generator.get_state())
    assert original.magnet.age == restored.magnet.age == 0
    for left, right in ((original.net, restored.net), (original.ema, restored.ema),
                        (original.magnet.anchor, restored.magnet.anchor)):
        torch.testing.assert_close(left.state_dict(), right.state_dict(), atol=0, rtol=0)


def test_exact_cr_placement_mixture():
    generator = torch.Generator().manual_seed(27)

    def logits(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=generator)

    legal = torch.tensor([True, True, True, False, True])
    placements = torch.arange(576)[None, :] % torch.arange(2, 7)[:, None] != 0

    def cr():
        return ActionTree.from_logits(logits(5), legal, Head(logits(5, 576), legal & (torch.arange(5) > 0),
                                                            placements))

    def cr_joint(tree):
        return tree.cmd.exp()[:, None] * tree.heads[0].logits.exp()

    p, a, b = cr(), cr(), cr()
    expected = direct(cr_joint(p), .4 * cr_joint(a) + .6 * cr_joint(b))
    torch.testing.assert_close(mixture_kl(p, (a, b), (.4, .6)), expected, atol=1e-5, rtol=0)


def test_cr_game_prior_finite_across_legal_card_counts():
    from types import SimpleNamespace
    from crrl.config import Config, Environment, Network, Run, Train
    from crrl.games.cr.adapter import Adapter

    cfg = Config(Environment(deck="xbow"), Network(),
                 SelfPlay(prior_mode="game_default"), Train(), Run(device="cpu"))
    adapter = object.__new__(Adapter)
    adapter.config = cfg
    cmd = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    pos = torch.randn(4, 4, 6, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(4, 4, 6, dtype=torch.bool)
    # Rows with 0, 1, 2, and 4 legal cards
    mask[1, 0, :3] = True
    mask[2, 0, :2] = True
    mask[2, 2, :4] = True
    mask[3, :, :5] = True
    tree = Adapter.distribution(cmd, pos, mask)
    model = SimpleNamespace(wait_reference=0.93)
    penalty = adapter.prior(model, tree, tree.detach())
    assert torch.isfinite(penalty)
    penalty.backward()
    assert torch.isfinite(cmd.grad).all() and torch.isfinite(pos.grad).all()


def test_magnet_prunes_expired_snapshots_and_restores(tmp_path):
    win_dir = tmp_path / "win"
    cfg_w = replace(SelfPlay(), magnet_mode="window_rev", magnet_lag=2, magnet_warmup=0)
    m = nn.Linear(1, 1, bias=False)
    win = Magnet(cfg_w, win_dir, lambda: nn.Linear(1, 1, bias=False))
    for u in range(7):
        with torch.no_grad():
            m.weight.fill_(float(u))
        refs = win.begin(m, u)
        if u >= 2:
            assert len(refs) == 1 and refs[0].weight.item() == float(u - 2)
    assert set(win.history) == {4, 5, 6}
    assert len(list(win_dir.glob("*.pt"))) == 7
    assert len(win.stale) == 4
    restored = Magnet(cfg_w, win_dir, lambda: nn.Linear(1, 1, bias=False))
    restored.restore(win.state_dict())
    assert set(restored.history) == {4, 5, 6}

    mix_dir = tmp_path / "mix"
    cfg_m = replace(SelfPlay(), magnet_mode="mix_rev", snapshot_every=5, mix_fractions=(0.5, 0.8), magnet_warmup=0)
    mix = Magnet(cfg_m, mix_dir, lambda: nn.Linear(1, 1, bias=False))
    for u in range(21):
        with torch.no_grad():
            m.weight.fill_(float(u))
        refs = mix.begin(m, u)
    # At u=20: targets 10 and 16 -> nearest stored multiples of 5 are 10 and 15; 0 and 5 pruned.
    assert [r.weight.item() for r in refs] == [10.0, 15.0]
    assert set(mix.history) == {10, 15, 20}
    assert len(list(mix_dir.glob("*.pt"))) == 5
    assert len(mix.stale) == 2


def test_trainer_assign_respects_historical_ratio(tmp_path):
    from crrl.core.league import Opponent
    from crrl.core.trainer import Trainer

    trainer = object.__new__(Trainer)
    trainer.rng = np.random.default_rng(42)
    opponents = (Opponent(tmp_path / "a.pt", 0.5), Opponent(tmp_path / "b.pt", 0.5))
    games = np.arange(400)

    a0 = np.zeros(800, dtype=np.int64)
    trainer.assign(games, a0, opponents, historical_ratio=0.0)
    assert np.count_nonzero(a0) == 0

    a_quarter = np.zeros(800, dtype=np.int64)
    trainer.assign(games, a_quarter, opponents, historical_ratio=0.25)
    frac = np.count_nonzero(a_quarter.reshape(400, 2).any(axis=1)) / 400
    assert 0.18 <= frac <= 0.32

    a_all = np.zeros(800, dtype=np.int64)
    trainer.assign(games, a_all, opponents, historical_ratio=1.0)
    assert np.count_nonzero(a_all.reshape(400, 2).any(axis=1)) == 400


def test_plot_autoelo_with_wall_clock_hours(tmp_path):
    from crrl.plotting import plot_autoelo

    result = {
        "timeline": [
            {"arm": "ppo", "update": 0, "elapsed": 0.0, "elo": 1000.0},
            {"arm": "ppo", "update": 100, "elapsed": 1800.0, "elo": 1120.0},
            {"arm": "ripo", "update": 0, "elapsed": 0.0, "elo": 1000.0},
            {"arm": "ripo", "update": 100, "elapsed": 2100.0, "elo": 1180.0},
        ]
    }
    plot_autoelo(tmp_path, result)
    assert (tmp_path / "plots" / "elo.png").stat().st_size > 1000
