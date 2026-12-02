from dataclasses import replace

import numpy as np
import pytest
import torch

from splab.core.action_space import ActionTree, Head
from splab.core.returns import lambda_returns, vtrace_returns
from splab.core.sm_search import sample_candidates, search_cross_entropy, SMRegretSearch


class Matrix:
    def __init__(self, payoff):
        self.payoff = np.asarray(payoff)
        self.terminal = False

    def clone(self):
        return Matrix(self.payoff)

    def step(self, a, b):
        assert not self.terminal
        self.terminal = True
        return self.payoff[a[0], b[0]]

    def evaluate(self, state, memory):
        # Asymmetric priors rule out returning the initial policies.
        return [np.linspace(0, 2, n) for n in self.payoff.shape], 0., None


@pytest.mark.parametrize("matrix, expected", [
    ([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], [1/3]*3),
    ([[1, -1], [-1, 1]], [.5, .5]),
    ([[1, -1], [-1, 0]], [1/3, 2/3]),
])
def test_sampled_nash(matrix, expected):
    state = Matrix(matrix)
    result = SMRegretSearch(len(expected), 1, np.random.default_rng(920)).run(state, state.evaluate, 60000)
    p, q = result.policy
    assert not state.terminal
    assert np.max(state.payoff @ q) - np.min(p @ state.payoff) < .03
    np.testing.assert_allclose([p, q], [expected, expected], atol=.015)
    assert abs(result.value - p @ state.payoff @ q) < .035


def test_command_coverage():
    logits = np.full((5, 3, 2), -np.inf)
    logits[[0, 2], :, 0] = 0
    logits[4, 2, 1] = -20
    rng = np.random.default_rng(4)
    for k in (3, 5, 20):
        for _ in range(12):
            actions, prior = sample_candidates(logits, k, 1.2, rng)
            assert len(actions) == len(np.unique(actions, axis=0)) == min(k, 7)
            assert set(actions[:, 0]) == {0, 2, 4} and np.isfinite(logits[tuple(actions.T)]).all()
            assert np.isclose(prior.sum(), 1)
    with pytest.raises(ValueError, match="cover"):
        sample_candidates(logits, 2, 1.2, rng)


def test_sparse_forward_cross_entropy_and_cheap_rows():
    cmd = torch.zeros((2, 2), requires_grad=True)
    active = torch.tensor([[False, True]]).expand_as(cmd)
    direction = Head(torch.zeros(2, 2, 2), active)
    distance = Head(torch.zeros(2, 2, 2, 3), active, parent=0)
    tree = ActionTree.from_logits(cmd, torch.ones_like(active), direction, distance)
    target = (np.array([[0, 0, 0], [1, 1, 2]]), np.array([.25, .75]))
    loss = search_cross_entropy(tree, [target, None])
    assert loss.item() == pytest.approx((.25*np.log(2) + .75*np.log(12))/2)
    loss.backward()
    torch.testing.assert_close(cmd.grad, torch.tensor([[.125, -.125], [0., 0.]]))
    assert search_cross_entropy(tree, [None, None]).item() == 0


def test_hand_computed_vtrace():
    # A two-step episode followed by a two-step fragment. The final row bootstraps an unfinished rollout.
    # δ = [.1, .5, -.2, .3]. ρ = [.5, 1, .25, 1], c = [.5, .75, .25, .75].
    v = np.array([.4, .5, .6, .4, .7])
    rewards = np.array([0., 1., 0., 0.])
    done = np.array([False, True, False, False])
    mu = np.full(4, .25)
    pi = mu * [.5, 2., .25, 3.]
    targets, advantages = vtrace_returns(v, rewards, done, np.log(pi), np.log(mu), c_bar=.75)
    np.testing.assert_allclose(targets, [.7, 1., .625, .7])
    np.testing.assert_allclose(advantages, [.3, .5, .025, .3])

    targets, advantages = vtrace_returns(v, rewards, done.astype(int), np.log(pi), np.log(mu),
                                         rho_bar=.8, c_bar=.6)
    np.testing.assert_allclose(targets, [.65, .9, .61, .64])
    np.testing.assert_allclose(advantages, [.25, .4, .01, .24])


@pytest.mark.parametrize("lam", [0., .65, 1.])
def test_on_policy_vtrace_lambda(lam):
    v = np.array([[.1, .9], [.8, .3], [.7, .2], [.4, .6], [.6, .5]])
    r = np.array([[0., 0.], [1., .4], [0., .2], [.6, 0.]])
    done = np.array([[0, 0], [1, 0], [0, 1], [1, 0]], dtype=bool)
    logp = np.full_like(r, -.75)
    targets, adv = vtrace_returns(v, r, done, logp, logp, lam, gamma=.9)
    expected = lambda_returns(v, r, done, lam, gamma=.9)
    np.testing.assert_allclose(targets, expected)
    next_values = np.vstack([expected[1:], v[-1]])
    np.testing.assert_allclose(adv, r + .9 * ~done * next_values - v[:-1], atol=1e-7)


def test_tree_revisits_joint_child_with_branch_memory():
    class Chain:
        def __init__(self, depth=0):
            self.depth = depth

        def clone(self):
            return Chain(self.depth)

        def step(self, a, b):
            self.depth += 1
            return 1.0 if self.depth == 4 else None

    evaluated = []

    def evaluate(state, parent):
        assert parent == state.depth - 1
        evaluated.append(state.depth)
        return (np.zeros(1), np.zeros(1)), 0., state.depth

    state = Chain()
    result = SMRegretSearch(1, 1, np.random.default_rng(3)).run(state, evaluate, 8, memory=-1)
    assert evaluated == [0, 1, 2, 3] and state.depth == 0
    assert result.value == pytest.approx(5/8)


@pytest.mark.native_lol
def test_native_clone_tracks_batch_mirror_rng_and_terminal():
    from splab.games.lol.arena import Batch, Duel, NUM_CMDS, NUM_DIRS, NUM_DISTS, load_champion

    specs = [load_champion(name, limit=1) for name in ("aatrox", "jayce")]
    batch = Batch(specs, 3, seed=17, threads=1, mirror=True)
    snapshots = [batch.duel(i) for i in range(3)]
    branches = [s.clone() for s in snapshots]
    root = batch.observe()
    rng = np.random.default_rng(29)
    for _ in range(15):
        actions = rng.integers([0, 0, 0], [NUM_CMDS, NUM_DIRS, NUM_DISTS], size=(3, 2, 3), dtype=np.int32)
        terminal, score, _ = batch.advance(actions)
        obs = batch.observe()
        for i, branch in enumerate(branches):
            payoff = branch.step(*actions[i])
            if terminal[i]:
                assert payoff == 2 * score[i] - 1
            else:
                assert payoff is None
                for key, value in branch.observe_pair().items():
                    np.testing.assert_array_equal(value, obs[key][i])
    assert terminal.all()
    del batch
    for i, snapshot in enumerate(snapshots):
        for key, value in snapshot.observe_pair().items():
            np.testing.assert_array_equal(value, root[key][i])
    original = Duel(specs, seed=33)
    copy = original.clone()
    copy.step([1, 3, 0], [1, 8, 0])
    assert original.snapshot() != copy.snapshot()
    del original
    assert copy.clone().snapshot() == copy.snapshot()


@pytest.mark.native_lol
@pytest.mark.gpu
@pytest.mark.parametrize("cheap_prob, cheap_sims", [(0., 0), (1., 0), (1., 2)])
def test_pcr_full_and_cheap_cuda(cheap_prob, cheap_sims, tmp_path):
    from splab.core.trainer import Trainer
    from splab.profiles import load_profile

    base, _ = load_profile("configs/checks/lol_smoke")
    cfg = replace(base, environment=replace(base.environment, limit=.4),
                  selfplay=replace(base.selfplay, search_mode="sm_mcts", search_full_sims=3,
                                   cheap_search_prob=cheap_prob, search_cheap_sims=cheap_sims))
    trainer = Trainer(cfg.validate(), tmp_path)
    rollout, _ = trainer.collect()
    for i in range(rollout.active.shape[1]):
        labels = rollout.targets[:, i][rollout.active[:, i]]
        assert labels[0] in (0., .5, 1.)
        np.testing.assert_array_equal(labels, np.full_like(labels, labels[0]))
    assert len(rollout.search_targets) == (0 if cheap_prob else rollout.active.sum())
    metrics = trainer.train()
    assert metrics["episodes"] == cfg.environment.games
    assert (metrics["policy_loss"] == 0) == bool(cheap_prob)
    assert metrics["value_bce"] > 0


@pytest.mark.gpu
@pytest.mark.parametrize("game", [pytest.param("lol", marks=pytest.mark.native_lol),
                                  pytest.param("cr", marks=pytest.mark.native_cr)])
def test_tempered_actor_vtrace_cuda(game, tmp_path):
    from splab.core.trainer import Trainer
    from splab.profiles import load_profile

    base, _ = load_profile(f"configs/checks/{game}_smoke")
    temperature = 1.7
    cfg = replace(base, train=replace(base.train, behavior_temperature=temperature, use_vtrace=False,
                                      shape_weight=.1 if game == "cr" else 0.))
    trainer = Trainer(cfg.validate(), tmp_path)
    rollout, _ = trainer.collect()
    # Evaluate the two distributions independently on the same sampled action.
    first = {k: torch.as_tensor(v, device=trainer.device) for k, v in rollout.frames[0].public.items()}
    rows = rollout.actions.shape[1]
    with torch.no_grad():
        if game == "lol":
            first = {k: v[None] for k, v in first.items()}
        state = trainer.adapter.initial(trainer.net, rows, trainer.device)
        tree = trainer.adapter.forward(trainer.net, first, state).policy
        if game == "lol":
            tree = tree.at(0)
        mu = ActionTree.from_logits(tree.cmd / temperature, tree.legal,
                                    *(replace(h, logits=h.logits / temperature) for h in tree.heads))
        action = torch.as_tensor(rollout.actions[0], device=trainer.device)
        for distribution, stored in ((tree, rollout.logp), (mu, rollout.behavior_logp)):
            expected = distribution.selected(action)[0].cpu().numpy()
            np.testing.assert_allclose(stored[0], expected, atol=2e-5)
    assert (np.abs(rollout.logp - rollout.behavior_logp) > 1e-5).any()
    assert np.isfinite(rollout.targets).all() and np.isfinite(rollout.advantage).all()
    if game == "cr":
        assert np.isfinite(rollout.shape_targets).all()
    assert np.isfinite(trainer.train()["loss"])


@pytest.mark.native_lol
def test_unit_temperature_preserves_actor_stream(tmp_path):
    from splab.core.trainer import Trainer
    from splab.profiles import load_profile

    base, _ = load_profile("configs/checks/lol_smoke")
    base = replace(base, run=replace(base.run, device="cpu"))
    traced = replace(base, train=replace(base.train, use_vtrace=True))
    ordinary, _ = Trainer(base, tmp_path / "ordinary").collect()
    corrected, _ = Trainer(traced, tmp_path / "traced").collect()
    assert ordinary.behavior_logp is None
    for name in ("actions", "logp", "values", "done", "active"):
        np.testing.assert_array_equal(getattr(ordinary, name), getattr(corrected, name))
    np.testing.assert_array_equal(corrected.behavior_logp, corrected.logp)
    np.testing.assert_allclose(corrected.targets, ordinary.targets, atol=1e-7)
