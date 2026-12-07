from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch

from splab.core.action_space import ActionTree
from splab.core.returns import lambda_returns, vtrace_returns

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


@pytest.mark.gpu
@pytest.mark.native_cr
def test_tempered_actor_vtrace_cuda(tmp_path):
    from splab.core.trainer import Trainer
    from splab.profiles import load_profile

    base, _ = load_profile("configs/checks/cr_smoke")
    temperature = 1.7
    cfg = replace(base, train=replace(base.train, behavior_temperature=temperature, use_vtrace=False,
                                      shape_weight=.1))
    trainer = Trainer(cfg.validate(), tmp_path)
    rollout, _ = trainer.collect()
    # Evaluate the two distributions independently on the same sampled action.
    first = {k: torch.as_tensor(v, device=trainer.device) for k, v in rollout.frames[0].public.items()}
    rows = rollout.actions.shape[1]
    with torch.no_grad():
        tree = trainer.adapter.forward(trainer.net, first).policy
        mu = ActionTree.from_logits(tree.cmd / temperature, tree.legal,
                                    *(replace(h, logits=h.logits / temperature) for h in tree.heads))
        action = torch.as_tensor(rollout.actions[0], device=trainer.device)
        for distribution, stored in ((tree, rollout.logp), (mu, rollout.behavior_logp)):
            expected = distribution.selected(action)[0].cpu().numpy()
            np.testing.assert_allclose(stored[0], expected, atol=2e-5)
    assert (np.abs(rollout.logp - rollout.behavior_logp) > 1e-5).any()
    assert np.isfinite(rollout.targets).all() and np.isfinite(rollout.advantage).all()
    assert np.isfinite(rollout.shape_targets).all()
    assert np.isfinite(trainer.train()["loss"])
    trainer.close()


@pytest.mark.native_cr
def test_unit_temperature_preserves_actor_stream(tmp_path):
    from splab.core.trainer import Trainer
    from splab.profiles import load_profile

    base, _ = load_profile("configs/checks/cr_smoke")
    base = replace(base, run=replace(base.run, device="cpu"))
    traced = replace(base, train=replace(base.train, use_vtrace=True))
    with closing(Trainer(base, tmp_path / "ordinary")) as a, closing(Trainer(traced, tmp_path / "traced")) as b:
        ordinary, _ = a.collect()
        corrected, _ = b.collect()
    assert ordinary.behavior_logp is None
    for name in ("actions", "logp", "values", "done", "active"):
        np.testing.assert_array_equal(getattr(ordinary, name), getattr(corrected, name))
    np.testing.assert_array_equal(corrected.behavior_logp, corrected.logp)
    np.testing.assert_allclose(corrected.targets, ordinary.targets, atol=1e-6)


@pytest.mark.parametrize("settings", [
    dict(vtrace_c_bar=0.), dict(vtrace_c_bar=.9, vtrace_rho_bar=.8),
    dict(vtrace_rho_bar=1.01), dict(behavior_temperature=.001), dict(behavior_temperature=float("nan")),
])
def test_vtrace_configuration_rejects_unstable_values(settings):
    from splab.profiles import load_profile

    cfg, _ = load_profile("configs/checks/cr_smoke")
    with pytest.raises(ValueError):
        replace(cfg, train=replace(cfg.train, **settings)).validate()


def test_vtrace_win_target_is_a_convex_combination():
    from splab.core.returns import vtrace_returns

    rng = np.random.default_rng(123)
    for rho, c in ((.95, .6), (1., 1.), (.1, .1)):
        value = rng.random((81, 32)).astype(np.float32)
        done = rng.random((80, 32)) < .07
        reward = (done * rng.choice([0., .5, 1.], size=done.shape)).astype(np.float32)
        target, _ = vtrace_returns(value, reward, done, rng.normal(size=done.shape),
                                   rng.normal(size=done.shape), lam=.995, rho_bar=rho, c_bar=c)
        assert ((target >= 0) & (target <= 1)).all()

