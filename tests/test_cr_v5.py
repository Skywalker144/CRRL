import hashlib
import importlib.util
import math
from contextlib import ExitStack, closing
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl import ROOT
from crrl.autoelo import run_autoelo
from crrl.config import Config, Environment, Network, Run, SelfPlay, Train
from crrl.core import returns
from crrl.core.action_space import ActionTree
from crrl.core.regularizers import cap_wait_log_play_penalty
from crrl.core.trainer import Trainer
from crrl.evaluation import _cache_entrant, match
from crrl.games.base import RolloutFrames, entity_width
from crrl.games.cr.actor import Actor, policy_step
from crrl.games.cr.adapter import Adapter, observation_contract, tensors
from crrl.games.cr.arena import HP, V5_ENTITY, V5_OBS_VERSION, V5_TIMERS, v5_elixir_rate
from crrl.games.cr.battle import command_logs
from crrl.games.cr.battlenet_v5 import masked_spatial_statistics, rotate_2d
from crrl.games.cr.parallel import terminal_margin
from crrl.games.cr.privileged_critic import paired_values, two_hot
from crrl.games.cr.targets import V5Targets
from crrl.provenance import load, read_json, save, write_json
from crrl.run import run, saved_state


def config(mode="stateless", **changes):
    base = Config(Environment(games=1, threads=1), Network(64, 1, 2, arch="battlenet_v5",
                  memory_mode=mode, enemy_elixir_input=False),
                  SelfPlay(prior_mode="game_default"), Train(auxiliary_weight=.35, cuda_graph=True,
                  minibatch=128, critic_minibatch=128), Run(snapshot_every=1))
    return replace(base, **changes).validate()


def test_v5_config_and_legacy_signature():
    old = Config(Environment(), Network(), SelfPlay(), Train(), Run())
    assert old.signature()["network"] == dict(width=256, layers=4, heads=8, auxiliary=True, arch="battlenet_v4")
    assert "critic_lr" not in old.serializable()["train"]
    assert Config.from_dict(old.serializable()) == old
    data = old.serializable()
    data["train"]["critic_lr"] = 1e-4
    with pytest.raises(ValueError, match="Invalid fields in train"):
        Config.from_dict(data)

    for mode in ("stateless", "event_lstm"):
        cfg = config(mode)
        inferred = replace(cfg, network=replace(cfg.network, enemy_elixir_input=None))
        assert inferred.serializable()["network"]["enemy_elixir_input"] == (mode == "stateless")
        assert Config.from_dict(cfg.serializable()) == cfg
    cfg = config("event_lstm")
    with pytest.raises(ValueError, match="requires enemy_elixir_input"):
        replace(cfg, network=replace(cfg.network, enemy_elixir_input=True)).validate()
    with pytest.raises(ValueError, match="frame_lstm requires enemy_elixir_input"):
        replace(cfg, network=replace(cfg.network, memory_mode="frame_lstm", enemy_elixir_input=True)).validate()
    data = cfg.serializable()
    del data["train"]["critic_epochs"]
    with pytest.raises(ValueError, match="Invalid fields in train"):
        Config.from_dict(data)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log_play_cost_is_stable_and_only_changes_the_marginal_at_fixed_gate(dtype):
    z = torch.tensor([-20., 0., 20., 60., 20., 20.], dtype=dtype, requires_grad=True)
    slots = torch.tensor([[1., -4., .25, 5.]], dtype=z.dtype).repeat(len(z), 1).requires_grad_()
    play = torch.tensor([[True, False, True, True]]).repeat(len(z), 1)
    play[-2] = False
    exposure = torch.tensor([.25, .125, .25, .25, .25, 0.], dtype=z.dtype)
    for floor in (0., .02):
        cmd = command_logs(z[:, None], slots, play, play.sum(-1, keepdim=True), .5, z.new_tensor(floor))
        tree = ActionTree(cmd, torch.nn.functional.pad(play, (1, 0), value=True))
        loss = cap_wait_log_play_penalty(tree, exposure, .001)
        scale = exposure / .25 * .001
        expected = (scale * torch.nn.functional.softplus(z)).masked_fill(~play.any(-1), 0)
        torch.testing.assert_close(loss, expected, rtol=2e-6, atol=1e-9)
        gate_grad, slot_grad = torch.autograd.grad(loss.sum(), (z, slots))
        torch.testing.assert_close(gate_grad, (scale * z.sigmoid()).masked_fill(~play.any(-1), 0),
                                   rtol=2e-6, atol=1e-9)
        torch.testing.assert_close(slot_grad, torch.zeros_like(slots), rtol=0, atol=2e-9)


def test_compact_uses_last_present_row_in_selected_seats():
    entities = np.zeros((2, 2, 96, len(V5_ENTITY) + 1), dtype=np.int16)
    entities[0, 0, 63, -1] = 1  # A present entity may have an unknown vocabulary row.
    entities[1, 1, 8, -1] = 1
    assert entity_width(entities, (np.array([0]), np.array([1]))) == 8
    assert entity_width(entities, (np.array([1]), np.array([1]))) == 16
    assert entity_width(entities, (np.array([0, 1]), np.array([0, 1]))) == 64


def test_log_play_mode_is_part_of_resume_contract(tmp_path):
    cfg = config()
    legacy = cfg.serializable()
    del legacy["train"]["cap_wait_mode"]
    write_json(tmp_path / "config.json", legacy)
    write_json(tmp_path / "state.json", {"update": 1})
    assert saved_state(tmp_path, cfg)["update"] == 1
    log = replace(cfg, train=replace(cfg.train, cap_wait_mode="log_play"))
    assert log.signature() == cfg.signature()
    with pytest.raises(ValueError, match="Effective configuration differs"):
        saved_state(tmp_path, log)
    bad = replace(cfg, train=replace(cfg.train, cap_wait_mode="invalid"))
    with pytest.raises(ValueError, match="cap_wait_mode"):
        bad.validate()


def test_v5_auxiliary_controls_preserve_policy_contract():
    cfg = config()
    old = cfg.serializable()
    for key in ("cycle_easy_weight", "entity_displacement_scope", "spatial_pos_weights"):
        del old["train"][key]
    assert Config.from_dict(old) == cfg
    custom = replace(cfg, train=replace(cfg.train, cycle_easy_weight=.1, entity_displacement_scope="mobile_characters",
                                        spatial_pos_weights=(1., 2., 3.))).validate()
    assert Config.from_dict(custom.serializable()) == custom
    assert cfg.training_config() != custom.training_config() and cfg.signature() == custom.signature()
    for key, value in (("cycle_easy_weight", -1.), ("cycle_easy_weight", 1.01),
                       ("entity_displacement_scope", "unknown"), ("spatial_pos_weights", (1., 2.)),
                       ("spatial_pos_weights", (1., 0., 3.)), ("spatial_pos_weights", (1., 2., math.inf))):
        with pytest.raises(ValueError, match=key):
            replace(cfg, train=replace(cfg.train, **{key: value})).validate()
    with pytest.raises(ValueError, match="matching network mode"):
        replace(custom, network=Network()).validate()


@pytest.mark.native_cr
def test_cycle_easy_public_rule_and_mobile_tokens():
    adapter = Adapter(config(), "cpu")
    with closing(adapter.training_session(6, 6137, shaping=True)) as session:
        arena, collector = session.arena, session.target_collector
        support = holes = mobile = 0
        for _ in range(120):
            public = session.observe(training=True).public
            clear, all_four = collector.public_cycle[-1].T
            incomplete = (arena.get("hand_card")[arena.rows ^ 1] < 0).any(-1)
            assert not (incomplete & clear).any()
            holes += incomplete.sum()
            match = public["enemy_revealed"][..., None] == collector.card_ids[:, None, :] + 1
            gap = np.where(match, public["enemy_gap"][..., None], 4).min(1)
            easy = all_four[:, None] | (clear[:, None] & match.any(1))
            label = collector.cycles[-1]
            valid = easy & (label >= 0)
            support += valid.sum()
            np.testing.assert_array_equal(label[valid], (4 - gap)[valid])
            kind, flags = (public["ent"][:, :48, V5_ENTITY.index(k)] for k in ("kind", "flags"))
            expected = ((kind == arena.s.kinds["character"]) & ((flags & arena.s.flags["building"]) == 0)
                        & (session.entity_rows[:, :48] >= 0))
            np.testing.assert_array_equal(collector.mobile[-1], expected)
            mobile += expected.sum()
            mask = arena.v.masks.reshape(arena.b, -1)[:, 1:2305]
            first = mask.argmax(-1)
            session.step(np.column_stack((1 + first // 576, first % 576)) * mask.any(-1)[:, None])
        assert support > 0 and holes > 0 and mobile > 0


def test_v5_auxiliary_gradients_and_denominators():
    from types import SimpleNamespace
    from crrl.games.cr.battlenet_v5 import V5Auxiliary

    adapter = Adapter.__new__(Adapter)
    adapter.device = torch.device("cpu")
    adapter._candidate_ids = torch.arange(1, 9)
    adapter._active_cards = torch.ones(8, dtype=torch.bool)
    base = config()
    targets = dict(aux_resource_diff=np.zeros((1, 1, 3), np.float32),
                   aux_resource_future_valid=np.ones((1, 1), bool),
                   aux_enemy_revealed=np.array([[[1, 2, 0, 0, 0, 0, 0, 0]]]),
                   enemy_deck_columns=np.arange(8)[None], aux_enemy_cycle=np.array([[[4, 3, 0, 0, 0, 0, 2, -100]]]),
                   aux_cycle_visibility=np.array([[[True, False]]]),
                   aux_future_lanes=np.zeros((1, 1, 1, 7), np.float32),
                   aux_future_lanes_valid=np.ones((1, 1, 1), bool),
                   aux_future_spatial=np.ones((1, 1, 6, 1), np.uint8),
                   aux_future_spatial_valid=np.ones((1, 1), bool), aux_privileged_win=np.zeros((1, 1), np.float32),
                   aux_future_entity=np.zeros((1, 1, 2, 4), np.float32),
                   aux_future_entity_valid=np.ones((1, 1, 2, 4), bool),
                   aux_entity_mobile=np.array([[[False, True]]]))
    for weight in (1., .25, 0.):
        train = replace(base.train, cycle_easy_weight=weight, entity_displacement_scope="mobile_characters",
                        spatial_pos_weights=(2., 3., 5.))
        adapter.config = replace(base, train=train)
        aux = V5Auxiliary(*(torch.full((1, *shape), .2, requires_grad=True)
                            for shape in ((3,), (8, 6), (8, 5), (1, 7), (6, 8), (), (2, 4))))
        index = (np.array([0]), np.array([0]))
        loss = adapter.auxiliary(SimpleNamespace(aux=aux), None, targets, index, None)
        loss.backward()
        metrics = adapter.last_aux_metrics
        assert metrics["aux_cycle_acc_easy"].support == 2 and metrics["aux_cycle_acc_hard"].support == 5
        assert metrics["aux_cycle_loss"].support == 5 + 2 * weight
        assert metrics["aux_entity_move_loss"].support == 2
        assert aux.entity.grad[0, :, :2].all() and not aux.entity.grad[0, 0, 2:].any()
        assert aux.entity.grad[0, 1, 2:].all()  # Zero true displacement still supervises a character.
        assert aux.cards.grad[0, 7, 1:].count_nonzero() == 0
        assert aux.cycle.grad.norm().item() > 0 if weight else aux.cycle.grad.count_nonzero() == 0
        gradients = aux.spatial.grad[0, :, 0]
        torch.testing.assert_close(gradients / gradients[0], torch.tensor([1., 1.5, 2.5] * 2))
        assert torch.all(aux.spatial.grad[0, :, 1] == aux.spatial.grad[0, 0, 1])


def test_policy_cache_fingerprints_entire_checkpoint(tmp_path):
    common = b"a" * (1024 * 1024)
    left, right = tmp_path / "left.pt", tmp_path / "right.pt"
    left.write_bytes(common + b"x")
    right.write_bytes(common + b"y")
    with ExitStack() as files:
        a, stream = _cache_entrant(left, files)
        b, _ = _cache_entrant(right, files)
        assert a == hashlib.sha256(common + b"x").hexdigest()
        assert b == hashlib.sha256(common + b"y").hexdigest()
        assert a != b and stream.tell() == 0


@pytest.mark.native_cr
def test_evaluation_identity_names_the_resolved_packer(monkeypatch):
    adapter = Adapter(config(run=Run(device="cpu")), "cpu")
    monkeypatch.delenv("CRRL_V5_SPATIAL_LAYOUT", raising=False)
    monkeypatch.setenv("CRRL_CR_PACKER", "auto")
    automatic = adapter.evaluation_identity()
    monkeypatch.setenv("CRRL_CR_PACKER", "native")
    assert adapter.evaluation_identity() == automatic
    monkeypatch.setenv("CRRL_CR_PACKER", "numpy")
    reference = adapter.evaluation_identity()
    assert len(automatic["packer"]["binary"]) == 64
    assert reference["packer"] == {"backend": "numpy"}
    assert reference["implementation"] == automatic["implementation"]
    assert "games/cr/battlenet_v5.py" in reference["implementation"]
    assert reference["v5_spatial_layout"] == "nchw"
    monkeypatch.setenv("CRRL_V5_SPATIAL_LAYOUT", "channels_last")
    assert adapter.evaluation_identity()["v5_spatial_layout"] == "channels_last"
    monkeypatch.setenv("CRRL_V5_SPATIAL_LAYOUT", "unknown")
    with pytest.raises(ValueError, match="CRRL_V5_SPATIAL_LAYOUT"):
        adapter.model()


@pytest.mark.gpu
@pytest.mark.native_cr
def test_v5_spatial_layout_keeps_fused_adamw_moments(tmp_path, monkeypatch):
    cfg = config()
    state = None
    for layout in ("channels_last", "nchw", "channels_last"):
        monkeypatch.setenv("CRRL_V5_SPATIAL_LAYOUT", layout)
        with closing(Trainer(cfg, tmp_path)) as trainer:
            if state is not None:
                trainer.restore(state)
                torch.testing.assert_close(trainer.state()["optimizer"], state["optimizer"], rtol=0, atol=0)
            assert trainer.net.spatial_nchw == (layout == "nchw")
            for parameter in trainer.net.parameters():
                parameter.grad = torch.ones_like(parameter)
            trainer.optimizer.step()
            state = trainer.state()


def test_two_hot_terminal_margin_and_vtrace():
    support = torch.linspace(-1, 1, 101)
    values = torch.tensor([-1., -.61, -.01, 0., .31, 1.])
    prob = two_hot(values, support)
    torch.testing.assert_close(prob.sum(-1), torch.ones_like(values))
    torch.testing.assert_close(prob @ support, values)
    torch.testing.assert_close(two_hot(-values, support), prob.flip(-1), atol=8e-6, rtol=0)
    assert torch.count_nonzero(prob[1]) == 2
    torch.testing.assert_close(prob[1, 19:21], torch.tensor([.5, .5]))
    torch.testing.assert_close(two_hot(torch.tensor([-5., 5.]), support).argmax(-1), torch.tensor([0, 100]))

    # The destroyed princess is excluded, while the lower living king counts.
    hp = np.array([[[300, 0, 800], [800, 700, 0]]])
    crowns = np.array([[1, 0]])
    scale = np.array([1000.])
    z = terminal_margin(hp, crowns, scale)
    np.testing.assert_allclose(z, [(2 - .4) / 7])
    np.testing.assert_array_equal(terminal_margin(hp[:, ::-1], crowns[:, ::-1], scale), -z)
    win, margin, _ = paired_values(tuple(np.array([[.2, .7], [.6, .1]]) for _ in range(3)))
    np.testing.assert_allclose(win.sum(-1), 1)
    np.testing.assert_allclose(margin.sum(-1), 0)
    reward = np.array([[0., 0.], [1., 0.]], np.float32)
    done = np.array([[False, False], [True, True]])
    log_pi = np.zeros_like(reward)
    log_mu = np.full_like(reward, np.log(2))
    result, _ = returns.vtrace_returns(np.vstack((win, [0., 0.])), reward, done, log_pi, log_mu, .5)
    # At terminal rho=.5. At t=0, the next value coefficient is .25 and the next target coefficient .25.
    np.testing.assert_allclose(result[1], .5 * win[1] + .5 * reward[1])
    np.testing.assert_allclose(result[0], .5 * win[0] + .25 * win[1] + .25 * result[1])
    np.testing.assert_allclose(result.sum(-1), 1)


def test_spatial_energy_uses_legal_support_and_rope_content():
    raw = torch.tensor([[1., 1., 100.], [1., 1., 1.], [9., 8., 7.], [9., 8., 7.]],
                       requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    logs, stats = masked_spatial_statistics(raw, mask)
    torch.testing.assert_close(stats[0], stats[1])
    torch.testing.assert_close(stats[2:, -1], torch.zeros(2))
    torch.testing.assert_close(stats[3], torch.zeros(3))
    assert logs[3, 0] == 0 and logs[0, 2] == -torch.inf
    stats.sum().backward()
    assert raw.grad.isfinite().all() and not torch.count_nonzero(raw.grad[~mask])

    x = torch.arange(32, dtype=torch.float32).reshape(1, 1, 1, 32)
    angle = torch.tensor([math.pi / 2] * 4 + [0] * 4)
    rotated = rotate_2d(x, angle.cos(), angle.sin())
    torch.testing.assert_close(rotated[..., 8:], x[..., 8:])
    torch.testing.assert_close(rotated[..., :2].flatten(), torch.tensor([-1., 0.]), atol=1e-6, rtol=0)
    torch.testing.assert_close(rotate_2d(rotated, angle.cos(), -angle.sin()), x)


@pytest.mark.native_cr
def test_v5_command_losses_isolate_placement_parameters():
    cfg = config(run=Run(device="cpu"))
    adapter = Adapter(cfg, "cpu")
    with closing(adapter.session(1, 78)) as session:
        for _ in range(32):
            session.step(np.zeros((2, 2), np.int64))
        obs = tensors(session.observe().public, "cpu")
    net = adapter.model()
    with torch.no_grad():
        net.slot[-1].weight.fill_(.1)
        net.wait[-1].weight.fill_(.1)
    placement = tuple(net.place_grid.parameters()) + tuple(net.place_slot.parameters())
    cmd, pos, _, legal = net(obs)
    assert legal.any(-1).sum(-1).max() >= 2
    # Exercise WAIT and play gradients after the coupling has nonzero weights.
    for loss in (cmd[:, 0].sum(), cmd[:, 1:].masked_fill(~legal.any(-1), 0).sum()):
        net.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        assert net.slot[-1].weight.grad.abs().any()
        assert all(p.grad is None or not p.grad.count_nonzero() for p in placement)
    net.zero_grad(set_to_none=True)
    row, slot = (legal.sum(-1) > 1).nonzero()[0]
    cell = legal[row, slot].nonzero()[0, 0]
    pos[row, slot, cell].backward()
    assert net.place_grid.weight.grad.abs().any() and net.place_slot.weight.grad.abs().any()


@pytest.mark.native_cr
@pytest.mark.parametrize("mode", ("stateless", "event_lstm"))
def test_v5_event_encoder_reads_side_and_adjacent_tick_intervals(mode):
    adapter = Adapter(config(mode, run=Run(device="cpu")), "cpu")
    net = adapter.model()
    events = torch.zeros((2, 1, 64, 8), dtype=torch.int16)
    events[0, 0, :3, 1] = torch.tensor([100, 131, 900])
    events[0, 0, :3, 7] = torch.tensor([0, 1, 0])
    observed = []
    with torch.no_grad():
        hook = net.event.register_forward_pre_hook(lambda _, args: observed.append(args[0]))
        try:
            summary, _, valid, _ = net.encode_events(dict(events=events, count=torch.tensor([[3], [0]])),
                                                      torch.tensor([1000., 1000.]))
        finally:
            hook.remove()
    inputs = observed[0][..., net.encoder.embed_dim:]
    torch.testing.assert_close(inputs[0, :3, 6], torch.tensor([0., 1., 0.]))
    torch.testing.assert_close(inputs[0, :3, -1], torch.tensor([0., .05, 1.]))
    assert not inputs[0, 3:, -1].count_nonzero()
    assert not inputs[1, :, -1].count_nonzero()
    assert valid.sum().item() == 3 and not summary[1].count_nonzero()


@pytest.mark.native_cr
def test_v5_native_order_ids_and_integer_boundaries():
    with closing(Adapter(config(), "cpu").training_session(1, 78, shaping=True)) as session:
        a = session.arena
        a.flips[:] = [True, False]
        data = np.zeros((2, 202, len(V5_ENTITY) + len(V5_TIMERS)), np.int32)[:, ::2]
        data[..., 1] = a.s.kinds["projectile"]
        data[..., 3] = 1000 + np.arange(101)
        data[..., 4] = 33500
        data[..., 16] = -1
        data[..., 17] = 7300
        # Different hidden targets and unknown aim coordinates must not break a public tie.
        data[:, 48, 3] = data[:, 47, 3]
        data[:, 48, [11, 12, 17]] = [10, 20, 30]
        data[:, 0, [5, 7, 9, 10, 14]] = [-50000, -50000, 0x8001, 50000, -50000]
        data[:, 0, len(V5_ENTITY):] = [50000, -50000, 77777, 0, -1, 200000, -200000]
        data[:, 1, [11, 12, 16, 17]] = [5000, 8000, 3000, 4500]
        target = np.zeros(data.shape[:2], bool)
        target[:, 1] = True
        counts = np.array([101, 0], np.int32)
        a.native_packing = True
        native, ids = a.pack_v5(data, counts, target, entity_rows=True)
        a.native_packing = False
        expected, reference = a.pack_v5(data, counts, target, entity_rows=True)
        np.testing.assert_array_equal(ids, reference)
        for k in expected:
            np.testing.assert_array_equal(native[k], expected[k])
            assert native[k].flags.c_contiguous and not native[k][1].any()
        np.testing.assert_array_equal(ids[0, 46:50], [46, -1, -1, 49])
        assert (ids[1] == -1).all()
        assert native["overflow"][0, 0, 31, 16] == 5
        tokens = native["ent"][0]
        np.testing.assert_array_equal(tokens[0, [5, 7, 9, 10, 14]], [32767, -32768, -32767, 0, 0])
        np.testing.assert_array_equal(tokens[0, [11, 12, 16, 17]], [0, 0, -1, -1])
        np.testing.assert_array_equal(tokens[1, [11, 12, 16, 17]], [13000, 8000, 15000, 4500])
        np.testing.assert_array_equal(native["timers"][0, 0], data[0, 0, len(V5_ENTITY):])
        a.native_packing = True
        for invalid in ([-1, 0], [102, 0]):
            with pytest.raises(ValueError, match="entity count"):
                a.pack_v5(data, invalid, target)
        with pytest.raises(ValueError, match="entity column"):
            a.pack_v5(data.astype(np.int16), counts, target)
        data[0, 0, 0] = len(a.v5_cost)
        with pytest.raises(ValueError, match="vocabulary"):
            a.pack_v5(data, counts, target)


@pytest.mark.native_cr
def test_v5_sparse_privileged_entity_views():
    with closing(Adapter(config(), "cpu").training_session(2, 79, shaping=True)) as session:
        a, critic = session.arena, session.privileged
        a.flips[:] = [False, True, True, False]
        # Synthetic fields in a detached copy, including a completely empty game.
        critic.fields = {k: np.zeros_like(v) for k, v in critic.fields.items() if k.startswith("entity.")}
        f = critic.fields
        f["entity.present"][0, [1, 4, 9]] = 1
        f["entity.kind.true"][:] = a.s.kinds["projectile"]
        f["entity.side.true"][0, [1, 4, 9]] = [0, 1, 2]
        f["entity.x.true"][0, [1, 4, 9]] = [1200, 200, 3500]
        f["entity.y.true"][:] = 30900
        f["entity.aim_x.true"][0, 1] = -1
        f["entity.target.true"][0, 4] = -12
        f["entity.target_x.true"][:] = 15000
        f["entity.target_y.true"][:] = 20000
        f["entity.buff_ms.true"][0, 9, 2] = 120000
        critic.entity_columns = tuple(critic.entity_column(k) for k in V5_ENTITY + V5_TIMERS)
        a.native_packing = True
        native = critic.entities()
        a.native_packing = False
        expected = critic.entities()
        for k in expected:
            np.testing.assert_array_equal(native[k], expected[k])
        np.testing.assert_array_equal(native["ent"][..., -1].sum(1), [3, 3, 0, 0])
        assert (native["timers"][..., -1] == 120000).sum() == 2


@pytest.mark.native_cr
def test_v5_native_numpy_public_packet_and_private_geometry():
    cfg = config(run=Run(device="cpu"))
    adapter = Adapter(cfg, "cpu")
    with closing(adapter.session(1, 78, training=True)) as session:
        arena = session.arena
        arena.flips[:] = [True, False]
        raw = np.zeros((2, 103, len(V5_ENTITY) + len(V5_TIMERS)), np.int32)
        raw[..., 0] = 0
        raw[..., 1] = 1
        raw[..., 3] = np.arange(103)
        raw[:, -1, :2] = [-1, 2]
        raw[:, -1, len(V5_ENTITY) + 2] = 65000
        raw[:, 1, 1] = arena.s.kinds["projectile"]
        raw[:, 2, 9] = arena.s.flags["building"]
        raw[:, 3, 7:9] = (50, 700)
        raw[:, 4, 1] = arena.s.kinds["area"]
        counts = np.array([103, 98], np.int32)
        target = np.zeros(raw.shape[:2], bool)
        assert arena.native_packing
        native, nrows = arena.pack_v5(raw, counts, target, entity_rows=True)
        arena.native_packing = False
        python, prows = arena.pack_v5(raw, counts, target, entity_rows=True)
        np.testing.assert_array_equal(nrows, prows)
        for key in native:
            np.testing.assert_array_equal(native[key], python[key])
        np.testing.assert_array_equal(nrows[0, :3], [102, 3, 2])
        assert 1 not in nrows[0]
        short_counts = np.array([6, 6], np.int32)
        _, small = arena.pack_v5(raw[:, :6], short_counts, target[:, :6], entity_rows=True)
        assert list(small[0, :6]).index(4) < list(small[0, :6]).index(1)
        assert native["ent"][0, 0, 0] == 0 and native["ent"][0, 0, -1] == 1
        assert native["timers"][0, 0, 2] == 65000
        assert native["overflow"][0].sum() == 7

        # Compare both implementations across real transitions and a mirror in only one seat.
        for _ in range(45):
            arena.native_packing = True
            first = session.observe(training=True, defer_targets=True)
            assert first.privileged is None
            session.record_targets(first)
            native_rows = session.entity_rows
            arena.native_packing = False
            second = session.observe(training=True, defer_targets=True)
            np.testing.assert_array_equal(native_rows, session.entity_rows)
            kind, flags = (second.public["ent"][:, :48, V5_ENTITY.index(k)] for k in ("kind", "flags"))
            character, building = arena.entity_types(kind, flags)
            np.testing.assert_array_equal(session.target_collector.mobile[-1],
                                          character & ~building & (session.entity_rows[:, :48] >= 0))
            expected_private = session.privileged.snapshot()
            for key in first.public:
                np.testing.assert_array_equal(first.public[key], second.public[key])
            for key in expected_private:
                np.testing.assert_array_equal(first.privileged[key], expected_private[key])
            assert not ({"id", "battle_id", "cards", "resources"} & first.public.keys())
            assert first.public["scalars"].shape[1] == 17
            orders = session.bot("ScriptedBot", None, np.array([1]))
            session.step(np.vstack(([0, 0], orders)))
        assert first.public["events"].shape == (2, 1, 64, 8)
        np.testing.assert_array_equal(v5_elixir_rate(np.array([28000, 14000, 9300])), [1, 2, 3])
        assert len(arena.v.buff_names) > 0
        assert len(arena.catalog.buff_matrix(arena.v.buff_names)) == len(arena.v.buff_names) + 1
        compact_config = replace(cfg, train=replace(cfg.train, compact_learner_entities=True))
        compact = Adapter(compact_config, "cpu")
        frames = RolloutFrames([second])
        times, seats = np.array([0, 0]), np.array([0, 1])
        small, _ = compact.rows(frames, times, seats, "cpu")
        assert small["ent"].shape[1] == small["timers"].shape[1] < 48
        assert not second.public["ent"][:, small["ent"].shape[1]:, -1].any()
        net = adapter.model().eval()
        with torch.no_grad():
            full = adapter.forward_policy(net, tensors(second.public, "cpu"))
            short = compact.forward_policy(net, small)
        torch.testing.assert_close(short.cmd, full.cmd)
        torch.testing.assert_close(short.heads[0].logits, full.heads[0].logits)


@pytest.mark.native_cr
@pytest.mark.parametrize("auxiliary_weight", [0., .35])
def test_deferred_training_views_match_eager_before_step(auxiliary_weight):
    cfg = config(run=Run(device="cpu"))
    cfg = replace(cfg, selfplay=replace(cfg.selfplay, cf_regret_weight=.1),
                  train=replace(cfg.train, auxiliary_weight=auxiliary_weight)).validate()
    adapter = Adapter(cfg, "cpu")
    with closing(adapter.session(1, 123, training=True)) as eager, \
            closing(adapter.session(1, 123, training=True)) as staged:
        for _ in range(45):
            expected = eager.observe(training=True)
            actual = staged.observe(training=True, defer_targets=True)
            assert actual.privileged is None and not actual.private
            actions = staged.bot("ScriptedBot", None, np.arange(2))
            staged.record_targets(actual)
            for name in ("public", "private", "privileged"):
                left, right = getattr(expected, name), getattr(actual, name)
                assert left and left.keys() == right.keys()
                for key in left:
                    np.testing.assert_array_equal(left[key], right[key], err_msg=key)
            eager.step(actions)
            staged.step(actions)
        if auxiliary_weight:
            live = np.ones((45, 2), bool)
            expected = eager.target_collector.targets(live)
            actual = staged.target_collector.targets(live)
            for key in expected:
                np.testing.assert_array_equal(expected[key], actual[key], err_msg=key)


@pytest.mark.native_cr
@pytest.mark.parametrize("mode", ["stateless", "event_lstm", "frame_lstm"])
def test_compact_rows_preserve_actor_auxiliary_critic_and_actor_gradients(mode):
    cfg = config(mode, run=Run(device="cpu"))
    adapter = Adapter(cfg, "cpu")
    compact = Adapter(replace(cfg, train=replace(cfg.train, compact_learner_entities=True)), "cpu")
    with closing(adapter.session(1, 3, training=True)) as session:
        for _ in range(30):
            session.step(np.zeros((2, 2), np.int64))
        obs = session.observe(training=True)
        targets = session.target_collector.targets(np.ones((1, 2), bool))
    targets["aux_privileged_win"] = np.array([[.23, .77]], np.float32)
    targets["aux_future_entity"][0, :, :3] = [.75, .5, -.2, .1]
    targets["aux_future_entity_valid"][0, :, :3] = True
    index = np.array([0, 0]), np.array([0, 1])
    frames = RolloutFrames([obs])
    full, private = adapter.rows(frames, *index, "cpu")
    short, _ = compact.rows(frames, *index, "cpu")
    width = short["ent"].shape[1]
    assert full["ent"].shape[1] == 96 and 0 < width < 48 and width % 8 == 0
    assert not targets["aux_future_entity_valid"][..., width:, :].any()
    net = adapter.model().eval()
    with torch.no_grad():
        net.slot[-1].weight.normal_(std=.02)
        net.wait[-1].weight.normal_(std=.02)
    if mode == "frame_lstm":
        state = torch.randn(2, 2, cfg.network.frame_hidden)
        live = torch.tensor([[True, True], [True, False]])
        rows = torch.tensor([2, 1])

        def sequence(z):
            return {key: value.expand(2, *value.shape) for key, value in z.items()}

        full_pred = adapter.forward_chunk(net, sequence(full), state, live, rows, auxiliary=True)
        short_pred = adapter.forward_chunk(net, sequence(short), state, live, rows, auxiliary=True)
    else:
        full_pred = adapter.forward(net, full, auxiliary=True)
        short_pred = adapter.forward(net, short, auxiliary=True)

    def close(a, b):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)

    close(full_pred.policy.cmd, short_pred.policy.cmd)
    close(full_pred.policy.heads[0].logits, short_pred.policy.heads[0].logits)
    for a, b in zip(full_pred.aux[:-1], short_pred.aux[:-1], strict=True):
        close(a, b)
    close(full_pred.aux[-1][:, :width], short_pred.aux[-1])
    close(full_pred.frame_state, short_pred.frame_state)
    full_loss = adapter.auxiliary(full_pred, private, targets, index, None)
    short_loss = compact.auxiliary(short_pred, private, targets, index, None)
    close(full_loss, short_loss)
    for name, full_metric in adapter.last_aux_metrics.items():
        short_metric = compact.last_aux_metrics[name]
        close(full_metric.numerator, short_metric.numerator)
        close(full_metric.support, short_metric.support)
    weight = net.encoder.unit_token[0].weight
    full_grad, = torch.autograd.grad(full_loss - full_pred.policy.cmd[:, 0].mean(), weight)
    short_grad, = torch.autograd.grad(short_loss - short_pred.policy.cmd[:, 0].mean(), weight)
    assert full_grad.norm() > 0
    close(full_grad, short_grad)

    value = adapter.privileged_critic().eval()
    qa, pa = frames.value_rows(index, "cpu")
    qb, pb = frames.value_rows(index, "cpu", compact=True)
    assert qa["ent"].shape[1] == pa["ent"].shape[1] == 96
    assert qb["ent"].shape[1] == qb["timers"].shape[1] < 48
    assert pb["ent"].shape[1] == pb["timers"].shape[1] == width
    with torch.no_grad():
        for head in (value.win, value.margin, value.shape):
            head.weight.normal_(std=.01)
        a = value(qa, pa)
        b = value(qb, pb)
        for x, y in zip(a, b, strict=True):
            close(x, y)
        y = torch.tensor([.2, .8]), torch.tensor([.1, -.1]), torch.tensor([-.22, .22])
        for x, y in zip(value.losses(a, *y), value.losses(b, *y), strict=True):
            close(x, y)


@pytest.mark.native_cr
def test_v5_pending_tesla_cells_match_deployed_entities_in_both_views():
    adapter = Adapter(config(run=Run(device="cpu")), "cpu")
    with closing(adapter.session(4, 3, training=True)) as session:
        arena = session.arena
        arena.flips.fill(False)
        tesla = arena.v.card_id("Tesla")
        for _ in range(100):
            mask = arena.v.masks[:, :, 1:2305].reshape(arena.b, 4, 32, 18)
            chosen = np.argwhere((arena.get("hand_card") == tesla) & mask[:, :, 10, 8])
            if set(chosen[:, 0] % 2) == {0, 1}:
                break
            arena.advance(np.zeros(arena.b, dtype=np.int64))
        else:
            pytest.fail("No playable Tesla in both physical seats")
        seats, slots = chosen.T
        actions = np.zeros(arena.b, np.int64)
        actions[seats] = 1 + slots * 576 + 10 * 18 + 8
        arena.advance(actions)
        assert 8000 in arena.get("pending_x")[arena.get("pending_card") == tesla]
        own = arena.get("pending_card").shape[1]
        placements = []
        for flip in (False, True):
            arena.flips.fill(flip)
            public = arena.observe(V5_OBS_VERSION)
            private = session.privileged.snapshot()
            for seat in seats:
                public_cells = public["pending_cell"][seat, public["pending_card"][seat] == tesla + 1]
                for viewer, sl in ((seat, slice(None, own)), (seat ^ 1, slice(own, None))):
                    cards = private["pending_card"][viewer, sl]
                    cells = private["pending_cell"][viewer, sl][cards == tesla + 1]
                    assert cells.size == 1
                    if viewer == seat:
                        np.testing.assert_array_equal(public_cells, cells)
                        x, y = (9, 10) if seat % 2 == 0 else (8, 11)
                        assert cells.item() == y * 18 + (18 - x if flip else x)
                    placements.append((flip, int(viewer), int(viewer != seat), cells.item()))
        ended = {}
        for _ in range(8):
            arena.advance(np.zeros(arena.b, np.int64))
            for flip in (False, True):
                arena.flips.fill(flip)
                private = session.privileged.snapshot()
                public = arena.observe(V5_OBS_VERSION)
                for _, viewer, side, _ in (p for p in placements if p[0] == flip):
                    for is_private, obs in enumerate((public, private) if side == 0 else (None, private)):
                        if obs is None:
                            continue
                        rows = obs["ent"][viewer]
                        xy = rows[(rows[:, 0] == tesla + 1) & (rows[:, 2] == side), 3:5]
                        if xy.size:
                            ended[(flip, viewer, side, is_private)] = (xy[0, 1] // 1000) * 18 + xy[0, 0] // 1000
        for flip, viewer, side, cell in placements:
            assert ended.get((flip, viewer, side, 1)) == cell
            if side == 0:
                assert ended.get((flip, viewer, side, 0)) == cell


@pytest.mark.native_cr
def test_v5_tiebreak_margin_latches_immediately_before_native_drain():
    adapter = Adapter(config(run=Run(device="cpu")), "cpu")
    with closing(adapter.session(1, 0, training=True)) as session:
        arena = session.arena
        arena.flips.fill(False)
        referee = arena.matches[0]
        fireball = arena.v.card_id("Fireball")
        slot = np.flatnonzero(arena.get("hand_card")[0] == fireball).item()
        cell = 25 * 18 + 3
        played = False
        snapshots = []
        for _ in range(adapter.max_steps):
            commands = np.zeros((2, 2), dtype=np.int64)
            if not played and arena.v.masks[0, 0, 1 + slot * 576 + cell]:
                commands[0] = (slot + 1, cell)
                played = True
            result = session.step(commands)
            elapsed = referee.getTiebreakMs()
            if elapsed:
                hp = np.column_stack([arena.get(k) for k in HP[:3]])
                snapshots.append((elapsed, hp, float(session.predrain[0])))
            if result.done[0]:
                break
        else:
            pytest.fail("Native tiebreak did not terminate")
        assert played and result.score[0] == 1
        first_drain = next(i for i, (_, hp, _) in enumerate(snapshots)
                           if not np.array_equal(hp, snapshots[0][1]))
        before, drained = snapshots[first_drain - 1:first_drain + 1]
        assert before[0] == 3200 and drained[0] == 3450
        assert all(np.isnan(margin) for _, _, margin in snapshots[:first_drain - 1])
        expected = (before[1][0].min() - before[1][1].min()) / session.margin_scale[0] / 7
        assert expected > 0 and before[2] == pytest.approx(expected)
        assert session.margin[0] == pytest.approx(expected)
        # The post-drain tower target uses the actual terminal state with a crown.
        terminal = session.target_collector.terminal
        assert terminal[0, 6] == 1 and terminal[1, 6] == -1
        assert (terminal[:, :6] == 0).any()


def test_tower_targets_use_each_episodes_terminal_snapshot():
    collector = object.__new__(V5Targets)
    collector.lanes = np.zeros((3, 2, 7), np.float32)
    collector.lanes[:, :, 0] = [[.9, .8], [.8, .7], [.6, .6]]
    collector.terminal = np.zeros((2, 7), np.float32)
    collector.terminal[:, 0] = [.4, .2]
    collector.resources = np.zeros((3, 2, 2), np.float32)
    collector.spatial = np.zeros((3, 2, 6, 72), np.uint8)
    collector.cycles = collector.revealed = np.zeros((3, 2, 8), np.int16)
    collector.deck_columns = np.zeros((2, 8), np.int16)
    collector.track_targets = collector.track_masks = []
    collector.mobile = np.zeros((3, 2, 48), bool)
    collector.public_cycle = np.zeros((3, 2, 2), bool)
    live = np.array([[1, 1], [1, 1], [0, 1]], bool)
    result = collector.targets(live)
    np.testing.assert_allclose(result["aux_future_lanes"][0, :, 2, 0], [-.5, -.6])
    np.testing.assert_allclose(result["aux_future_lanes"][1, :, 0, 0], [-.4, -.5])
    np.testing.assert_array_equal(result["aux_future_lanes_valid"][2, :, 0], [False, True])
    assert not result["aux_future_entity_valid"].any()


@pytest.mark.gpu
@pytest.mark.native_cr
@pytest.mark.parametrize("mode", ["stateless", "event_lstm"])
def test_v5_eager_graph_public_actions(mode):
    cfg = config(mode)
    adapter = Adapter(cfg, "cuda")
    net = adapter.model().to("cuda").eval()
    with closing(adapter.session(1, 111)) as session, closing(Actor(net, "cuda")) as actor, torch.no_grad():
        rng = np.random.default_rng(23)
        for _ in range(2):
            for _ in range(50):
                session.step(session.bot("ScriptedBot", None, np.arange(2)))
            obs = session.observe().public
            u = rng.random((2, 2), dtype=np.float32)
            # Use the same batch shape in graph and eager execution.
            eager = policy_step(net, tensors(obs, "cuda"), torch.from_numpy(u).cuda())
            graph = actor(obs, u, padded_rows=2)
            torch.testing.assert_close(graph[0], eager[0], atol=0, rtol=0)
            torch.testing.assert_close(graph[1], eager[1], atol=1e-5, rtol=1e-5)
            assert graph[2:] == eager[2:] == (None, None)
        if mode == "event_lstm":
            lstm = net.event_lstm
            torch.testing.assert_close((lstm.bias_hh_l0 + lstm.bias_ih_l0)[64:128], torch.full((64,), 1.5).cuda())


@pytest.mark.gpu
@pytest.mark.native_cr
def test_critic_outlives_actor_kl_stop_with_tempering_and_cf(tmp_path):
    base = config()
    cfg = replace(base, train=replace(base.train, kl_limit=1e-12, lr=4e-4, epochs=2,
                                      behavior_temperature=1.15, shape_weight=.15, cycle_easy_weight=.1,
                                      entity_displacement_scope="mobile_characters", spatial_pos_weights=(10., 4., 8.)),
                  selfplay=replace(base.selfplay, cf_regret_weight=.1)).validate()
    with closing(Trainer(cfg, tmp_path)) as trainer:
        metrics = trainer.train()
        assert metrics["kl_early_stopped"] == 1
        assert metrics["aux_mobile_move_loss"] == metrics["aux_entity_move_loss"]
        assert metrics["aux_cycle_easy_support"] + metrics["aux_cycle_hard_support"] > 0
        assert metrics["play_decisions"] <= metrics["selectable_decisions"]
        assert metrics["anchor_kl"] == pytest.approx(
            sum(metrics["anchor_kl_" + branch] for branch in ("gate", "slot", "pos")), abs=1e-7)
        assert metrics["sgd_completion"] < 1
        assert metrics["critic_sgd_steps"] == cfg.train.critic_epochs * math.ceil(
            metrics["decisions"] / cfg.train.critic_minibatch)
        for key in ("command_value_loss", "cf_regret_loss", "aux_resource_loss", "aux_tower_loss",
                    "aux_cycle_loss", "aux_spatial_loss", "aux_distill_loss", "aux_entity_alive_loss",
                    "aux_entity_hp_loss", "aux_entity_move_loss", "critic_win_bce", "critic_margin_ce",
                    "critic_shape_ce"):
            assert math.isfinite(metrics[key])
        state = trainer.state()
        assert state["privileged_critic"]["optimizer"]["state"]
        assert not any("privileged" in name for name in state["policy"]["model"])
        with pytest.raises(ValueError, match="PrivilegedCritic"):
            trainer.restore({key: v for key, v in state.items() if key != "privileged_critic"})
        trainer.restore(state)
        assert trainer.privileged_steps == state["privileged_critic"]["steps"]
        assert trainer.privileged_rng.bit_generator.state == state["privileged_critic"]["rng"]
        capture = trainer._episode_session.target_collector
        assert np.isfinite(capture.terminal).all() and capture.terminal[:, :6].max() > 0


@pytest.mark.gpu
@pytest.mark.native_cr
@pytest.mark.parametrize("mode", ["mixed_league", "p2sro"])
def test_v5_role_and_oracle_resume(tmp_path, mode, monkeypatch):
    base = config()
    cfg = replace(base, train=replace(base.train, auxiliary_weight=0),
                  selfplay=replace(base.selfplay, league_mode=mode, pipeline_levels=1,
                                   pipeline_refresh_updates=1, pipeline_eval_pairs=1,
                                   oracle_min_updates=2, oracle_max_updates=12))
    # Exercise real rollout and optimizer state, with a fixed verdict for admission scheduling.
    from crrl.games.base import MatchResult
    monkeypatch.setattr(Trainer, "play", lambda *args: MatchResult(0, 2, 0))
    assert run(cfg, tmp_path, 1, None) == 0
    p2 = mode == "p2sro"
    journal = tmp_path / ("p2sro.json" if p2 else "state.json")
    first = read_json(journal)
    path = first["levels"][0]["checkpoint"] if p2 else first["active"]["main"]
    before = load(tmp_path / path)["privileged_critic"]
    assert before["steps"] > 0
    assert run(cfg, tmp_path, 2, None, resume=True) == 0
    after = read_json(journal)
    assert after["update"] == 2
    record, = (tmp_path / "resumes").glob("*.json")
    segment = read_json(record)
    assert (segment["restored_update"], segment["start_update"]) == (1, 2)
    assert segment["archive"] == "source.tar.gz"
    assert len(segment["checkpoints"]) == (1 if p2 else 3)
    assert segment["runtime"]["packer"]["backend"] in ("native", "numpy")
    assert segment["runtime"]["jars"] and segment["runtime"]["v5_spatial_layout"] in ("nchw", "channels_last")
    files = [level["checkpoint"] for level in after["levels"]] if p2 else list(after["active"].values())
    states = [load(tmp_path / name)["privileged_critic"] for name in files]
    assert max(state["steps"] for state in states) >= before["steps"]
    if p2:
        assert states[0]["steps"] > before["steps"]
    else:
        assert sum(state["steps"] > 0 for state in states) == 2


@pytest.mark.gpu
@pytest.mark.native_cr
def test_v4_v5_match_autoelo_and_web(tmp_path):
    cfg = config("event_lstm")
    legacy = replace(cfg, network=Network(64, 1, 2), train=Train(cuda_graph=True))
    paths, arms = [], []
    for name, profile in (("v4", legacy), ("v5", cfg)):
        output = tmp_path / name
        with closing(Trainer(profile, output)) as trainer:
            path = output / "checkpoints" / "update-00000000.pt"
            policy = trainer.policy()
            save(path, policy)
            save(output / "latest.pt", policy)
            write_json(output / "config.json", profile.serializable())
            paths.append(path)
            arms.append({"name": name, "config": profile.serializable(), "run_dir": str(output)})
    a, b = paths
    with torch.inference_mode():
        left = match(Adapter(legacy, "cuda"), a, b, pairs=1, seed=35)
        right = match(Adapter(cfg, "cuda"), b, a, pairs=1, seed=35)
    assert left == right.reversed()
    options = dict(stride=1, neighbors=0, pairs=1, seed=35, temperature=1.,
                   prd_exploration_gamma=.4, prior_games=2., final_cross=True)
    result = run_autoelo(tmp_path, options, plan={"arms": arms})
    assert result["final"]["win_rates"][0][1] == left.score

    spec = importlib.util.spec_from_file_location("crrl_v5_web_test", ROOT / "web/cr/play_server.py")
    play = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(play)
    with closing(Adapter(legacy, "cpu").session(1, 10)) as session:
        game = play.Match(session.arena, None, torch.device("cpu"), tmp_path)
        try:
            for name, version in (("v4", 4), ("v5", 5)):
                game.new_game({"opponent": f"{name} / latest.pt", "seed": 10})
                assert observation_contract(game.net)[0] == version
                game.step()
                assert 0 <= game.win <= 1
        finally:
            if game.arena is not session.arena:
                game.arena.close()
