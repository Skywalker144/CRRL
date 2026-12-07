"""Public policy invariants for the CR architecture alternatives."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from splab.core.action_space import categorical_kl, masked_logs
from splab.core.trainer import Trainer, verify_policy
from splab.evaluation import match
from splab.games.cr.actor import Actor, policy_step
from splab.games.cr.adapter import Adapter, compact_entities, make_model
from splab.games.cr.architectures import ARCHITECTURES, area_logmeanexp
from splab.games.cr.battle import CommandCritic
from splab.profiles import load_profile


def config(arch, device="cpu"):
    base, _ = load_profile("configs/checks/cr_smoke")
    return replace(base, network=replace(base.network, arch=arch, width=32, layers=2, heads=2),
                   run=replace(base.run, device=device),
                   selfplay=replace(base.selfplay, prior_mode="game_default")).validate()


def public():
    rng = np.random.default_rng(85)
    mask = np.zeros((3, 4, 576), dtype=bool)
    mask[0, 0] = True
    mask[0, 2, :252] = True
    mask[0, 3, 500] = True
    mask[1, 1, 32:200] = True
    ent = np.zeros((3, 16, 19), dtype=np.int16)
    ent[:, :10, 0] = rng.integers(1, 14, (3, 10))
    ent[:, :10, 1] = rng.integers(1, 4, (3, 10))
    ent[:, :10, 2] = np.arange(10) % 2
    ent[:, :10, 3:5] = rng.integers(700, 17000, (3, 10, 2))
    ent[:, 1:3, 2:5] = ent[:, :1, 2:5]
    ent[:, :10, 7:9] = rng.integers(100, 6000, (3, 10, 2))
    ent[:, :3, 11:13] = ent[:, 3:6, 3:5]
    events = rng.integers(0, 100, (3, 2, 19, 7), dtype=np.int16)
    events[..., 0] %= 14
    events[..., 1] = np.arange(19) * 315
    events[..., 4] %= 16
    events[..., 5] = np.where((events[..., 4] & 2) != 0, events[..., 1] + 5, -1)
    sc = rng.random((3, 58), dtype=np.float32).astype(np.float16)
    sc[:, 0] = 0.98
    sc[:, 24:40] = 0
    sc[0, 24:32] = [7 / 13, 0.3, 0.4, 0.5, 5 / 13, 0.3, 0.4, 0.75]
    cards = np.array([[7, 5, 1, 9, 6, 1, 3, 5, 6, 7, 9, 10, 13],
                      [2, 6, 1, 7, 8, 1, 2, 4, 6, 7, 8, 11, 12],
                      [4, 1, 8, 7, 5, 1, 3, 4, 5, 7, 8, 9, 13]], dtype=np.int16)
    return dict(ent=ent, overflow=np.zeros((3, 2, 32, 18), dtype=np.uint8),
                events=events, count=np.array([[19, 12], [4, 3], [0, 0]], dtype=np.int16),
                cards=cards,
                scalars=sc, mask=np.packbits(mask.reshape(3, -1), axis=-1, bitorder="little"),
                own_known_queue=rng.integers(1, 14, (3, 3), dtype=np.int16),
                enemy_pub_queue=rng.integers(0, 14, (3, 4), dtype=np.int16))


def tensors(z, device):
    return {k: torch.as_tensor(v, device=device) for k, v in z.items()}


def nonzero_readouts(model):
    # Exercise equivariance and reduced precision with meaningful WAIT/value outputs.
    layers = [model.command, model.slot_command, model.value, model.shape_value]
    if hasattr(model, "board_command"):
        layers.extend((model.board_command, model.board_slot))
    with torch.no_grad():
        for layer in layers:
            layer.weight.normal_(std=0.03)
    return model


def permute(z, order):
    out = {k: v.clone() for k, v in z.items()}
    out["cards"][:, :4] = z["cards"][:, order]
    out["mask"] = z["mask"].reshape(-1, 4, 72)[:, order].flatten(1)
    for start in (16, 20):
        out["scalars"][:, start:start + 4] = z["scalars"][:, start + order]
    return out


def assert_equivariant(model, z):
    order = torch.tensor([2, 0, 3, 1], device=z["ent"].device)
    a = model(z, with_aux=True, with_shape=True, with_command_features=True)
    b = model(permute(z, order), with_aux=True, with_shape=True, with_command_features=True)
    assert torch.equal(b[0], torch.cat((a[0][:, :1], a[0][:, 1:][:, order]), 1))
    assert torch.equal(b[1], a[1][:, order])
    assert torch.equal(b[2], a[2])
    assert torch.equal(b[3], a[3][:, order])
    assert all(torch.equal(x, y) for x, y in zip(a[4], b[4], strict=True))
    assert torch.equal(b[5], a[5])
    assert torch.equal(b[6], torch.cat((a[6][:, :1], a[6][:, 1:][:, order]), 1))
    return a


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_public_heads_backward_and_slot_permutation(arch):
    cfg = config(arch)
    model = nonzero_readouts(make_model(cfg, 13, 58))
    model.slot_floor.zero_()  # The tail of the prior schedule must still backpropagate.
    obs = tensors(public(), "cpu")
    cmd, pos, value, mask, aux, shape, features = assert_equivariant(model, obs)
    assert cmd.shape == (3, 5) and pos.shape == mask.shape == (3, 4, 576)
    assert value.shape == shape.shape == (3,) and features.shape == (3, 5, cfg.network.width)
    assert [x.shape for x in aux] == [(3, 3), (3, 8, 5), (3, 3, 5), (3, 6, 576)]
    legal = mask.any(-1)
    assert torch.equal(cmd[:, 1:].isfinite(), legal)
    assert torch.equal(pos.isfinite()[legal], mask[legal])
    assert torch.equal(pos[~legal].isfinite(), torch.arange(576)[None].expand((~legal).sum(), -1) == 0)
    torch.testing.assert_close(cmd.exp().sum(-1), torch.ones(3))
    torch.testing.assert_close(pos.exp().sum(-1), torch.ones(3, 4))

    # Compact learner inputs keep all live entities and ignore the empty suffix.
    with torch.no_grad():
        cropped = model({**obs, "ent": obs["ent"][:, :10]})
        for x, y in zip(cropped[:3], (cmd, pos, value), strict=True):
            torch.testing.assert_close(x, y)

    critic = CommandCritic(13, cfg.network.width)
    private = dict(deal=torch.ones(3, 16, dtype=torch.int16), resources=torch.zeros(3, 4),
                   field=torch.zeros(3, 8))
    q = critic(features, private)
    assert q.shape == cmd.shape
    q.square().mean().backward()
    assert all(p.grad is None for p in model.parameters())
    loss = -cmd[0, 1] - pos[0, 2, 64] + value.square().mean() + shape.square().mean()
    loss = loss + sum(x.square().mean() for x in aux)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.place_slot.weight.grad.abs().sum() > 0


def test_area_compensation_ignores_illegal_logits_and_empty_gradients():
    logits = torch.tensor([[2.0, 100.0, 100.0], [2.0, 2.0, 2.0], [50.0, 51.0, 52.0]],
                          requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, True], [False, False, False]])
    scores = area_logmeanexp(logits, mask)
    torch.testing.assert_close(scores, torch.tensor([2.0, 2.0, 0.0]))
    scores.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[1.0, 0, 0], [1 / 3] * 3, [0, 0, 0]]))


def test_battlenet_v3_init_and_matched_budget():
    v3_smoke = make_model(config("battlenet_v3"), 13, 58)
    assert v3_smoke.area_coupling == 0.25 and v3_smoke.bounded_placement and v3_smoke.place_norm is not None
    assert torch.count_nonzero(v3_smoke.board_film.weight) == 0
    assert torch.count_nonzero(v3_smoke.board_film.bias) == 0
    assert torch.count_nonzero(v3_smoke.place_slot.weight[:2 * v3_smoke.placement_width]) == 0
    assert torch.count_nonzero(v3_smoke.place_slot.weight[-v3_smoke.placement_width:]) > 0
    assert v3_smoke.low_blocks[1].pool is not None
    assert all(torch.count_nonzero(b.expand.bias) == 0
               for b in (v3_smoke.high_encode, *v3_smoke.low_blocks, v3_smoke.high_decode))
    # scatter_sqrt keeps FP32 accumulation through normalization before casting back to BF16.
    feats = torch.tensor([[[1.0], [1.0 / 256.0]]], dtype=torch.bfloat16)
    cells = torch.tensor([[0, 0]], dtype=torch.long)
    valid = torch.tensor([[True, True]])
    scaled, counts = v3_smoke.scatter_sqrt(feats, cells, valid)
    want = ((1.0 + 1.0 / 256.0) / (2.0 ** 0.5))
    assert scaled[0, 0, 0].item() == torch.tensor(want, dtype=torch.bfloat16).item()
    assert counts[0, 0, 0].item() == 2.0

    v3_cfg, _ = load_profile("configs/exp_cr_v3_long/arm1_battlenet_v3")
    base_cfg, _ = load_profile("configs/exp_cr_v3_long/arm2_battlenet")
    # Native X-Bow catalog dimensions: vocab=1466, scalars=58.
    v3 = make_model(v3_cfg, 1466, 58)
    base = make_model(base_cfg, 1466, 58)
    v3_params = sum(p.numel() for p in v3.parameters())
    base_params = sum(p.numel() for p in base.parameters())
    assert abs(v3_params - base_params) / base_params < 0.01


def test_battlenet_v4_matched_budget():
    v4_cfg, _ = load_profile("configs/exp_cr_v4_long/arm3_battlenet_v4")
    v4_1m_cfg, _ = load_profile("configs/exp_cr_v4_long/arm4_battlenet_v4_1m")
    base_cfg, _ = load_profile("configs/exp_cr_v4_long/arm2_battlenet")
    v4, v4_1m, base = (make_model(cfg, 1466, 58) for cfg in (v4_cfg, v4_1m_cfg, base_cfg))
    v4_params, v4_1m_params, base_params = (sum(p.numel() for p in model.parameters() if p.requires_grad)
                                            for model in (v4, v4_1m, base))
    assert base_params == 3_491_188
    assert abs(v4_params - base_params) / base_params < 0.01
    assert abs(v4_1m_params - 1_000_000) / 1_000_000 < 0.01


def v4_public():
    data = public()
    # Empty slots may carry different refill metadata. Their card ID is shared.
    data["cards"][1, [0, 2]] = 0
    data["cards"][2, :4] = 0
    data["ent"] = np.pad(data["ent"], ((0, 0), (0, 80), (0, 0)))
    return data


def test_v4_detaches_only_placement_weights_from_slot_kl():
    model = make_model(config("battlenet_v4"), 13, 58)
    model.slot_floor.zero_()
    obs = tensors(v4_public(), "cpu")
    with torch.no_grad():
        model.board_slot.weight.normal_(std=0.03)
        model.board_command.weight.normal_(std=0.03)
    assert_equivariant(model, obs)
    placement = model.placement
    raw = []

    def capture(board, slots):
        logits = placement(board, slots)
        raw.append(logits)
        return logits

    with patch.object(model, "placement", side_effect=capture):
        cmd, pos, _, mask = model(obs)
    legal = mask[0, :, :].any(-1)
    logits = cmd[0, 1:]
    loss = categorical_kl(masked_logs(torch.zeros_like(logits), legal), masked_logs(logits, legal))
    dedicated = (raw[0], *model.place_grid.parameters(), *model.place_slot.parameters())
    for objective in (loss, -cmd[0, 0]):
        command_grads = torch.autograd.grad(objective, (*dedicated, model.stem[0].weight),
                                           allow_unused=True, retain_graph=True)
        assert all(grad is None or torch.count_nonzero(grad) == 0 for grad in command_grads[:-1])
        assert command_grads[-1].abs().sum() > 0
    assert torch.autograd.grad(-pos[0, 0, 0], raw[0])[0].abs().sum() > 0


def test_v4_public_entity_sentinels_and_deck_validation():
    model = make_model(config("battlenet_v4"), 13, 58)
    obs = tensors(public(), "cpu")
    e = obs["ent"].float()
    e[0, :3, 1] = torch.tensor([1, 3, 3])
    e[0, :3, 11:13] = torch.tensor([[0, 0], [0, 16000], [12000, 0]])
    e[0, :3, 16:18] = torch.tensor([[1000, 2000], [-1, -1], [0, 2000]])
    features = model.entity_features(e)[0, :3]
    torch.testing.assert_close(features[:, -13], torch.tensor([0., 1., 1.]))
    torch.testing.assert_close(features[0, -12:-10], torch.zeros(2))
    torch.testing.assert_close(features[1:, -12:-10],
                               (e[0, 1:3, 11:13] - e[0, 1:3, 3:5]) / model.board_units)
    # The existing continuous aim fields have two coordinates after 15 entity attributes.
    aim_offset = model.word.embedding_dim + model.entity_static.shape[1] + 15
    torch.testing.assert_close(features[:2, aim_offset:aim_offset + 2], torch.zeros(2, 2))
    assert features[2, aim_offset + 1] > 0
    with pytest.raises(ValueError, match="eight deck IDs"):
        model({**obs, "cards": obs["cards"][:, :5]})


@pytest.mark.gpu
@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_cuda_graph_and_bf16(arch):
    device = torch.device("cuda")
    cfg = config(arch, "cuda")
    if arch == "battlenet_v4":
        cfg, _ = load_profile("configs/exp_cr_v4_long/arm3_battlenet_v4")
    model = nonzero_readouts(make_model(cfg, 13, 58)).eval().to(device)
    data = v4_public() if arch == "battlenet_v4" else public()
    obs = tensors(data, device)
    uniform = np.random.default_rng(6).random((len(data["ent"]), 2), dtype=np.float32)
    with torch.no_grad():
        fp32 = (assert_equivariant(model, obs) if arch == "battlenet_v4"
                else model(obs, with_aux=True, with_shape=True))
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            amp = assert_equivariant(model, obs)
        for a, b in zip((*fp32[:3], *fp32[4], fp32[5]), (*amp[:3], *amp[4], amp[5]), strict=True):
            assert torch.equal(a.isfinite(), b.isfinite())
            torch.testing.assert_close(a, b, atol=0.05, rtol=0.02)

        variants = (True, False) if arch == "battlenet_v4" else (True,)
        for bf16 in variants:
            actor = Actor(model, device, bf16=bf16)
            changed = {**data, "ent": data["ent"].copy()}
            changed["ent"][:, 1, 3] += 1000
            for public_data, draws in ((data, uniform), (changed, 1 - uniform)):
                got = actor(public_data, draws)
                want = policy_step(model, tensors(public_data, device), torch.from_numpy(draws).to(device), bf16)
                for a, b in zip(got, want, strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
            assert len(actor.packets) == 1 and next(iter(actor.packets.values())).graph is not None

    if arch == "battlenet_v4":
        model.slot_floor.zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            full = model(obs, with_aux=True, with_shape=True)
            compact = model({**obs, "ent": torch.as_tensor(compact_entities(data["ent"]), device=device)},
                            with_aux=True, with_shape=True)
        for a, b in zip((*full[:4], *full[4], full[5]), (*compact[:4], *compact[4], compact[5]), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        cmd, pos, value, _, aux, shape = compact
        (-cmd[0, 1] - pos[0, 0, 0] + value.square().mean() + shape.square().mean()
         + sum(x.square().mean() for x in aux)).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.native_cr
@pytest.mark.parametrize("deck,pool,scalars", [
    ("xbow", "full112", 58), ("classic6", "full112", 118),
    ("random", "classic32", 106), ("random", "full112", 266),
])
def test_v4_native_public_layout(deck, pool, scalars):
    cfg = config("battlenet_v4")
    cfg = replace(cfg, environment=replace(cfg.environment, deck=deck, pool=pool)).validate()
    adapter = Adapter(cfg, "cpu")
    with closing(adapter.session(1, cfg.run.seed)) as session:
        obs = session.observe().public
        assert obs["cards"].shape == (2, 13)
        assert obs["scalars"].shape == (2, scalars)
        model = adapter.model()
        with torch.no_grad():
            cmd, pos, *_ = model(tensors(obs, "cpu"))
        assert cmd.shape == (2, 5) and pos.shape == (2, 4, 576)


@pytest.mark.gpu
@pytest.mark.native_cr
def test_cross_architecture_matches(tmp_path):
    cfg = config("battlenet", "cuda")
    assert "arch" not in cfg.signature()["network"]
    with closing(Trainer(cfg, tmp_path / "base")) as baseline:
        anchor = baseline.policy()
        for arch in ARCHITECTURES:
            settings = config(arch, "cuda")
            assert settings.signature()["network"]["arch"] == arch
            with closing(Trainer(settings, tmp_path / arch)) as challenger:
                checkpoint = challenger.policy()
            with pytest.raises(ValueError, match="architecture"):
                verify_policy(checkpoint, baseline.adapter)
            result = match(baseline.adapter, anchor, checkpoint, pairs=1, seed=71)
            assert result.games == 2
