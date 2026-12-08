"""Fixed CR public inputs, action equivariance and portable strict loading."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl.config import LEGACY_PFSP_FIELDS, Config, Environment, Network, Run, SelfPlay, Train
from crrl.core.trainer import Trainer, verify_policy
from crrl.evaluation import load_entrant, match
from crrl.games.cr.actor import Actor, policy_step
from crrl.games.cr.adapter import Adapter, compact_entities, make_model, tensors
from crrl.games.cr.arena import ENTITY, GAME_SCALARS
from crrl.games.cr.catalog import CLASSIC6, CLASSIC_DECKS, FIELDS
from crrl.games.cr.parallel import opening_plan
from crrl.profiles import load_profile
from crrl.provenance import load, read_json, save, write_json

POOLS = (("xbow", "full112"), ("classic6", "full112"),
         ("random", "classic32"), ("random", "full112"))


def config(device="cpu"):
    return Config(Environment(games=1, threads=1), Network(width=32, layers=1, heads=4),
                  SelfPlay(), Train(), Run(device=device)).validate()


def small_model(cfg=None):
    static = torch.zeros(13, len(FIELDS))
    return make_model(cfg or config(), 12, torch.arange(1, 13), static, static)


def public():
    n = 3
    mask = np.zeros((n, 4, 576), bool)
    mask[..., :54] = True
    return dict(
        own_deck=np.tile(np.arange(1, 9, dtype=np.int16), (n, 1)),
        own_deck_state=np.random.default_rng(3).normal(size=(n, 8, 8)).astype(np.float16),
        hand_to_deck=np.array([[0, 2, 5, 7], [6, -1, 2, 3], [-1, 3, -1, 1]], np.int8),
        enemy_revealed=np.array([[1, 4, 6, 7, 9, 10, 11, 12], [1, 4, 0, 0, 0, 0, 0, 0],
                                 [0, 0, 0, 0, 0, 0, 0, 0]], np.int16),
        enemy_gap=np.zeros((n, 8), np.uint8), enemy_recent=np.zeros((n, 8), np.uint8),
        pending_card=np.zeros((n, 4), np.int16), pending_state=np.zeros((n, 4, 3), np.float16),
        events=np.zeros((n, 2, 8, 7), np.int16), count=np.zeros((n, 2), np.int16),
        ent=np.zeros((n, 96, len(ENTITY)), np.int16), overflow=np.zeros((n, 2, 32, 18), np.uint8),
        scalars=np.zeros((n, GAME_SCALARS), np.float16),
        mask=np.packbits(mask.reshape(n, -1), axis=-1, bitorder="little"),
    )


def test_action_slot_equivariance_and_refill():
    model = small_model()
    obs = tensors(public(), "cpu")
    cmd, pos, value, mask, aux = model(obs, with_aux=True)
    slots = torch.tensor([2, 3, 0, 1])
    hand = obs["hand_to_deck"][:, slots]
    packed = obs["mask"].reshape(3, 4, -1)[:, slots].flatten(1)
    own = torch.tensor([3, 2, 5, 1, 0, 6, 7, 4])
    mapped = own.argsort()[hand.long().clamp_min(0)].masked_fill(hand < 0, -1)
    perm = model({**obs, "hand_to_deck": mapped, "mask": packed, "own_deck": obs["own_deck"][:, own],
                  "own_deck_state": obs["own_deck_state"][:, own]}, with_aux=True)
    torch.testing.assert_close(perm[0], cmd[:, torch.cat((torch.zeros(1, dtype=torch.long), 1 + slots))])
    torch.testing.assert_close(perm[1], pos[:, slots])
    torch.testing.assert_close(perm[2], value)
    assert torch.equal(perm[3], mask[:, slots])
    assert not mask[obs["hand_to_deck"] < 0].any()
    assert torch.isneginf(cmd[:, 1:][obs["hand_to_deck"] < 0]).all()
    for a, b in zip(perm[4], aux, strict=True):
        torch.testing.assert_close(a, b)
    (-cmd[0, 1] - pos[0, 0, 0] + value.square().mean() +
     sum(x.square().mean() for x in aux)).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


def test_slot_loss_does_not_train_placement_weights():
    model = small_model()
    obs = tensors(public(), "cpu")
    cmd, pos, *_ = model(obs)
    cmd[:, 1].masked_fill(~cmd[:, 1].isfinite(), 0).sum().backward()
    assert model.place_slot.weight.grad is None
    assert model.slot_command.weight.grad.abs().any()
    model.zero_grad(set_to_none=True)
    model(obs)[1][0, 0, 0].backward()
    assert model.place_slot.weight.grad.abs().any()


@pytest.mark.gpu
def test_cuda_graph_and_bf16():
    device = torch.device("cuda")
    model = small_model(config("cuda")).to(device).eval()
    data = public()
    uniform = np.random.default_rng(9).uniform(.1, .9, (3, 2)).astype(np.float32)
    with torch.no_grad():
        eager = policy_step(model, tensors(data, device), torch.from_numpy(uniform).to(device))
        actor = Actor(model, device, graphs=True, bf16=True)
        for _ in range(2):
            graph = actor(data, uniform, padded_rows=8)
            for actual, expected in zip(graph, eager, strict=True):
                torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)


@pytest.mark.gpu
@pytest.mark.parametrize("bf16", [False, True])
def test_graph_selected_logs_match_learner_contract(bf16):
    cfg = config("cuda")
    cfg = replace(cfg, train=replace(cfg.train, bf16=bf16, cuda_graph=True),
                  selfplay=replace(cfg.selfplay, prior_mode="game_default", prior_decay_updates=800))
    adapter = Adapter(cfg, "cuda")
    model = small_model(cfg).to(adapter.device).eval()
    data = public()
    data["mask"][2] = 0
    data["ent"][0, 0, :5] = (1, 1, 0, 8500, 14500)
    uniforms = np.array([[.995, .33], [.996, .65], [.999, .8]], np.float32)
    with torch.no_grad():
        model.slot_floor.zero_()
        generator = torch.Generator(device=adapter.device).manual_seed(18)
        for head in (model.slot_command, model.command, model.board_slot, model.value):
            head.weight.normal_(std=.03, generator=generator)
        actor = Actor(model, adapter.device, bf16=bf16)
        actions, logs, values, _ = actor(data, uniforms)
        assert actions[2].tolist() == [0, 0] and logs[2].tolist() == [0, 0]
        obs = tensors(data, adapter.device)
        full = adapter.forward(model, obs, with_command_features=True)
        policy = adapter.forward_policy(model, obs)
        torch.testing.assert_close(full.policy.cmd, policy.cmd, atol=0, rtol=0)
        torch.testing.assert_close(full.policy.heads[0].logits, policy.heads[0].logits, atol=0, rtol=0)
        conditional = policy.conditional_entropies()
        separate = adapter.extra_metrics(policy, obs, actions)
        shared = adapter.extra_metrics(policy, obs, actions, conditional_entropies=conditional)
        assert separate.keys() == shared.keys()
        for name in separate:
            torch.testing.assert_close(separate[name].numerator, shared[name].numerator, atol=0, rtol=0)
            torch.testing.assert_close(separate[name].support, shared[name].support, atol=0, rtol=0)
        assert actions[:2, 0].min() > 0
        torch.testing.assert_close(logs, full.policy.selected(actions)[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(values, full.value.sigmoid(), atol=1e-6, rtol=1e-6)
        missing = torch.from_numpy(data["hand_to_deck"] < 0).to(adapter.device)
        assert not full.command_features[:, 1:][missing].any()
        assert not full.policy.cmd[:, 1:][missing].exp().any()
        compact = adapter.forward(model, tensors({**data, "ent": compact_entities(data["ent"])}, adapter.device))
        tol = .015 if bf16 else 2e-6
        torch.testing.assert_close(logs, compact.policy.selected(actions)[0], atol=tol, rtol=0)
        torch.testing.assert_close(values, compact.value.sigmoid(), atol=tol, rtol=0)


@pytest.mark.native_cr
def test_all_pool_shapes_and_strict_checkpoint_loading(tmp_path):
    base, _ = load_profile("configs/cr_xbow_v4_pfsp")
    base = replace(base, run=replace(base.run, device="cpu"))
    adapters = [Adapter(replace(base, environment=replace(base.environment, deck=deck, pool=pool)), "cpu")
                for deck, pool in POOLS]
    with closing(Trainer(base, tmp_path / "source", adapters[0])) as source:
        policy = source.policy()
        path = tmp_path / "policy.pt"
        save(path, policy)
        first = source.net
        assert sum(p.numel() for p in first.parameters()) == 3_525_342
        for adapter in adapters:
            portable = load_entrant(adapter, str(path))
            assert adapter.model_identity() == adapters[0].model_identity()
            assert {k: v.shape for k, v in portable.state_dict().items()} == {
                k: v.shape for k, v in first.state_dict().items()}
            torch.testing.assert_close(first.card_static, portable.card_static)
            torch.testing.assert_close(first.entity_static, portable.entity_static)
            with closing(adapter.session(1, 30)) as env:
                obs = env.observe().public
                assert obs["own_deck"].shape == obs["enemy_revealed"].shape == (2, 8)
                assert obs["scalars"].shape == (2, 17)
            with closing(Trainer(adapter.config, tmp_path / "target", adapter)) as target:
                target.reset("learner", 1, path)
                for key, value in target.net.named_parameters():
                    torch.testing.assert_close(value, dict(first.named_parameters())[key])
                if adapter is not adapters[0]:
                    with pytest.raises(ValueError, match="run identity"):
                        target.restore(source.state())
        invalid = policy | {"model": {k: v for k, v in policy["model"].items() if k != "word.weight"}}
        with pytest.raises(RuntimeError, match="word.weight"):
            load_entrant(adapters[1], invalid)


@pytest.mark.native_cr
def test_classic6_ordered_strata_and_native_opening():
    cfg = config()
    adapter = Adapter(replace(cfg, environment=replace(cfg.environment, deck="classic6")), "cpu")
    plan = opening_plan(adapter, 36, 4321)
    assert len(set(plan.decks)) == len(set(plan.seeds)) == 36
    assert sum(a == b for a, b in plan.decks) == 6
    training = opening_plan(adapter, 64, 4321)
    assert sorted(training.decks.count(pair) for pair in set(training.decks)) == [1] * 8 + [2] * 28
    larger = opening_plan(adapter, 81, 4321)
    assert set(larger.decks) == set(plan.decks)
    assert max(larger.decks.count(pair) for pair in plan.decks) == 3
    with closing(adapter.session(36, 111, opening=plan)) as a, closing(adapter.session(36, 222, opening=plan)) as b:
        for key in ("deck", "hand_card", "queue", "next_card", "hand_cost", "hand_pending"):
            np.testing.assert_array_equal(a.arena.get(key), b.arena.get(key))
        np.testing.assert_array_equal(a.arena.v.masks, b.arena.v.masks)


@pytest.mark.gpu
@pytest.mark.native_cr
def test_policy_match_across_pools(tmp_path):
    cfg = config("cuda")
    mixed = replace(cfg, environment=replace(cfg.environment, deck="classic6"))
    with closing(Trainer(cfg, tmp_path / "mirror")) as a, closing(Trainer(mixed, tmp_path / "mixed")) as b:
        seed = 731
        result = match(b.adapter, a.policy(), b.policy(), pairs=1, seed=seed)
        decks = {CLASSIC_DECKS[name]: name for name in CLASSIC6}
        (blue_cards, red_cards), = opening_plan(b.adapter, 1, seed).decks
        blue, red = decks[blue_cards], decks[red_cards]
        assert result.games == 2
        expected = {f"{blue}/{red}": 2} if blue == red else {f"{blue}/{red}": 1, f"{red}/{blue}": 1}
        assert {key: sum(row.values()) for key, row in result.matchup_results.items()} == expected


@pytest.mark.native_cr
def test_cli_weights_initialize_across_pools_and_resume_rejects_changed_deal(tmp_path, capsys):
    from crrl.__main__ import main

    cfg, _ = load_profile("configs/cr_xbow_v4_pfsp")
    cfg = replace(cfg, run=replace(cfg.run, device="cpu"))
    path = tmp_path / "xbow.pt"
    with closing(Trainer(cfg, tmp_path / "source")) as source:
        policy = source.policy()
        assert policy["kind"] == "crrl-policy"
        assert verify_policy(policy, source.adapter) == cfg
        legacy_config = cfg.serializable()
        for key in LEGACY_PFSP_FIELDS:
            del legacy_config["selfplay"][key]
        legacy = dict(policy, kind="splab-policy", config=legacy_config)
        assert verify_policy(legacy, source.adapter) == cfg
        with pytest.raises(ValueError, match="Expected a current CRRL policy checkpoint"):
            verify_policy(dict(policy, kind="other-policy"), source.adapter)
        save(path, legacy)
    run_dir = tmp_path / "classic6"
    common = ["run", "--run-dir", str(run_dir), "--device", "cpu", "--updates", "0", "--config"]
    assert main([*common, "configs/cr_classic6_v4_pfsp", "--weights", str(path)]) == 0
    result = load(run_dir / "latest.pt")
    assert result["identity"]["deck"] == "classic6"
    assert result["model_identity"] == policy["model_identity"]
    torch.testing.assert_close(result["model"], policy["model"])
    state_path = run_dir / read_json(run_dir / "state.json")["checkpoint"]
    state = load(state_path)
    legacy_run = read_json(run_dir / "config.json")
    for key in LEGACY_PFSP_FIELDS:
        del legacy_run["selfplay"][key]
    write_json(run_dir / "config.json", legacy_run)
    save(state_path, dict(state, policy=dict(state["policy"], kind=legacy["kind"], config=legacy_run)))
    assert main([*common, "configs/cr_classic6_v4_pfsp", "--resume"]) == 0
    assert read_json(run_dir / "config.json") == legacy_run
    resumed = load(run_dir / "latest.pt")
    assert resumed["kind"] == "crrl-policy"
    assert load(state_path)["policy"]["kind"] == legacy["kind"]
    assert load(path)["kind"] == legacy["kind"]
    torch.testing.assert_close(resumed["model"], result["model"])
    with pytest.raises(SystemExit) as error:
        main([*common, "configs/cr_xbow_v4_pfsp", "--resume"])
    assert error.value.code == 1 and "configuration differs" in capsys.readouterr().err


@pytest.mark.native_cr
def test_full_resume_keeps_deployed_slot_floor(tmp_path):
    cfg = config()
    cfg = replace(cfg, selfplay=replace(cfg.selfplay, prior_mode="game_default", prior_decay_updates=800))
    with closing(Trainer(cfg, tmp_path)) as trainer:
        trainer.update = 800
        trainer.adapter.prepare_update(trainer.net, trainer.update - 1)
        trainer.adapter.prepare_update(trainer.ema, trainer.update)
        state = trainer.state()
        assert state["policy"]["model"]["slot_floor"].item() == 0
        assert state["network"]["slot_floor"].item() > 0
        trainer.restore(state)
        torch.testing.assert_close(trainer.policy()["model"], state["policy"]["model"], atol=0, rtol=0)
        torch.testing.assert_close(trainer.net.state_dict(), state["network"], atol=0, rtol=0)
