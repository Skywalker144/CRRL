import shlex
import subprocess
import sys
from unittest.mock import Mock

import pytest

from crrl import ROOT
from crrl.config import Config, SelfPlay, Train
from crrl.experiment import arm_launch, experiment_plan, run_experiment
from crrl.profiles import GROUPS, builtin_profiles, default_output, load_profile, read_sections
from crrl.provenance import read_json
from crrl.run import launch_plan


def test_every_builtin_profile():
    profiles = builtin_profiles()
    assert profiles
    for profile in profiles:
        cfg, output = load_profile(profile)
        assert Config.from_dict(cfg.serializable()) == cfg
        if cfg.selfplay.magnet_mode.startswith("emagnet_"):
            assert cfg.selfplay.magnet_ema_interval == "update"
            assert cfg.selfplay.magnet_tau == SelfPlay().magnet_tau
        assert cfg.train.policy_ema_interval == "update"
        assert cfg.train.policy_ema == Train().policy_ema
        assert output is None
        assert default_output(profile) == ROOT / "data" / profile.relative_to(ROOT / "configs")
        assert launch_plan(profile, updates=1)[2] == 1


@pytest.mark.parametrize("overrides", [
    {"pfsp_adaptive": True},
    {"pfsp_forget_rate": 0.01},
    {"league_mode": "pfsp", "historical_ratio_min": 0.6, "historical_ratio_max": 0.4},
    {"league_mode": "pfsp", "pfsp_adaptive": True, "historical_ratio_min": 0.3},
    {"league_mode": "pfsp", "pfsp_target_score": 1},
    {"league_mode": "pfsp", "pfsp_adaptive_gain": -1},
    {"league_mode": "pfsp", "pfsp_forget_rate": 1},
])
def test_invalid_pfsp_controls(overrides):
    cfg, _ = load_profile("configs/checks/cr_smoke")
    raw = cfg.serializable()
    raw["selfplay"].update(overrides)
    with pytest.raises(ValueError):
        Config.from_dict(raw)


def test_config_rejects_unknown_and_missing_required_selfplay_fields():
    cfg, _ = load_profile("configs/checks/cr_smoke")
    raw = cfg.serializable()
    del raw["selfplay"]["pfsp_adaptive"]
    assert Config.from_dict(raw) == cfg
    raw["selfplay"]["pfsp_adaptiv"] = True
    with pytest.raises(ValueError, match="Invalid fields in selfplay"):
        Config.from_dict(raw)
    del raw["selfplay"]["pfsp_adaptiv"]
    del raw["selfplay"]["league_mode"]
    with pytest.raises(ValueError, match="Invalid fields in selfplay"):
        Config.from_dict(raw)


def test_include_order_local_and_display_groups(tmp_path):
    part = tmp_path / "part.cfg"
    part.write_text("[train]\nsteps = 2\n")
    part.with_suffix(".cfg.local").write_text("[optimizer]\nsteps = 3\n")
    profile = tmp_path / "train.cfg"
    profile.write_text("[train]\nsteps = 1\n@include = part.cfg # later include\n")
    schema = {"train": {"steps": int}}
    alias = {"optimizer": "train"}
    values, origins = read_sections(profile, schema, alias)
    assert values["train"]["steps"] == 3
    assert origins["train", "steps"] == part.with_suffix(".cfg.local")
    profile.with_suffix(".cfg.local").write_text("[train]\nsteps = 4\n")
    assert read_sections(profile, schema, alias)[0]["train"]["steps"] == 4


@pytest.mark.parametrize("contents, message", [
    ("[train]\nsteps=1\n[optimizer]\nsteps=2\n", "duplicate key"),
    ("[trainer]\nsteps=1\n", "unknown section"),
    ("[train]\nstep=1\n", "unknown key"),
    ("@include train.cfg\n", "include cycle"),
])
def test_bad_profiles(tmp_path, contents, message):
    profile = tmp_path / "train.cfg"
    profile.write_text(contents)
    with pytest.raises(ValueError, match=message):
        read_sections(profile, {"train": {"steps": int}}, {"optimizer": "train"})


def test_external_output(tmp_path):
    with pytest.raises(ValueError, match="explicit output"):
        default_output(tmp_path)
    for name in ("env", "net", "selfplay", "train", "run"):
        (tmp_path / f"{name}.cfg").write_text(f"@include {ROOT}/configs/baseline_ppo/{name}.cfg\n")
    fragment = tmp_path / "shared" / "location.cfg"
    fragment.parent.mkdir()
    fragment.write_text("[run]\nrun_dir = results\n")
    (tmp_path / "run.cfg.local").write_text("@include shared/location.cfg\n")
    assert launch_plan(tmp_path)[1] == fragment.parent / "results"


def test_autoexp_plan():
    plan = experiment_plan("configs/autoexp_example")
    assert len(plan["arms"]) == 2 and len(plan["groups"]) == 1
    assert plan["evaluation"]["final_cross"]
    assert len({arm["run_dir"] for arm in plan["arms"]}) == 2
    assert {arm["config"]["selfplay"]["surrogate"] for arm in plan["arms"]} == {"ppo", "ripo"}






def test_algorithm_fragments_compose(tmp_path):
    directory = ROOT / "configs"
    for fragment in (directory / "algorithms").glob("*.cfg"):
        section = next(line.strip()[1:-1] for line in fragment.read_text().splitlines()
                       if line.startswith("["))
        target = "train" if section in ("train", *GROUPS["train"]) else "selfplay"
        for name in ("env", "net", "selfplay", "train", "run"):
            include = f"@include {fragment}\n" if name == target else ""
            (tmp_path / f"{name}.cfg").write_text(f"@include {directory}/games/cr/{name}.cfg\n{include}")
        assert load_profile(tmp_path)[0].network.arch == "battlenet_v4"


def test_remote_gpu_slots(tmp_path, monkeypatch):
    profile = tmp_path / "exp.cfg"
    profile.write_text(f"[experiment]\ngpus = 0, ssh://sky-5090:GPU-ab12\nupdates=2\n"
                       f"[arms]\ntrain={ROOT}/configs/cr_xbow_v4_pfsp\n")
    plan = experiment_plan(profile, tmp_path / "work dir")
    local, remote = plan["slots"]
    args = ["run", "--config", plan["arms"][0]["profile"],
            "--run-dir", plan["arms"][0]["run_dir"], "--updates", "2", "--resume"]
    command, env, stdin = arm_launch(local, args, plan["work_dir"])
    assert command == [sys.executable, "-m", "crrl", *args] and env["CUDA_VISIBLE_DEVICES"] == "0" and stdin is None
    command, _, stdin = arm_launch(remote, args, plan["work_dir"])
    assert stdin == subprocess.PIPE and command[0] == "ssh" and command[-2] == "sky-5090"
    guard, launch = command[-1].split("}; ", 1)
    assert shlex.split(guard)[:3] == ["test", "-r", str(tmp_path / "work dir" / "plan.json")]
    assert shlex.split(launch) == ["cd", str(ROOT), "&&", "exec", "env",
                                        "CUDA_VISIBLE_DEVICES=GPU-ab12", "bash", "scripts/run.sh", *args]
    for invalid in ("ssh://-options:0", "ssh://host:0;id", "ssh://host:", "ssh://host:cuda:0"):
        with pytest.raises(ValueError, match="GPU slot"):
            arm_launch(invalid, args, plan["work_dir"])

    # Exercise coordinator launch, remote exit, publication check and status.
    plan["slots"] = [remote]
    child = Mock(stdin=Mock())
    child.pid = 123
    child.poll.return_value = 0
    launch = Mock(return_value=child)
    published = Mock(side_effect=[False, True])
    monkeypatch.setattr("crrl.experiment.subprocess.Popen", launch)
    monkeypatch.setattr("crrl.experiment.arm_state", published)
    monkeypatch.setattr("crrl.experiment.initialize", lambda plan: {})
    run_experiment(plan)
    actual, = launch.call_args.args
    assert actual[-2] == "sky-5090" and "--resume" in shlex.split(actual[-1])
    status = read_json(tmp_path / "work dir" / "status.json")["arms"]["train"]
    assert status["gpu"] == remote and status["status"] == "complete"


@pytest.mark.parametrize("deck,pairs", [("classic6", 36), ("xbow", 32)])
def test_launch_profiles(deck, pairs, tmp_path):
    profile = ROOT / f"configs/cr_{deck}_v4_pfsp"
    cfg, _ = load_profile(profile)
    assert cfg.environment.deck == deck
    for name in ("env", "net", "selfplay", "train", "run"):
        (tmp_path / f"{name}.cfg").write_text(f"@include {profile}/{name}.cfg\n")
    workers = cfg.environment.threads + 1
    (tmp_path / "env.cfg.local").write_text(f"[environment]\nthreads = {workers}\n")
    moved = load_profile(tmp_path)[0].serializable()
    expected = cfg.serializable()
    expected["environment"]["threads"] = workers
    assert moved == expected
    assert (cfg.network.width, cfg.network.layers, cfg.network.heads) == (256, 4, 8)
    assert cfg.selfplay.league_mode == "pfsp"
    assert (cfg.run.snapshot_every, cfg.run.eval_every, cfg.run.eval_pairs) == (50, 50, pairs)
    assert cfg.run.auto_plot and cfg.run.updates is cfg.run.max_hours is None
    assert (cfg.train.cap_wait_cost_per_second, cfg.train.cap_wait_grace_seconds) == (0.0004, 1)
