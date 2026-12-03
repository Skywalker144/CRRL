import shlex
import subprocess
import sys
from unittest.mock import Mock

import pytest

from splab import ROOT
from splab.config import Config, SelfPlay, Train
from splab.experiment import arm_launch, experiment_plan, run_experiment
from splab.profiles import GROUPS, builtin_profiles, default_output, load_profile, read_sections
from splab.provenance import read_json
from splab.run import launch_plan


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


@pytest.mark.parametrize("game", ["lol", "cr", "lol_toplane"])
def test_import_isolation(game):
    # A finder observes attempted imports, including ones suppressed by callers.
    script = """
import importlib.abc
import importlib.util
import sys
from types import ModuleType
from splab.config import CHAMPIONS
from splab.games import GAMES, get_adapter
from splab.profiles import load_profile

game = sys.argv[1]
opposite = tuple('splab.games.' + name for name in GAMES if name != game)
if game != 'cr':
    opposite += ('jpype', 'crforge_env')
class Barrier(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == item or fullname.startswith(item + '.') for item in opposite):
            raise AssertionError(f'{game} attempted to import {fullname}')

sys.meta_path.insert(0, Barrier())
config, _ = load_profile(f'configs/checks/{game}_smoke')
if game == 'lol':
    name = 'splab.games.lol._arena'
    if importlib.util.find_spec(name) is None:
        # Supply only the native metadata needed for importing Python modules.
        # The shim has no simulator methods and cannot run a duel or a rollout.
        native = ModuleType(name)
        native.CHAMPIONS = CHAMPIONS
        native.Batch = native.Duel = object
        native.NUM_CMDS, native.NUM_DIRS, native.NUM_DISTS = 11, 32, 5
        native.MAX_ENTITIES, native.AATROX_ENTITY_LIMIT = 16, 8
        native.ENTITY_KINDS, native.NUM_ENTITY_KINDS = ('empty',), 1
        native.OBS_FIELDS = dict.fromkeys((
            'global_feat', 'global_cats', 'fighter_feat', 'fighter_cats', 'entity_feat',
            'entity_cats', 'privileged_feat', 'belief_target', 'belief_cast'
        ), ())
        native.METRIC_NAMES = native.SEAT_METRIC_NAMES = ()
        sys.modules[name] = native
    get_adapter(game)(config, 'cpu')
elif game == 'lol_toplane':
    assert get_adapter(game)(config, 'cpu').identity()['game'] == game
else:
    adapter = get_adapter(game)
    assert not any(x.startswith(('jpype', 'crforge_env')) for x in sys.modules)
    import os
    os.environ['CRFORGE_INSTALL'] = '/nonexistent/splab-crforge'
    try:
        adapter(config, 'cpu')
    except RuntimeError as error:
        assert 'CRFORGE_INSTALL' in str(error)
    else:
        raise AssertionError('invalid runtime path accepted')
assert not (set(opposite) & set(sys.modules))
"""
    subprocess.run([sys.executable, "-c", script, game], cwd=ROOT, check=True)


@pytest.mark.parametrize("game", ["lol", "cr"])
def test_algorithm_fragments_compose(game, tmp_path):
    directory = ROOT / "configs"
    for fragment in (directory / "algorithms").glob("*.cfg"):
        section = next(line.strip()[1:-1] for line in fragment.read_text().splitlines()
                       if line.startswith("["))
        target = "train" if section in ("train", *GROUPS["train"]) else "selfplay"
        for name in ("env", "net", "selfplay", "train", "run"):
            include = f"@include {fragment}\n" if name == target else ""
            (tmp_path / f"{name}.cfg").write_text(f"@include {directory}/games/{game}/{name}.cfg\n{include}")
        if section == "search" and game == "cr":
            with pytest.raises(ValueError, match="requires a LoL duel"):
                load_profile(tmp_path)
        else:
            assert load_profile(tmp_path)[0].game == game


def test_remote_gpu_slots(tmp_path, monkeypatch):
    profile = tmp_path / "exp.cfg"
    profile.write_text(f"[experiment]\ngpus = 0, ssh://sky-5090:GPU-ab12\nupdates=2\n"
                       f"[arms]\ntrain={ROOT}/configs/lol_aatrox_search\n")
    plan = experiment_plan(profile, tmp_path / "work dir")
    local, remote = plan["slots"]
    args = ["run", "--config", plan["arms"][0]["profile"],
            "--run-dir", plan["arms"][0]["run_dir"], "--updates", "2", "--resume"]
    command, env, stdin = arm_launch(local, args, plan["work_dir"])
    assert command == [sys.executable, "-m", "splab", *args] and env["CUDA_VISIBLE_DEVICES"] == "0" and stdin is None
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
    monkeypatch.setattr("splab.experiment.subprocess.Popen", launch)
    monkeypatch.setattr("splab.experiment.arm_state", published)
    monkeypatch.setattr("splab.experiment.initialize", lambda plan: {})
    run_experiment(plan)
    actual, = launch.call_args.args
    assert actual[-2] == "sky-5090" and "--resume" in shlex.split(actual[-1])
    status = read_json(tmp_path / "work dir" / "status.json")["arms"]["train"]
    assert status["gpu"] == remote and status["status"] == "complete"
