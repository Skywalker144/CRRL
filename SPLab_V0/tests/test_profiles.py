import subprocess
import sys

import pytest

from splab import ROOT
from splab.config import Config
from splab.experiment import experiment_plan
from splab.profiles import builtin_profiles, default_output, load_profile, read_sections
from splab.run import launch_plan


def test_every_builtin_profile():
    profiles = builtin_profiles()
    assert len(profiles) == 13
    for profile in profiles:
        cfg, output = load_profile(profile)
        assert Config.from_dict(cfg.serializable()) == cfg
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


@pytest.mark.parametrize("game", ["lol", "cr"])
def test_import_isolation(game):
    # A finder observes attempted imports, including ones suppressed by callers.
    script = """
import importlib.abc
import importlib.util
import sys
from types import ModuleType
from splab.config import CHAMPIONS
from splab.games import get_adapter
from splab.profiles import load_profile

game = sys.argv[1]
opposite = ('jpype', 'crforge_env', 'splab.games.cr') if game == 'lol' else ('splab.games.lol',)
class Barrier(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.rsplit('.', 1)[-1] == '_arena' and game == 'cr' or any(
                fullname == item or fullname.startswith(item + '.') for item in opposite):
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
    for name in ("env", "net", "train", "run"):
        (tmp_path / f"{name}.cfg").write_text(f"@include {directory}/games/{game}/{name}.cfg\n")
    for fragment in (directory / "algorithms").glob("*.cfg"):
        (tmp_path / "selfplay.cfg").write_text(
            f"@include {directory}/games/{game}/selfplay.cfg\n@include {fragment}\n"
        )
        config, _ = load_profile(tmp_path)
        assert config.game == game
