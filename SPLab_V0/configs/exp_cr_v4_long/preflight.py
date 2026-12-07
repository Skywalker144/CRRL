"""Verify the completed baseline copies and reused AutoElo matches before launch."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from splab import ROOT, evaluation
from splab.autoelo import selection
from splab.config import Config
from splab.experiment import arm_state, experiment_plan
from splab.provenance import digest, load, read_json


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def missing_cache(*args, **kwargs):
    raise SystemExit("Missing AutoElo cache entry for the copied baseline checkpoints")


def main():
    source = experiment_plan(ROOT / "configs/exp_cr_v3_long")
    plan = experiment_plan(Path(__file__).resolve().parent)
    output = Path(plan["work_dir"])
    cache = output / "autoelo" / "cache"
    source_cache = Path(source["work_dir"]) / "autoelo" / "cache"
    originals = {arm["name"]: arm for arm in source["arms"]}
    complete, pending = [], []
    for arm in plan["arms"]:
        root = Path(arm["run_dir"])
        require(root == root.resolve(), f"Arm path resolves through a symlink: {root}")
        if arm_state(arm, plan):
            complete.append(arm)
        else:
            pending.append(arm["name"])
        if arm["name"] in originals:
            original = Path(originals[arm["name"]]["run_dir"])
            for path in original.rglob("*"):
                copy = root / path.relative_to(original)
                require(copy.exists() and not copy.is_symlink() and not path.samefile(copy),
                        f"Expected independent arm copy: {copy}")
            state = read_json(root / "state.json")
            for filename in ("config.json", "state.json", "publication.json", "metrics.jsonl", state["checkpoint"]):
                require(digest(root / filename) == digest(original / filename), f"Copy differs: {root / filename}")

    expected_pending = ["arm3_battlenet_v4", "arm4_battlenet_v4_1m"]
    require({arm["name"] for arm in complete} == originals.keys() and pending == expected_pending,
            f"Expected {expected_pending} pending, got {pending}")
    settings = plan["evaluation"]
    require({k: v for k, v in settings.items() if k != "config"}
            == {k: v for k, v in source["evaluation"].items() if k != "config"}, "Evaluation settings differ")
    entries, pairs, _ = selection({**plan, "arms": complete}, settings)
    old_entries, old_pairs, _ = selection(source, source["evaluation"])
    require(pairs == old_pairs and len(pairs) == 31, "Expected the 31 baseline comparisons")
    for key, entry in entries.items():
        old = old_entries[key]
        require(entry["elapsed"] is not None and entry["elapsed"] == old["elapsed"], f"Elapsed time differs: {key}")
        require(digest(Path(entry["path"])) == digest(Path(old["path"])), f"Checkpoint differs: {key}")
    for path in source_cache.glob("*.json"):
        copy = cache / path.name
        require(copy.is_file() and not copy.is_symlink() and not path.samefile(copy)
                and copy.read_bytes() == path.read_bytes(), f"Expected independent cache copy: {copy}")

    # Run the production cache lookup without starting the simulator on a cache miss.
    config = Config.from_dict(complete[0]["config"])
    identity = load(Path(next(iter(entries.values()))["path"]))["identity"]
    adapter = SimpleNamespace(config=config, device=config.run.device, identity=lambda: identity)
    with patch.object(evaluation, "load_entrant", side_effect=missing_cache):
        for left, right in pairs:
            result = evaluation.match(adapter, entries[left]["path"], entries[right]["path"], cache=cache,
                                      pairs=settings["pairs"], seed=settings["seed"],
                                      temperature=settings["temperature"])
            require(result.games == 2 * settings["pairs"], f"Unexpected cached game count: {left}, {right}")
    print(json.dumps({"output": str(output), "complete": [arm["name"] for arm in complete],
                      "pending": pending, "cache_hits": len(pairs), "cache_total": len(pairs)}, indent=2))


if __name__ == "__main__":
    main()
