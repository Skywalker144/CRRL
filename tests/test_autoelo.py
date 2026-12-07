import json

import pytest

from splab.autoelo import load_evaluation, selection


def test_elapsed_cross_links_and_missing_times(tmp_path):
    plan = {"arms": []}
    for name, snapshots in (("slow", [(0, None), (4, 10), (8, 20), (9, None), (12, 30)]),
                            ("fast", [(0, None), (8, 9), (16, 21), (24, 29)])):
        run = tmp_path / name
        folder = run / "checkpoints"
        folder.mkdir(parents=True)
        for update, _ in snapshots:
            (folder / f"update-{update:08d}.pt").touch()
        (run / "metrics.jsonl").write_text("".join(
            json.dumps(dict(update=n, elapsed=t)) + "\n" for n, t in snapshots
        ))
        plan["arms"].append(dict(name=name, run_dir=run))

    cfg = tmp_path / "eval.cfg"
    cfg.write_text("[evaluation]\nmatch_by = elapsed\n")
    settings = load_evaluation(cfg)
    _, links, finals = selection(plan, settings)
    assert finals == ["slow@12", "fast@24"]
    assert {pair for pair in links if pair[0].startswith("fast") and pair[1].startswith("slow")} == {
        ("fast@0", "slow@0"), ("fast@8", "slow@4"), ("fast@16", "slow@8"),
        ("fast@8", "slow@9"), ("fast@24", "slow@12"),
    }
    assert ("slow@8", "slow@9") in links

    cfg.write_text("[evaluation]\n")
    _, update_links, _ = selection(plan, load_evaluation(cfg))
    assert ("fast@8", "slow@8") in update_links
    assert ("fast@16", "slow@8") not in update_links
    cfg.write_text("[evaluation]\nmatch_by = invalid\n")
    with pytest.raises(ValueError, match="Invalid evaluation settings"):
        load_evaluation(cfg)
