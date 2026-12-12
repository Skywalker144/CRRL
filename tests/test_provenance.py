import hashlib
import io
from dataclasses import replace

import pytest

from crrl.provenance import (digest_stream, read_json, reconcile_metrics, snapshot_source,
                             verify_digest, write_json)


def test_full_digest_and_legacy_receipt(tmp_path):
    prefix = b"x" * 2**20
    for payload in (b"", prefix, prefix + b"suffix"):
        assert digest_stream(io.BytesIO(payload)) == hashlib.sha256(payload).hexdigest()
    path = tmp_path / "initial.pt"
    path.write_bytes(prefix + b"other")
    with pytest.raises(ValueError, match="legacy first-MiB"):
        verify_digest(path, hashlib.sha256(prefix).hexdigest())
    with pytest.raises(ValueError, match="changed"):
        verify_digest(path, hashlib.sha256(prefix + b"suffix").hexdigest())


def test_legacy_receipt_blocks_incomplete_run_and_experiment(tmp_path):
    from crrl.config import Config, Environment, Network, Run, SelfPlay, Train
    from crrl.experiment import initialize
    from crrl.run import run

    cfg = Config(Environment(), Network(), SelfPlay(), Train(), Run(device="cpu"))
    group = dict(signature=cfg.signature(), name="first", seed=cfg.run.seed)
    plan = dict(groups=[group], work_dir=str(tmp_path), arms=[dict(group="first", config=cfg.serializable())])
    source = tmp_path / "initialization" / "first.pt"
    source.parent.mkdir()
    prefix = b"x" * 2**20
    source.write_bytes(prefix + b"tail")
    receipt = source.with_suffix(".json")
    old = hashlib.sha256(prefix).hexdigest()
    write_json(receipt, dict(group, sha256=old))
    write_json(tmp_path / "config.json", cfg.serializable())
    write_json(tmp_path / "initialization.json", dict(weights=str(source), sha256=old))
    with pytest.raises(ValueError, match="legacy first-MiB"):
        initialize(plan)
    with pytest.raises(ValueError, match="legacy first-MiB"):
        run(cfg, tmp_path, 1, None, resume=True)
    assert read_json(receipt)["sha256"] == read_json(tmp_path / "initialization.json")["sha256"] == old
    assert not (tmp_path / "state.json").exists()


@pytest.mark.native_cr
@pytest.mark.parametrize("interrupted_before", ["source.json", "config.json"])
def test_initialization_resumes_without_overwriting_source(tmp_path, monkeypatch, interrupted_before):
    from crrl import provenance, run as runner
    from crrl.config import Config, Environment, Network, Run, SelfPlay, Train

    root = tmp_path / "repo"
    root.mkdir()
    (root / "file.py").write_text("original")
    output = tmp_path / "run"
    cfg = Config(Environment(), Network(), SelfPlay(), Train(), Run(device="cpu"))
    monkeypatch.setattr(runner, "ROOT", root)

    def interrupt(path, value):
        if path.name == interrupted_before:
            raise InterruptedError(path.name)
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(provenance if interrupted_before == "source.json" else runner, "write_json", interrupt)
        with pytest.raises(InterruptedError, match=interrupted_before):
            runner.run(cfg, output, 0, None)

    originals = {name: (output / name).read_bytes()
                 for name in ("initialization.json", "source.tar.gz", "source.json")
                 if (output / name).is_file()}
    assert {"initialization.json", "source.tar.gz"} <= originals.keys()
    assert not (output / "config.json").exists()
    (root / "file.py").write_text("changed")
    incompatible = replace(cfg, run=replace(cfg.run, seed=cfg.run.seed + 1))
    with pytest.raises(ValueError, match="same configuration"):
        runner.run(incompatible, output, 0, None, resume=True)
    assert runner.run(cfg, output, 0, None, resume=True) == 0
    assert all((output / name).read_bytes() == data for name, data in originals.items())
    assert read_json(output / "source.json")["archive_sha256"] == hashlib.sha256(originals["source.tar.gz"]).hexdigest()
    assert read_json(output / "state.json")["update"] == 0


@pytest.mark.parametrize("tail", [b'{"update":', b'{"update":3,"text":"\xe5', b'{"update":3,"a":1e-',
                                  b'{"update":3,"text":"\\u53', b'{"update":3,"done":fal'])
def test_recover_metric_tail(tmp_path, tail):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{"update":1}\n' + tail)
    with pytest.warns(UserWarning, match="truncated"):
        reconcile_metrics(path, 2, {"update": 2})
    assert path.read_bytes() == b'{"update": 1}\n{"update": 2}\n'
    with pytest.warns(UserWarning, match="missing updates 3..4"):
        reconcile_metrics(path, 5, {"update": 5})


@pytest.mark.parametrize("tail", [b'{"update":\n', b'{}\n', b'bad', b'{bad\xe5', b'{"update":2}\n',
                                  b'{"update":1}', b'bad\n{"update":3}', b'{"update":4,"x":NaN}'])
def test_corrupt_metrics_preserved_even_past_commit(tmp_path, tail):
    path = tmp_path / "metrics.jsonl"
    original = b'{"update":1}\n{"update":2}\n' + tail
    path.write_bytes(original)
    with pytest.raises(ValueError):
        reconcile_metrics(path, 1, {"update": 1})
    assert path.read_bytes() == original


def test_resume_archives_are_immutable_and_shared(tmp_path):
    output = tmp_path / "run"
    source = tmp_path / "file.py"
    source.write_text("a")
    snapshot_source(output, tmp_path, "cpu")
    original = {p: p.read_bytes() for p in output.iterdir()}
    for content in ("a", "b", "b"):
        source.write_text(content)
        snapshot_source(output, tmp_path, "cpu", resume={"restored_update": 1})
    assert all(p.read_bytes() == data for p, data in original.items())
    records = [read_json(p) for p in (output / "resumes").glob("*.json")]
    assert len(records) == 3
    assert sum(r["archive"] == "source.tar.gz" for r in records) == 1
    assert len(list((output / "sources").glob("*.tar.gz"))) == 1
