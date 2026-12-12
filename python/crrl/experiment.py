"""EtaZero-style multi-arm planning, shared initialization and GPU slots."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
import os
import re
import signal
import shlex
import subprocess
import sys
import time

from . import ROOT
from .config import Config, validate_budget
from .profiles import default_output, load_profile, profile_path, read_sections
from .provenance import digest, lease, read_json, save, verify_digest, write_json
from .run import complete, saved_state

SCHEMA = {
    "experiment": {"updates": int, "max_hours": float, "shared_init": bool, "gpus": tuple[str, ...]},
    "arms": None,
    "evaluation": {"config": str, "enabled": bool},
}


CUDA_SLOT = r"(?:[0-9]+|(?:GPU|MIG)-[A-Za-z0-9-]+)"
SLOT = re.compile(rf"(?:ssh://(?P<host>[A-Za-z0-9][A-Za-z0-9.-]*):)?(?P<gpu>{CUDA_SLOT})")


def arm_launch(slot, args, work_dir):
    command = [sys.executable, "-m", "crrl", *args]
    env = os.environ.copy()
    if slot is None:
        return command, env, None
    match = SLOT.fullmatch(slot)
    if match is None:
        raise ValueError(f"Invalid GPU slot {slot!r}")
    host, gpu = match.groups()
    if host is None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
        return command, env, None
    # Both hosts see the same profiles, weights and leased run directory.
    # A remote PTY delivers Ctrl-C to the training process for graceful commits.
    args = ["env", f"CUDA_VISIBLE_DEVICES={gpu}", "bash", "scripts/run.sh", *args]
    manifest = shlex.quote(str(Path(work_dir) / "plan.json"))
    check = f"test -r {manifest} || {{ echo 'Mount the coordinator experiment directory on this host' >&2; exit 1; }}"
    remote = f"{check}; cd {shlex.quote(str(ROOT))} && exec {shlex.join(args)}"
    return ["ssh", "-tt", "-o", "BatchMode=yes", "-e", "none", "--", host, remote], env, subprocess.PIPE


def experiment_plan(profile, work_dir=None):
    path = profile_path(profile, "exp.cfg")
    sections, origins = read_sections(path, SCHEMA)
    opts, evaluations = sections["experiment"], sections["evaluation"]
    updates, hours = opts.get("updates"), opts.get("max_hours")
    validate_budget(updates, hours)
    if updates is None and hours is None:
        raise ValueError("Experiment requires updates or max_hours")
    gpus = opts.get("gpus")
    if gpus is not None and (not gpus or len(set(gpus)) != len(gpus) or
                             any(not SLOT.fullmatch(slot) for slot in gpus)):
        raise ValueError("gpus must list distinct CUDA indices, UUIDs or ssh://host:gpu slots")
    output = Path(work_dir).resolve() if work_dir else default_output(path, "exp.cfg")
    selected = sections["arms"]
    if not selected:
        selected = {p.name: str(p) for p in sorted(path.parent.iterdir()) if (p / "run.cfg").is_file()}
    if not selected:
        raise ValueError("Experiment needs at least one arm")
    arms = []
    shared = opts.get("shared_init", True)
    signatures = {}
    for name, raw in sorted(selected.items()):
        if not re.fullmatch(r"[\w][\w.-]*", name):
            raise ValueError(f"Invalid experiment arm name: {name}")
        folder = (origins.get(("arms", name), path).parent / raw).resolve()
        config, _ = load_profile(folder)
        if gpus and config.run.device != "cuda":
            raise ValueError(f"{name} must select run.device=cuda when GPU slots are assigned")
        for group in signatures.values():
            if group["signature"] == config.signature():
                break
        else:
            group = dict(signature=config.signature(), seed=config.run.seed, name=f"group-{len(signatures):03d}")
            signatures[group["name"]] = group
        if shared and config.run.seed != group["seed"]:
            raise ValueError("Shared initialization requires the same run.seed within each network signature")
        arms.append(dict(name=name, profile=str(folder), config=config.serializable(),
                         run_dir=str(output / "runs" / name), group=group["name"]))
    evaluation = None
    if evaluations and evaluations.get("enabled", True):
        from .autoelo import load_evaluation
        if "config" not in evaluations:
            raise ValueError("Experiment evaluation requires config")
        eval_path = (origins["evaluation", "config"].parent / evaluations["config"]).resolve()
        evaluation = load_evaluation(eval_path)
        environments = [arm["config"]["environment"] for arm in arms]
        match_fields = ("deck", "pool")
        if len({tuple(str(env.get(key)) for key in match_fields) for env in environments}) != 1:
            raise ValueError("Automatic Elo needs compatible game and rules across all arms")
    return dict(profile=str(path), work_dir=str(output), arms=arms, slots=list(gpus or (None,)),
                updates=updates, max_hours=hours, shared_init=shared,
                groups=list(signatures.values()) if shared else [], evaluation=evaluation)


def arm_state(arm, plan):
    output = Path(arm["run_dir"])
    state = saved_state(output, Config.from_dict(arm["config"]))
    if state is None or not complete(state, plan["updates"], plan["max_hours"]):
        return False
    publication = output / "publication.json"
    return (publication.is_file() and read_json(publication)["update"] == state["update"]
            and (output / "checkpoints" / f"update-{state['update']:08d}.pt").is_file())


def initialize(plan):
    from .core.trainer import Trainer, verify_policy
    from .provenance import load

    output = Path(plan["work_dir"])
    initializations = {}
    for group in plan["groups"]:
        arm = next(a for a in plan["arms"] if a["group"] == group["name"])
        source = output / "initialization" / (group["name"] + ".pt")
        receipt = source.with_suffix(".json")
        if source.is_file() and receipt.is_file():
            recorded = read_json(receipt)
            if {k: v for k, v in recorded.items() if k != "sha256"} != group:
                raise ValueError(f"Shared initialization differs from committed receipt {receipt}")
            verify_digest(source, recorded["sha256"])
        else:
            config = Config.from_dict(arm["config"])
            config = replace(config, run=replace(config.run, device="cpu"))
            with closing(Trainer(config, output / "initialization")) as trainer:
                if source.is_file():
                    verify_policy(load(source), trainer.adapter, initialization=True)
                else:
                    save(source, trainer.policy())
            write_json(receipt, {**group, "sha256": digest(source)})
        initializations[group["name"]] = source
    return initializations


def run_experiment(plan):
    output = Path(plan["work_dir"])
    with lease(output / ".lock") as fd:
        manifest = output / "plan.json"
        if manifest.is_file():
            recorded = read_json(manifest)
            for arm in recorded["arms"]:
                arm["config"] = Config.from_dict(arm["config"]).serializable()
            if recorded != plan:
                raise ValueError(f"Experiment plan differs from {manifest}")
        else:
            write_json(manifest, plan)
        queue = [arm for arm in plan["arms"] if not arm_state(arm, plan)]
        status = {a["name"]: {"status": "pending" if a in queue else "complete"} for a in plan["arms"]}
        running = {}
        stopping = False

        def stop(*_):
            nonlocal stopping
            stopping = True

        def write_status():
            write_json(output / "status.json", dict(arms=status, stopping=stopping))

        handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        write_status()
        try:
            initial = initialize(plan) if queue else {}
            while (queue or running) and not stopping:
                for slot, (arm, process, log) in list(running.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    log.close()
                    if process.stdin:
                        process.stdin.close()
                    del running[slot]
                    success = code == 0 and arm_state(arm, plan)
                    status[arm["name"]].update(status="complete" if success else "failed", returncode=code)
                    write_status()
                    if not success:
                        raise RuntimeError(f"Arm {arm['name']} exited before committing its budget. See {log.name}")
                for slot, gpu in enumerate(plan["slots"]):
                    if not queue or stopping:
                        break
                    if slot in running:
                        continue
                    arm = queue.pop(0)
                    command = ["run", "--config", arm["profile"],
                               "--run-dir", arm["run_dir"], "--resume"]
                    for key in ("updates", "max_hours"):
                        if plan[key] is not None:
                            command += ["--" + key.replace("_", "-"), str(plan[key])]
                    if arm["group"] in initial and not (Path(arm["run_dir"]) / "config.json").is_file():
                        command += ["--weights", str(initial[arm["group"]])]
                    if plan["updates"] is None:
                        command += ["--time-only"]
                    if plan["max_hours"] is None:
                        command += ["--updates-only"]
                    command, env, stdin = arm_launch(gpu, command, output)
                    logfile = output / "logs" / (arm["name"] + ".log")
                    logfile.parent.mkdir(exist_ok=True)
                    log = logfile.open("a")
                    try:
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=stdin, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(fd,))
                    except BaseException:
                        log.close()
                        raise
                    running[slot] = (arm, process, log)
                    status[arm["name"]].update(status="running", gpu=gpu, pid=process.pid, log=str(logfile))
                    write_status()
                if running:
                    time.sleep(0.25)
        finally:
            for _, process, _ in running.values():
                try:
                    if process.stdin:
                        process.stdin.write(b"\x03")
                        process.stdin.close()
                    else:
                        os.killpg(process.pid, signal.SIGINT)
                except (BrokenPipeError, ProcessLookupError):
                    pass
            for arm, process, log in running.values():
                code = process.wait()
                log.close()
                success = arm_state(arm, plan)
                status[arm["name"]].update(status="complete" if success else "interrupted", returncode=code)
            write_status()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        if not stopping and plan["evaluation"]:
            from .autoelo import run_autoelo
            env = os.environ.get("CUDA_VISIBLE_DEVICES")
            slot = next((s for s in plan["slots"] if s and not s.startswith("ssh://")), None)
            try:
                if slot is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = slot
                run_autoelo(output, plan["evaluation"], plan=plan)
            finally:
                if env is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = env
    return 130 if stopping else 0
