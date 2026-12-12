"""Single arm launch and publication around a committed update counter."""

from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path
import signal
import time
from uuid import uuid4
import warnings

from . import ROOT
from .config import Config, validate_budget
from .profiles import default_output, load_profile
from .provenance import (append_metric, digest, lease, load, read_json, reconcile_metrics, save,
                         record_resume, snapshot_source, verify_digest, write_json)


def limit_cuda_allocator(device, mib, *, dry_run=False):
    """Set this process's allocator budget before creating any models or graphs."""
    import torch
    device = torch.device(device)
    if mib <= 0 or device.type != "cuda":
        raise ValueError("--allocator-limit-mib requires a positive MiB budget and a CUDA device")
    if dry_run:
        return
    capacity = torch.cuda.get_device_properties(device).total_memory
    if mib * 2**20 > capacity:
        raise ValueError("--allocator-limit-mib exceeds device capacity")
    torch.cuda.set_per_process_memory_fraction(mib * 2**20 / capacity, device.index)


def launch_plan(profile, *, run_dir=None, updates=None, max_hours=None, device=None):
    config, configured_output = load_profile(profile)
    path = Path(run_dir).resolve() if run_dir else configured_output or default_output(profile)
    if device is not None:
        config = replace(config, run=replace(config.run, device=device)).validate()
    updates = config.run.updates if updates is None else updates
    hours = config.run.max_hours if max_hours is None else max_hours
    validate_budget(updates, hours)
    return config, path, updates, hours


def complete(state: dict, updates: int | None, hours: float | None) -> bool:
    return ((updates is not None and state["update"] >= updates)
            or (hours is not None and state["elapsed"] >= hours * 3600))


def _training_config(payload: dict) -> dict:
    return Config.from_dict(payload).training_config()


def saved_state(output: Path, config: Config):
    name = "p2sro.json" if config.selfplay.league_mode == "p2sro" else "state.json"
    path = output / name
    if not path.exists():
        return None
    if _training_config(read_json(output / "config.json")) != config.training_config():
        raise ValueError(f"Effective configuration differs from the run at {output}")
    state = read_json(path)
    if state.get("last_metric") is not None and state["last_metric"]["update"] != state["update"]:
        raise ValueError("Last metric update differs from journal")
    return state


def publish(output, policy, *, historical, max_snapshots=None):
    update = policy["update"]
    path = output / "checkpoints" / f"update-{update:08d}.pt"
    if historical and not path.exists():
        save(path, policy)
    save(output / "latest.pt", policy)
    write_json(output / "publication.json", {"update": update})
    if historical and max_snapshots is not None:
        from .autoelo import checkpoints
        snapshots = checkpoints(output)
        for _, expired in snapshots[1:1 + max(0, len(snapshots) - max_snapshots)]:
            expired.unlink()


def run(config: Config, output: Path, updates: int | None, hours: float | None,
        *, weights: Path | None = None, resume: bool = False):
    from .core.league import GenerationalLeague, MixedLeague, OpponentPool
    from .core.p2sro import P2SRORunner
    from .core.trainer import Trainer, verify_policy

    if ROOT.is_relative_to(output.resolve()):
        raise ValueError("Use a dedicated output directory within or outside the repository")
    with lease(output / ".lock"), ExitStack() as resources:
        mode = config.selfplay.league_mode
        state = saved_state(output, config)
        config_file = output / "config.json"
        if state is not None and (not resume or weights is not None):
            raise ValueError(f"{output} already has training state. Use --resume or a new output directory.")
        initialization = output / "initialization.json"
        ready = config_file.is_file()
        started = initialization.is_file()
        restoring = resume and (ready or started)
        if state is None:
            if not ready:
                collisions = ("latest.pt", "metrics.jsonl", "checkpoints", "opponents",
                              "population", "main", "active", "magnets")
                if not started:
                    collisions += ("source.json", "source.tar.gz")
                if any((output / name).exists() for name in collisions):
                    raise ValueError(f"Existing artifacts at {output} require their original run configuration")
            if ready or started:
                source = read_json(initialization)
                recorded = read_json(config_file) if ready else source.get("config")
                if not resume or recorded is None or _training_config(recorded) != config.training_config():
                    raise ValueError(f"Existing run initialization at {output} requires --resume with the same configuration")
                if weights is not None and str(weights.resolve()) != source["weights"]:
                    raise ValueError("Initialization weights differ from the recorded source")
                weights = None if source["weights"] is None else Path(source["weights"])
                if weights is not None:
                    verify_digest(weights, source["sha256"])
            else:
                write_json(initialization, dict(config=config.serializable(),
                                                weights=str(weights.resolve()) if weights else None,
                                                sha256=digest(weights) if weights else None))
            if not ready:
                snapshot_source(output, ROOT, config.run.device, recover_initial=started)
                write_json(config_file, config.serializable())

        trainer = Trainer(config, output)
        resources.callback(trainer.close)
        pool = None
        league = None
        p2sro = None
        pointer = output / "state.json"
        metrics_file = output / "metrics.jsonl"
        if mode == "p2sro":
            p2sro = P2SRORunner(trainer, output)
            if state is None:
                p2sro.initialize(weights)
            else:
                p2sro.reconcile()
            state = p2sro.state
        elif mode in {"league", "mixed_league"}:
            scheduler = MixedLeague if mode == "mixed_league" else GenerationalLeague
            league = scheduler(trainer, output, config.run.eval_pairs)
            if state is None:
                league.initialize(weights)
                state = dict(league.state, elapsed=0.0, last_metric=None)
                write_json(pointer, state)
                if resume and mode == "mixed_league":
                    league.reconcile_files()
            else:
                league.restore(state.copy())
        else:
            pool = OpponentPool(config.selfplay, output / "opponents")
            if state is None:
                trainer.reset("learner", config.run.seed, weights, reuse_initial=True)
                if mode != "selfplay":
                    pool.publish(0, trainer.policy())
                initial = f".states/init-{uuid4().hex}.pt"
                save(output / initial, trainer.state())
                state = dict(update=0, elapsed=0.0, checkpoint=initial, pool=pool.state_dict(), last_metric=None)
                write_json(pointer, state)
            else:
                trainer.restore(load(output / state["checkpoint"]), expected_update=state["update"],
                                expected_scope="learner")
                pool.restore(state["pool"])

        def deployment():
            if p2sro:
                policy = p2sro.deployment()
            elif mode == "mixed_league":
                policy = load(output / league.state["players"]["main"])
            elif league:
                policy = load(output / league.state["active"]["main"])["policy"]
            else:
                return trainer.policy()
            verify_policy(policy, trainer.adapter)
            return dict(policy, update=state["update"])

        publication_limit = config.run.max_snapshots
        last_evaluation = None

        def plots():
            from .plotting import plot_run
            plot_run(output)

        def evaluation_due(update):
            interval = config.run.eval_every
            return interval and update and update % interval == 0

        def report(deploy):
            nonlocal last_evaluation
            update = deploy["update"]
            if evaluation_due(update):
                path = output / "evaluation" / f"update-{update:08d}.json"
                if not path.exists():
                    history = league.benchmarks() if mode == "mixed_league" else {}
                    observation("periodic evaluation", lambda: evaluate_trainer(trainer, output, deploy, history))
                if path.is_file():
                    last_evaluation = path
            if mode == "mixed_league":
                league.progress(last_evaluation)

        reconcile_metrics(metrics_file, state["update"], state["last_metric"])
        deploy = deployment()
        if Config.from_dict(read_json(config_file)).serializable() != config.serializable():
            write_json(config_file, config.serializable())
        historical = state["update"] % config.run.snapshot_every == 0 or complete(state, updates, hours)
        publish(output, deploy, historical=historical, max_snapshots=publication_limit)
        if p2sro:
            p2sro.publish_population()
        if restoring:
            record_resume(output, ROOT, config, state, trainer.adapter.evaluation_identity())
        if resume and mode == "mixed_league":
            last_evaluation = max((output / "evaluation").glob("update-*.json"), default=None)
        recovered_elo = False
        if resume and config.run.eval_every:
            from .autoelo import checkpoints
            from .elo_tracker import backfill_elo_history

            def backfill():
                nonlocal recovered_elo
                interval = config.run.eval_every
                if mode != "mixed_league":
                    for snap_u, _ in checkpoints(output):
                        report_path = output / "evaluation" / f"update-{snap_u:08d}.json"
                        if 0 < snap_u <= state["update"] and snap_u % interval == 0 and not report_path.exists():
                            evaluate_trainer(trainer, output, {"update": snap_u}, {})
                            recovered_elo = True
                recovered_elo |= backfill_elo_history(trainer, output, state["update"])

            observation("elo backfill", backfill)
        observation("progress", lambda: report(deploy))
        if (resume and state["update"] and config.run.auto_plot
                and (historical or recovered_elo or evaluation_due(state["update"]))):
            observation("plots", plots)

        stopping = False

        def stop(*_):
            nonlocal stopping
            stopping = True

        previous_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            elapsed_before, started = state["elapsed"], time.monotonic()

            def elapsed():
                return elapsed_before + time.monotonic() - started

            while not stopping and not complete(state, updates, hours):
                before = None
                if p2sro:
                    row = p2sro.step(elapsed)
                elif league:
                    before = league.files()
                    row = dict(league.step(), elapsed=elapsed())
                    state = dict(league.state, elapsed=row["elapsed"], last_metric=row)
                    write_json(pointer, state)
                    observation("magnet cleanup", trainer.checkpoint_committed)
                    league.cleanup(before)
                else:
                    old_file = state["checkpoint"]
                    opponents = pool.distribution()
                    weighted_score = pool.weighted_score(opponents) if mode == "pfsp" and opponents else None
                    historical_ratio = pool.historical_ratio(weighted_score)
                    points, games = 0.0, 0
                    played = set()

                    def record(key, score):
                        nonlocal points, games
                        pool.record(key, score)
                        played.add(key)
                        points += score
                        games += 1

                    row = dict(trainer.train(opponents, record=record, historical_ratio=historical_ratio),
                               elapsed=elapsed())
                    if mode == "pfsp":
                        row["historical_ratio_eff"] = historical_ratio
                        if weighted_score is not None:
                            row["pfsp_weighted_score"] = weighted_score
                        pool.forget_unplayed(played)
                    if games:
                        row.update(pfsp_score=points / games, pfsp_completed=games)
                    row.update(pool.summary())
                    if mode != "selfplay" and trainer.update % config.selfplay.snapshot_every == 0:
                        pool.publish(trainer.update, trainer.policy())
                    checkpoint = f".states/update-{trainer.update:08d}-{uuid4().hex}.pt"
                    save(output / checkpoint, trainer.state())
                    state = dict(update=trainer.update, elapsed=row["elapsed"], checkpoint=checkpoint,
                                 pool=pool.state_dict(), last_metric=row)
                    write_json(pointer, state)
                    observation("magnet cleanup", trainer.checkpoint_committed)
                    (output / old_file).unlink(missing_ok=True)
                observation("metrics", lambda: append_metric(metrics_file, row))
                done = complete(state, updates, hours)
                historical = state["update"] % config.run.snapshot_every == 0 or done
                deploy = deployment()
                publish(output, deploy, historical=historical, max_snapshots=publication_limit)
                if p2sro:
                    observation("population report", p2sro.publish_population)
                if not stopping:
                    observation("progress", lambda: report(deploy))
                elif mode == "mixed_league":
                    observation("progress", lambda: league.progress(last_evaluation))
                if config.run.auto_plot and (historical or stopping or evaluation_due(state["update"])):
                    observation("plots", plots)
                print(f"update={state['update']} loss={row['loss']:.5g} elapsed={state['elapsed']:.1f}s", flush=True)
            closing_files = league.files() if league else None
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
        if league:
            league.cleanup(closing_files)
        if p2sro:
            p2sro.prune_training_states()
    return 130 if stopping else 0


def observation(name, operation):
    try:
        operation()
    except Exception as error:
        import torch
        from .games.cr.actor import GraphCaptureError

        if isinstance(error, (torch.AcceleratorError, GraphCaptureError)):
            raise
        warnings.warn(f"{name} failed: {error}", RuntimeWarning)


def evaluate_trainer(trainer, output, policy, history):
    from .elo_tracker import EVAL_SEED, update_elo_history
    from .evaluation import MatchSeries, match

    update = policy["update"]
    snapshot = output / "checkpoints" / f"update-{update:08d}.pt"
    left = snapshot if snapshot.is_file() else policy
    reports, played = {}, {}
    opponents = {name: f"bot:{name}" for name in trainer.adapter.bots}
    opponents.update({name: output / file for name, file in history.items()})
    with closing(MatchSeries(trainer.adapter, left)) as series:
        for name, opponent in opponents.items():
            key = opponent.resolve() if isinstance(opponent, Path) else opponent
            if key not in played:
                played[key] = match(trainer.adapter, left, opponent, pairs=trainer.config.run.eval_pairs,
                                    seed=EVAL_SEED, cache=output / "match-cache", series=series)
            result = played[key]
            reports[name] = result.as_dict() | {"score": result.score}
            if name in history:
                reports[name]["checkpoint"] = history[name]
        observation("historical evaluation", lambda: update_elo_history(trainer, output, update, policy, played=played, series=series))
    write_json(output / "evaluation" / f"update-{update:08d}.json", reports)
