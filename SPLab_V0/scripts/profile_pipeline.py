#!/usr/bin/env python3
"""Profile CUDA learner updates. Run with the SPLab pytorch environment."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, time_ns
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from splab.core.league import MixedLeague
from splab.core.trainer import Trainer
from splab.profiles import load_profile
from splab.provenance import append_metric, snapshot_source, write_json
from splab.run import limit_cuda_allocator, run


class PhaseClock:
    """Exclusive wall time. A CUDA fence at each transition charges pending work to its issuer."""

    def __init__(self, device):
        self.device = device
        self.enabled = True
        self.reset()

    def reset(self):
        self.ns = Counter()
        self.cr_step_ns = 0
        self.phase = "league_other"
        self.last = None

    def switch(self, phase):
        torch.cuda.synchronize(self.device)
        now = perf_counter_ns()
        if self.last is not None:
            self.ns[self.phase] += now - self.last
        self.phase, self.last = phase, now

    @contextmanager
    def scope(self, phase):
        if not self.enabled:
            yield
            return
        previous = self.phase
        self.switch(phase)
        try:
            yield
        finally:
            self.switch(previous)


class ProfileSession:
    """Delegate to the training session without extending its lifetime past collection."""

    def __init__(self, session, trainer, clock, steps, detailed):
        self.session = session
        self.trainer = trainer
        self.clock = clock
        self.steps = steps
        self.detailed = detailed

    def __getattr__(self, name):
        return getattr(self.session, name)

    def observe(self, *args, **kwargs):
        with self.clock.scope("env_step") if self.detailed else nullcontext():
            return self.session.observe(*args, **kwargs)

    def reset_episode(self, *args, **kwargs):
        with self.clock.scope("env_step") if self.detailed else nullcontext():
            return self.session.reset_episode(*args, **kwargs)

    def step(self, *args, **kwargs):
        if self.trainer.adapter.fixed_episode_batch:
            self.steps[0] += int((~self.session.done).sum())
        elif "live_games" in kwargs:
            self.steps[0] += int(kwargs["live_games"].sum())
        else:
            self.steps[0] += self.trainer.config.environment.games
        with self.clock.scope("env_step") if self.detailed else nullcontext():
            return self.session.step(*args, **kwargs)

    def close(self):
        self.session.close()


@contextmanager
def probes(trainer, clock, steps, detailed, *, wrap_train=True):
    adapter = trainer.adapter
    with ExitStack() as stack:
        def install(obj, name, factory):
            original = getattr(obj, name)
            stack.enter_context(patch.object(obj, name, wraps(original)(factory(original))))

        def timed(phase):
            def decorate(fn):
                def call(*args, **kwargs):
                    with clock.scope(phase):
                        return fn(*args, **kwargs)
                return call
            return decorate

        def session_factory(fn):
            def create(*args, **kwargs):
                if not kwargs.get("training"):
                    return fn(*args, **kwargs)
                with clock.scope("env_step") if detailed else nullcontext():
                    session = fn(*args, **kwargs)
                return ProfileSession(session, trainer, clock, steps, detailed)
            return create

        install(adapter, "session", session_factory)
        if trainer.config.game == "cr":
            from crforge_env import VectorBattle

            def cr_step(fn):
                def call(*args, **kwargs):
                    start = perf_counter_ns()
                    result = fn(*args, **kwargs)
                    clock.cr_step_ns += perf_counter_ns() - start
                    return result
                return call
            install(VectorBattle, "step", cr_step)
        if detailed:
            if wrap_train:
                install(trainer, "train", timed("learner_step"))
            install(trainer, "collect", timed("collect_other"))
            install(trainer, "roster", timed("opponent_infer"))
            install(adapter, "rows", timed("gae_prepare"))
            if hasattr(adapter, "targets"):
                install(adapter, "targets", timed("gae_prepare"))

            def actor(fn):
                def call(model, *args, **kwargs):
                    is_learner = model is trainer.net or model is trainer._rollout_learner
                    with clock.scope("actor_infer" if is_learner else "opponent_infer"):
                        return fn(model, *args, **kwargs)
                return call
            install(adapter, "act", actor)
            if adapter.recurrent:
                install(trainer, "rehydrate", timed("recurrent_prefix"))
                install(trainer, "_refresh_stream", timed("recurrent_prefix"))
            def learner_forward(fn):
                def call(model, *args, **kwargs):
                    phase = "learner_forward" if model is trainer.net else "frozen_forward"
                    with clock.scope(phase):
                        return fn(model, *args, **kwargs)
                return call
            install(adapter, "forward", learner_forward)
            if trainer.privileged_value:
                install(adapter, "critic_value", timed("actor_infer"))

            def transfer(fn):
                def call(data, *args, **kwargs):
                    dest = kwargs.get("device", args[0] if args else None)
                    host = isinstance(data, np.ndarray) or isinstance(data, torch.Tensor) and data.device.type == "cpu"
                    if host and isinstance(dest, (str, torch.device)) and torch.device(dest).type == "cuda":
                        with clock.scope("h2d_copy"):
                            return fn(data, *args, **kwargs)
                    return fn(data, *args, **kwargs)
                return call
            install(torch, "as_tensor", transfer)
            install(torch.Tensor, "to", transfer)
            if trainer.config.game == "cr":
                from splab.games.cr.actor import Packet
                from splab.games.cr.targets import LeagueTargets
                install(LeagueTargets, "targets", timed("gae_prepare"))
                install(Packet, "write", timed("h2d_copy"))
        yield


def jvm_stats(game):
    if game == "cr":
        from jpype import JClass
        factory = JClass("java.lang.management.ManagementFactory")
        collectors = factory.getGarbageCollectorMXBeans()
        return (sum(b.getCollectionCount() for b in collectors), sum(b.getCollectionTime() for b in collectors),
                factory.getMemoryMXBean().getHeapMemoryUsage().getUsed() / 2**20)
    return None


def summarize(args, rows):
    elapsed = sum(row["total_update_ms"] for row in rows)
    phases = Counter()
    for row in rows:
        phases.update(row["phases_ms"])
    summary = dict(total_update_ms=elapsed / len(rows), env_steps_per_sec=sum(r["env_steps"] for r in rows) * 1000 / elapsed,
                   updates_per_hour=3_600_000 * len(rows) / elapsed, peak_vram_mib=max(r["peak_vram_mib"] for r in rows),
                   reserved_mib=max(r["reserved_mib"] for r in rows),
                   phases_ms={k: v / len(rows) for k, v in phases.items()})
    if "cr_vector_step_ms" in rows[0]:
        summary["cr_vector_step_ms"] = sum(r["cr_vector_step_ms"] for r in rows) / len(rows)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def profile_pfsp(args, config):
    """Use the ordinary run journal, checkpoint publication and PFSP scheduler."""
    clock = PhaseClock(torch.device(config.run.device))
    steps = [0]
    measurements = []
    original_train = Trainer.train
    with ExitStack() as stack:
        def train(trainer, *positional, **keywords):
            if not measurements:
                stack.enter_context(probes(trainer, clock, steps, not args.wall_only, wrap_train=False))
            clock.reset()
            steps[0] = 0
            clock.enabled = not args.wall_only and len(measurements) >= args.warmup
            jvm_before = jvm_stats(config.game)
            torch.cuda.reset_peak_memory_stats(clock.device)
            clock.switch("learner_step")
            row = original_train(trainer, *positional, **keywords)
            clock.switch("end")
            result = dict(env_steps=steps[0],
                          peak_vram_mib=torch.cuda.max_memory_allocated(clock.device) / 2**20,
                          reserved_mib=torch.cuda.max_memory_reserved(clock.device) / 2**20,
                          phases_ms={k: ns / 1e6 for k, ns in clock.ns.items()} if clock.enabled else {})
            if jvm_before is not None:
                result["cr_vector_step_ms"] = clock.cr_step_ns / 1e6
                count, ms, heap = jvm_stats(config.game)
                result.update(jvm_gc_count=count - jvm_before[0], jvm_gc_ms=ms - jvm_before[1], jvm_heap_mib=heap)
            measurements.append(result)
            return row

        stack.enter_context(patch.object(Trainer, "train", train))
        run(config, args.output / "run", args.updates + args.warmup, None)
    previous = 0.0
    rows = []
    logs = (args.output / "run" / "metrics.jsonl").read_text().splitlines()
    for i, (log, row) in enumerate(zip(logs, measurements, strict=True)):
        metric = json.loads(log)
        elapsed = (metric["elapsed"] - previous) * 1000
        previous = metric["elapsed"]
        row.update(update=i + 1, warmup=i < args.warmup, total_update_ms=elapsed,
                   env_steps_per_sec=row["env_steps"] * 1000 / elapsed, updates_per_hour=3_600_000 / elapsed,
                   sample_ms=1000 * metric["sample_seconds"], train_ms=1000 * metric["train_seconds"],
                   loss=metric["loss"], policy_entropy=metric["policy_entropy"], sgd_steps=metric["sgd_steps"],
                   magnet_alpha=metric["magnet_alpha"])
        row["phases_ms"]["sample"] = row["sample_ms"]
        row["phases_ms"]["train"] = row["train_ms"]
        row["phases_ms"]["other"] = elapsed - row["sample_ms"] - row["train_ms"]
        append_metric(args.output / "metrics.jsonl", row)
        if not row["warmup"]:
            rows.append(row)
    summarize(args, rows)


def profile(args, config, folder):
    if config.selfplay.league_mode == "stratified_pfsp":
        profile_pfsp(args, config)
        return
    trainer = Trainer(config, folder)
    league = MixedLeague(trainer, folder, config.run.eval_pairs)
    league.initialize(None)
    device = trainer.device
    rows = []
    steps = [0]
    clock = PhaseClock(device)
    try:
        with probes(trainer, clock, steps, not args.wall_only):
            for i in range(args.warmup + args.updates):
                warmup = i < args.warmup
                steps[0] = 0
                clock.reset()
                gc_before = jvm_stats(config.game)
                torch.cuda.reset_peak_memory_stats(device)
                detailed = not warmup and not args.wall_only
                clock.enabled = detailed
                clock.switch("league_other")
                started_ns = time_ns()
                before = league.files()
                metrics = league.step()
                league.cleanup(before)
                clock.switch("end")
                elapsed = sum(clock.ns.values()) / 1e6
                row = dict(update=i + 1, role=metrics["phase"], warmup=warmup, started_unix_ns=started_ns, env_steps=steps[0],
                           total_update_ms=elapsed, env_steps_per_sec=steps[0] * 1000 / elapsed,
                           updates_per_hour=3_600_000 / elapsed, peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                           reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
                           phases_ms={k: ns / 1e6 for k, ns in clock.ns.items()} if detailed else {},
                           loss=metrics["loss"], policy_entropy=metrics["policy_entropy"], decisions=metrics["decisions"])
                if "emagnet_kl" in metrics:
                    row["emagnet_kl"] = metrics["emagnet_kl"]
                if gc_before is not None:
                    row["cr_vector_step_ms"] = clock.cr_step_ns / 1e6
                    count, ms, heap = jvm_stats(config.game)
                    row.update(jvm_gc_count=count - gc_before[0], jvm_gc_ms=ms - gc_before[1], jvm_heap_mib=heap)
                print(json.dumps(row), flush=True)
                append_metric(args.output / "metrics.jsonl", row)
                if not warmup:
                    rows.append(row)
    finally:
        trainer.close()
    summarize(args, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for measurements and provenance")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--games", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--minibatch", type=int)
    parser.add_argument("--magnet-warmup", type=int)
    parser.add_argument("--no-evaluation", action="store_true", help="skip reporting and plots during PFSP profiling")
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None,
                        help="override CUDA BF16 autocast for this profile run")
    parser.add_argument("--wall-only", action="store_true", help="synchronize only update boundaries")
    parser.add_argument("--allocator-limit-mib", type=int, help="cap PyTorch CUDA allocator during the run")
    args = parser.parse_args()
    config, _ = load_profile(args.config)

    def overrides(section, names):
        return replace(section, **{n: getattr(args, n) for n in names if getattr(args, n) is not None})

    config = replace(config, environment=overrides(config.environment, ("games", "threads")),
                     train=overrides(config.train, ("minibatch", "cuda_graph", "bf16")),
                     selfplay=overrides(config.selfplay, ("magnet_warmup",)),
                     run=replace(config.run, eval_every=0, auto_plot=False) if args.no_evaluation else config.run).validate()
    if config.selfplay.league_mode not in {"mixed_league", "stratified_pfsp"} or torch.device(config.run.device).type != "cuda":
        parser.error("a CUDA mixed_league or stratified_pfsp profile is required")
    if args.updates < 1 or args.warmup < 0:
        parser.error("updates must be positive and warmup nonnegative")
    if args.allocator_limit_mib is not None:
        limit_cuda_allocator(config.run.device, args.allocator_limit_mib)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", config.serializable())
    write_json(args.output / "command.json", dict(argv=sys.argv, pid=os.getpid(),
               omp_num_threads=os.environ.get("OMP_NUM_THREADS"), torch_num_threads=torch.get_num_threads(),
               float32_matmul_precision=torch.get_float32_matmul_precision(),
               cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
               cudnn_benchmark=torch.backends.cudnn.benchmark))
    snapshot_source(args.output, ROOT, config.run.device)
    scratch = ROOT / "tmp"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch, prefix="pipeline-") as folder:
        try:
            profile(args, config, Path(folder))
        except torch.OutOfMemoryError as error:
            write_json(args.output / "failure.json", {"error": str(error),
                       "peak_allocated_mib": torch.cuda.max_memory_allocated(config.run.device) / 2**20,
                       "peak_reserved_mib": torch.cuda.max_memory_reserved(config.run.device) / 2**20})
            raise


if __name__ == "__main__":
    main()
