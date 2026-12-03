#!/usr/bin/env python3
"""Profile real CUDA mixed-league updates. Run with the SPLab pytorch environment."""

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
from splab.run import limit_cuda_allocator


class PhaseClock:
    """Exclusive wall time. A CUDA fence at each transition charges pending work to its issuer."""

    def __init__(self, device):
        self.device = device
        self.ns = Counter()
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
        if self.detailed:
            self.clock.switch("gae_prepare")


@contextmanager
def probes(trainer, clock, steps, detailed):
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
                session = fn(*args, **kwargs)
                return ProfileSession(session, trainer, clock, steps, detailed)
            return create

        install(adapter, "session", session_factory)
        if detailed:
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
            if trainer.privileged_value:
                install(adapter, "critic_value", timed("actor_infer"))

            def transfer(fn):
                def call(data, *args, **kwargs):
                    if isinstance(data, np.ndarray) and torch.device(kwargs.get("device") or "cpu").type == "cuda":
                        with clock.scope("h2d_copy"):
                            return fn(data, *args, **kwargs)
                    return fn(data, *args, **kwargs)
                return call
            install(torch, "as_tensor", transfer)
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


def profile(args, config, folder):
    trainer = Trainer(config, folder)
    league = MixedLeague(trainer, folder, config.run.eval_pairs)
    league.initialize(None)
    device = trainer.device
    rows = []
    for i in range(args.warmup + args.updates):
        warmup = i < args.warmup
        steps = [0]
        clock = PhaseClock(device)
        gc_before = jvm_stats(config.game)
        torch.cuda.reset_peak_memory_stats(device)
        detailed = not warmup and not args.wall_only
        with probes(trainer, clock, steps, detailed):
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
            count, ms, heap = jvm_stats(config.game)
            row.update(jvm_gc_count=count - gc_before[0], jvm_gc_ms=ms - gc_before[1], jvm_heap_mib=heap)
        print(json.dumps(row), flush=True)
        append_metric(args.output / "metrics.jsonl", row)
        if not warmup:
            rows.append(row)
    elapsed = sum(row["total_update_ms"] for row in rows)
    phases = Counter()
    for row in rows:
        phases.update(row["phases_ms"])
    summary = dict(total_update_ms=elapsed / len(rows), env_steps_per_sec=sum(r["env_steps"] for r in rows) * 1000 / elapsed,
                   updates_per_hour=3_600_000 * len(rows) / elapsed, peak_vram_mib=max(r["peak_vram_mib"] for r in rows),
                   reserved_mib=max(r["reserved_mib"] for r in rows),
                   phases_ms={k: v / len(rows) for k, v in phases.items()})
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for measurements and provenance")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--games", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--minibatch", type=int)
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--wall-only", action="store_true", help="synchronize only update boundaries")
    parser.add_argument("--allocator-limit-mib", type=int, help="cap PyTorch CUDA allocator during the run")
    args = parser.parse_args()
    config, _ = load_profile(args.config)

    def overrides(section, names):
        return replace(section, **{n: getattr(args, n) for n in names if getattr(args, n) is not None})

    config = replace(config, environment=overrides(config.environment, ("games", "threads")),
                     train=overrides(config.train, ("minibatch", "cuda_graph"))).validate()
    if config.selfplay.league_mode != "mixed_league" or torch.device(config.run.device).type != "cuda":
        parser.error("a CUDA mixed_league profile is required")
    if args.updates < 1 or args.warmup < 0:
        parser.error("updates must be positive and warmup nonnegative")
    if args.allocator_limit_mib is not None:
        limit_cuda_allocator(config.run.device, args.allocator_limit_mib)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", config.serializable())
    write_json(args.output / "command.json", dict(argv=sys.argv, pid=os.getpid(),
               omp_num_threads=os.environ.get("OMP_NUM_THREADS"), torch_num_threads=torch.get_num_threads(),
               float32_matmul_precision=torch.get_float32_matmul_precision(),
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
