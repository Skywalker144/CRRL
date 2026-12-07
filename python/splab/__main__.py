"""SPLab command line."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys

from . import ROOT, __version__
from .profiles import load_profile, profile_path
from .run import launch_plan


def profile_arg(parser):
    parser.add_argument("--config", default=os.environ.get("CONFIG_DIR"), metavar="DIR")


def evaluation_args(parser):
    profile_arg(parser)
    parser.add_argument("--device")
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)


def parser():
    cli = argparse.ArgumentParser(prog="splab", allow_abbrev=False)
    cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-config", help="expand and validate an arm or experiment profile")
    profile_arg(check)
    run = commands.add_parser("run", help="train or resume one arm")
    profile_arg(run)
    run.add_argument("--run-dir", type=Path)
    run.add_argument("--updates", type=int)
    run.add_argument("--max-hours", "--hours", type=float)
    run.add_argument("--device")
    run.add_argument("--allocator-limit-mib", type=int, help="CUDA allocator budget for this process")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--updates-only", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--time-only", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--weights", type=Path)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    experiment = commands.add_parser("experiment", help="run a multi-arm experiment")
    profile_arg(experiment)
    experiment.add_argument("--work-dir", type=Path)
    experiment.add_argument("--dry-run", action="store_true")
    elo = commands.add_parser("autoelo", help="evaluate experiment checkpoints")
    profile_arg(elo)
    elo.add_argument("--work-dir", type=Path)
    elo.add_argument("--device")
    elo.add_argument("--dry-run", action="store_true")
    match = commands.add_parser("match", help="play a paired head-to-head match")
    evaluation_args(match)
    match.add_argument("left")
    match.add_argument("right")
    tournament = commands.add_parser("tournament", help="play a paired round robin")
    evaluation_args(tournament)
    tournament.add_argument("entrants", nargs="+", metavar="NAME=CHECKPOINT")
    plot = commands.add_parser("plot", help="render committed training metrics")
    plot.add_argument("--run-dir", type=Path, required=True)
    web = commands.add_parser("web", help="launch the game browser")
    web.add_argument("args", nargs=argparse.REMAINDER)
    return cli


def output(value):
    print(json.dumps(value, indent=2, allow_nan=False))


def main(argv=None):
    cli = parser()
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["web"]:
        args = cli.parse_args(["web"])
        args.args = argv[1:]
    else:
        args = cli.parse_args(argv)
    if args.command in {"check-config", "run", "experiment", "match", "tournament"} and args.config is None:
        cli.error(f"{args.command} requires --config or CONFIG_DIR")
    try:
        if args.command == "check-config":
            exp = profile_path(args.config, "exp.cfg")
            if exp.name == "exp.cfg" and exp.is_file():
                from .experiment import experiment_plan
                output(experiment_plan(exp))
            else:
                config, _ = load_profile(args.config)
                output(config.serializable())
        elif args.command == "run":
            config, folder, updates, hours = launch_plan(args.config, run_dir=args.run_dir, updates=args.updates,
                                                          max_hours=args.max_hours, device=args.device)
            if args.updates_only:
                hours = None
            if args.time_only:
                updates = None
            if args.allocator_limit_mib is not None:
                from .run import limit_cuda_allocator
                limit_cuda_allocator(config.run.device, args.allocator_limit_mib, dry_run=args.dry_run)
            if args.dry_run:
                output(dict(config=config.serializable(), output=str(folder), updates=updates, max_hours=hours,
                            resume=args.resume, weights=str(args.weights) if args.weights else None,
                            allocator_limit_mib=args.allocator_limit_mib))
            else:
                from .run import run
                return run(config, folder, updates, hours, weights=args.weights, resume=args.resume)
        elif args.command == "experiment":
            from .experiment import experiment_plan, run_experiment

            plan = experiment_plan(args.config, args.work_dir)
            if args.dry_run:
                output(plan)
            else:
                return run_experiment(plan)
        elif args.command == "autoelo":
            from . import autoelo
            from .experiment import experiment_plan
            from .provenance import read_json

            plan = None
            if args.config and (Path(args.config).name == "exp.cfg" or
                                ((ROOT / args.config) / "exp.cfg").is_file() or
                                (Path(args.config) / "exp.cfg").is_file()):
                plan = experiment_plan(args.config, args.work_dir)
                args.work_dir = Path(plan["work_dir"])
                settings = plan["evaluation"]
            elif args.work_dir:
                plan = read_json(args.work_dir / "plan.json")
                settings = autoelo.load_evaluation(args.config) if args.config else plan["evaluation"]
            else:
                cli.error("autoelo requires an experiment profile or --work-dir")
            if settings is None:
                raise ValueError("No evaluation is defined. Supply an eval.cfg with --config and --work-dir.")
            output(autoelo.run_autoelo(args.work_dir, settings, plan=plan, device=args.device, dry_run=args.dry_run))
        elif args.command in {"match", "tournament"}:
            from .evaluation import match, tournament
            from .games.cr.adapter import Adapter
            from .provenance import write_json

            config, _ = load_profile(args.config)
            adapter = Adapter(config, args.device or config.run.device)
            options = dict(pairs=config.run.eval_pairs if args.pairs is None else args.pairs, seed=args.seed, temperature=args.temperature, cache=args.cache)
            if args.command == "match":
                match_result = match(adapter, args.left, args.right, **options)
                value = match_result.as_dict() | {"score": match_result.score}
            else:
                entrants = {}
                for item in args.entrants:
                    name, sep, path = item.partition("=")
                    if not sep or not name or not path or name in entrants:
                        raise ValueError("Entrants must use unique NAME=CHECKPOINT or NAME=bot:NAME")
                    entrants[name] = path
                value = tournament(adapter, entrants, **options)
            if args.output:
                write_json(args.output, value)
            output(value)
        elif args.command == "plot":
            from .plotting import plot_run
            plot_run(args.run_dir)
        elif args.command == "web":
            filename = ROOT / "web" / "cr" / "play_server.py"
            sys.argv = [str(filename), *args.args]
            runpy.run_path(str(filename), run_name="__main__")
    except (ValueError, OSError, RuntimeError) as error:
        cli.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
