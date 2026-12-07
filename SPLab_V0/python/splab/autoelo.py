"""Cross-arm Elo timeline and independent final cross-play."""

from itertools import combinations
import math
from pathlib import Path

from .profiles import profile_path, read_sections
from .provenance import lease, read_json, write_json, write_text

OPTIONS = dict(pairs=int, seed=int, stride=int, neighbors=int, final_cross=bool,
               temperature=float, prd_exploration_gamma=float, prior_games=float, match_by=str)


def load_evaluation(path):
    source = profile_path(path, "eval.cfg")
    sections, _ = read_sections(source, {"evaluation": OPTIONS})
    opts = dict(pairs=8, seed=7301, stride=1, neighbors=1, final_cross=True,
                temperature=1.0, prd_exploration_gamma=0.4, prior_games=2.0)
    opts.update(sections["evaluation"])
    if (opts.get("match_by", "update") not in {"update", "elapsed"}
            or not all(math.isfinite(v) for k, v in opts.items() if k != "match_by")
            or opts["pairs"] < 1 or opts["seed"] < 0
            or opts["stride"] < 1 or opts["neighbors"] < 0 or opts["temperature"] < 0
            or not 0 <= opts["prd_exploration_gamma"] <= 1 or opts["prior_games"] <= 0):
        raise ValueError(f"Invalid evaluation settings in {source}")
    if opts.get("match_by") == "update":
        del opts["match_by"]
    return dict(opts, config=str(source))


def checkpoints(run_dir):
    number = "update-"
    files = {}
    for path in (Path(run_dir) / "checkpoints").glob("update-*.pt"):
        stem = path.stem.removeprefix(number)
        if stem.isdecimal():
            files[int(stem)] = path
    return sorted(files.items())


def elapsed_by_update(run_dir):
    import json
    source = Path(run_dir) / "metrics.jsonl"
    if not source.is_file():
        return {}
    times = {0: 0.0}
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        elapsed = row.get("elapsed")
        if "update" in row and isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed >= 0:
            times[int(row["update"])] = float(elapsed)
    return times


def _nearest(entries, name, candidates, timed):
    entry = entries[name]
    elapsed = entry["elapsed"]
    if timed and elapsed is not None:
        with_time = [key for key in candidates if entries[key]["elapsed"] is not None]
        if with_time:
            return min(with_time, key=lambda key: (abs(entries[key]["elapsed"] - elapsed), entries[key]["update"]))
    return min(candidates, key=lambda key: (abs(entries[key]["update"] - entry["update"]), entries[key]["update"]))


def selection(plan, settings):
    entries = {}
    histories = {}
    pairs = set()

    def key(arm, update):
        return f"{arm}@{update}"

    def connect(first, second):
        if first != second:
            pairs.add(tuple(sorted((first, second))))

    for arm in plan["arms"]:
        all_files = checkpoints(arm["run_dir"])
        if not all_files:
            raise ValueError(f"No committed checkpoints for {arm['name']}")
        times = elapsed_by_update(arm["run_dir"])
        files = all_files[::settings["stride"]]
        if files[-1] != all_files[-1]:
            files.append(all_files[-1])
        history = histories[arm["name"]] = [key(arm["name"], number) for number, _ in files]
        entries.update({item: {"path": str(path), "arm": arm["name"], "update": number,
                               "elapsed": times.get(number)}
                        for item, (number, path) in zip(history, files)})
        for i, left in enumerate(history):
            for right in history[i + 1:i + 1 + settings["neighbors"]]:
                connect(left, right)
    finals = [history[-1] for history in histories.values()]
    timed = settings.get("match_by", "update") == "elapsed"
    for left, right in combinations(histories.values(), 2):
        for a in left:
            connect(a, _nearest(entries, a, right, timed))
        for b in right:
            connect(_nearest(entries, b, left, timed), b)
    if settings["final_cross"]:
        for left, right in combinations(finals, 2):
            connect(left, right)
    return entries, sorted(pairs), finals


def run_autoelo(output, settings, *, plan=None, device=None, dry_run=False):
    output = Path(output).resolve()
    plan = read_json(output / "plan.json") if plan is None else plan
    if dry_run:
        available = all(checkpoints(arm["run_dir"]) for arm in plan["arms"])
        return {"output": str(output / "autoelo"), "settings": settings,
                "selection": selection(plan, settings) if available else None}
    from .config import Config
    from .evaluation import match, summarize
    from .games import get_adapter
    from .plotting import plot_autoelo

    with lease(output / "autoelo" / ".lock"):
        folder = output / "autoelo"
        entries, pairs, finals = selection(plan, settings)
        config = Config.from_dict(plan["arms"][0]["config"])
        adapter = get_adapter(config.game)(config, device or config.run.device)
        labels = list(entries)
        label_ids = {name: index for index, name in enumerate(labels)}
        records = {}
        for i, (left, right) in enumerate(pairs, 1):
            records[left, right] = match(adapter, entries[left]["path"], entries[right]["path"],
                                         pairs=settings["pairs"], seed=settings["seed"],
                                         temperature=settings["temperature"], cache=folder / "cache")
            write_text(folder / "PROGRESS.md", f"# AutoElo\n\nCompleted {i} of {len(pairs)} paired comparisons.\n")
        result = summarize(labels, [(label_ids[a], label_ids[b], match) for (a, b), match in records.items()],
                           prior_games=settings["prior_games"], complete=False)
        result["timeline"] = [dict(entries[name], elo=elo) for name, elo in zip(labels, result["elo"])]
        if settings["final_cross"]:
            final = []
            for (i, a), (j, b) in combinations(enumerate(finals), 2):
                final.append((i, j, records[a, b] if (a, b) in records else records[b, a].reversed()))
            result["final"] = summarize(finals, final, exploration=settings["prd_exploration_gamma"],
                                        prior_games=settings["prior_games"])
        write_json(folder / "results.json", result)
        lines = ["# AutoElo", "", f"Paired comparisons completed: {len(pairs)}", "",
                 "| Arm | Final update | Global Elo |", "| --- | ---: | ---: |"]
        for name in finals:
            row = result["timeline"][label_ids[name]]
            lines.append(f"| {row['arm']} | {row['update']} | {row['elo']:.1f} |")
        if "final" in result:
            meta = result["final"]
            lines += ["", f"Final Nash duality gap: {meta['nash']['duality_gap']:.3g}",
                      f"Final PRD exploitability: {meta['prd']['max_exploit']:.3g}"]
        write_text(folder / "REPORT.md", "\n".join(lines) + "\n")
        write_text(folder / "PROGRESS.md", f"# AutoElo\n\nCompleted {len(pairs)} paired comparisons.\n")
        plot_autoelo(folder, result)
        return result
