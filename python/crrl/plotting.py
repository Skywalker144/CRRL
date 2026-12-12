"""One Dark training, tactical, league and population dashboards."""

import json
import math
from pathlib import Path

import numpy as np

from .games.cr.catalog import CLASSIC6
from .provenance import atomic, read_json

CANVAS = "#1e2127"
BACKGROUND = "#282c34"
FOREGROUND = "#abb2bf"
TITLE = "#c8ccd4"
BORDER = "#454c5a"
GRID = "#3b4250"
REFERENCE = "#768398"
LEGEND_BG = "#21252b"
COLORS = ("#61afef", "#98c379", "#e5c07b", "#e06c75", "#c678dd", "#56b6c2", "#d19a66", "#a3a9f5")
DECK_LABELS = {
    "hog-cycle": "2.6 Hog", "log-bait": "Log Bait", "xbow": "2.9 X-Bow",
    "pekka-bridge": "PEKKA Bridge", "golem-night-witch": "Golem NW", "lava-balloon": "LavaLoon",
}


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({
        "font.family": ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": CANVAS,
        "axes.facecolor": BACKGROUND,
        "savefig.facecolor": CANVAS,
        "text.color": FOREGROUND,
        "axes.labelcolor": FOREGROUND,
        "axes.titlecolor": TITLE,
        "axes.edgecolor": BORDER,
        "grid.color": GRID,
        "xtick.color": FOREGROUND,
        "ytick.color": FOREGROUND,
        "legend.facecolor": LEGEND_BG,
        "legend.edgecolor": BORDER,
        "legend.labelcolor": FOREGROUND,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.grid": True,
        "grid.alpha": 0.65,
        "font.size": 9.5,
    })
    return plt


def figure(path, plot):
    plt = pyplot()
    existing = set(plt.get_fignums())
    try:
        fig = plot(plt)
        atomic(path, lambda stream: fig.savefig(stream, format="png", dpi=150))
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _paired_interval(points, games):
    # Each opening contributes one bounded mean of the two dependent legs.
    pairs = games // 2
    if pairs <= 0:
        return 0.0, 1.0
    score = points / games
    radius = math.sqrt(math.log(40) / (2 * pairs))
    return max(0.0, score - radius), min(1.0, score + radius)


def _trend(ax, x, y, label, color, fmt):
    text = f"{label}  {y[-1]:{fmt}}"
    if len(y) >= 12:
        ax.plot(x, y, color=color, alpha=0.22, lw=0.9)
        span = min(101, max(5, round(len(y) * 0.06)))
        end = np.arange(1, len(y) + 1)
        start = np.maximum(end - span, 0)
        origin = y[0]
        cumulative = np.concatenate(([0.0], np.cumsum(np.asarray(y, dtype=np.float64) - origin)))
        y = origin + (cumulative[end] - cumulative[start]) / (end - start)
    return ax.plot(x, y, color=color, label=text, lw=1.9, marker="." if len(x) <= 6 else "")[0]


def _lines(ax, data, keys, fmt, *, offset=0):
    handles = []
    for i, (key, label) in enumerate(keys, start=offset):
        xy = [(r["update"], float(r[key])) for r in data
              if r.get(key) is not None and isinstance(r[key], (int, float)) and math.isfinite(r[key])]
        if xy:
            x, y = zip(*xy)
            handles.append(_trend(ax, x, y, label, COLORS[i % len(COLORS)], fmt))
    return handles


def _legend(ax, handles, columns=None):
    if handles:
        ax.legend(handles=handles, loc="best", fontsize=8, ncols=columns or (2 if len(handles) > 4 else 1))


def _setup_axes(ax, xlabel="Update"):
    from matplotlib.ticker import MaxNLocator

    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6, min_n_ticks=1))
    ax.grid(alpha=0.65)
    ax.set_axisbelow(True)


def _series(ax, title, data, keys, *, normalized=False, percent=False, fmt=None, right=(),
            right_normalized=False, right_percent=False, right_fmt=None, xlabel="Update",
            legend_columns=None, pending="Awaiting data"):
    from matplotlib.ticker import PercentFormatter

    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", pad=6)
    handles = _lines(ax, data, keys, fmt or (".1%" if (normalized or percent) else ".3g"))
    if normalized:
        ax.set_ylim(0.0, 1.0)
    if normalized or percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    else:
        ax.ticklabel_format(axis="y", useOffset=False)
    _setup_axes(ax, xlabel)
    second = None
    has_right = right and any(
        r.get(k) is not None and isinstance(r[k], (int, float)) and math.isfinite(r[k])
        for r in data for k, _ in right
    )
    if has_right:
        second = ax.twinx()
        ax.set_zorder(second.get_zorder() + 1)
        ax.patch.set_visible(False)
        second.patch.set_visible(True)
        second.grid(False)
        rfmt = right_fmt or (".1%" if (right_normalized or right_percent) else ".3g")
        handles += _lines(second, data, right, rfmt, offset=len(keys))
        if right_normalized:
            second.set_ylim(0.0, 1.0)
        if right_normalized or right_percent:
            second.yaxis.set_major_formatter(PercentFormatter(1.0))
        else:
            second.ticklabel_format(axis="y", useOffset=False)
        second.tick_params(axis="y", colors=COLORS[len(keys) % len(COLORS)])
    _legend(ax, handles, legend_columns)
    if not handles:
        ax.text(0.5, 0.5, pending, ha="center", va="center", color=REFERENCE, transform=ax.transAxes)
    return second


def _grid_figure(plt, rows_n, cols_n, title, status, *, cell_w=4.7, cell_h=3.2, mosaic=None):
    height = rows_n * cell_h
    fig = plt.figure(figsize=(cols_n * cell_w, height + 0.85), layout="constrained")
    header, body = fig.subfigures(2, 1, height_ratios=(0.82, height))
    header.text(0.5, 0.68, title, ha="center", va="center", fontsize=17, color=TITLE, fontweight="bold")
    header.text(0.5, 0.22, status, ha="center", va="center", fontsize=10, color=FOREGROUND)
    if mosaic is not None:
        return fig, body.subplot_mosaic(mosaic)
    axes = body.subplots(rows_n, cols_n, squeeze=False)
    return fig, axes.ravel()


def _load_config(output: Path) -> dict:
    path = output / "config.json"
    return read_json(path) if path.is_file() else {}


def _status_line(cfg: dict, rows: list[dict], main_rows: list[dict]) -> str:
    latest = rows[-1] if rows else {}
    latest_main = main_rows[-1] if main_rows else latest
    parts = [f"Update {latest.get('update', 0):,}"]
    if latest.get("elapsed") is not None:
        parts.append(f"Elapsed {latest['elapsed'] / 3600:.2f}h")
    env = cfg.get("environment") or {}
    if env.get("deck"):
        parts.append(env["deck"])
    sp = cfg.get("selfplay") or {}
    recipe = " / ".join(filter(None, (sp.get("league_mode"), sp.get("surrogate"), sp.get("magnet_mode"))))
    if recipe:
        parts.append(recipe)
    if latest_main.get("lr") is not None:
        parts.append(f"lr={latest_main['lr']:.2e}")
    if latest_main.get("env_steps_per_sec") is not None:
        parts.append(f"{latest_main['env_steps_per_sec']:,.0f} env steps/s")
    elif latest_main.get("decisions") and latest_main.get("sample_seconds"):
        total = (latest_main.get("sample_seconds") or 0.0) + (latest_main.get("train_seconds") or 0.0)
        if total > 0:
            parts.append(f"{latest_main['decisions'] / total:,.0f} decisions/s")
    return " · ".join(parts)


def _derive_row(row: dict) -> dict:
    enriched = dict(row)
    if "env_steps_per_sec" not in enriched and row.get("decisions"):
        total = (row.get("sample_seconds") or 0.0) + (row.get("train_seconds") or 0.0)
        if total > 0:
            enriched["env_steps_per_sec"] = row["decisions"] / (2.0 * total)
    for phase in ("sample", "train"):
        seconds = row.get(f"{phase}_seconds")
        if row.get("decisions") is not None and seconds and seconds > 0:
            enriched[f"{phase}_steps_per_sec"] = row["decisions"] / (2.0 * seconds)
    if row.get("shape_weight_eff") is not None:
        enriched["shape_weight_scaled"] = 0.1 * row["shape_weight_eff"]
    if "cuda_peak_allocated_mib" in row and row["cuda_peak_allocated_mib"] is not None:
        enriched["vram_gib"] = row["cuda_peak_allocated_mib"] / 1024.0
    return enriched


def _evaluation_reports(output):
    return [(int(path.stem.removeprefix("update-")), read_json(path))
            for path in sorted((output / "evaluation").glob("update-*.json"))]


def plot_evaluation(output, cfg, rows, main_rows, reports):
    from matplotlib.ticker import PercentFormatter

    path = output / "evaluation" / "elo_history.json"
    if not reports and not path.is_file():
        return
    timeline = read_json(path)["timeline"] if path.is_file() else []
    latest = max([0, *(u for u, _ in reports), *(r["update"] for r in timeline)])
    status = _status_line(cfg, rows or [{"update": latest}], main_rows)
    historical = timeline
    if not path.is_file():
        historical = []
        for update, report in reports:
            scores = [(name, r) for name, r in report.items() if "checkpoint" in r]
            if scores:
                name, hardest = min(scores, key=lambda item: item[1]["score"])
                words = Path(hardest["checkpoint"]).stem.removeprefix("u").split("-")
                number = next((int(word) for word in words if word.isdecimal()), None)
                historical.append(dict(update=update, hist_min_score=hardest["score"],
                                       hist_mean_score=float(np.mean([r["score"] for _, r in scores])),
                                       hardest_update=number, hardest_name=name))

    def plot(plt):
        fig, ax = _grid_figure(plt, 2, 2, "Fixed-Seed Evaluation & Population Meta-Game", status, cell_w=6.2, cell_h=4.0)
        names = sorted({name for _, report in reports for name, r in report.items() if "checkpoint" not in r})
        handles = []
        for i, name in enumerate(names):
            samples = []
            for update, report in reports:
                result = report.get(name)
                if result is None or "checkpoint" in result:
                    continue
                games = sum(result[k] for k in ("wins", "draws", "losses"))
                if games > 0:
                    samples.append((update, result["wins"], games))
            if samples:
                x, wins, games = zip(*samples)
                color = COLORS[i % len(COLORS)]
                handles.append(_trend(ax[0], x, [w / g for w, g in zip(wins, games)], name, color, ".1%"))
                low, high = zip(*[_paired_interval(w, g) for w, g in zip(wins, games)])
                if len(x) == 1:
                    ax[0].vlines(x, low, high, color=color, alpha=0.55, lw=1.4)
                else:
                    ax[0].fill_between(x, low, high, color=color, alpha=0.16)
        ax[0].set_title("EMA Win Rate vs Scripted Bots (95% Paired CI)", loc="left", fontsize=11, fontweight="semibold")
        ax[0].set_ylim(0.0, 1.0)
        ax[0].yaxis.set_major_formatter(PercentFormatter(1.0))
        ax[0].axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
        _setup_axes(ax[0])
        _legend(ax[0], handles)
        if not handles:
            ax[0].text(0.5, 0.5, "Awaiting bot evaluation", ha="center", va="center", color=REFERENCE,
                       transform=ax[0].transAxes)

        _series(ax[1], "Global Bradley–Terry Elo", timeline, (("global_elo", "Global Elo"),),
                fmt=".0f", pending="Awaiting snapshots")
        _series(ax[2], "Historical responses and Nash solver residual", timeline,
                (("restricted_gap", "Nash LP residual"), ("worst_response_adv", "Pool incl. estimates"),
                 ("empirical_worst_response_adv", "Measured opponents")),
                percent=True, pending="Awaiting snapshots")
        ax[2].axhline(0.0, ls="--", c=REFERENCE, lw=1.0)
        ax[2].set_ylim(bottom=0.0)
        _series(ax[3], "EMA Score vs Historical Snapshots", historical,
                (("hist_mean_score", "Mean Score"), ("hist_min_score", "Min Score")),
                normalized=True, pending="Awaiting snapshots")
        ax[3].axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
        hardest = next((r for r in reversed(historical) if r.get("hist_min_score") is not None), None)
        if hardest:
            number = hardest.get("hardest_update")
            label = f"Update {number}" if number is not None else hardest.get("hardest_name", "History")
            ax[3].text(0.98, 0.04, f"Hardest · {label} · Score {hardest['hist_min_score']:.1%}",
                       ha="right", va="bottom", transform=ax[3].transAxes, fontsize=8.5,
                       bbox=dict(facecolor=LEGEND_BG, edgecolor=BORDER, alpha=0.9))
        return fig

    figure(output / "plots" / "evaluation.png", plot)


def _has(rows, *keys):
    return any(row.get(key) is not None for row in rows for key in keys)


def _matchup_matrix(results):
    matrix = np.full((len(CLASSIC6), len(CLASSIC6)), np.nan)
    for i, own in enumerate(CLASSIC6):
        for j, enemy in enumerate(CLASSIC6):
            if row := results.get(f"{own}/{enemy}"):
                games = row["wins"] + row["draws"] + row["losses"]
                if games:
                    matrix[i, j] = (row["wins"] + 0.5 * row["draws"]) / games
    return matrix


def _matchup_heatmap(fig, ax, latest, pending):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    title = "Directed Matchup Score Matrix"
    if latest is None:
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
        ax.set_axis_off()
        ax.text(0.5, 0.5, pending, ha="center", va="center", color=REFERENCE, transform=ax.transAxes)
        return
    update, name, values = latest
    matrix = np.ma.masked_invalid(values)
    ax.set_title(f"{title} · Update {update:,} · {name}", loc="left", fontsize=11, fontweight="semibold")
    cmap = LinearSegmentedColormap.from_list("matchup_score", ("#a14550", BACKGROUND, "#3f765b"))
    cmap.set_bad(CANVAS)
    heat = ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap, aspect="auto", interpolation="nearest")
    scale = fig.colorbar(heat, ax=ax, pad=0.02, format=PercentFormatter(1.0))
    scale.set_ticks((0.0, 0.25, 0.5, 0.75, 1.0))
    ax.grid(False)
    labels = [DECK_LABELS[deck] for deck in CLASSIC6]

    def mean_label(mean):
        return "—" if np.ma.is_masked(mean) else f"{mean:.0%}"

    ax.set_xticks(range(len(labels)), [f"{label}\n{mean_label(mean)}" for label, mean in
                                      zip(labels, matrix.mean(axis=0), strict=True)])
    ax.set_yticks(range(len(labels)), [f"{label}  {mean_label(mean)}" for label, mean in
                                      zip(labels, matrix.mean(axis=1), strict=True)])
    ax.set_xlabel("Opponent Deck · Col Mean")
    ax.set_ylabel("Own Deck · Row Mean")
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="#f0f2f6")


def plot_multideck(output, cfg, rows, main_rows, reports):
    latest = None
    script_rows = []
    for update, report in reports:
        directed = {name: row for name, row in report.items() if row.get("matchup_results")}
        scripts = [name for name, row in directed.items() if "checkpoint" not in row]
        script = "ScriptedBot" if "ScriptedBot" in scripts else next(iter(scripts), None)
        if script is not None:
            matrix = _matchup_matrix(directed[script]["matchup_results"])
            scores = {deck: float(row.mean()) for deck, row in zip(CLASSIC6, matrix, strict=True)
                      if np.isfinite(row).all()}
            script_rows.append({"update": update, **scores})
            latest = update, script, matrix
        elif directed:
            name, row = next(iter(directed.items()))
            latest = update, name, _matchup_matrix(row["matchup_results"])
    if ((cfg.get("environment") or {}).get("deck") != "classic6"
            and latest is None and not _has(rows, "deck_score", "deck_at_cap")):
        return
    status = _status_line(cfg, rows or [{"update": reports[-1][0] if reports else 0}], main_rows)
    keys = tuple((deck, DECK_LABELS[deck]) for deck in CLASSIC6)
    fine = tuple((f"aux_deck_acc_rev{suffix}", label) for suffix, label in
                 (("0", "0 rev"), ("1", "1 rev"), ("2", "2 rev"), ("3", "3 rev"), ("4p", "≥4 rev")))
    coarse = (("aux_deck_acc_rev0_3", "0–3 rev"), ("aux_deck_acc_rev4_7", "4–7 rev"),
              ("aux_deck_acc_rev8_8", "8 rev"))
    aux = fine if _has(main_rows, *(key for key, _ in fine)) else coarse
    pending = "Awaiting directed multideck evaluation"

    def plot(plt):
        fig, ax = _grid_figure(plt, 2, 3, "Multi-Deck Evaluation & Diagnostics", status, cell_w=5.2, cell_h=4.1,
                               mosaic=(("script", "matrix", "matrix"), ("score", "cap", "aux")))
        _series(ax["script"], "Score vs Scripted Bot by Deck", script_rows, keys, normalized=True,
                pending="Awaiting full-deck bot evaluation" if script_rows else pending)
        _matchup_heatmap(fig, ax["matrix"], latest, pending)
        for panel, metric, title in (("score", "deck_score", "Self-Play Score by Deck"),
                                     ("cap", "deck_at_cap", "Self-Play Cap-Elixir Rate by Deck")):
            data = [{"update": row["update"], **(row.get(metric) or {})} for row in main_rows]
            _series(ax[panel], title, data, keys, normalized=True)
        for panel in ("script", "score"):
            if ax[panel].lines:
                ax[panel].axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
        _series(ax["aux"], "Enemy Deck Accuracy by Revealed Cards", main_rows, aux, normalized=True)
        return fig

    figure(output / "plots" / "multideck.png", plot)


def plot_training(output, rows, cfg, status, role_tag):
    sp = cfg.get("selfplay") or {}
    train = cfg.get("train") or {}

    def plot(plt):
        from matplotlib.ticker import StrMethodFormatter

        fig, ax = _grid_figure(plt, 3, 4, f"Training Diagnostics{role_tag}", status)

        def series(panel, title, keys, **kwargs):
            return _series(ax[panel], title, rows, keys, **kwargs)

        def reference(panel, value):
            ax[panel].axhline(value, ls="--", c=REFERENCE, lw=1.0)

        series(0, "Total & Policy Loss", (("loss", "Total Loss"),), right=(("policy_loss", "Policy Loss"),))
        if _has(rows, "critic_win_bce", "critic_margin_ce", "critic_shape_ce", "aux_distill_loss"):
            series(1, "Privileged Critic & Value Losses",
                   (("critic_win_bce", "Critic Win BCE"), ("aux_distill_loss", "Distill BCE")),
                   right=(("critic_margin_ce", "Margin CE"), ("critic_shape_ce", "Shape CE")))
        else:
            values = [r | {"actor_bce": r.get("actor_value_bce", r.get("value_bce"))} for r in rows]
            _series(ax[1], "Value Prediction BCE", values, (("actor_bce", "Actor BCE"),))

        if _has(rows, "aux_cycle_acc", "aux_hand_acc", "aux_cycle_acc_rev8",
                "aux_hand_acc_rev4", "aux_elixir_mae"):
            series(2, "Auxiliary Accuracy & Elixir Error",
                   (("aux_cycle_acc", "8-Card Cycle"), ("aux_hand_acc", "Top-4 Hand"),
                    ("aux_deck_acc", "Top-8 Deck"),
                    ("aux_cycle_acc_rev8", "Cycle (8 rev)"), ("aux_hand_acc_rev4", "Hand (≥4 rev)")),
                   normalized=True, right=(("aux_elixir_mae", "Elixir Diff MAE"),))
        else:
            series(2, "Auxiliary Supervision", (("aux_loss", "Aux Loss"),))
        series(3, "Anchor KL & SGD Completion", (("anchor_kl", "Anchor KL"),),
               right=(("sgd_completion", "SGD Completion"),), right_normalized=True)
        if train.get("kl_limit"):
            reference(3, train["kl_limit"])

        head_kl = (("emagnet_kl_cmd", "Command"), ("emagnet_kl_pos", "Position"))
        magnet_loss = () if _has(rows, *(key for key, _ in head_kl)) else (("magnet_loss", "Magnet Loss"),)
        series(4, "Magnet KL (Joint & Per-Head)", (("emagnet_kl", "Joint"), *head_kl), right=magnet_loss)
        if sp.get("magnet_mode", "none") != "none" and sp.get("magnet_warmup"):
            warmup = sp["magnet_warmup"] * (3 if role_tag else 1)
            if rows[-1]["update"] >= warmup * 0.5:
                ax[4].axvline(warmup, ls="--", c=REFERENCE, lw=1.0)

        ent = [r | {"cmd_entropy": r.get("cond_entropy_cmd", r.get("entropy_cmd"))} for r in rows]
        norm = _has(rows, "norm_entropy_pos")
        pos = ("norm_entropy_pos", "Norm. Position") if norm else ("entropy_pos", "Position (nats)")
        _series(ax[5], "Policy & Normalized Position Entropy" if norm else "Command & Position Entropy",
                ent, (("cmd_entropy", "Command (nats)"),), right=(pos,), right_normalized=norm)
        series(6, "RIPO / PPO Clip Fraction", (("clip_fraction", "Total"), ("clip_idle", "Idle / WAIT"),
                                               ("clip_active", "Active Play")), percent=True)

        grad, pfsp = 8, 9
        series(7, "LR & Prior / Shaping Schedule", (("lr", "LR"),), fmt=".2e",
               right=(("prior_cmd_alpha", "Cmd Prior"), ("prior_slot_alpha", "Slot Prior"),
                      ("prior_pos_alpha", "Pos Prior"), ("slot_floor", "Slot Floor"),
                      ("shape_weight_scaled", "Shape ×0.1")))
        series(10, "Update Wall Time Breakdown (s)", (("sample_seconds", "Sample"), ("train_seconds", "Train")), fmt=".2f")
        throughput = (("env_steps_per_sec", "Env Steps/s"),)
        lr_panel = 7
        ax[lr_panel].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        series(grad, "Gradient Norm", (("grad_norm", "Pre-Clip"),))
        if train.get("grad_clip"):
            reference(grad, train["grad_clip"])
        pool = (("pfsp_min", "Min"), ("pfsp_mean", "Mean"), ("pfsp_weighted_score", "Weighted"),
                ("pfsp_score", "Batch"), ("historical_ratio_eff", "Hist Ratio"))
        if _has(rows, "pfsp_min", "pfsp_mean", "pfsp_score"):
            series(pfsp, "PFSP Opponent Pool", pool, normalized=True)
            reference(pfsp, 0.5)
        else:
            series(pfsp, "Completed Episodes per Update", (("episodes", "Episodes"),), fmt=".0f")
        second = series(11, "Throughput & Peak VRAM", throughput, fmt=",.0f",
                        right=(("vram_gib", "VRAM GiB"),), right_fmt=".2f")
        ax[11].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if second is not None:
            second.set_ylabel("GiB")
        return fig

    figure(output / "plots" / "training.png", plot)


def plot_run(output):
    output = Path(output)
    source = output / "metrics.jsonl"
    raw_rows = []
    if source.is_file():
        with source.open() as stream:
            raw_rows = [json.loads(row) for row in stream if row.strip()]
    rows = [_derive_row(r) for r in raw_rows]
    cfg = _load_config(output)
    has_phases = any("phase" in r for r in rows)
    main_rows = ([r for r in rows if r.get("phase") == "main"] if has_phases else rows) or rows
    reports = _evaluation_reports(output)
    plot_evaluation(output, cfg, rows, main_rows, reports)
    plot_multideck(output, cfg, rows, main_rows, reports)
    if not rows:
        return
    status = _status_line(cfg, rows, main_rows)
    role_tag = " (Main)" if has_phases else ""
    plot_training(output, main_rows, cfg, status, role_tag)
    plot_tactics(output, main_rows, status, role_tag)
    if has_phases or any("selfplay_games" in r for r in rows):
        plot_league(output, rows, cfg, status)
    population = output / "population.json"
    if population.exists():
        plot_population(output, read_json(population))


def plot_tactics(output: Path, main_rows: list[dict], status: str, role_tag: str):
    def plot_cr(plt):
        fig, ax = _grid_figure(plt, 3, 3, f"CR Elixir & Spatial Diagnostics{role_tag}", status, cell_w=5.5, cell_h=3.6)
        cards = tuple(dict.fromkeys(name for r in main_rows for name in (r.get("card_plays") or {})))
        ent_cards = tuple(dict.fromkeys(key.removeprefix("card_ent_") for r in main_rows for key in r
                                       if key.startswith("card_ent_")))
        play_rows = [r | {f"plays_{name}": count for name, count in (r.get("card_plays") or {}).items()}
                     for r in main_rows]
        _series(ax[0], "Elixir Tempo: Active WAIT & Play Elixir", main_rows, (("active_wait", "Active WAIT"),),
                normalized=True, right=(("elixir_at_play", "Play Elixir"),), right_fmt=".2f")
        _series(ax[1], "High & Capped Elixir Frame Share", main_rows,
                (("elixir8_fraction", "≥8 Elixir"), ("at_cap", "Capped ≥9.99")), percent=True)
        ax[1].set_ylim(bottom=0.0)
        _series(ax[2], "Match Duration & Draw Rate", main_rows, (("match_duration_s", "Duration (s)"),), fmt=".1f",
                right=(("draw_rate", "Draw Rate"),), right_normalized=True)
        if _has(main_rows, "match_duration_s"):
            ax[2].axhline(180, ls="--", c=REFERENCE, lw=1.0)
        _series(ax[3], "Card Plays per Match (per Seat)", play_rows, tuple((f"plays_{name}", name) for name in cards),
                fmt=".2f", legend_columns=2)
        # Keep each card's color aligned with the play-count panel when it is observed.
        ordered_cards = tuple(dict.fromkeys((*cards, *ent_cards)))
        _series(ax[4], "Normalized Position Entropy by Card", main_rows, tuple((f"card_ent_{name}", name) for name in ordered_cards),
                normalized=True, legend_columns=2)
        _series(ax[5], "Post-Grace Capped WAIT & Penalty", main_rows,
                (("cap_wait_paid_rate", "Paid WAIT / Choice"),), normalized=True,
                right=(("cap_wait_loss", "Cap Penalty"),), right_fmt=".2g")
        _series(ax[6], "Card Plays by Family", main_rows,
                (("family_troop_share", "Troop"), ("family_building_share", "Building"),
                 ("family_spell_share", "Spell")), normalized=True)
        _series(ax[7], "Left-Half Placement Share (Dashed 50%)", main_rows,
                (("play_all_left_share", "All"), ("play_troop_left_share", "Troop"),
                 ("play_building_left_share", "Building"), ("play_spell_left_share", "Spell")), normalized=True)
        ax[7].axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
        families = (("ent_pos_troop", "Troop"), ("ent_pos_building", "Building"), ("ent_pos_spell", "Spell"))
        if not _has(main_rows, *(key for key, _ in families)):
            families = (("norm_entropy_pos", "Overall"),)
        _series(ax[8], "Normalized Position Entropy by Family", main_rows, families, normalized=True)
        return fig

    figure(output / "plots" / "tactics.png", plot_cr)


def plot_league(output, rows, cfg=None, status=None):
    output = Path(output)
    cfg = cfg if cfg is not None else _load_config(output)
    main = [r for r in rows if r.get("phase", "main") == "main"]
    main_exp = [r for r in rows if r.get("phase") == "main-exploiter"]
    league_exp = [r for r in rows if r.get("phase") == "league-exploiter"]
    status = status or _status_line(cfg, rows, main or rows)
    evaluations = _evaluation_reports(output)

    def plot(plt):
        from matplotlib.ticker import PercentFormatter

        fig, axes = _grid_figure(plt, 3, 2, "League Anti-Regression & Population Play", status, cell_w=6.2, cell_h=3.6)
        bots, history, pfsp, admissions, entropy, kl = axes

        bot_i = hist_i = 0
        latest_hist = {}
        for name in sorted({key for _, report in evaluations for key in report}):
            points = [(u, report[name]) for u, report in evaluations if name in report]
            is_hist = "checkpoint" in points[0][1]
            ax = history if is_hist else bots
            color = COLORS[(hist_i if is_hist else bot_i) % len(COLORS)]
            if is_hist:
                hist_i += 1
                latest_hist[name] = points[-1][1]["score"]
            else:
                bot_i += 1
            xs = [u for u, _ in points]
            ys = [r["score"] for _, r in points]
            ax.plot(xs, ys, ".-", color=color, lw=1.8, label=f"{name}  {ys[-1]:.1%}")
            ci = np.asarray([_paired_interval(r["wins"] + 0.5 * r["draws"], r["wins"] + r["draws"] + r["losses"])
                             for _, r in points])
            ax.fill_between(xs, ci[:, 0], ci[:, 1], color=color, alpha=0.14)

        for ax, title in ((bots, "Main Score vs Scripted Bots (95% Paired CI)"),
                          (history, "Main Score vs Archived Main Snapshots")):
            ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", pad=6)
            ax.axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
            ax.set_ylim(-0.03, 1.03)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            _setup_axes(ax, "League Update")
            if ax.lines and len(ax.lines) > 1:
                ax.legend(loc="best", fontsize=8, ncols=2 if len(ax.lines) > 5 else 1)
            else:
                ax.text(0.5, 0.5, "Awaiting evaluation", transform=ax.transAxes, ha="center", color=REFERENCE)
        if latest_hist:
            hardest = min(latest_hist, key=latest_hist.get)
            history.text(0.98, 0.04, f"Hardest Archived · {hardest} · Score {latest_hist[hardest]:.1%}",
                         ha="right", va="bottom", transform=history.transAxes, fontsize=8.5,
                         bbox=dict(facecolor=LEGEND_BG, edgecolor=BORDER, alpha=0.9))

        _series(pfsp, "Main Live Score vs PFSP Pool", main, (("pfsp_score", "PFSP Score"),),
                normalized=True, xlabel="League Update")
        pfsp.axhline(0.5, ls="--", c=REFERENCE, lw=1.0)

        admissions.set_title("Exploiter Admission Evaluation Score", loc="left", fontsize=11, fontweight="semibold", pad=6)
        for i, role in enumerate(("main-exploiter", "league-exploiter")):
            attempts = [r["admission"] for r in rows if r.get("admission", {}).get("role") == role]
            if attempts:
                xs = [a["update"] for a in attempts]
                ys = [a["score"] for a in attempts]
                admissions.plot(xs, ys, "o-", color=COLORS[i], lw=1.8, label=f"{role}  {ys[-1]:.1%}")
        threshold = (cfg.get("selfplay") or {}).get("admission_threshold", 0.55)
        admissions.axhline(threshold, ls="--", c=REFERENCE, lw=1.1, label=f"Threshold {threshold:.0%}")
        admissions.set_ylim(-0.03, 1.03)
        admissions.yaxis.set_major_formatter(PercentFormatter(1.0))
        _setup_axes(admissions, "League Update")
        admissions.legend(loc="best", fontsize=8)
        if len(admissions.lines) == 1:
            admissions.text(0.5, 0.5, "Awaiting generational admission", transform=admissions.transAxes, ha="center", color=REFERENCE)

        entropy.set_title("Role Policy Entropy Comparison (nats)", loc="left", fontsize=11, fontweight="semibold", pad=6)
        ent_handles = []
        for i, (subset, label) in enumerate(((main, "Main"), (main_exp, "Main-Exploiter"),
                                              (league_exp, "League-Exploiter"))):
            xy = [(r["update"], r["policy_entropy"]) for r in subset if r.get("policy_entropy") is not None]
            if xy:
                x, y = zip(*xy)
                ent_handles.append(_trend(entropy, x, y, label, COLORS[i], ".3f"))
        _setup_axes(entropy, "League Update")
        _legend(entropy, ent_handles)
        if not ent_handles:
            entropy.text(0.5, 0.5, "Awaiting data", transform=entropy.transAxes, ha="center", color=REFERENCE)

        _series(kl, "Main Policy Divergence: EMAgnet & Step Anchor KL (nats)", main,
                (("emagnet_kl", "KL(policy ∥ EMAgnet)"), ("anchor_kl", "Step anchor_kl")), xlabel="League Update")
        return fig

    figure(output / "plots" / "league.png", plot)


def plot_population(output, result):
    def plot(plt):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
        labels = result.get("entrants") or [member["id"] for member in result["population"]]
        ax, composition = axes
        image = ax.imshow(result["win_rates"], vmin=0, vmax=1, cmap="coolwarm")
        ax.set(title="Paired Score Matrix", xticks=range(len(labels)), yticks=range(len(labels)),
               xticklabels=labels, yticklabels=labels)
        ax.tick_params(axis="x", labelrotation=35)
        fig.colorbar(image, ax=ax)
        width = 0.36
        composition.bar([i - width / 2 for i in range(len(labels))], result["prd"]["weights"], width, label="PRD")
        composition.bar([i + width / 2 for i in range(len(labels))], result["nash"]["weights"], width, label="Nash")
        composition.set(title="Population Equilibrium Mixture Weights", xticks=range(len(labels)), xticklabels=labels, ylim=(0, 1))
        composition.tick_params(axis="x", labelrotation=35)
        composition.legend(frameon=False)
        return fig

    figure(output / "plots" / "population.png", plot)


def plot_autoelo(output, result):
    def plot(plt):
        timeline = result["timeline"]
        has_time = any(r.get("elapsed") is not None for r in timeline)
        cols = 2 if has_time else 1
        fig, axes = plt.subplots(1, cols, figsize=(7 * cols, 5), layout="constrained")
        axes = (axes,) if cols == 1 else tuple(axes)
        for name in dict.fromkeys(r["arm"] for r in timeline):
            arm = [r for r in timeline if r["arm"] == name]
            axes[0].plot([r["update"] for r in arm], [r["elo"] for r in arm], label=name, marker=".")
            if has_time:
                timed = [r for r in arm if r.get("elapsed") is not None]
                if timed:
                    axes[1].plot([r["elapsed"] / 3600 for r in timed], [r["elo"] for r in timed],
                                 label=name, marker=".")
        axes[0].set(title="Cross-Arm Bradley–Terry Elo (by Update)", xlabel="Update", ylabel="Elo")
        axes[0].legend(frameon=False)
        if has_time:
            axes[1].set(title="Cross-Arm Bradley–Terry Elo (by Wall Time)", xlabel="Wall Time (h)", ylabel="Elo")
            axes[1].legend(frameon=False)
        return fig

    figure(output / "plots" / "elo.png", plot)
    if "final" in result:
        plot_population(output, result["final"])
