"""One Dark training, tactical, league and population dashboards."""

import json
import math
from pathlib import Path

import numpy as np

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


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    installed = {font.name for font in font_manager.fontManager.ttflist}
    if "Noto Sans CJK SC" not in installed and "Noto Sans CJK JP" in installed:
        try:
            from fontTools.ttLib import TTCollection

            source = Path(font_manager.findfont("Noto Sans CJK JP"))
            if source.suffix.lower() == ".ttc":
                target = Path(matplotlib.get_cachedir()) / "NotoSansCJK-SC.otf"
                if not target.exists():
                    collection = TTCollection(source, lazy=True)
                    try:
                        face = next((f for f in collection.fonts if f["name"].getBestFamilyName() == "Noto Sans CJK SC"), None)
                        if face is not None:
                            atomic(target, face.save)
                    finally:
                        collection.close()
                if target.exists():
                    font_manager.fontManager.addfont(target)
                    installed.add("Noto Sans CJK SC")
        except Exception:
            pass
    candidates = ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "WenQuanYi Zen Hei",
                  "Noto Sans CJK JP", "DejaVu Sans")
    families = [name for name in candidates if name in installed] or ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": families,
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


def _wilson(wins, games, z=1.96):
    if games <= 0:
        return 0.0, 1.0
    p = wins / games
    denom = 1.0 + z * z / games
    center = (p + z * z / (2.0 * games)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * games)) / games) / denom
    return max(0.0, center - half), min(1.0, center + half)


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


def _setup_axes(ax, xlabel="更新轮次"):
    from matplotlib.ticker import MaxNLocator

    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6, min_n_ticks=1))
    ax.grid(alpha=0.65)
    ax.set_axisbelow(True)


def _series(ax, title, data, keys, *, normalized=False, percent=False, fmt=None, right=(),
            right_normalized=False, right_percent=False, right_fmt=None, xlabel="更新轮次",
            legend_columns=None, pending="等待数据"):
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


def _grid_figure(plt, rows_n, cols_n, title, status, *, cell_w=4.7, cell_h=3.2):
    height = rows_n * cell_h
    fig = plt.figure(figsize=(cols_n * cell_w, height + 0.85), layout="constrained")
    header, body = fig.subfigures(2, 1, height_ratios=(0.82, height))
    header.text(0.5, 0.68, title, ha="center", va="center", fontsize=17, color=TITLE, fontweight="bold")
    header.text(0.5, 0.22, status, ha="center", va="center", fontsize=10, color=FOREGROUND)
    axes = body.subplots(rows_n, cols_n, squeeze=False)
    return fig, axes.ravel()


def _load_config(output: Path) -> dict:
    path = output / "config.json"
    return read_json(path) if path.is_file() else {}


def _status_line(cfg: dict, rows: list[dict], main_rows: list[dict]) -> str:
    latest = rows[-1] if rows else {}
    latest_main = main_rows[-1] if main_rows else latest
    parts = [f"第 {latest.get('update', 0):,} 轮"]
    if latest.get("elapsed") is not None:
        parts.append(f"已运行 {latest['elapsed'] / 3600:.2f}h")
    env = cfg.get("environment") or {}
    game = env.get("game")
    if game:
        detail = env.get("deck") if game == "cr" else ",".join(env.get("champions") or ())
        parts.append(f"{game}:{detail}" if detail else game)
    sp = cfg.get("selfplay") or {}
    recipe = " / ".join(filter(None, (sp.get("league_mode"), sp.get("surrogate"), sp.get("magnet_mode"))))
    if recipe:
        parts.append(recipe)
    if latest_main.get("lr") is not None:
        parts.append(f"lr={latest_main['lr']:.2e}")
    if latest_main.get("env_steps_per_sec") is not None:
        parts.append(f"吞吐 {latest_main['env_steps_per_sec']:,.0f} 步/秒")
    elif latest_main.get("decisions") and latest_main.get("sample_seconds"):
        total = (latest_main.get("sample_seconds") or 0.0) + (latest_main.get("train_seconds") or 0.0)
        if total > 0:
            parts.append(f"决策 {latest_main['decisions'] / total:,.0f}/秒")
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
    if "kill_rate" not in enriched and row.get("kill") is not None:
        enriched["kill_rate"] = row["kill"]
        enriched["timeout_rate"] = 1.0 - row["kill"]
    if "q_cast" not in enriched and all(row.get(f"q{i}_cast") is not None for i in (1, 2, 3)):
        enriched["q_cast"] = sum(row[f"q{i}_cast"] for i in (1, 2, 3))
    for i in (1, 2, 3):
        if f"q{i}_hit_per_q{i}_cast" in row:
            enriched[f"q{i}_hit_rate"] = row[f"q{i}_hit_per_q{i}_cast"]
        if f"q{i}_sweet_per_q{i}_cast" in row:
            enriched[f"q{i}_sweet_rate"] = row[f"q{i}_sweet_per_q{i}_cast"]
    if "w_hit_per_w_cast" in row:
        enriched["w_hit_rate"] = row["w_hit_per_w_cast"]
    if "w_pull_per_w_hit" in row:
        enriched["w_pull_rate"] = row["w_pull_per_w_hit"]
    if "r_time_per_r_cast" in row:
        enriched["r_time_mean"] = row["r_time_per_r_cast"]
    if "r_hp_per_r_cast" in row:
        enriched["r_hp_mean"] = row["r_hp_per_r_cast"]
    for key in ("aa_hit", "passive_hit", "q_cast"):
        if enriched.get(key) is not None:
            enriched[f"{key}_seat"] = enriched[key] / 2.0
    return enriched


def _evaluation_reports(output):
    return [(int(path.stem.removeprefix("update-")), read_json(path))
            for path in sorted((output / "evaluation").glob("update-*.json"))]


def plot_evaluation(output, cfg, rows, main_rows):
    from matplotlib.ticker import PercentFormatter

    reports = _evaluation_reports(output)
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
        fig, ax = _grid_figure(plt, 2, 2, "固定种子评测与种群博弈", status, cell_w=6.2, cell_h=4.0)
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
                low, high = zip(*[_wilson(w, g) for w, g in zip(wins, games)])
                if len(x) == 1:
                    ax[0].vlines(x, low, high, color=color, alpha=0.55, lw=1.4)
                else:
                    ax[0].fill_between(x, low, high, color=color, alpha=0.16)
        ax[0].set_title("EMA 对固定脚本胜率（含 95% Wilson 区间）", loc="left", fontsize=11, fontweight="semibold")
        ax[0].set_ylim(0.0, 1.0)
        ax[0].yaxis.set_major_formatter(PercentFormatter(1.0))
        ax[0].axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
        _setup_axes(ax[0])
        _legend(ax[0], handles)
        if not handles:
            ax[0].text(0.5, 0.5, "等待脚本评测", ha="center", va="center", color=REFERENCE,
                       transform=ax[0].transAxes)

        _series(ax[1], "全局 Bradley–Terry Elo", timeline, (("global_elo", "全局 Elo"),),
                fmt=".0f", pending="等待历史快照")
        _series(ax[2], "种群纳什均衡可利用度", timeline,
                (("restricted_gap", "受限纳什间隔"), ("worst_response_adv", "最新 EMA 最坏对策劣势")),
                percent=True, pending="等待历史快照")
        ax[2].axhline(0.0, ls="--", c=REFERENCE, lw=1.0)
        ax[2].set_ylim(bottom=0.0)
        _series(ax[3], "EMA 对历史快照得分率（防退化监控）", historical,
                (("hist_mean_score", "平均历史得分"), ("hist_min_score", "最差历史得分")),
                normalized=True, pending="等待历史快照")
        ax[3].axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
        hardest = next((r for r in reversed(historical) if r.get("hist_min_score") is not None), None)
        if hardest:
            number = hardest.get("hardest_update")
            label = f"第 {number} 轮" if number is not None else hardest.get("hardest_name", "历史对手")
            ax[3].text(0.98, 0.04, f"最难快照 · {label} · 得分 {hardest['hist_min_score']:.1%}",
                       ha="right", va="bottom", transform=ax[3].transAxes, fontsize=8.5,
                       bbox=dict(facecolor=LEGEND_BG, edgecolor=BORDER, alpha=0.9))
        return fig

    figure(output / "plots" / "evaluation.png", plot)


def _has(rows, *keys):
    return any(row.get(key) is not None for row in rows for key in keys)


def plot_training(output, rows, cfg, game, status, role_tag):
    sp = cfg.get("selfplay") or {}
    train = cfg.get("train") or {}

    def plot(plt):
        from matplotlib.ticker import StrMethodFormatter

        fig, ax = _grid_figure(plt, 3, 4, f"训练诊断{role_tag}", status)
        cr = game == "cr"

        def series(panel, title, keys, **kwargs):
            return _series(ax[panel], title, rows, keys, **kwargs)

        def reference(panel, value):
            ax[panel].axhline(value, ls="--", c=REFERENCE, lw=1.0)

        series(0, "总损失与策略损失", (("loss", "总损失"),), right=(("policy_loss", "策略损失"),))
        values = [r | {"actor_bce": r.get("actor_value_bce", r.get("value_bce"))} for r in rows]
        keys = (("actor_bce", "Actor BCE"),)
        if not cr:
            keys += (("priv_value_bce", "特权 Critic BCE"),)
        _series(ax[1], "价值预测 BCE", values, keys)

        if cr:
            if _has(rows, "aux_cycle_acc", "aux_hand_acc", "aux_elixir_mae"):
                series(2, "辅助表征精度与圣水误差", (("aux_cycle_acc", "8 卡循环"), ("aux_hand_acc", "Top-4 手牌")),
                       normalized=True, right=(("aux_elixir_mae", "圣水差 MAE"),))
            else:
                series(2, "辅助表征监督", (("aux_loss", "辅助损失"),))
            series(3, "锚定 KL 与 SGD 完成率", (("anchor_kl", "锚定 KL"),),
                   right=(("sgd_completion", "SGD 完成率"),), right_normalized=True)
            if train.get("kl_limit"):
                reference(3, train["kl_limit"])
        else:
            if _has(rows, "aux_belief_loss", "aux_hp_loss"):
                series(2, "辅助表征监督", (("aux_belief_loss", "敌情表征"),),
                       right=(("aux_hp_loss", "血量预测"),))
            else:
                series(2, "辅助表征监督", (("aux_loss", "辅助损失"),))
            series(3, "锚定 KL 与目标区间", (("anchor_kl", "锚定 KL"),))
            if train.get("kl_target_high"):
                ax[3].axhspan(train.get("kl_target_low", 0.0), train["kl_target_high"], color=COLORS[1], alpha=0.15)
            elif train.get("kl_target"):
                reference(3, train["kl_target"])

        head_kl = ((("emagnet_kl_pos", "落点"),) if cr else
                   (("emagnet_kl_dir", "方向"), ("emagnet_kl_dist", "距离")))
        if game == "lol_toplane":
            head_kl += (("emagnet_kl_shop", "商店"),)
        head_kl = (("emagnet_kl_cmd", "指令"), *head_kl)
        magnet_loss = () if _has(rows, *(key for key, _ in head_kl)) else (("magnet_loss", "磁铁损失"),)
        series(4, "磁铁 KL（联合与分头）", (("emagnet_kl", "联合"), *head_kl), right=magnet_loss)
        if sp.get("magnet_mode", "none") != "none" and sp.get("magnet_warmup"):
            warmup = sp["magnet_warmup"] * (3 if role_tag else 1)
            if rows[-1]["update"] >= warmup * 0.5:
                ax[4].axvline(warmup, ls="--", c=REFERENCE, lw=1.0)

        if cr:
            ent = [r | {"cmd_entropy": r.get("cond_entropy_cmd", r.get("entropy_cmd"))} for r in rows]
            norm = _has(rows, "norm_entropy_pos")
            pos = ("norm_entropy_pos", "归一化落点") if norm else ("entropy_pos", "落点（nats）")
            _series(ax[5], "策略熵与归一化落点熵" if norm else "指令与落点策略熵",
                    ent, (("cmd_entropy", "指令（nats）"),), right=(pos,), right_normalized=norm)
        else:
            keys = (("cond_entropy_cmd", "指令 ln 11"), ("cond_entropy_move", "移动 ln 32"),
                    ("cond_entropy_skill", "技能 ln 32"), ("cond_entropy_dist", "距离 ln 5"))
            if not _has(rows, *(key for key, _ in keys)):
                keys = (("entropy_cmd", "指令"), ("entropy_dir", "方向"),
                        ("entropy_dist", "距离"), ("entropy_shop", "商店"))
            series(5, "条件策略熵（虚线为均匀上限）", keys)
            for size in (11, 32, 5):
                reference(5, math.log(size))
        series(6, "RIPO / PPO 裁剪率", (("clip_fraction", "总体"), ("clip_idle", "空闲/等待"),
                                       ("clip_active", "主动动作")), percent=True)

        grad, pfsp = (8, 9) if cr else (9, 10)
        if cr:
            series(7, "学习率与先验/塑形退火日程", (("lr", "学习率"),), fmt=".2e",
                   right=(("prior_cmd_alpha", "指令先验"), ("prior_slot_alpha", "手牌先验"),
                          ("prior_pos_alpha", "落点先验"), ("slot_floor", "手牌下限"),
                          ("shape_weight_scaled", "塑形 ×0.1")))
            series(10, "单轮耗时拆分（秒）", (("sample_seconds", "采样"), ("train_seconds", "训练")), fmt=".2f")
            throughput = (("env_steps_per_sec", "环境步/秒"),)
            lr_panel = 7
        else:
            series(7, "动作指令占比",
                   tuple((f"cmd_{cmd.lower()}_share", cmd) for cmd in ("MOVE", "AA", "Q", "W", "E", "R", "FLASH")),
                   normalized=True)
            series(8, "自适应学习率", (("lr", "学习率"),), fmt=".2e",
                   right=(("lr_factor", "倍率"),), right_fmt=".2f")
            throughput = (("sample_steps_per_sec", "采样步/秒"), ("train_steps_per_sec", "训练步/秒"))
            lr_panel = 8
        ax[lr_panel].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        series(grad, "梯度范数", (("grad_norm", "裁剪前"),))
        if train.get("grad_clip"):
            reference(grad, train["grad_clip"])
        pool = (("pfsp_min", "最低"), ("pfsp_mean", "平均"), ("pfsp_score", "当轮"))
        if _has(rows, *(key for key, _ in pool)):
            series(pfsp, "PFSP 对手池平滑胜率", pool, normalized=True)
            reference(pfsp, 0.5)
        else:
            series(pfsp, "每轮完赛局数", (("episodes", "完赛局数"),), fmt=".0f")
        second = series(11, "系统吞吐与峰值显存", throughput, fmt=",.0f",
                        right=(("vram_gib", "显存 GiB"),), right_fmt=".2f")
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
    plot_evaluation(output, cfg, rows, main_rows)
    if not rows:
        return
    status = _status_line(cfg, rows, main_rows)
    game = (cfg.get("environment") or {}).get("game")
    if not game:
        if _has(main_rows, "entropy_pos", "norm_entropy_pos", "active_wait"):
            game = "cr"
        elif _has(main_rows, "entropy_dir", "cond_entropy_move", "cmd_move_share"):
            game = "lol"
    role_tag = "（Main 主策略）" if has_phases else ""
    plot_training(output, main_rows, cfg, game, status, role_tag)
    if game in {"lol", "cr"}:
        plot_tactics(output, main_rows, game, status, role_tag)
    if has_phases or any("selfplay_games" in r for r in rows):
        plot_league(output, rows, cfg, status)
    population = output / "population.json"
    if population.exists():
        plot_population(output, read_json(population))


def plot_tactics(output: Path, main_rows: list[dict], game: str, status: str, role_tag: str):
    if game == "lol":
        tactic_rows = [r for r in main_rows if (r.get("episodes") or 0) > 0]

        def plot_lol(plt):
            from matplotlib.ticker import MaxNLocator

            fig, ax = _grid_figure(plt, 3, 4, f"LoL 剑魔战术演化{role_tag}", status)
            _series(ax[0], "终局原因", tactic_rows, (("kill_rate", "击杀"), ("timeout_rate", "超时")), normalized=True)
            _series(ax[1], "平均局时（秒）", tactic_rows, (("duration", "局时"),), fmt=".1f")
            ax[1].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            _series(ax[2], "平均交战间距（码）", tactic_rows,
                    (("distance", "整局"), ("tail_distance", "末段 15 秒")), fmt=".0f")
            _series(ax[3], "Q 命中率", tactic_rows,
                    (("q1_hit_rate", "Q1"), ("q2_hit_rate", "Q2"), ("q3_hit_rate", "Q3")), normalized=True)
            _series(ax[4], "Q 甜点率", tactic_rows,
                    (("q1_sweet_rate", "Q1"), ("q2_sweet_rate", "Q2"), ("q3_sweet_rate", "Q3")), normalized=True)
            _series(ax[5], "Q 联动次数（每局）", tactic_rows, (("qe", "Q-E"), ("qflash", "Q-闪现")), fmt=".2f")
            _series(ax[6], "场均攻击与 Q 施放（每席）", tactic_rows,
                    (("aa_hit_seat", "普攻命中"), ("passive_hit_seat", "被动触发"), ("q_cast_seat", "Q 施放")), fmt=".1f")
            _series(ax[7], "E 用途分布", tactic_rows,
                    (("e_early_share", "Q 早期"), ("e_late_share", "Q 后期"),
                     ("e_defense_share", "防守"), ("e_other_share", "其他")), normalized=True)
            _series(ax[8], "E / 闪现距离（五档归一化）", main_rows,
                    (("e_dist_mean", "E"), ("flash_dist_mean", "闪现")), normalized=True)
            _series(ax[9], "W 命中与拉回率", tactic_rows,
                    (("w_hit_rate", "命中 / 施放"), ("w_pull_rate", "拉回 / 命中")), normalized=True)
            _series(ax[10], "R 时机与开启血量占比", tactic_rows, (("r_time_mean", "开启时刻（秒）"),), fmt=".1f",
                    right=(("r_hp_mean", "血量占比"),), right_normalized=True)
            ax[10].set_ylim(bottom=0.0)
            _series(ax[11], "闪现用途分布", tactic_rows,
                    (("flash_offense_share", "进攻"), ("flash_defense_share", "防守")), normalized=True)
            return fig

        figure(output / "plots" / "tactics.png", plot_lol)
        return

    def plot_cr(plt):
        fig, ax = _grid_figure(plt, 3, 3, f"CR 圣水与空间诊断{role_tag}", status, cell_w=5.5, cell_h=3.6)
        cards = tuple(dict.fromkeys(name for r in main_rows for name in (r.get("card_plays") or {})))
        ent_cards = tuple(dict.fromkeys(key.removeprefix("card_ent_") for r in main_rows for key in r
                                       if key.startswith("card_ent_")))
        spells = tuple(dict.fromkeys(key.removeprefix("spell_near_any_") for r in main_rows for key in r
                                     if key.startswith("spell_near_any_")))
        play_rows = [r | {f"plays_{name}": count for name, count in (r.get("card_plays") or {}).items()}
                     for r in main_rows]
        _series(ax[0], "圣水节奏：主动等待与出牌圣水", main_rows, (("active_wait", "主动等待"),),
                normalized=True, right=(("elixir_at_play", "出牌圣水"),), right_fmt=".2f")
        _series(ax[1], "高费与满费帧占比", main_rows,
                (("elixir8_fraction", "≥8 费"), ("at_cap", "满费 ≥9.99")), percent=True)
        ax[1].set_ylim(bottom=0.0)
        _series(ax[2], "平均局时与平局率", main_rows, (("match_duration_s", "局时（秒）"),), fmt=".1f",
                right=(("draw_rate", "平局率"),), right_normalized=True)
        if _has(main_rows, "match_duration_s"):
            ax[2].axhline(180, ls="--", c=REFERENCE, lw=1.0)
        _series(ax[3], "单卡场均出牌次数（每席）", play_rows, tuple((f"plays_{name}", name) for name in cards),
                fmt=".2f", legend_columns=2)
        # Keep each card's color aligned with the play-count panel when it is observed.
        ordered_cards = tuple(dict.fromkeys((*cards, *ent_cards)))
        _series(ax[4], "单卡归一化落点熵", main_rows, tuple((f"card_ent_{name}", name) for name in ordered_cards),
                normalized=True, legend_columns=2)
        spell_keys = tuple((f"spell_near_{metric}_{name}", f"{name} · {label}")
                           for name in spells for metric, label in (("unit", "单位"), ("any", "含塔")))
        _series(ax[5], "分法术近敌率（发令时）", main_rows,
                (("spell_near_enemy_rate", "总体 2.5 格"), *spell_keys), normalized=True)
        _series(ax[6], "各类卡占实际出牌比例", main_rows,
                (("family_troop_share", "兵种"), ("family_building_share", "建筑"),
                 ("family_spell_share", "法术")), normalized=True)
        _series(ax[7], "模型视角 · 左半场出牌占比（虚线 50%）", main_rows,
                (("play_all_left_share", "全部"), ("play_troop_left_share", "兵种"),
                 ("play_building_left_share", "建筑"), ("play_spell_left_share", "法术")), normalized=True)
        ax[7].axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
        families = (("ent_pos_troop", "兵种"), ("ent_pos_building", "建筑"), ("ent_pos_spell", "法术"))
        if not _has(main_rows, *(key for key, _ in families)):
            families = (("norm_entropy_pos", "总体"),)
        _series(ax[8], "各卡类归一化落点熵对比", main_rows, families, normalized=True)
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

        fig, axes = _grid_figure(plt, 3, 2, "联盟抗退化与种群博弈", status, cell_w=6.2, cell_h=3.6)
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
            ci = np.asarray([_wilson(r["wins"] + 0.5 * r["draws"], r["wins"] + r["draws"] + r["losses"])
                             for _, r in points])
            ax.fill_between(xs, ci[:, 0], ci[:, 1], color=color, alpha=0.14)

        for ax, title in ((bots, "Main 对固定脚本胜率（含 95% Wilson 区间）"),
                          (history, "Main 对历史 Main 快照得分率（防退化监控）")):
            ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", pad=6)
            ax.axhline(0.5, ls="--", c=REFERENCE, lw=1.0)
            ax.set_ylim(-0.03, 1.03)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            _setup_axes(ax, "联盟轮次")
            if ax.lines and len(ax.lines) > 1:
                ax.legend(loc="best", fontsize=8, ncols=2 if len(ax.lines) > 5 else 1)
            else:
                ax.text(0.5, 0.5, "等待评测节点", transform=ax.transAxes, ha="center", color=REFERENCE)
        if latest_hist:
            hardest = min(latest_hist, key=latest_hist.get)
            history.text(0.98, 0.04, f"当前最难历史对手 · {hardest} · 得分 {latest_hist[hardest]:.1%}",
                         ha="right", va="bottom", transform=history.transAxes, fontsize=8.5,
                         bbox=dict(facecolor=LEGEND_BG, edgecolor=BORDER, alpha=0.9))

        _series(pfsp, "Main 对 PFSP 采样池实时胜率", main, (("pfsp_score", "PFSP 胜率"),),
                normalized=True, xlabel="联盟轮次")
        pfsp.axhline(0.5, ls="--", c=REFERENCE, lw=1.0)

        admissions.set_title("Exploiter 准入评测得分", loc="left", fontsize=11, fontweight="semibold", pad=6)
        for i, role in enumerate(("main-exploiter", "league-exploiter")):
            attempts = [r["admission"] for r in rows if r.get("admission", {}).get("role") == role]
            if attempts:
                xs = [a["update"] for a in attempts]
                ys = [a["score"] for a in attempts]
                admissions.plot(xs, ys, "o-", color=COLORS[i], lw=1.8, label=f"{role}  {ys[-1]:.1%}")
        threshold = (cfg.get("selfplay") or {}).get("admission_threshold", 0.55)
        admissions.axhline(threshold, ls="--", c=REFERENCE, lw=1.1, label=f"准入阈值 {threshold:.0%}")
        admissions.set_ylim(-0.03, 1.03)
        admissions.yaxis.set_major_formatter(PercentFormatter(1.0))
        _setup_axes(admissions, "联盟轮次")
        admissions.legend(loc="best", fontsize=8)
        if len(admissions.lines) == 1:
            admissions.text(0.5, 0.5, "等待代际准入评测", transform=admissions.transAxes, ha="center", color=REFERENCE)

        entropy.set_title("三角色策略熵对比（nats）", loc="left", fontsize=11, fontweight="semibold", pad=6)
        ent_handles = []
        for i, (subset, label) in enumerate(((main, "Main"), (main_exp, "Main-Exploiter"),
                                              (league_exp, "League-Exploiter"))):
            xy = [(r["update"], r["policy_entropy"]) for r in subset if r.get("policy_entropy") is not None]
            if xy:
                x, y = zip(*xy)
                ent_handles.append(_trend(entropy, x, y, label, COLORS[i], ".3f"))
        _setup_axes(entropy, "联盟轮次")
        _legend(entropy, ent_handles)
        if not ent_handles:
            entropy.text(0.5, 0.5, "等待数据", transform=entropy.transAxes, ha="center", color=REFERENCE)

        _series(kl, "Main 策略散度：EMAgnet KL 与单步锚定 KL（nats）", main,
                (("emagnet_kl", "KL(policy ∥ EMAgnet)"), ("anchor_kl", "单步 anchor_kl")), xlabel="联盟轮次")
        return fig

    figure(output / "plots" / "league.png", plot)


def plot_population(output, result):
    def plot(plt):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
        labels = result.get("entrants") or [member["id"] for member in result["population"]]
        ax, composition = axes
        image = ax.imshow(result["win_rates"], vmin=0, vmax=1, cmap="coolwarm")
        ax.set(title="配对胜率矩阵", xticks=range(len(labels)), yticks=range(len(labels)),
               xticklabels=labels, yticklabels=labels)
        ax.tick_params(axis="x", labelrotation=35)
        fig.colorbar(image, ax=ax)
        width = 0.36
        composition.bar([i - width / 2 for i in range(len(labels))], result["prd"]["weights"], width, label="PRD")
        composition.bar([i + width / 2 for i in range(len(labels))], result["nash"]["weights"], width, label="Nash")
        composition.set(title="种群均衡混合权重", xticks=range(len(labels)), xticklabels=labels, ylim=(0, 1))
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
        axes[0].set(title="跨分支 Bradley–Terry Elo（按轮次）", xlabel="更新轮次", ylabel="Elo")
        axes[0].legend(frameon=False)
        if has_time:
            axes[1].set(title="跨分支 Bradley–Terry Elo（按墙钟时长）", xlabel="墙钟小时", ylabel="Elo")
            axes[1].legend(frameon=False)
        return fig

    figure(output / "plots" / "elo.png", plot)
    if "final" in result:
        plot_population(output, result["final"])
