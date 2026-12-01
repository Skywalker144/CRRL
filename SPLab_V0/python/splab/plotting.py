"""One Dark plots for committed training and evaluation records."""

import json
from pathlib import Path

from .provenance import atomic, read_json

BACKGROUND = "#282c34"
FOREGROUND = "#abb2bf"
COLORS = ("#61afef", "#c678dd", "#98c379", "#e5c07b", "#e06c75", "#56b6c2")


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
                         "text.color": FOREGROUND, "axes.labelcolor": FOREGROUND,
                         "axes.edgecolor": FOREGROUND, "xtick.color": FOREGROUND, "ytick.color": FOREGROUND,
                         "axes.prop_cycle": plt.cycler(color=COLORS), "grid.alpha": .2,
                         "axes.grid": True, "legend.labelcolor": FOREGROUND})
    return plt


def figure(path, plot):
    plt = pyplot()
    fig = plot(plt)
    try:
        atomic(path, lambda stream: fig.savefig(stream, format="png", dpi=150, bbox_inches="tight"))
    finally:
        plt.close(fig)


def plot_run(output):
    output = Path(output)
    source = output / "metrics.jsonl"
    rows = [json.loads(row) for row in source.read_text().splitlines() if row.strip()]

    def plot(plt):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
        panels = [("Loss", ("loss", "policy_loss", "value_bce")), ("KL", ("anchor_kl", "magnet_loss")),
                  ("Entropy", ("entropy_cmd", "entropy_dir", "entropy_dist", "entropy_pos")),
                  ("Importance clipping", ("clip_fraction", "clip_idle", "clip_active"))]
        for ax, (title, keys) in zip(axes.flat, panels):
            for key in keys:
                if any(key in row for row in rows):
                    ax.plot([row["update"] for row in rows], [row.get(key, float("nan")) for row in rows], label=key)
            ax.set(title=title, xlabel="Update")
            if ax.lines:
                ax.legend(frameon=False)
        return fig

    figure(output / "plots" / "training.png", plot)
    population = output / "population.json"
    if population.exists():
        plot_population(output, read_json(population))


def plot_population(output, result):
    def plot(plt):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        labels = result.get("entrants") or [member["id"] for member in result["population"]]
        ax, composition = axes
        image = ax.imshow(result["win_rates"], vmin=0, vmax=1, cmap="coolwarm")
        ax.set(title="Paired win rate", xticks=range(len(labels)), yticks=range(len(labels)),
               xticklabels=labels, yticklabels=labels)
        ax.tick_params(axis="x", labelrotation=35)
        fig.colorbar(image, ax=ax)
        width = .36
        composition.bar([i - width / 2 for i in range(len(labels))], result["prd"]["weights"], width, label="PRD")
        composition.bar([i + width / 2 for i in range(len(labels))], result["nash"]["weights"], width, label="Nash")
        composition.set(title="Population mixture", xticks=range(len(labels)), xticklabels=labels, ylim=(0, 1))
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
        axes[0].set(title="Cross-arm Bradley–Terry Elo (Updates)", xlabel="Update", ylabel="Elo")
        axes[0].legend(frameon=False)
        if has_time:
            axes[1].set(title="Cross-arm Bradley–Terry Elo (Wall-Clock)", xlabel="Wall-clock hours", ylabel="Elo")
            axes[1].legend(frameon=False)
        return fig

    figure(output / "plots" / "elo.png", plot)
    if "final" in result:
        plot_population(output, result["final"])
