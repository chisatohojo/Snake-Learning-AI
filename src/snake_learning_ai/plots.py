"""Generate a portable comparison figure from the saved evaluation metrics."""

from pathlib import Path


def plot_comparison(rows: list[dict], summaries: list[dict], path: Path) -> None:
    try:
        import matplotlib
        from matplotlib.figure import Figure
        from matplotlib.ticker import PercentFormatter
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        raise ValueError('Install charts with pip install -e ".[analysis]"') from error

    ids = [row["policy"] for row in summaries]
    positions = list(range(len(ids)))
    labels = [f'{row["policy"]}  {row["name"]}' for row in summaries]
    scores = [[row["food_eaten"] for row in rows if row["policy"] == name] for name in ids]
    ink, muted, blue, teal = "#162f42", "#496476", "#31779a", "#207965"

    with matplotlib.rc_context({"svg.fonttype": "none", "font.family": "DejaVu Sans", "svg.hashsalt": "snake-grid-v1"}):
        figure = Figure(figsize=(11.5, 8.8), facecolor="#f5f8fa", layout="constrained")
        score_plot, win_plot, efficiency_plot = figure.subplots(3, 1)
        figure.suptitle(f'SnakeGrid baseline comparison · {summaries[0]["episodes"]} shared seeds per policy',
                        color=ink, fontsize=17, fontweight="bold")
        for axis in (score_plot, win_plot, efficiency_plot):
            axis.set_facecolor("#ffffff")
            axis.grid(axis="y", color="#dfe9ed", linewidth=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#b0c4ce")
            axis.set_xlim(-0.6, len(ids) - 0.4)
            axis.set_xticks(positions, labels, fontsize=9, color=muted)
            axis.tick_params(axis="both", length=0, labelcolor=muted)

        score_plot.set_title("Score distribution", color=ink, loc="left", fontweight="bold")
        score_plot.set_ylabel("Food eaten (symlog scale)", color=muted)
        score_plot.set_yscale("symlog", linthresh=5)
        score_plot.boxplot(scores, positions=positions, widths=0.45, patch_artist=True,
                           showfliers=False, manage_ticks=False, boxprops={"facecolor": "#d6eaf3", "color": blue},
                           medianprops={"color": ink, "linewidth": 2})
        for x, group in zip(positions, scores, strict=True):
            jitter = [x + ((index * 37) % 101 - 50) / 240 for index in range(len(group))]
            score_plot.scatter(jitter, group, s=12, color=blue, alpha=0.32, linewidths=0, zorder=3)
        score_plot.set_yticks((0, 2, 5, 15, 50, 150, 400), ("0", "2", "5", "15", "50", "150", "400"))
        score_plot.minorticks_off()
        score_plot.set_ylim(-0.8, 540)

        win_plot.set_title("Board clear rate", color=ink, loc="left", fontweight="bold")
        wins = [row["clear_rate"] for row in summaries]
        bars = win_plot.bar(positions, wins, color=teal, width=0.54)
        win_plot.bar_label(bars, labels=[f"{win:.0%}" for win in wins], padding=3, color=ink)
        win_plot.set_ylim(0, 1.2)
        win_plot.set_yticks((0, 0.25, 0.5, 0.75, 1))
        win_plot.yaxis.set_major_formatter(PercentFormatter(xmax=1))

        efficiency_plot.set_title("Moves per food", color=ink, loc="left", fontweight="bold")
        efficiency_plot.set_ylabel("Mean steps per food", color=muted)
        means = [row["steps_per_food_mean"] for row in summaries]
        bars = efficiency_plot.bar(positions, [value or 0 for value in means], color=blue, width=0.54)
        efficiency_plot.bar_label(bars, labels=[f"{value:.1f}" if value is not None else "n/a" for value in means],
                                  padding=3, color=ink)
        efficiency_plot.set_ylim(0, max((value for value in means if value is not None), default=1) * 1.30)
        counts = [row["episodes"] - row["zero_score_episodes"] for row in summaries]
        efficiency_plot.set_xticks(positions, [f"{label}\n{count} scoring episodes" for label, count in zip(labels, counts)],
                                   fontsize=9, color=muted)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"Title": "SnakeGrid baseline comparison"}
        if path.suffix == ".svg":
            metadata["Date"] = None
        figure.savefig(path, dpi=140, metadata=metadata)
        if path.suffix == ".svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
