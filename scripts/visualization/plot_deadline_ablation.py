from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from plot_sweep import DEFAULT_METRICS, _metric_label

MODE_STYLES = {
    "mirror": ("#2a78d6", "o"),
    "arithmetic": ("#eb6834", "s"),
    "client": ("#1baf7a", "^"),
    "fcfs": ("#eda100", "D"),
}


def plot_deadline_ablation(
    results: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    x: str = "num_robots",
    metrics: list[str] | None = None,
) -> list[pathlib.Path]:
    df = pd.read_csv(results)
    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()
    if "deadline_mode" not in df.columns or df["deadline_mode"].nunique() < 2:
        print("Skipping deadline ablation plots: deadline_mode does not vary.")
        return []

    df["shape"] = df["experiment"].str.rsplit("_", n=2).str[0]
    shapes = sorted(df["shape"].unique())
    schedulers = sorted(df["scheduler"].unique())
    modes = [m for m in MODE_STYLES if m in set(df["deadline_mode"])]
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[pathlib.Path] = []
    for metric in [m for m in (metrics or DEFAULT_METRICS) if m in df.columns]:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        fig, axes = plt.subplots(
            len(shapes),
            len(schedulers),
            figsize=(4.8 * len(schedulers), 3.6 * len(shapes)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for i, shape in enumerate(shapes):
            for j, scheduler in enumerate(schedulers):
                ax = axes[i][j]
                cell = df[(df["shape"] == shape) & (df["scheduler"] == scheduler)]
                for mode in modes:
                    color, marker = MODE_STYLES[mode]
                    agg = (
                        cell[cell["deadline_mode"] == mode]
                        .groupby(x)[metric]
                        .agg(["mean", "min", "max"])
                        .reset_index()
                        .sort_values(x)
                    )
                    if agg.empty:
                        continue
                    ax.plot(
                        agg[x].to_numpy(),
                        agg["mean"].to_numpy(),
                        marker=marker,
                        markersize=6,
                        linewidth=2.0,
                        color=color,
                        label=mode,
                    )
                    ax.fill_between(
                        agg[x].to_numpy(),
                        agg["min"].to_numpy(),
                        agg["max"].to_numpy(),
                        alpha=0.15,
                        color=color,
                    )
                ax.set_title(f"{scheduler} / {shape}", fontsize=10)
                ax.grid(True, axis="y", alpha=0.25)
                ax.set_xticks(sorted(df[x].unique()))
                if i == len(shapes) - 1:
                    ax.set_xlabel(x.replace("_", " ").title())
                if j == 0:
                    ax.set_ylabel(_metric_label(metric))
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, title="Deadline mode", loc="upper right", ncol=len(modes))
        fig.suptitle(_metric_label(metric), x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        path = output_dir / f"{metric}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    parser.add_argument("--x", default="num_robots")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    args = parser.parse_args()

    written = plot_deadline_ablation(
        args.results,
        args.output_dir or args.results.parent / "plots" / "deadline_ablation",
        x=args.x,
        metrics=[m.strip() for m in args.metrics.split(",") if m.strip()],
    )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
