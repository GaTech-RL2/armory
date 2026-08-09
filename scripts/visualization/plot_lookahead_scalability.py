from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from evaluation.metrics.loading import load_scheduler_decisions  # noqa: E402

OPS = ["twin", "queue", "fastforward", "evaluate", "expand"]


def load_case(case_dir: pathlib.Path) -> list[dict]:
    case = json.loads((case_dir / "case.json").read_text())
    decisions = load_scheduler_decisions(case_dir / "output")

    rows = []
    seen: set[float] = set()
    for decision in decisions:
        notes = decision["notes"]
        # base.schedule emits one row per dispatched batch with the same notes;
        # started_at identifies the scheduling tick they came from.
        if "search_op_time_s" not in notes or decision["started_at"] in seen:
            continue
        seen.add(decision["started_at"])
        nodes = notes["search_nodes_visited"]
        rows.append(
            {
                "run_id": case["run_id"],
                "num_robots": case["num_robots"],
                "shape": case["experiment"].removesuffix(f"_{case['num_robots']}_robots"),
                "seed": case["seed"],
                "started_at": decision["started_at"],
                "duration_ms": decision["duration"] * 1e3,
                "slack_ms": notes["slack_s"] * 1e3,
                "search_ms": notes["search_duration_s"] * 1e3,
                "nodes": nodes,
                "search_iters": notes["search_iters"],
                "depth_reached": notes["search_depth_reached"],
                "done": notes["search_done"],
                "branching": notes["search_frontier_pushes"] / nodes if nodes else float("nan"),
                "us_per_node": notes["search_duration_s"] / nodes * 1e6 if nodes else float("nan"),
                "max_node_us": notes["search_max_node_time_s"] * 1e6,
                **{
                    f"{op}_us_per_node": notes["search_op_time_s"][op] / nodes * 1e6 if nodes else 0
                    for op in OPS
                },
            }
        )
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["shape", "num_robots"])
    summary = grouped.agg(
        ticks=("nodes", "size"),
        nodes_median=("nodes", "median"),
        nodes_max=("nodes", "max"),
        us_per_node_median=("us_per_node", "median"),
        us_per_node_p95=("us_per_node", lambda s: s.quantile(0.95)),
        max_node_us=("max_node_us", "max"),
        search_ms_median=("search_ms", "median"),
        search_ms_p95=("search_ms", lambda s: s.quantile(0.95)),
        slack_ms_median=("slack_ms", "median"),
        depth_median=("depth_reached", "median"),
        branching_median=("branching", "median"),
        done_frac=("done", "mean"),
        **{f"{op}_us": (f"{op}_us_per_node", "median") for op in OPS},
    ).reset_index()
    return summary.sort_values(["shape", "num_robots"])


def plot(df: pd.DataFrame, summary: pd.DataFrame, out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes = sorted(summary["shape"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for shape in shapes:
        rows = summary[summary["shape"] == shape]
        axes[0].plot(rows["num_robots"], rows["us_per_node_median"], marker="o", label=shape)
        axes[0].fill_between(
            rows["num_robots"], rows["us_per_node_median"], rows["us_per_node_p95"], alpha=0.15
        )
        axes[1].plot(rows["num_robots"], rows["nodes_median"], marker="o", label=shape)
        axes[1].fill_between(
            rows["num_robots"], rows["nodes_median"], rows["nodes_max"], alpha=0.15
        )
        axes[2].plot(rows["num_robots"], rows["search_ms_median"], marker="o", label=shape)
        axes[2].plot(
            rows["num_robots"],
            rows["slack_ms_median"],
            marker="x",
            linestyle="--",
            label=f"{shape} slack",
        )
    axes[0].set(xlabel="robots", ylabel="us / node", title="Per-node search cost (median, p95 band)")
    axes[1].set(xlabel="robots", ylabel="nodes", title="Nodes visited per tick (median, max band)")
    axes[2].set(xlabel="robots", ylabel="ms", title="Search time vs available slack")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "lookahead_scalability.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(shapes), figsize=(6 * len(shapes), 4.5), squeeze=False)
    for ax, shape in zip(axes[0], shapes):
        rows = summary[summary["shape"] == shape]
        ax.stackplot(
            rows["num_robots"],
            *[rows[f"{op}_us"] for op in OPS],
            labels=OPS,
        )
        ax.set(xlabel="robots", ylabel="us / node", title=f"Per-node cost breakdown ({shape})")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "lookahead_op_breakdown.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path)
    args = parser.parse_args()

    case_dirs = sorted(p.parent for p in args.run_dir.glob("**/case.json"))
    if not case_dirs:
        raise SystemExit(f"No case.json under {args.run_dir}")

    df = pd.DataFrame([row for case_dir in case_dirs for row in load_case(case_dir)])
    if df.empty:
        raise SystemExit(
            f"No instrumented lookahead decisions under {args.run_dir}; "
            "is this a lookahead-actions sweep run after the instrumentation commit?"
        )

    out_dir = args.out_dir or args.run_dir / "plots"
    summary = summarize(df)
    print(
        summary.set_index(["shape", "num_robots"]).T.to_string(float_format=lambda v: f"{v:.2f}")
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "lookahead_ticks.csv", index=False)
    summary.to_csv(out_dir / "lookahead_scalability.csv", index=False)
    plot(df, summary, out_dir)
    print(f"\nwrote {out_dir}/lookahead_{{ticks,scalability}}.csv and plots")


if __name__ == "__main__":
    main()
