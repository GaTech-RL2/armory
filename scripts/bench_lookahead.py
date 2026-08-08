from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import tyro  # noqa: E402

from armory.scheduling.latency import EMALatencyTracker  # noqa: E402
from armory.scheduling.lookahead_actions import IncrementalSearch  # noqa: E402
from armory.scheduling.mirror import Mirror  # noqa: E402
from armory.serving.rtc import InferType  # noqa: E402
from armory.serving.schemas import SlotRequest  # noqa: E402

SIM_EPOCH_OFFSET = 1_000.0


@dataclasses.dataclass
class Args:
    fleet_sizes: tuple[int, ...] = (5, 10, 15, 20)
    max_batch_size: int = 5
    max_depth: int = 5
    node_budget: int = 2000
    repeats: int = 5
    warmup_batches: int = 20
    control_hz: float = 30.0
    min_horizon: int = 1
    max_horizon: int = 6
    infer_base_s: float = 0.05
    infer_per_item_s: float = 0.01
    observation_latency_s: float = 0.01
    action_latency_s: float = 0.01
    output: pathlib.Path | None = None


def make_tracker(args: Args, robot_ids: list[str]) -> EMALatencyTracker:
    tracker = EMALatencyTracker()
    for size in range(args.max_batch_size + 1):
        tracker.update_infer(size, args.infer_base_s + args.infer_per_item_s * size)
    for robot_id in robot_ids:
        tracker.update_obs(robot_id, args.observation_latency_s, 0.0)
        tracker.update_action_delivery(robot_id, args.action_latency_s, 0.0)
    return tracker


def make_request(args: Args, robot_id: str, timestamp: float) -> SlotRequest:
    return SlotRequest(
        slot_index=0,
        robot_id=robot_id,
        request_id=0,
        arrival_timestamp=timestamp,
        observation_step=0,
        action_index_start=0,
        request_timestamp=timestamp,
        deadline=timestamp,
        min_execution_horizon=args.min_horizon,
        max_execution_horizon=args.max_horizon,
        infer_type=InferType.SYNC,
        params=None,
        noise=None,
        control_hz=args.control_hz,
    )


def make_mirror(args: Args, n_robots: int) -> Mirror:
    robot_ids = [f"robot_{i}" for i in range(n_robots)]
    mirror = Mirror(make_tracker(args, robot_ids))
    # A simulated epoch in the future keeps next_time_server_available off the
    # wall clock, so the warmup advances deterministically.
    epoch = time.time() + SIM_EPOCH_OFFSET
    mirror.last_batch_completed_time = epoch
    for robot_id in robot_ids:
        mirror.receive_request(make_request(args, robot_id, epoch))

    batch_ids = itertools.count(1)
    for _ in range(args.warmup_batches):
        dispatch_time = mirror.next_time_server_available()
        mirror.fast_forward(dispatch_time)
        deadlines = mirror.deadlines()
        schedulable = sorted(
            mirror.schedulable_robot_ids(fast_forward=False), key=lambda rid: deadlines[rid]
        )
        if not schedulable:
            mirror.queue_idle(1.0 / args.control_hz, next(batch_ids), dispatch_time=dispatch_time)
            continue
        mirror.queue_batch(
            schedulable[: args.max_batch_size],
            next(batch_ids),
            origin="queued",
            fast_forward=False,
            dispatch_time=dispatch_time,
        )
    return mirror


def run_trial(args: Args, mirror: Mirror) -> dict:
    search = IncrementalSearch(
        mirror, mirror.latency_tracker, args.max_depth, args.max_batch_size
    )
    start = time.perf_counter()
    while not search.is_done() and search.nodes_visited < args.node_budget:
        search.step(args.node_budget - search.nodes_visited)
    duration = time.perf_counter() - start
    return {
        "duration_s": duration,
        "nodes": search.nodes_visited,
        "s_per_node": duration / search.nodes_visited,
        "max_node_time_s": search.max_node_time,
        "depth_reached": search.search_level,
        "branching": search.frontier_pushes / search.nodes_visited,
        "op_time_s": search.op_time,
        "done": search.is_done(),
    }


def main(args: Args) -> None:
    results = []
    for n_robots in args.fleet_sizes:
        mirror = make_mirror(args, n_robots)
        schedulable = len(mirror.schedulable_robot_ids())
        trials = [run_trial(args, mirror) for _ in range(args.repeats)]
        median = {
            key: statistics.median(t[key] for t in trials)
            for key in ("duration_s", "nodes", "s_per_node", "max_node_time_s", "branching")
        }
        op_time = {
            op: statistics.median(t["op_time_s"][op] / t["nodes"] for t in trials)
            for op in trials[0]["op_time_s"]
        }
        results.append(
            {
                "n_robots": n_robots,
                "schedulable": schedulable,
                "depth_reached": trials[0]["depth_reached"],
                "done": trials[0]["done"],
                **median,
                "op_s_per_node": op_time,
            }
        )
        print(
            f"n={n_robots:>3} schedulable={schedulable:>3} nodes={median['nodes']:>6.0f} "
            f"total={median['duration_s'] * 1e3:>8.1f}ms "
            f"per_node={median['s_per_node'] * 1e6:>8.1f}us "
            f"max_node={median['max_node_time_s'] * 1e6:>8.1f}us "
            f"branching={median['branching']:.2f} depth={trials[0]['depth_reached']}"
        )
        print(
            "     ops(us/node): "
            + "  ".join(f"{op}={value * 1e6:.1f}" for op, value in op_time.items())
        )

    baseline = results[0]["s_per_node"]
    print("\nscaling vs n=%d:" % results[0]["n_robots"])
    for row in results:
        print(f"  n={row['n_robots']:>3}  {row['s_per_node'] / baseline:.2f}x")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"args": dataclasses.asdict(args), "results": results}, default=str, indent=2)
        )
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main(tyro.cli(Args))
