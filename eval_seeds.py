"""Evaluate an agent on several seeds under the standard conditions (docs/student_guide.md section 3).

    python eval_seeds.py                                   # agents.team1_pid, seeds 0 1 2, lite LiDAR
    python eval_seeds.py --agent agents.team1_map --seeds 0 1 2 3 4
    python eval_seeds.py --target-error 20                 # challenge condition

Runs one seed after another in this process (on an 8 GB PC several at once ran out of memory) and
prints one line per seed plus a summary; --out saves every score dict as JSON. Keys are the ones
cavesim.sim.Simulator.score() returns for a rescue mission.
"""
import argparse
import contextlib
import importlib
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np

from cavesim.config import SimConfig
from cavesim.sim import Simulator

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="agents.team1_pid", help="module with an `Agent` class (or module:Class)")
    ap.add_argument("--map", default="rescue_easy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lidar", default="lite", choices=["os0-32", "lite", "lite-top", "lite-center", "ideal"])
    ap.add_argument("--odom", default="default", choices=["perfect", "default", "hard", "off"])
    ap.add_argument("--aero", default="default", choices=["off", "default", "hard"])
    ap.add_argument("--target-error", type=float, default=0.0)
    ap.add_argument("--quiet", action="store_true", help="hide the agent's own prints")
    ap.add_argument("--out", help="save all score dicts to this JSON file")
    args = ap.parse_args()

    mod_name, _, cls_name = args.agent.partition(":")
    agent_cls = getattr(importlib.import_module(mod_name), cls_name or "Agent")
    map_dir = Path(args.map) if Path(args.map).exists() else ROOT / "maps" / args.map
    print(f"{args.agent} on {map_dir.name}: lidar={args.lidar} odom={args.odom} aero={args.aero} "
          f"target_error={args.target_error} seeds={args.seeds}", flush=True)

    results = []
    for seed in args.seeds:
        t0 = time.time()
        sink = io.StringIO() if args.quiet else None
        with contextlib.redirect_stdout(sink) if sink else contextlib.nullcontext():
            # run_mission's loop, kept here so the harness can also measure where the drone landed
            # (ground truth for the report only; the agent never sees it)
            sim = Simulator(map_dir, 1, agent_cls, cfg=SimConfig(target_error_m=args.target_error), odom=args.odom,
                            lidar=args.lidar, seed=seed, aero=args.aero)
            try:
                while sim.step():
                    pass
                r = sim.score()
                d = sim.drones[0]
                r["status"] = d.status
                r["landing_to_base_m"] = (round(float(np.linalg.norm((d.true_pos() - sim.base)[:2])), 2)
                                          if d.status == "landed" else None)
            finally:
                sim.close()
        r["seed"], r["wall_s"] = seed, round(time.time() - t0)
        results.append(r)
        print(f"seed {seed}: success={r['success']} lap={r['lap_time_s']} rescued={r['rescued_at_s']} "
              f"status={r['status']} landing_to_base={r['landing_to_base_m']} "
              f"collisions={r['collisions']} worst_hit={r['worst_hit_ms']} crashed={r['crashed']} "
              f"cause={r['crash_cause']} battery_dead={r['battery_dead']} out={r['out_of_course']} "
              f"drift={r['final_drift_m']} dist={r['distance_m']} t={r['time_s']} wall={r['wall_s']}s", flush=True)

    laps = [r["lap_time_s"] for r in results if r["success"]]
    print(f"success {len(laps)}/{len(results)}"
          + (f", lap median {statistics.median(laps):.1f} s (min {min(laps)}, max {max(laps)})" if laps else ""))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
