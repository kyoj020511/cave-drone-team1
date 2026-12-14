"""Evaluate an agent on several seeds under the standard conditions (docs/student_guide.md section 3).

    python eval_seeds.py                                   # agents.team1_pid, seeds 0 1 2, lite LiDAR
    python eval_seeds.py --agent agents.team1_map --seeds 0 1 2 3 4
    python eval_seeds.py --target-error 20                 # challenge condition

Runs one seed after another in this process (on an 8 GB PC several at once ran out of memory) and
prints one line per seed plus a summary. Keys are the ones cavesim.sim.Simulator.score() returns for a
rescue mission, plus status, landing_to_base_m, failure (cause type), version.

After every seed: --out (JSON list) is rewritten, so a crash or a PC restart loses at most the seed in
progress, and a line is appended to results/history.csv (version = git commit, "+dirty" if the agent
files differ from it). --resume skips seeds already in --out.
"""
import argparse
import contextlib
import csv
import subprocess
import sys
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
HISTORY = ROOT / "results" / "history.csv"
HISTORY_COLS = ["when", "version", "agent", "lidar", "odom", "aero", "target_error", "seed", "success",
                "lap_time_s", "rescued_at_s", "failure", "landing_to_base_m", "collisions", "distance_m",
                "time_s", "wall_s"]
LAND_OK_M = 3.0        # docs/student_guide.md: land within 3 m of the base


def git_version():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "agents"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except OSError:
        return "?"


def failure_type(r):
    """Cause type of a failed run (Korean labels used in results/ tables); '' on success."""
    if r["success"]:
        return ""
    if r["crashed"]:
        return "충돌"
    if r["out_of_course"]:
        return "코스 이탈"
    if r["battery_dead"]:
        return "배터리 부족" + ("(구조 후)" if r["rescued_at_s"] else "(구조 전)")
    if r["status"] == "landed":
        if r["landing_to_base_m"] is not None and r["landing_to_base_m"] > LAND_OK_M:
            return "위치 오차(착륙)"
        return "구조 못 함(착륙)" if not r["rescued_at_s"] else "기타(착륙)"
    return "시간 초과" + ("(구조 후)" if r["rescued_at_s"] else "(구조 전)")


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
    ap.add_argument("--out", help="save all score dicts to this JSON file (rewritten after every seed)")
    ap.add_argument("--resume", action="store_true", help="skip seeds already saved in --out")
    ap.add_argument("--no-history", action="store_true", help="don't append to results/history.csv")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)     # agent prints reach the log as they happen
    version = git_version()

    mod_name, _, cls_name = args.agent.partition(":")
    agent_cls = getattr(importlib.import_module(mod_name), cls_name or "Agent")
    map_dir = Path(args.map) if Path(args.map).exists() else ROOT / "maps" / args.map
    print(f"{args.agent} on {map_dir.name}: lidar={args.lidar} odom={args.odom} aero={args.aero} "
          f"target_error={args.target_error} seeds={args.seeds} version={version}", flush=True)

    results = []
    if args.resume and args.out and Path(args.out).exists():
        results = json.loads(Path(args.out).read_text())
        print(f"resume: seeds {[r['seed'] for r in results]} already in {args.out}", flush=True)
    done = {r["seed"] for r in results}
    for seed in args.seeds:
        if seed in done:
            continue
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
        r["failure"], r["version"] = failure_type(r), version
        results.append(r)
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=1, default=str))
        if not args.no_history:
            new = not HISTORY.exists()
            HISTORY.parent.mkdir(exist_ok=True)
            with HISTORY.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(HISTORY_COLS)
                w.writerow([time.strftime("%Y-%m-%d %H:%M"), version, args.agent, args.lidar, args.odom,
                            args.aero, args.target_error, seed, r["success"], r["lap_time_s"],
                            min(r["rescued_at_s"].values(), default=""), r["failure"], r["landing_to_base_m"],
                            r["collisions"][0] if r["collisions"] else "", r["distance_m"][0], r["time_s"],
                            r["wall_s"]])
        print(f"seed {seed}: success={r['success']} failure={r['failure'] or '-'} lap={r['lap_time_s']} "
              f"rescued={r['rescued_at_s']} "
              f"status={r['status']} landing_to_base={r['landing_to_base_m']} "
              f"collisions={r['collisions']} worst_hit={r['worst_hit_ms']} crashed={r['crashed']} "
              f"cause={r['crash_cause']} battery_dead={r['battery_dead']} out={r['out_of_course']} "
              f"drift={r['final_drift_m']} dist={r['distance_m']} t={r['time_s']} wall={r['wall_s']}s", flush=True)

    laps = [r["lap_time_s"] for r in results if r["success"]]
    print(f"success {len(laps)}/{len(results)}"
          + (f", lap median {statistics.median(laps):.1f} s (min {min(laps)}, max {max(laps)})" if laps else "")
          + "".join(f"\n  seed {r['seed']}: {r['failure']}" for r in results if not r["success"]))


if __name__ == "__main__":
    main()
