"""Team 1 failure analysis: run one seed headless and log what happened (ANALYSIS ONLY).

This script reads the simulator's true drone position to measure the agent's errors.
The agent itself never sees it; it is not part of the submission's flight code.

    python tools/team1_trace.py --seed 58 --target-error 20 --csv tr55te_s58.csv
    python tools/team1_trace.py --agent path/to/old_team1.py --seed 58 --target-error 20

stdout: the agent's own messages ([team1] ...), every 10 s the mode, true position,
odometry and estimate errors, collisions, and at the end the score (JSON).
--csv: every 0.1 s  t, true x y z, odometry x y z, mode, current goal x y z.
"""
import argparse, csv, importlib.util, json, os, sys, time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from cavesim.config import SimConfig  # noqa: E402
from cavesim.sim import Simulator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default=os.path.join(REPO, "agents", "team1.py"), help="agent file (Team1Agent)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-error", type=float, default=0.0)
    ap.add_argument("--csv", help="write the 0.1 s trajectory here")
    ap.add_argument("--max-t", type=float, default=1210.0, help="s of sim time at most")
    a = ap.parse_args()
    out = os.path.abspath(a.csv) if a.csv else None
    os.chdir(REPO)
    spec = importlib.util.spec_from_file_location("agents.team1", os.path.abspath(a.agent))
    T = importlib.util.module_from_spec(spec); sys.modules["agents.team1"] = T; spec.loader.exec_module(T)
    sim = Simulator("maps/rescue_easy", 1, T.Team1Agent, cfg=SimConfig(target_error_m=a.target_error),
                    lidar="lite", aero="default", seed=a.seed)
    d, ag = sim.drones[0], sim.agents[0]
    print("target error", a.target_error, "given", ag.target.round(1), "true", sim.target().round(1),
          "off", round(float(np.linalg.norm(ag.target - sim.target())), 1), flush=True)
    rows, t0, k = [], time.perf_counter(), 0
    while True:
        running = sim.step(); k += 1
        tp = d.true_pos()
        goal = getattr(ag, "goal", None)
        rows.append([round(sim.t, 1), *np.round(tp, 2), *np.round(d.odom_pos, 2), ag.mode,
                     *(np.round(goal, 1) if goal is not None else [None] * 3)])
        if k % 100 == 0:
            print(f"t={sim.t:6.1f} {ag.mode:8s} true {np.round(tp, 1)} odom-true {np.linalg.norm(d.odom_pos - tp):.1f} "
                  f"est-true {np.linalg.norm(ag.pos - tp):.1f} m  to survivor {np.linalg.norm(tp - sim.target()):.0f} m  "
                  f"hits {len(d.hits)} {d.status}  wall {time.perf_counter() - t0:.0f}s", flush=True)
        if not running or sim.t >= a.max_t:
            break
    print("score:", json.dumps(sim.score()))
    print("battery_end:", round(float(d.battery), 3), "status:", d.status, flush=True)
    if out:
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "tx", "ty", "tz", "ox", "oy", "oz", "mode", "gx", "gy", "gz"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
