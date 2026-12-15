"""Team 1 batch check: run agents.team1 headless on many seeds and print success, lap times and hits.

    python tools/team1_eval.py --seeds 0-19
    python tools/team1_eval.py --seeds 0-9 --target-error 20 --jobs 4
    python tools/team1_eval.py --seeds 20-59 --agent-file my_variant.py --out runs/eval.json

Settings match the term project (rescue_easy, 1 drone, --lidar lite, default aero/odometry).
One run takes about 8-10 minutes of CPU; --jobs runs several in parallel (one per core).
"""
import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds += list(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def run_one(seed, terr, agent_file):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import importlib.util
    from cavesim.config import SimConfig
    from cavesim.sim import Simulator
    if agent_file:
        spec = importlib.util.spec_from_file_location("agents.team1", agent_file)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["agents.team1"] = mod
        spec.loader.exec_module(mod)
    else:
        import agents.team1 as mod
    t0 = time.time()
    sim = Simulator("maps/rescue_easy", 1, mod.Team1Agent, cfg=SimConfig(target_error_m=terr),
                    lidar="lite", aero="default", seed=seed)
    while sim.step():
        pass
    s = sim.score()
    return {"seed": seed, "target_error": terr, "success": bool(s.get("success")),
            "lap_time_s": s.get("lap_time_s"), "worst_hit_ms": (s.get("worst_hit_ms") or [0.0])[0],
            "crash_cause": s.get("crash_cause"), "rescued_at_s": s.get("rescued_at_s"),
            "wall_s": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0-9", help="e.g. 0-19 or 0,3,7")
    ap.add_argument("--target-error", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--agent-file", default=None, help="test another copy of the agent (default agents/team1.py)")
    ap.add_argument("--out", default=None, help="write all results as JSON")
    args = ap.parse_args()
    agent_file = os.path.abspath(args.agent_file) if args.agent_file else None
    seeds = parse_seeds(args.seeds)
    print(f"{len(seeds)} runs, target error {args.target_error} m, {args.jobs} in parallel", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_one, s, args.target_error, agent_file): s for s in seeds}
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            lap = "-" if r["lap_time_s"] is None else f"{r['lap_time_s']:.1f} s"
            print(f"seed {r['seed']:3d}: {'OK  ' if r['success'] else 'FAIL'} lap {lap:>8}  "
                  f"worst hit {r['worst_hit_ms']:.2f} m/s  {r['crash_cause'] or ''}", flush=True)
    results.sort(key=lambda r: r["seed"])
    ok = [r for r in results if r["success"]]
    laps = [r["lap_time_s"] for r in ok]
    print(f"\nsuccess {len(ok)}/{len(results)}", end="")
    if laps:
        print(f", lap median {statistics.median(laps):.1f} s (min {min(laps):.1f}, max {max(laps):.1f})", end="")
    print(f", worst hit {max(r['worst_hit_ms'] for r in results):.2f} m/s")
    fails = [r["seed"] for r in results if not r["success"]]
    if fails:
        print("failed seeds:", fails)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
