"""Team 1 failure analysis: print the agent's frontier choice once a second in a time window.

For each choice: the drone position, the chosen frontier, the 8 best candidates with their
path cost, distance to the survivor sphere, score, and the open air the agent's map shows
above and below them (air_up / air_dn). Uses only the agent's own state.

    python tools/team1_probe.py --agent old_team1.py --seed 58 --target-error 20 --t0 380 --t1 406
"""
import argparse, importlib.util, os, sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from cavesim.config import SimConfig  # noqa: E402
from cavesim.sim import Simulator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default=os.path.join(REPO, "agents", "team1.py"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-error", type=float, default=0.0)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--t1", type=float, required=True)
    a = ap.parse_args()
    os.chdir(REPO)
    spec = importlib.util.spec_from_file_location("agents.team1", os.path.abspath(a.agent))
    T = importlib.util.module_from_spec(spec); sys.modules["agents.team1"] = T; spec.loader.exec_module(T)
    sim = Simulator("maps/rescue_easy", 1, T.Team1Agent, cfg=SimConfig(target_error_m=a.target_error),
                    lidar="lite", aero="default", seed=a.seed)
    ag = sim.agents[0]; orig = ag.choose; last = [-99.0]

    def choose(plan, obs):
        k = orig(plan, obs)
        if a.t0 <= obs.t <= a.t1 and obs.t - last[0] >= 1.0 and ag.mode == "explore":
            last[0] = obs.t
            f = np.array(plan.frontiers(ag.staging), dtype=int); P = plan.points(f)
            w = T.W_GOAL if a.target_error <= 0 else T.W_SHELL
            gap = getattr(ag, "shell_cost", ag.target_gap)(P)
            sc = plan.dist[f] + w * gap
            ok = np.isfinite(sc); f, P, sc, gap = f[ok], P[ok], sc[ok], gap[ok]
            ijk = ag.map.index([obs.pos])[0][0]       # the agent's own map: open air over / under the drone
            up, dn = T.air_run_up(ag.map.L, *ijk) * ag.map.res, T.air_run(ag.map.L, *ijk) * ag.map.res
            print(f"t {obs.t:5.1f} pos {np.round(obs.pos, 1)} chosen {np.round(plan.points([k])[0], 1) if k is not None else None} "
                  f"n_front {len(f)} air_up {up:.1f} air_dn {dn:.1f} rd {obs.range_down:.1f}", flush=True)
            for i in np.argsort(sc)[:8]:
                c = f[i:i + 1]
                print(f"    cand {np.round(P[i], 1)} path {plan.dist[f[i]]:5.1f} gap {gap[i]:5.1f} score {sc[i]:6.1f} "
                      f"below {plan.air_below(c)[0]:4.1f} above {plan.air_above(c)[0]:4.1f}", flush=True)
        return k

    ag.choose = choose
    while sim.step() and sim.t < a.t1 + 0.1:
        pass


if __name__ == "__main__":
    main()
