"""Fast checks of team1_nav's safety rules (no simulator)."""
import types

import numpy as np

from agents.team1_nav import RET_MARGIN, T_LAND_EST, V_RET_EST, Team1Nav

INFO = {"max_speed_xy": 3.0, "max_speed_z": 1.5, "base": [0.0, 0.0, 0.0], "target": [100.0, 0.0, 0.0],
        "entrance_route": [[5.0, 0.0, 1.0]], "hover_endurance_s": 1200.0, "mission_time_s": 1200.0,
        "target_error_m": 0.0}


def nav():
    return Team1Nav(0, 1, dict(INFO))


def test_loop_erased_route_cuts_loops():
    a = nav()
    # out 20 m, a 4 m loop sideways and back, on 10 m more
    pts = [[x, 0, 1] for x in range(0, 21, 2)] + [[20, 2, 1], [20, 4, 1], [18, 4, 1], [18, 2, 1], [20.5, 0.3, 1]] \
        + [[x, 0, 1] for x in range(22, 31, 2)]
    for p in pts:
        a.add_route_point(p)
    assert abs(a.route_len[-1] - 30.0) < 1.5
    assert len(a.route) == len(a.route_len)


def test_budget_triggers_only_when_short():
    a = nav()
    for x in range(0, 201, 2):
        a.add_route_point([x, 0, 1])
    t_need, bat_need = a.home_need(types.SimpleNamespace(pos=np.array([200.0, 0, 1])))
    assert abs(t_need - (200.0 / V_RET_EST + T_LAND_EST)) < 1e-6
    full = types.SimpleNamespace(pos=np.array([200.0, 0, 1]), battery=1.0, t=100.0)
    assert a.out_of_budget(full) == ""
    low = types.SimpleNamespace(pos=np.array([200.0, 0, 1]), battery=RET_MARGIN * bat_need - 0.01, t=100.0)
    assert a.out_of_budget(low).startswith("battery")
    late = types.SimpleNamespace(pos=np.array([200.0, 0, 1]), battery=1.0, t=1200.0 - RET_MARGIN * t_need + 1)
    assert a.out_of_budget(late).startswith("time")
