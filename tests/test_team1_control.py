"""agents.team1_control: braking speed, progress along a path, carrot, speed plan."""
import os
import types

import numpy as np
import pytest

from agents.team1_control import (A_BRAKE, LAG, MARGIN, PurePursuit, braking_speed, circumradius,
                                  free_distance)


def obs_with(points=np.zeros((0, 3))):
    return types.SimpleNamespace(lidar=np.asarray(points, dtype=float), roll=0.0, pitch=0.0, yaw=0.0)


def test_braking_speed_stops_in_time():
    for d in (0.5, 1.0, 2.5, 5.0, 10.0):
        v = braking_speed(d)
        assert v >= 0
        assert v * LAG + v * v / (2 * A_BRAKE) <= max(d - MARGIN, 0) + 1e-9
    assert braking_speed(MARGIN) == 0.0
    assert braking_speed(5.0) > braking_speed(2.0)


def test_free_distance_ignores_side_walls_of_a_tunnel():
    # walls 1.5 m to each side all along, rock 8 m straight ahead
    xs = np.arange(0.5, 20, 0.5)
    walls = np.vstack([np.c_[xs, np.full_like(xs, 1.5), np.zeros_like(xs)],
                       np.c_[xs, np.full_like(xs, -1.5), np.zeros_like(xs)],
                       [[8.0, 0.0, 0.0]]])
    assert abs(free_distance(obs_with(walls), np.array([1.0, 0, 0])) - 8.0) < 1e-9
    assert free_distance(obs_with(), np.array([1.0, 0, 0])) == 30.0


def test_progress_does_not_jump_to_the_return_leg():
    # out along y=0 for 20 m, back along y=1: the start of the way back passes right next to the way out
    out = np.c_[np.arange(0, 21, 2.0), np.zeros(11), np.zeros(11)]
    back = np.c_[np.arange(20, -1, -2.0), np.ones(11), np.zeros(11)]
    pp = PurePursuit(np.vstack([out, back]))
    pp.update_progress(np.array([2.0, 0.6, 0.0]))       # closer to the return leg (y=1) than to y=0
    assert pp.s < 5.0                                    # still on the way out
    for x in np.arange(2.0, 20.0, 1.0):
        pp.update_progress(np.array([x, 0.0, 0.0]))
    assert 17.0 < pp.s < 21.0
    assert np.allclose(pp.carrot(), pp.point_at(pp.s + pp.lookahead))


def test_command_full_speed_on_a_clear_straight_and_slow_at_the_end():
    pp = PurePursuit(np.c_[np.arange(0, 41, 2.0), np.zeros(21), np.ones(21)], vmax_xy=3.0)
    pos = np.array([0.0, 0.0, 1.0])
    pp.update_progress(pos)
    v, _ = pp.command(obs_with(), pos)
    assert abs(np.linalg.norm(v) - 3.0) < 1e-6 and v[0] > 0
    end = np.array([39.5, 0.0, 1.0])
    for x in np.arange(0, 39.6, 0.5):
        pp.update_progress(np.array([x, 0.0, 1.0]))
    v_end, _ = pp.command(obs_with(), end)
    assert np.linalg.norm(v_end) < 1.5


def test_pinned_against_rock_no_push_and_no_burst_on_release():
    """Seed 1, t=196-200 s: rock in the way (free distance 0) and 0.23 m to the side for 4 s; the old
    V_MIN pushed 0.4 m/s into it, and on release the drone shot off at 2.1 m/s and broke."""
    path = np.c_[np.arange(0, 41, 2.0), np.zeros(21), np.ones(21)]
    pp = PurePursuit(path, vmax_xy=3.0)
    pos = np.array([10.0, 0.0, 1.0])
    pp.update_progress(pos)
    pinned = obs_with([[0.1, 0.0, 0.0],      # rock right ahead, inside the tube
                       [0.0, -0.23, 0.0]])   # and beside the drone
    for _ in range(40):                      # 4 s pinned
        v, carrot = pp.command(pinned, pos)
        u = (carrot - pos) / np.linalg.norm(carrot - pos)
        assert v @ u <= 1e-9                 # nothing toward the rock ahead
    released = obs_with([[0.25, -0.15, 0.0]])   # the tube ahead opens, rock still 0.3 m off ahead-right
    v, _ = pp.command(released, pos)
    assert np.linalg.norm(v) <= 0.5          # creeps away instead of bursting to full speed
    clear = obs_with([[0.0, -2.0, 0.0]])
    v, _ = pp.command(clear, pos)
    assert np.linalg.norm(v) > 2.5           # and the cap does not slow open passages


def test_side_walls_of_a_narrow_passage_do_not_slow_the_drone():
    """0.9 m passage: walls 0.45 m to each side all along. Only rock toward the way we fly counts."""
    xs = np.arange(-2, 10, 0.25)
    walls = np.vstack([np.c_[xs, np.full_like(xs, 0.45), np.zeros_like(xs)],
                       np.c_[xs, np.full_like(xs, -0.45), np.zeros_like(xs)]])
    pp = PurePursuit(np.c_[np.arange(0, 41, 2.0), np.zeros(21), np.zeros(21)], vmax_xy=3.0)
    pos = np.zeros(3)
    pp.update_progress(pos)
    v, _ = pp.command(obs_with(walls), pos)
    assert np.linalg.norm(v) > 2.0
    assert pp.stats["near_capped"] == 0 and pp.stats["near_any"] == 1


@pytest.mark.skipif(os.environ.get("CAVE_SLOW") != "1", reason="slow (~3 min): set CAVE_SLOW=1")
def test_seed1_crash_at_200s_does_not_come_back():
    """The real run: agents.team1_pid, rescue_easy seed 1, lite LiDAR, to t=205 s."""
    import contextlib
    import io
    from pathlib import Path
    from cavesim.sim import Simulator
    import agents.team1_pid as pid
    root = Path(__file__).resolve().parents[1]
    cwd = os.getcwd()
    os.chdir(root)                           # the agent reads logs/route.json relative to here
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sim = Simulator(root / "maps" / "rescue_easy", 1, pid.Agent, odom="default", lidar="lite",
                            aero="default", seed=1)
            while sim.t < 205 and sim.step():
                pass
        status, worst = sim.drones[0].status, max(sim.drones[0].hits, default=0.0)
        sim.close()
    finally:
        os.chdir(cwd)
    assert status != "crashed"
    assert worst < 1.5


def test_turn_speed_from_circumradius():
    assert circumradius(np.zeros(3), np.array([1.0, 0, 0]), np.array([2.0, 0, 0])) == np.inf
    r = circumradius(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([-1.0, 0, 0]))
    assert abs(r - 1.0) < 1e-9
