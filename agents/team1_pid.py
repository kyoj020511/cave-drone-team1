"""Step 2: fly a recorded route with a PID position loop (agents.pid_follower with the TODOs filled).

    python -m agents.waypoints runs/manual_....jsonl            # writes runs/route.json
    python -m cavesim.run --agent agents.team1_pid --map rescue_easy --drones 1 --lidar ideal --aero off

Replay with the same --lidar/--aero the route was recorded with (logs/route.json: ideal, off), or the
odometry drifts differently and the recorded waypoints end up in rock. A waypoint that cannot be
reached is skipped after STALL_T s without progress, instead of holding the drone there.

On other seeds the odometry drifts a few metres away from the recording's, so the route can pass
the survivor 4-5 m off (a rescue needs 3 m). Near info["target"] the nose turns to the survivor so
the detector (6 m, +-60 deg) can see it; once seen, the drone flies to it by the detection's
relative position, which no odometry drift is in, then rejoins the route. And the speed limit
falls with the LiDAR distance to rock ahead, so a far waypoint after a skip cannot fling the
drone into a wall at crash speed (2 m/s), while open passages keep the full speed.

A drifted waypoint behind a wall would have the drone press into it; close to rock the part of
the command that points into the rock is dropped, so the drone slides along the wall toward the
waypoint instead.

The way back is not the recorded route but the drone's own way in (breadcrumbs, reversed): those
positions carry this flight's odometry error rather than the recording's, so they stay in the
passage. Home is found by GPS: once the survivor is reached and GPS is back (outside the cave),
the drone corrects its position with it and flies to info["base"] to land, so the odometry drift
built up in the cave does not move the landing spot. Inside the cave it never lands.

The route is a list of positions in the odometry frame (from agents.waypoints). The drone aims at
one waypoint at a time and moves on once within ACCEPT_R of it; after the last one it lands.

PID.update() turns the position error into a velocity command. The simulator's flight controller
already tracks that velocity, so the position loop is close to an integrator: P alone converges,
D (on the measured velocity) damps the lag of that inner loop, and a small I removes the steady
offset that wall turbulence pushes in. Every tick goes to runs/pid_log.csv to plot and tune.
"""
import csv
import json
from pathlib import Path

import numpy as np

from cavesim.api import Agent, Command, body_rotation
from agents.team1_control import PurePursuit

# A freshly built runs/route.json wins; otherwise the route committed to the repo (runs/ is gitignored).
ROUTE = next((p for p in (Path("runs/route.json"), Path("logs/route.json")) if p.exists()), Path("logs/route.json"))
LOG = Path("runs/pid_log.csv")
ACCEPT_R = 1.0        # m: this close to a waypoint, go on to the next
STALL_T = 5.0         # s: no progress toward a waypoint for this long -> skip it
STALL_GAIN = 0.2      # m: getting this much closer counts as progress
YAW_RATE_MAX = 0.8    # rad/s
KP, KI, KD = 1.0, 0.05, 0.2   # starting gains; tune from runs/pid_log.csv
SEEK_R = 12.0         # m: this close to info["target"], look toward it
REACH_R = 2.0         # m: this close to the detected survivor counts as reached (rescue: 3 m)
HOVER_Z = 1.0         # m: aim this far above the survivor, not at it on the floor
APPROACH_T = 30.0     # s: give up on a survivor not reached by then and rejoin the route
SLOW = ((0.5, 0.8), (2.5, 3.0))   # (m to rock ahead, m/s): speed limit ramps between these
SLIDE_R = 0.9         # m from the body centre: rock closer than this blocks motion toward it
PUSH = 1.0            # (m/s)/m: push away from rock closer than SLIDE_R
HOME_FROM = 0.8       # share of the route after which GPS homing may start even without a rescue
LAND_R = 1.0          # m: GPS distance to the base at which to land (home radius is 3 m)
CRUMB_STEP = 2.0      # m between breadcrumbs dropped on the way in (as the route's waypoints)


def flight_band(obs):
    """LiDAR returns at flight level, relative to the drone, odom-aligned."""
    pts = obs.lidar @ body_rotation(obs.roll, obs.pitch, obs.yaw).T
    return pts[np.abs(pts[:, 2]) < 0.6]


def slide(obs, v):
    """Drop the part of v that points into rock closer than SLIDE_R, and push off it."""
    pts = flight_band(obs)
    if len(pts) == 0:
        return v
    r = np.linalg.norm(pts[:, :2], axis=1)
    near = r < SLIDE_R
    if not near.any():
        return v
    # Toward the rock: the closer a return, the more it counts.
    w = (SLIDE_R - r[near])[:, None]
    n = (pts[near, :2] / r[near, None] * w).sum(0)
    n /= np.linalg.norm(n) + 1e-9
    v = v.copy()
    into = v[:2] @ n
    if into > 0:
        v[:2] -= into * n
    v[:2] -= PUSH * (SLIDE_R - r[near].min()) * n
    return v


def speed_limit(obs, direction):
    """Horizontal speed limit from the closest LiDAR return ahead of `direction` (odom frame)."""
    if len(obs.lidar) == 0 or np.linalg.norm(direction[:2]) < 1e-6:
        return SLOW[1][1]
    pts = flight_band(obs)                                             # rock at flight level, not floor/roof
    u = direction[:2] / np.linalg.norm(direction[:2])
    r = np.linalg.norm(pts[:, :2], axis=1)
    ahead = pts[:, :2] @ u > 0.5 * r                                   # within 60 deg of the way we go
    if not ahead.any():
        return SLOW[1][1]
    (d0, v0), (d1, v1) = SLOW
    return float(np.interp(r[ahead].min(), [d0, d1], [v0, v1]))


class PID:
    """Three-axis PID on the position error; returns a velocity command, m/s."""

    def __init__(self, kp, ki, kd, i_limit=2.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit = i_limit          # m*s: cap on the integral, so it cannot wind up while blocked
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.prev_error = None

    def update(self, error, dt, vel=None, out_limit=None):
        """error: waypoint - position (3,), odom frame. dt: s since the last call.
        vel: measured velocity (3,); when given, D acts on it instead of on the error.
        out_limit: per-axis output limit (3,); the output is clipped to it, and the integral
        stops growing on an axis whose output is already saturated in the same direction."""
        p = self.kp * error

        # D on the measurement, not the error: the error jumps every time the waypoint
        # switches, and differencing that jump would kick the drone.
        if vel is not None:
            d = -self.kd * np.asarray(vel, dtype=float)
        elif self.prev_error is not None and dt > 0:
            d = self.kd * (error - self.prev_error) / dt
        else:
            d = np.zeros(3)
        self.prev_error = error

        # Conditional integration (anti-windup): skip the axes where the output is pinned at the
        # limit and the error would push it further out.
        grow = np.ones(3, dtype=bool)
        if out_limit is not None:
            raw = p + self.ki * self.integral + d
            grow = ~((np.abs(raw) >= out_limit) & (np.sign(error) == np.sign(raw)))
        self.integral = np.clip(self.integral + np.where(grow, error * dt, 0.0), -self.i_limit, self.i_limit)

        out = p + self.ki * self.integral + d
        return out if out_limit is None else np.clip(out, -out_limit, out_limit)


class PIDFollower(Agent):
    def __init__(self, drone_id, n_drones, info):
        super().__init__(drone_id, n_drones, info)
        route = json.loads(ROUTE.read_text())
        self.wps = np.array(route["waypoints"], dtype=float)
        self.i = 0
        self.pid = PID(KP, KI, KD)
        self.vmax = np.array([info["max_speed_xy"], info["max_speed_xy"], info["max_speed_z"]])
        # The route (and later the breadcrumbs) is flown by Pure Pursuit with a braking-distance
        # speed plan (agents/team1_control.py); the PID is kept for point goals (survivor, base).
        self.pp = PurePursuit(self.wps, self.vmax[0], self.vmax[2])
        self.last_t = None
        self.best, self.best_t = None, 0.0      # closest approach to the current waypoint, and when
        self.target = np.array(info["target"], dtype=float)
        self.survivor = None                    # odom position of the detected survivor
        self.seen_t = None                      # when it was first seen
        self.reached = False                    # survivor reached (or given up): just follow the route
        self.base = np.array(info["base"], dtype=float)
        self.gps_off = None                     # GPS - odometry, horizontal, smoothed; set when homing
        self.crumbs = []                        # odom positions on the way in, CRUMB_STEP apart
        self.landing = False
        LOG.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = LOG.open("w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(["t", "wp", "ex", "ey", "ez", "vx", "vy", "vz"])

    def step(self, obs):
        if obs.landed:
            return Command()
        dt = 0.1 if self.last_t is None else obs.t - self.last_t
        self.last_t = obs.t

        if self.landing:
            return Command(land=True)
        if not self.reached:
            if not self.crumbs or np.linalg.norm(obs.pos - self.crumbs[-1]) >= CRUMB_STEP:
                self.crumbs.append(obs.pos.copy())
            self.look_for_survivor(obs)

        v = None
        if self.update_homing(obs):
            # Home: odometry corrected by GPS, base from info. Height stays on the odometry,
            # which hardly drifts vertically (GPS height is the noisiest axis).
            error = self.base - (obs.pos + np.r_[self.gps_off, 0.0])
            if np.linalg.norm(error[:2]) < LAND_R:
                print(f"[team1_pid] t={obs.t:.1f} s: over the base by GPS, landing")
                self.landing = True
                return Command(land=True)
        elif self.survivor is not None and not self.reached:
            # Approach: the goal comes from the detector's relative position, not the route.
            error = self.survivor + [0.0, 0.0, HOVER_Z] - obs.pos
        else:
            v, carrot = self.follow_route(obs)
            if v is None:
                self.landing = True                           # end of the recorded route, as before
                return Command(land=True)
            error = carrot - obs.pos

        if v is None:
            # Point goals: the PID clips its output at the speed limits and stops integrating on
            # saturated axes; the horizontal limit drops near rock ahead.
            vxy = min(self.vmax[0], speed_limit(obs, error))
            v = self.pid.update(error, dt, obs.vel, out_limit=np.array([vxy, vxy, self.vmax[2]]))
            h = np.linalg.norm(v[:2])
            if h > vxy:
                v[:2] *= vxy / h
        v = slide(obs, v)
        self.log.writerow([round(obs.t, 1), self.i, *np.round(error, 3), *np.round(v, 3)])
        self.log_file.flush()

        # Nose toward the waypoint, so the LiDAR and the viewer's FPV camera look where we go;
        # near the survivor's given position, toward that, so the detector can see it.
        look = error
        if not self.reached and self.survivor is None and np.linalg.norm((self.target - obs.pos)[:2]) < SEEK_R:
            look = self.target - obs.pos
        want = np.arctan2(look[1], look[0])
        turn = (want - obs.yaw + np.pi) % (2 * np.pi) - np.pi
        yaw_rate = np.clip(1.5 * turn, -YAW_RATE_MAX, YAW_RATE_MAX) if np.hypot(look[0], look[1]) > 0.5 else 0.0
        return Command(vel=v, yaw_rate=yaw_rate)

    def follow_route(self, obs):
        """Pure Pursuit along self.wps. Returns (velocity, carrot), or (None, None) at the end of the
        route on the way in. Stall rule as before: no STALL_GAIN of progress in STALL_T s skips
        ahead by one waypoint spacing."""
        pp = self.pp
        pp.update_progress(obs.pos)
        if self.best is None or pp.s > self.best + STALL_GAIN:
            self.best, self.best_t = pp.s, obs.t              # progress: restart the stall clock
        stalled = obs.t - self.best_t > STALL_T
        if stalled:
            print(f"[team1_pid] drone {self.id}: no progress near wp {pp.segment()} for {STALL_T:.0f} s, skipping it")
            pp.skip(CRUMB_STEP)
            self.best, self.best_t = pp.s, obs.t
        self.i = pp.segment()
        near_end = pp.remaining() < 0.5
        if near_end and not self.reached and (np.linalg.norm(pp.path[-1] - obs.pos) < ACCEPT_R or stalled):
            return None, None
        # On the way back the last crumb is just outside the cave: the arrival speed brings the
        # drone to rest there until GPS takes over; landing in the cave would end the mission.
        return pp.command(obs, obs.pos)

    def look_for_survivor(self, obs):
        """Track the survivor from the detector; mark it reached once close enough."""
        seen = [d for d in obs.detections if d.type == "survivor"]
        if seen:
            rel = body_rotation(obs.roll, obs.pitch, obs.yaw) @ np.asarray(seen[0].rel_pos, dtype=float)
            fix = obs.pos + rel
            # Each fix is noisy (0.2 m); a running average steadies the goal.
            self.survivor = fix if self.survivor is None else 0.7 * self.survivor + 0.3 * fix
            if self.seen_t is None:
                self.seen_t = obs.t
                print(f"[team1_pid] t={obs.t:.1f} s: survivor seen {np.linalg.norm(rel):.1f} m away, approaching")
            if np.linalg.norm(rel) < REACH_R:
                self.rejoin(obs, f"survivor reached ({np.linalg.norm(rel):.1f} m)")
        if self.seen_t is not None and not self.reached and obs.t - self.seen_t > APPROACH_T:
            self.rejoin(obs, f"survivor not reached in {APPROACH_T:.0f} s, giving up")

    def update_homing(self, obs):
        """True once the drone should fly home by GPS: survivor reached (or most of the route
        flown) and a GPS fix seen. Keeps the GPS - odometry offset up to date while fixes come."""
        if self.gps_off is None:
            late = self.i >= HOME_FROM * len(self.wps)
            if obs.gps is None or not (self.reached or late):
                return False
            self.gps_off = (obs.gps - obs.pos)[:2]
            self.pid.reset()
            print(f"[team1_pid] t={obs.t:.1f} s: GPS back at wp {self.i}, odometry off by "
                  f"{np.linalg.norm(self.gps_off):.1f} m, flying home")
        elif obs.gps is not None:
            # GPS wanders slowly (about 1 m, 30 s correlation): smooth the offset over a few seconds.
            self.gps_off = 0.95 * self.gps_off + 0.05 * (obs.gps - obs.pos)[:2]
        return True

    def rejoin(self, obs, why):
        """Survivor done: fly back along this flight's own breadcrumbs."""
        self.reached = True
        if len(self.crumbs) > 1:
            self.wps = np.array(self.crumbs[::-1])
            self.i = 0
            self.pp.set_path(self.wps)
        print(f"[team1_pid] t={obs.t:.1f} s: {why}, heading back along {len(self.wps)} breadcrumbs")
        self.pid.reset()
        self.best, self.best_t = None, obs.t     # the detour must not count as a stall

    def debug(self):
        if self.gps_off is not None:
            mode, goal = "home by GPS", self.base - np.r_[self.gps_off, 0.0]
        elif self.survivor is not None and not self.reached:
            mode, goal = "approach survivor", self.survivor
        else:
            mode, goal = f"wp {self.i}/{len(self.wps)}", self.wps[self.i]
        return {"path": self.wps[self.i:].tolist(), "goal": np.asarray(goal).tolist(), "mode": mode}


Agent = PIDFollower
