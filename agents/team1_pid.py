"""Step 2: fly a recorded route with a PID position loop (agents.pid_follower with the TODOs filled).

    python -m agents.waypoints runs/manual_....jsonl            # writes runs/route.json
    python -m cavesim.run --agent agents.team1_pid --map rescue_easy --drones 1 --lidar lite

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

from cavesim.api import Agent, Command

ROUTE = Path("runs/route.json")
LOG = Path("runs/pid_log.csv")
ACCEPT_R = 1.0        # m: this close to a waypoint, go on to the next
YAW_RATE_MAX = 0.8    # rad/s
KP, KI, KD = 1.0, 0.05, 0.2   # starting gains; tune from runs/pid_log.csv


class PID:
    """Three-axis PID on the position error; returns a velocity command, m/s."""

    def __init__(self, kp, ki, kd, i_limit=2.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit = i_limit          # m*s: cap on the integral, so it cannot wind up while blocked
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.prev_error = None

    def update(self, error, dt, vel=None):
        """error: waypoint - position (3,), odom frame. dt: s since the last call.
        vel: measured velocity (3,); when given, D acts on it instead of on the error."""
        p = self.kp * error

        self.integral = np.clip(self.integral + error * dt, -self.i_limit, self.i_limit)
        i = self.ki * self.integral

        # D on the measurement, not the error: the error jumps every time the waypoint
        # switches, and differencing that jump would kick the drone.
        if vel is not None:
            d = -self.kd * np.asarray(vel, dtype=float)
        elif self.prev_error is not None and dt > 0:
            d = self.kd * (error - self.prev_error) / dt
        else:
            d = np.zeros(3)
        self.prev_error = error
        return p + i + d


class PIDFollower(Agent):
    def __init__(self, drone_id, n_drones, info):
        super().__init__(drone_id, n_drones, info)
        route = json.loads(ROUTE.read_text())
        self.wps = np.array(route["waypoints"], dtype=float)
        self.i = 0
        self.pid = PID(KP, KI, KD)
        self.vmax = np.array([info["max_speed_xy"], info["max_speed_xy"], info["max_speed_z"]])
        self.last_t = None
        LOG.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = LOG.open("w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(["t", "wp", "ex", "ey", "ez", "vx", "vy", "vz"])

    def step(self, obs):
        if obs.landed:
            return Command()
        dt = 0.1 if self.last_t is None else obs.t - self.last_t
        self.last_t = obs.t

        error = self.wps[self.i] - obs.pos
        if np.linalg.norm(error) < ACCEPT_R:
            if self.i == len(self.wps) - 1:
                return Command(land=True)
            self.i += 1
            self.pid.reset()
            error = self.wps[self.i] - obs.pos

        # Integral is clipped inside the PID; the output is clipped here, at the speed limits.
        v = np.clip(self.pid.update(error, dt, obs.vel), -self.vmax, self.vmax)
        self.log.writerow([round(obs.t, 1), self.i, *np.round(error, 3), *np.round(v, 3)])
        self.log_file.flush()

        # Nose toward the waypoint, so the LiDAR and the viewer's FPV camera look where we go.
        want = np.arctan2(error[1], error[0])
        turn = (want - obs.yaw + np.pi) % (2 * np.pi) - np.pi
        yaw_rate = np.clip(1.5 * turn, -YAW_RATE_MAX, YAW_RATE_MAX) if np.hypot(error[0], error[1]) > 0.5 else 0.0
        return Command(vel=v, yaw_rate=yaw_rate)

    def debug(self):
        return {"path": self.wps[self.i:].tolist(), "goal": self.wps[self.i].tolist(), "mode": f"wp {self.i}/{len(self.wps)}"}


Agent = PIDFollower
