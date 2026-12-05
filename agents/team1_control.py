"""Path following for team 1: Pure Pursuit along a polyline, with a speed plan from braking distance.

Shared by agents/team1_pid.py (recorded route) and agents/team1_nav.py (A* path on the map).

Why this is faster than chasing the next waypoint with a P loop
----------------------------------------------------------------
A P loop on the next waypoint commands a speed proportional to the distance to it: with points
2 m apart that is 1-2 m/s at best, and it slows down at every point. Pure Pursuit aims at a
"carrot" LOOKAHEAD metres further along the path and flies toward it at the planned speed, so
the speed does not depend on how the path was sampled; it only drops where the path bends or
rock is near.

Speed plan
----------
  v = min(max speed,
          braking speed:  stop within the free distance ahead,  v*LAG + v^2/(2*A_BRAKE) <= d - MARGIN
          turn speed:     v^2 / R <= A_LAT, R = radius of the path ahead,
          arrival speed:  stop at the end of the path)
"Free distance ahead" is measured in a tube of radius TUBE_R around the direction of travel, not
in a wide cone: in a 3 m tunnel the side walls sit inside a +-60 deg cone 1.7 m away and would
slow the drone even with 20 m of open passage ahead.
"""
import numpy as np

from cavesim.api import body_rotation

LOOKAHEAD = 3.0       # m along the path to the carrot
SEARCH_AHEAD = 12.0   # m: the closest point is searched only this far along the path from the last one
                      # (a route that comes back past itself must not make progress jump to the other leg)
A_BRAKE = 2.5         # m/s^2 counted on for stopping (the airframe can do ~4.5: g*tan 25 deg)
LAG = 0.3             # s before braking bites (a tick to see, ~0.2 s for the attitude loop)
MARGIN = 0.7          # m left to the rock after stopping (drone radius 0.2 + 0.5)
TUBE_R = 0.3          # m: rock within this of the line of travel counts as "ahead" (drone radius 0.2 + 0.1;
                      # 0.5 put the walls of a 0.9 m passage inside the tube: "rock ahead at 0.25 m", speed 0)
FAR = 30.0            # m: free distance assumed when nothing is in the tube
A_LAT = 2.0           # m/s^2 sideways allowed in turns
V_MIN = 0.4           # m/s: never plan slower than this while the path continues (creep past clutter) --
                      # but only while the way ahead is open (free distance >= MARGIN): pushed on into rock, the
                      # drone stayed pinned for 4 s, then shot off at 2.1 m/s and broke (seed 1, t=200 s)
NEAR_R = 0.5          # m: rock this close at flight level, toward where we fly, lowers the speed cap...
NEAR_V = (0.3, 1.0)   # ... from NEAR_V[1] at NEAR_R down to NEAR_V[0] at half of it
NEAR_CONE = 0.5       # cos of the half-angle (60 deg) of "toward where we fly". Side walls are left out: a 0.9 m
                      # passage has them 0.45 m away all along, and counting them slowed whole passages to a crawl
BAND_Z = 0.4          # m: "flight level" = returns within this height of the drone (floor dust stays out)


def braking_speed(d, a=A_BRAKE, lag=LAG, margin=MARGIN):
    """Largest v with v*lag + v^2/(2a) <= d - margin."""
    room = max(d - margin, 0.0)
    return float(-a * lag + np.sqrt((a * lag) ** 2 + 2 * a * room))


def free_distance(obs, direction, tube_r=TUBE_R, far=FAR):
    """Distance to the nearest LiDAR return inside a tube of radius tube_r along `direction`
    (odom frame, from the drone). `far` when the tube is clear or there is no scan."""
    n = np.linalg.norm(direction)
    if n < 1e-6 or obs.lidar is None or len(obs.lidar) == 0:
        return far
    u = np.asarray(direction, dtype=float) / n
    pts = np.asarray(obs.lidar) @ body_rotation(obs.roll, obs.pitch, obs.yaw).T   # odom-aligned, from the drone
    f = pts @ u
    lat = np.linalg.norm(pts - f[:, None] * u, axis=1)
    hit = (f > 0) & (lat < tube_r)
    return float(f[hit].min()) if hit.any() else far


def nearest_rock(obs, direction=None, band_z=BAND_Z, cone=NEAR_CONE):
    """Horizontal distance to the closest LiDAR return at flight level (inf when there is none).
    With `direction` (odom frame), only returns within acos(cone) of its horizontal part count."""
    if obs.lidar is None or len(obs.lidar) == 0:
        return np.inf
    pts = np.asarray(obs.lidar) @ body_rotation(obs.roll, obs.pitch, obs.yaw).T
    band = pts[np.abs(pts[:, 2]) < band_z][:, :2]
    r = np.linalg.norm(band, axis=1)
    if direction is not None:
        h = np.asarray(direction, dtype=float)[:2]
        if np.linalg.norm(h) > 1e-6:
            keep = band @ (h / np.linalg.norm(h)) > cone * r
            r = r[keep]
    return float(r.min()) if len(r) else np.inf


def near_rock_cap(d, near_r=NEAR_R, v=NEAR_V):
    """Speed cap close to rock: v[1] at near_r, falling to v[0] at near_r / 2; no cap beyond near_r."""
    if d >= near_r:
        return np.inf
    return float(np.interp(d, [near_r / 2, near_r], [v[0], v[1]]))


def circumradius(a, b, c):
    """Radius of the circle through three points (inf when they are in a line)."""
    ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
    area2 = np.linalg.norm(np.cross(b - a, c - a))           # twice the triangle's area
    return np.inf if area2 < 1e-9 else ab * bc * ca / (2 * area2)


class PurePursuit:
    """Progress along a polyline and the velocity command toward a carrot ahead on it."""

    def __init__(self, path, vmax_xy=3.0, vmax_z=1.5, lookahead=LOOKAHEAD):
        self.vmax_xy, self.vmax_z, self.lookahead = vmax_xy, vmax_z, lookahead
        # ticks: commands given; near_capped: the near-rock cap set the speed;
        # near_any: rock within NEAR_R on any side (what the cap would see counting side walls)
        self.stats = {"ticks": 0, "near_capped": 0, "near_any": 0}
        self.set_path(path)

    def set_path(self, path):
        p = np.asarray(path, dtype=float)
        if len(p) == 1:
            p = np.vstack([p, p])
        self.path = p
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        self.cum = np.r_[0.0, np.cumsum(seg)]                 # arc length at each vertex
        self.length = float(self.cum[-1])
        self.s = 0.0                                          # progress, m along the path

    def point_at(self, s):
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.path) - 2))
        L = self.cum[i + 1] - self.cum[i]
        t = 0.0 if L < 1e-9 else (s - self.cum[i]) / L
        return self.path[i] + t * (self.path[i + 1] - self.path[i])

    def segment(self):
        """Index of the path vertex at or behind the current progress."""
        return int(np.clip(np.searchsorted(self.cum, self.s, side="right") - 1, 0, len(self.path) - 2))

    def update_progress(self, pos):
        """Move s to the closest point on the path within SEARCH_AHEAD of it (never backwards)."""
        i0 = self.segment()
        i1 = int(np.searchsorted(self.cum, self.s + SEARCH_AHEAD, side="right"))
        best_s, best_d = self.s, np.inf
        for i in range(i0, min(i1, len(self.path) - 1) + 1):
            a, b = self.path[i], self.path[min(i + 1, len(self.path) - 1)]
            ab = b - a
            L2 = float(ab @ ab)
            t = 0.0 if L2 < 1e-12 else float(np.clip((pos - a) @ ab / L2, 0.0, 1.0))
            d = float(np.linalg.norm(a + t * ab - pos))
            s = self.cum[i] + t * np.sqrt(L2)
            if d < best_d and s >= self.s:
                best_s, best_d = s, d
        self.s = max(self.s, best_s)
        return best_d

    def skip(self, metres):
        self.s = min(self.s + metres, self.length)

    def remaining(self):
        return self.length - self.s

    def carrot(self):
        return self.point_at(self.s + self.lookahead)

    def turn_speed(self):
        """Speed for the bend ahead, from the circle through three points along the path."""
        a, b, c = (self.point_at(self.s + k * self.lookahead) for k in (0.0, 1.0, 2.0))
        R = circumradius(a, b, c)
        return float(np.sqrt(A_LAT * R)) if np.isfinite(R) else np.inf

    def command(self, obs, pos):
        """Velocity command (odom frame) and the carrot. Call update_progress first."""
        goal = self.carrot()
        d = goal - pos
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return np.zeros(3), goal
        u = d / dist
        ahead = free_distance(obs, u)
        v = min(self.vmax_xy,
                braking_speed(ahead),
                self.turn_speed(),
                braking_speed(self.remaining(), margin=0.0))   # come to rest on the last point
        if self.remaining() > 0.5 and ahead >= MARGIN:
            v = max(v, V_MIN)                                  # creep on, but never into rock
        cap = near_rock_cap(nearest_rock(obs, u))
        self.stats["ticks"] += 1
        self.stats["near_capped"] += cap < v
        self.stats["near_any"] += nearest_rock(obs) < NEAR_R
        v = min(v, cap)
        vel = v * u
        if abs(vel[2]) > self.vmax_z:                        # keep the direction when the climb is capped
            vel *= self.vmax_z / abs(vel[2])
        return vel, goal
