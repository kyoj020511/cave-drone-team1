"""Team 1 agent: map the cave with LiDAR, explore it to the survivor and fly home (no recorded route).

    python -m cavesim.run --agent agents.team1 --map rescue_easy --drones 1 --lidar lite --wait

Built in the order of docs/student_guide.md section 4.

Stage 2, take-off and entrance. Outdoors the odometry starts aligned with the world and GPS is
good, so the drone flies info["entrance_route"] leg by leg with the PID from agents.team1_pid.

Stage 3, map. Every sweep goes into a voxel grid as log-odds: the voxel a return lands in gains
evidence of rock, the voxels the beam crossed on its way gain evidence of air. One stray return
does not make a voxel rock; it takes several. The map is drawn in the viewer (agent debug, cyan).

Stage 4-5, plan. About once a second, in a window of the map around the drone:
  - flyable = air seen by the LiDAR, at least CLEAR_MIN from rock (distance transform);
  - Dijkstra from the drone over the flyable voxels (26 neighbours), each step costing more the
    closer it runs to rock, so paths keep to the middle of the passage;
  - goal (long term): a frontier, a flyable voxel next to unknown space, i.e. where the map ends.
    Of the reachable ones the drone takes the one with the least path cost + W_GOAL x straight
    distance to info["target"], so it explores toward the survivor and backs out of dead ends
    only when going on costs more. Frontiers must lie under and over rock (in the cave: outside
    it is out of course) and outside the staging area.
  - short term: the drone flies with the PID to a point LOOKAHEAD m along the path, with the
    speed limit and wall sliding of agents.team1_pid. A goal not got closer to in STALL_T s is
    blacklisted and another chosen.

Stage 6, survivor and home (as agents.team1_pid). Near info["target"] the nose turns to it; once
the detector sees the survivor the drone flies to it on the detection's relative position, then
turns back. The way back is planned in the same map toward this flight's own breadcrumbs
(reversed), and outside the cave GPS takes over to land on info["base"].

Localization (the L of SLAM). obs.pos is the simulator's LiDAR-inertial odometry, which drifts a
few metres per kilometre (7.6 m on seed 0). Every LOC_T s the sweep is aligned to the map built so
far (ICP, point to nearest rock voxel, 4 DoF: x, y, z, yaw; roll and pitch come from the IMU and do
not drift). The result is a correction odom -> map that the agent applies to obs.pos / vel / yaw
before anything else, so the map is drawn with the corrected pose and the corrected pose is
measured against the map. On the way in the map is young and agrees with the odometry; on the way
back the sweeps meet the walls mapped on the way in, so the pose is pulled back onto that map and
the breadcrumbs line up with the passage again. Each step is clamped (LOC_MAX_T, LOC_MAX_YAW) and
only taken when enough of the sweep lands on rock, so a bad match cannot throw the pose.

Arrow keys / W S A D in the viewer still fly it by hand (as agents.manual); let go and it plans again.
"""
from dataclasses import replace

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cavesim.api import PILOT, Agent, Command, body_rotation
from agents.team1_pid import KD, KI, KP, PID, PUSH, SLIDE_R, SLOW, flight_band, slide, speed_limit

# ---- map
VOXEL = 0.5           # m, map resolution
MARGIN = (60.0, 60.0, 20.0)   # m of map around the base and the given survivor position
HIT, MISS = 6, -2     # log-odds steps (int8 units) for a return in a voxel / a beam through it
L_MIN, L_MAX = -40, 40
OCC_T, FREE_T = 10, -4    # above: rock; below: air; between: unknown
FREE_MAX = 12.0       # m of each beam carved as air (far returns are sparse and noisy)
MAP_SHOW_R = 35.0     # m around the drone sent to the viewer
MAP_SHOW_N = 6000     # at most this many map points per update
# ---- planning
WINDOW = (30.0, 30.0, 12.0)   # m, half size of the map window planned in (doubled if no goal in it)
REPLAN_T = 1.0        # s between plans
HOLD_REPLAN_T = 3.0   # s between plans while no goal is in reach
CLEAR_MIN = 0.7       # m from a rock voxel centre: flyable
CLEAR_PREF = 1.5      # m: closer than this to rock costs extra ...
CLEAR_K = 3.0         # ... up to (1 + CLEAR_K) x the length at CLEAR_MIN
W_GOAL = 4.0          # v19r51 (was 3; std 40 seeds -2.7 s); v19r8: 3 as W_SHELL (te explored ~70 m further by t=100 s); weight of the straight distance to the survivor in choosing a frontier
                      # (1: path cost + straight-line rest, the A* estimate of the whole way)
GOAL_MIN = 3.0        # m: frontiers closer than this are not worth a plan
FRONT_FRAC = 0.3      # share of unknown voxels within 1 m (5x5x5) a frontier needs: open unknown
                      # space, not the half-seen voxels along walls or the gaps between LiDAR rings
FRONT_CLEAR = 1.0     # m from rock a frontier needs
SWITCH = 5.0          # score margin a new goal must win by to replace the current one
GOAL_R = 1.0          # m: goal reached
LOOKAHEAD = 2.5       # m along the path: the point the PID flies to
STALL_T = 6.0         # s without getting STALL_GAIN closer to the goal: blacklist it
STALL_GAIN = 0.3
BLACK_R = 2.5         # m around a blacklisted goal
STAY_T, STAY_R = 25.0, 4.0    # s, m: never further than STAY_R from where it was STAY_T ago -> blacklist goal
ROOF_M = 15.0         # m: a frontier needs rock this close above and below (inside the cave)
ROOF_XY = 2.0         # m sideways: rock this close (shaft walls) also counts as above / below
COVER_M, COVER_XY = 24.0, 0.5   # m: rock mapped this close straight overhead (course rule: 30 m; v19r27: was 28, te20 seed 23 out of course with the height estimate 2.4 m high)
COVER_DROP = 1.0      # m: goals lower than this below the drone are checked for open sky
OPEN_RUN = 4.0        # m mapped free straight overhead: known tall open space
SLOW_Z = ((0.6, 0.2), (3.0, 1.5))   # (m gap to roof or floor, m/s): climb / sink limit ramps between these
BRAKE_A = (1.5, 1.0)  # m/s^2 (target error 0, > 0): along a path, slow down for its end (v19r5: 1.5 cost te20 +14 s)
CRUISE_TURN = (1.5, 1.0)  # m/s (target error 0, > 0): path speed with the carrot 90 deg or more off
CRUISE_MIN = 0.3      # m: the carrot this far off at least before flying at path speed
OVER_WALL = 0.6       # m: ... only this close to rock (v19r5: braking everywhere cost time)
OVER_V, OVER_DV, OVER_K = 1.6, 0.3, 1.0  # m/s: flying this much faster than commanded (wall gusts), push back
STEEP = 0.8           # tan of the elevation above which a LiDAR return counts as roof / floor (~39 deg)
# ---- localization (scan to map)
LOC_T = 0.5           # s between alignments
LOC_PTS = 800         # sweep points used (subsampled)
LOC_RANGE = (1.0, 20.0)   # m: returns used
LOC_REF_R = 22.0      # m around the drone: rock voxels matched against
LOC_REF_N = 40000     # at most this many of them
LOC_MATCH = 1.0       # m: farther from rock than this is no match
LOC_AGE = 60.0        # s: only rock mapped at least this long ago is matched against. Matching a
                      # sweep to the walls it drew a second ago adds nothing but the snap to voxel
                      # centres (it made the pose wander 1.4 m in 60 s); the old map is what holds
                      # the drone's earlier, less drifted idea of the place.
BLOCK = 4             # voxels per side of the blocks that remember when they first held rock
LOC_ITERS = 6
LOC_MIN_MATCH = 0.5   # share of the sweep that must match
LOC_GAIN = 0.5        # share of the solved step taken per alignment
LOC_MAX_T = 0.15      # m per alignment, at most
LOC_MAX_YAW = np.radians(0.5)  # rad per alignment, at most
# ---- flight, survivor, home (as agents.team1_pid)
ACCEPT_R = 1.0        # m, entrance waypoint reached
HAND_SPEED = 1.5      # m/s, keyboard flight (as agents.manual)
SEEK_R = 12.0         # m from info["target"]: look toward it
SEARCH_R = 15.0       # m around info["target"]: turn round, slow down, and cover the reachable voxels
SEARCH_GAP = 4.0      # m: a voxel this close to a breadcrumb counts as searched
SEARCH_SPEED = (2.0, 1.2)   # m/s horizontal limit while searching, [terr > 0] (v19r22: 2.0 at target error 0, was 1.2)
NEAR_WALL = ([0.4, 1.2], [0.8, 3.0])   # (m to the nearest rock sideways, m/s): horizontal speed cap
WALL_XY = ([0.3, 0.7], [1.0, 3.0])   # (m to rock sideways, m/s): horizontal cap on every command, also at
                      # target error 0 (v18 std seed 18 broke a frame at 2.5 m/s, 0.24 m off a wall)
WALL_Z = ([0.25, 0.45], [0.3, 1.5])  # (m to rock sideways, m/s): climb / sink cap grinding a wall
SELF_R = 0.4          # m: returns this close, ahead of the way the drone moves, are its own body
SELF_COS, SELF_V = 0.3, 0.3   # (cos to the velocity, m/s): flying 2 m/s, 3-10 returns at 0.24-0.35 m
#                       straight ahead came every ~0.8 s in open space (rays fired early in the sweep
#                       hit the frame that moved on); they slowed every limiter and went into the map
AHEAD_COS = 0.87      # v19r20, target error 0: rock this far off the heading (30 deg) caps speed (v19r19 0.8, v19r17 0.7, was 60 deg)
SIDE_K = 2             # the 3rd-nearest remembered return: lone returns (rotor dust, noise) do not count
SIDE_MEM = 5          # scans: rock beside the drone is remembered this long (close rock drops out)
WALL_XY_BAND = 0.3    # m up / down: rock at flight level for WALL_XY (v18p te seed 2: -0.56 m/s returning)
WALL_Z_BAND = 0.3     # m up / down: rock at flight level for WALL_Z
#                       (seeds 7, 9 at target error 20: 2.35 m/s along a wall 0.24 m off, broke at 2.0 m/s).
#                       This and the other wall / floor guards below only run with target_error_m > 0: with
#                       the exact survivor position the drone keeps to the passages it was tuned on (10/10),
#                       and the guards cost 26-30 s a lap there (v11 seeds 0, 1 at error 0).
ESCAPE_R, ESCAPE_V, ESCAPE_TAN = 0.45, 0.5, 0.3   # rock closer than ESCAPE_R m sideways: leave it at
#                       ESCAPE_V m/s, along it <= ESCAPE_TAN (v10 seed 0 at target error 20 hung 0.24 m
#                       off a wall for 2 s, wall turbulence threw it in at 2.4 m/s)
ESCAPE_MAP_R = 0.5    # m: a mapped rock voxel centre this close sideways also triggers it (blind < 0.3 m)
ESCAPE_LOOK = 1.0     # m: rock this close sideways sets the way out
ESCAPE_DZ = 0.5       # m up / down: rock at flight level
CONE_R, CONE_GAP, CONE_A, CONE_VMIN, CONE_VZ = 0.6, 0.6, 1.5, 0.5, 0.7   # v19r40 (te only): see cone_limit
AIR_LOOK, AIR_GOAL, AIR_CLIMB, AIR_SINK, AIR_V = 26.0, 15.0, 18.0, 22.0, 0.5   # v19r41 (te only): m of air mapped below; see air_run (te20 seed 12 up the 32 m shaft)
AIR_UP_LOOK, AIR_UP_GOAL, AIR_UP_CLIMB = 30.0, 25.0, 22.0   # v19r50: climb at 22 (was 26; te20 seed 58 out at 24.5 m mapped, the LiDAR maps short overhead); v19r42 (te only): m of air mapped overhead (te20 seed 21, 28 out of course low under the 32 m shaft, roof 30 m up)
ROOF_GOAL, ROOF_STOP = 1.5, 1.2   # v19r40 (te only): m, no goals / no climbing this close under rock
ROOF_GAP, ROOF_FLOOR, ROOF_V = 0.8, 2.0, 0.8   # v19r33 (te only): m roof gap, m floor gap, m/s down. Under a
#   roof the ceiling effect sucked the drone up at -0.2..-0.3 m/s asked; it slid up the sloped roof of the
#   31 m chamber until no floor within 30 m (te20 seed 20 at 229.7 s, v19r30 seed 23 at 217.9 s)
ESCAPE_Z = 0.3        # m/s up / down at most while leaving a wall (1.5 m/s up while grinding, v11 seed 0)
OPEN_FLOOR, OPEN_CLIMB = 5.0, 0.5   # v19r27: was 2.5 (te20 seed 23: 29.6 m under the roof at 1.9 m); m rangefinder, m/s: over a floor with no roof mapped within
#                       COVER_M, keep this high (v10 seed 1: out of course at the foot of the shaft
#                       with the odometry 4.9 m off; the rangefinder does not drift)
IN_K = 0.0            # v19r55: no cost inside the sphere (v19r49: 1/3 still held te20 seed 12 in a room on the near side for 200 s); see shell_cost
W_SHELL = 3.0         # weight of target_gap in choosing a frontier with target_error_m > 0 (W_GOAL 1.0: v13 seed 1
#                       turned back 24 m from the survivor for the near frontiers of a side chamber, rescue at 410 s)
SHELL_W = 9.0         # m each side of the sphere of radius target_error_m round info["target"]
#                       searched when the position is that far off (detector 6 m + drift)
REACH_R = 2.0         # m from the detected survivor: reached (rescue: 3 m)
HOVER_Z = 1.0         # m above the survivor
APPROACH_T = 30.0     # s: give up on a survivor not reached by then
TARGET_T = 20.0       # s near info["target"] without a detection: explore on around it
CRUMB_STEP = 2.0      # m between breadcrumbs on the way in
CRUMB_AHEAD = 12      # breadcrumbs looked ahead on the way back
GIVE_UP_T = 750.0     # s: no survivor by then -> fly home anyway
LAND_R = 1.0          # m: GPS distance to the base at which to land
LAND_V = 0.3          # v19r10: land() sinks at 0.5 m/s and only counts touchdown under 0.6 m/s in all; m/s: slower than this sideways before landing (v21 std seed 5 began at 1.9 m/s and
                      # came down outside the 3 m home radius)
LAND_H = 0.3          # v19r10 (std 18, te 8 slid 2-3 m in the land() phase from 1 m): m by the rangefinder: descend holding position by GPS, hand over to land this low
LAND_R_SINK = 1.5     # m by GPS: sink toward the pad this close
PRESS_V, TOUCH_H = 1.0, 0.10   # m/s down below LAND_H; m by the rangefinder: on the floor
SINK_MIN = 0.4        # m/s: sink at least this fast to LAND_H (ground effect: 0.15 g lift within 0.6 m)
HOLD_K, HOLD_V = 0.6, 0.6   # GPS hold over the pad: m/s per m off, cap m/s
SINK_K, SINK_V = 0.8, (0.25, 1.2)   # sink speed (m/s) per m above LAND_H, clipped
LAND_R_GO = 1.0       # m: and this close to the base by GPS (v21d te seed 2 began 0.9 m off, drifted 2.4 m)

# The 13 "positive" neighbour offsets; with their mirror images, all 26.
OFFSETS = [o for o in np.ndindex(3, 3, 3)]
OFFSETS = [tuple(np.array(o) - 1) for o in OFFSETS if tuple(np.array(o) - 1) > (0, 0, 0)]


class VoxelMap:
    """Occupancy grid in the odom frame, log-odds in int8."""

    def __init__(self, lo, hi, res=VOXEL):
        self.res = res
        self.lo = np.floor(np.asarray(lo) / res) * res
        self.shape = np.ceil((np.asarray(hi) - self.lo) / res).astype(int) + 1
        self.L = np.zeros(self.shape, dtype=np.int8)
        # When each BLOCK^3 block first held rock, s (32767: never).
        self.born = np.full(-(-self.shape // BLOCK), 32767, dtype=np.int16)

    def index(self, pts):
        """Voxel indices (N, 3) of points, and which of them fall inside the grid."""
        ijk = np.floor((np.asarray(pts) - self.lo) / self.res).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return ijk, ok

    def center(self, ijk):
        return self.lo + (np.asarray(ijk) + 0.5) * self.res

    def _add(self, ijk, step):
        if len(ijk) == 0:
            return
        flat = np.unique(np.ravel_multi_index(ijk.T, self.shape))   # each voxel once per sweep
        v = self.L.flat[flat].astype(np.int16) + step
        self.L.flat[flat] = np.clip(v, L_MIN, L_MAX).astype(np.int8)

    def _add_flat(self, flat, step):
        """As _add, for unique flat indices."""
        if len(flat) == 0:
            return
        v = self.L.flat[flat].astype(np.int16) + step
        self.L.flat[flat] = np.clip(v, L_MIN, L_MAX).astype(np.int8)

    def update(self, origin, hits, t=0.0):
        """One sweep at time t: origin (3,) and returns (N, 3), both in the map frame."""
        if len(hits) == 0:
            return
        d = hits - origin
        r = np.linalg.norm(d, axis=1)
        u = d / r[:, None]
        # Air: samples every half voxel from the sensor to just short of the return.
        reach = np.minimum(r - self.res, FREE_MAX)
        n = np.maximum((reach / (self.res / 2)).astype(int), 0)
        ray = np.repeat(np.arange(len(r)), n)
        k = np.arange(len(ray)) - np.repeat(np.cumsum(n) - n, n) + 1     # 1..n along each ray
        free = origin + u[ray] * (k * self.res / 2)[:, None]
        hit_ijk, hit_ok = self.index(hits)
        free_ijk, free_ok = self.index(free)
        hit_flat = np.unique(np.ravel_multi_index(hit_ijk[hit_ok].T, self.shape))
        if free_ok.any():
            ff = np.unique(np.ravel_multi_index(free_ijk[free_ok].T, self.shape))   # each voxel once
            ff = ff[~np.isin(ff, hit_flat, assume_unique=True)]   # a voxel hit this sweep is not air
            self._add_flat(ff, MISS)
        self._add_flat(hit_flat, HIT)
        rock = hit_ijk[hit_ok]
        rock = rock[self.L[tuple(rock.T)] > OCC_T] // BLOCK
        if len(rock):
            b = tuple(rock.T)
            self.born[b] = np.minimum(self.born[b], int(t))

    def old(self, pts, before):
        """Which points lie in blocks that held rock already at time `before`."""
        ijk, ok = self.index(pts)
        out = np.zeros(len(pts), dtype=bool)
        out[ok] = self.born[tuple((ijk[ok] // BLOCK).T)] <= before
        return out

    def occupied_near(self, p, radius, limit):
        """Centres of rock voxels within radius of p, at most limit of them."""
        lo, _ = self.index([p - radius])
        hi, _ = self.index([p + radius])
        lo, hi = np.clip(lo[0], 0, self.shape - 1), np.clip(hi[0], 0, self.shape - 1) + 1
        sub = self.L[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        ijk = np.argwhere(sub > OCC_T) + lo
        if len(ijk) > limit:
            ijk = ijk[np.random.default_rng(0).choice(len(ijk), limit, replace=False)]
        return self.center(ijk)

    def counts(self):
        return int((self.L > OCC_T).sum()), int((self.L < FREE_T).sum())


def _pair_slices(o, shape):
    """Slices a, b such that voxel a + o = voxel b, inside a grid of this shape."""
    a = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(o, shape))
    b = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(o, shape))
    return a, b


class Plan:
    """Shortest paths from the drone over the flyable voxels of one map window."""

    def __init__(self, vmap, pos, half_m):
        half = np.ceil(np.asarray(half_m) / vmap.res).astype(int)
        c, _ = vmap.index([pos])
        lo = np.clip(c[0] - half, 0, vmap.shape)
        hi = np.clip(c[0] + half + 1, 0, vmap.shape)
        self.vmap = vmap
        sub = vmap.L[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        # Only the box around the air seen matters (plus room for the distance to rock).
        air = np.argwhere(sub < FREE_T)
        if len(air):
            pad = int(np.ceil(CLEAR_PREF / vmap.res)) + 1
            a = np.maximum(air.min(0) - pad, 0)
            b = np.minimum(air.max(0) + pad + 1, sub.shape)
            sub = sub[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
            lo = lo + a
        self.lo = lo
        self.occ = sub > OCC_T
        self.free = sub < FREE_T
        self.clear = (distance_transform_edt(~self.occ, return_indices=False, sampling=vmap.res)
                      .astype(np.float32) if self.occ.any() else np.full(sub.shape, 99.0, np.float32))
        self.trav = self.free & (self.clear >= CLEAR_MIN)
        self.cells = np.argwhere(self.trav)                       # flyable voxels, window indices
        self.n = len(self.cells)
        self.dist = self.pred = None
        if self.n == 0:
            return
        idx = -np.ones(sub.shape, dtype=np.int64)
        idx[self.trav] = np.arange(self.n)
        pen = 1.0 + CLEAR_K * np.clip((CLEAR_PREF - self.clear) / (CLEAR_PREF - CLEAR_MIN), 0.0, 1.0)
        rows, cols, w = [], [], []
        for o in OFFSETS:
            a, b = _pair_slices(o, sub.shape)
            both = self.trav[a] & self.trav[b]
            rows.append(idx[a][both])
            cols.append(idx[b][both])
            w.append(np.linalg.norm(o) * vmap.res * 0.5 * (pen[a][both] + pen[b][both]))
        g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(self.n, self.n)).tocsr()
        self.start = self.nearest(pos, 1.5)
        if self.start is None:
            return
        self.dist, self.pred = dijkstra(g, directed=False, indices=self.start, return_predecessors=True)

    @property
    def ok(self):
        return self.dist is not None

    def points(self, k):
        """Odom positions of flyable voxels k."""
        return self.vmap.center(self.cells[k] + self.lo)

    def nearest(self, p, radius):
        """Flyable voxel nearest to p within radius (index into cells), or None."""
        d = np.linalg.norm(self.points(np.arange(self.n)) - p, axis=1)
        k = int(np.argmin(d))
        return k if d[k] <= radius else None

    def reachable_near(self, p, radius):
        """Reachable flyable voxel within radius of p with the least path cost, or None."""
        d = np.linalg.norm(self.points(np.arange(self.n)) - p, axis=1)
        near = np.flatnonzero((d <= radius) & np.isfinite(self.dist))
        return None if len(near) == 0 else int(near[np.argmin(self.dist[near])])

    def frontiers(self, staging_box):
        """Reachable flyable voxels next to unknown space, inside the cave."""
        unknown = ~self.occ & ~self.free
        p = np.pad(unknown, 1)
        nb = (p[2:, 1:-1, 1:-1] | p[:-2, 1:-1, 1:-1] | p[1:-1, 2:, 1:-1] | p[1:-1, :-2, 1:-1]
              | p[1:-1, 1:-1, 2:] | p[1:-1, 1:-1, :-2])
        above, below = self._roofed()
        frac = uniform_filter(unknown.astype(np.float32), size=5, mode="constant")
        mask = self.trav & nb & above & below & (frac >= FRONT_FRAC) & (self.clear >= FRONT_CLEAR)
        f = np.flatnonzero(mask[tuple(self.cells.T)] & np.isfinite(self.dist))
        if staging_box is not None and len(f):
            lo, hi = np.asarray(staging_box)
            pts = self.points(f)
            f = f[~np.all((pts >= lo) & (pts <= hi), axis=1)]
        return f

    def _roofed(self):
        """Per window voxel: something other than open air within ROOF_M above / below, i.e. inside
        the tunnels. Read from the whole map, not the cropped window (seed 6: the window ended 2 m
        over the top of a shaft, so no frontier up there passed and the drone never climbed it).
        Rock counts within ROOF_XY sideways (shaft walls); unknown in the voxel's own column counts
        too (the LiDAR's +-45 deg fan leaves the space straight up and down unseen)."""
        res, k = self.vmap.res, int(ROOF_M / self.vmap.res)
        r = int(ROOF_XY / res)
        lo, sh = self.lo, self.occ.shape
        z0, z1 = max(lo[2] - k, 0), min(lo[2] + sh[2] + k, self.vmap.shape[2])
        L = self.vmap.L[lo[0]:lo[0] + sh[0], lo[1]:lo[1] + sh[1], z0:z1]
        rock = maximum_filter(L > OCC_T, size=(2 * r + 1, 2 * r + 1, 1), mode="constant")
        seen = (rock | ((L >= FREE_T) & (L <= OCC_T))).astype(np.int32)
        cs = np.concatenate([np.zeros(sh[:2] + (1,), np.int32), np.cumsum(seen, axis=2)], axis=2)
        z = np.arange(sh[2]) + (lo[2] - z0)                       # window z -> index in L
        top = np.minimum(z + 1 + k, L.shape[2])
        bot = np.maximum(z - k, 0)
        return (cs[:, :, top] - cs[:, :, z + 1]) > 0, (cs[:, :, z] - cs[:, :, bot]) > 0

    def under_roof(self, k_idx):
        """Voxels k with rock mapped within ROOF_GOAL straight over them (3x3 columns, v19r40)."""
        L, n = self.vmap.L, int(np.ceil(ROOF_GOAL / self.vmap.res))
        c = self.cells[k_idx] + self.lo
        return np.array([bool((L[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2, kz + 1:kz + 1 + n] > OCC_T).any())
                         for i, j, kz in c], dtype=bool)

    def air_above(self, k_idx):
        """For voxels k: m of air mapped straight up (v19r42)."""
        c = self.cells[k_idx] + self.lo
        return np.array([air_run_up(self.vmap.L, i, j, kz) for i, j, kz in c]) * self.vmap.res

    def air_below(self, k_idx):
        """For voxels k: m of air mapped straight down (the longest run over the 3x3 columns,
        unknown or rock ends a run)."""
        c = self.cells[k_idx] + self.lo
        return np.array([air_run(self.vmap.L, i, j, kz) for i, j, kz in c]) * self.vmap.res

    def open_sky(self, k_idx):
        """For flyable voxels k: known tall open space overhead, i.e. no rock mapped within COVER_M
        straight over them (within COVER_XY) and the OPEN_RUN m right above mapped free. The course
        needs rock within 30 m straight up; at the foot of the 32 m shaft there is none (a variant
        that went down there for a floor frontier was out of course in seeds 2, 4, 7). Unknown
        overhead does not count: a guard on 'no rock mapped' alone also cut downhill frontiers,
        whose roof is seldom mapped yet (slowest seed 458.6 -> 480.9 s)."""
        res, L = self.vmap.res, self.vmap.L
        n, r, m = int(COVER_M / res), int(np.ceil(COVER_XY / res)), int(OPEN_RUN / res)
        c = self.cells[k_idx] + self.lo
        out = np.zeros(len(c), dtype=bool)
        for q, (i, j, kz) in enumerate(c):
            if (L[i, j, kz + 1:kz + 1 + m] < FREE_T).all() and \
                    not (L[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1, kz + 1:kz + 1 + n] > OCC_T).any():
                out[q] = True
        return out

    def path_to(self, k):
        """Odom positions from the drone's voxel to voxel k."""
        out = [k]
        while out[-1] != self.start and self.pred[out[-1]] >= 0 and len(out) < self.n:
            out.append(int(self.pred[out[-1]]))
        return self.points(np.array(out[::-1]))


def no_self_hits(obs):
    """obs.lidar without the drone's own frame (see SELF_R)."""
    L = np.asarray(obs.lidar, dtype=float)
    v = np.asarray(obs.vel, dtype=float)
    sp = float(np.linalg.norm(v))
    if len(L) == 0 or sp < SELF_V:
        return L
    r = np.linalg.norm(L, axis=1)
    close = np.flatnonzero(r < SELF_R)
    if len(close) == 0:
        return L
    P = L[close] @ body_rotation(obs.roll, obs.pitch, obs.yaw).T
    ahead = (P @ v) / (r[close] * sp) > SELF_COS
    return np.delete(L, close[ahead], axis=0)


def air_run(L, i, j, k):
    """Voxels of mapped air straight under (i, j, k), the most over the 3x3 columns (v19r36)."""
    n = int(AIR_LOOK / VOXEL)
    col = L[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2, max(k - n, 0):k][:, :, ::-1] < FREE_T
    if col.size == 0:
        return 0
    run = np.where(col.all(axis=2), col.shape[2], np.argmin(col, axis=2))
    return int(run.max())


def air_run_up(L, i, j, k):
    """Voxels of mapped air straight over (i, j, k), the most over the 3x3 columns (v19r42)."""
    n = int(AIR_UP_LOOK / VOXEL)
    col = L[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2, k + 1:k + 1 + n] < FREE_T
    if col.size == 0:
        return 0
    run = np.where(col.all(axis=2), col.shape[2], np.argmin(col, axis=2))
    return int(run.max())


def kth(r, k):
    """k-th smallest of r (0-based), the largest if r is shorter."""
    k = min(k, len(r) - 1)
    return float(np.partition(r, k)[k])


def speed_limit_k(obs, direction, cos_ahead=0.5):
    """team1_pid.speed_limit on the 3rd-nearest return ahead: a lone return (rotor dust within 2 m
    near the floor, noise) slowed every leg (v18x seed 2: -0.6 m/s mean while exploring)."""
    if len(obs.lidar) == 0 or np.linalg.norm(direction[:2]) < 1e-6:
        return SLOW[1][1]
    pts = flight_band(obs)
    u = direction[:2] / np.linalg.norm(direction[:2])
    r = np.linalg.norm(pts[:, :2], axis=1)
    ahead = pts[:, :2] @ u > cos_ahead * r
    if not ahead.any():
        return SLOW[1][1]
    (d0, v0), (d1, v1) = SLOW
    return float(np.interp(kth(r[ahead], SIDE_K), [d0, d1], [v0, v1]))


def slide_pts(pts, v):
    """team1_pid.slide on given flight-level points: drop the part of v into near rock, push off."""
    if len(pts) == 0:
        return v
    r = np.linalg.norm(pts[:, :2], axis=1)
    near = r < SLIDE_R
    if not near.any():
        return v
    w = (SLIDE_R - r[near])[:, None]
    n = (pts[near, :2] / r[near, None] * w).sum(0)
    n /= np.linalg.norm(n) + 1e-9
    v = v.copy()
    into = v[:2] @ n
    if into > 0:
        v[:2] -= into * n
    v[:2] -= PUSH * (SLIDE_R - r[near].min()) * n
    return v


class Team1Agent(Agent):
    def __init__(self, drone_id, n_drones, info):
        super().__init__(drone_id, n_drones, info)
        self.side_mem = []
        self.over_t = None
        self.rd_last = np.inf
        self.press_n = 0
        self.base = np.array(info["base"], dtype=float)
        self.target = np.array(info["target"], dtype=float)
        # The survivor is exactly this far from info["target"], in a random direction (sim.py).
        self.terr = float(info.get("target_error_m") or 0.0)
        self.staging = info.get("staging_box")
        # The survivor is up to terr off info["target"], up or down too: the map has to reach that far
        # (te seed 1 at z 20 with info["target"] at z 1.8: the map stopped at z 21.8, the ledge to the
        # survivor at z 23 was outside it and the drone searched the floor until 610 s).
        lo = np.minimum(self.base, self.target) - MARGIN - [0.0, 0.0, self.terr]
        hi = np.maximum(self.base, self.target) + MARGIN + [0.0, 0.0, self.terr]
        self.map = VoxelMap(lo, hi)
        self.mount = np.array(info["lidar_mount"], dtype=float)
        route = np.array(info["entrance_route"] or [info["entrance"]], dtype=float).reshape(-1, 3)
        self.legs = list(route)
        self.leg = 0
        self.pid = PID(KP, KI, KD)
        self.vmax = np.array([info["max_speed_xy"], info["max_speed_xy"], info["max_speed_z"]])
        self.mode = "entrance"          # entrance -> explore -> approach -> return -> home (GPS)
        self.last_t = None
        self.pos = self.base.copy()
        self.hold_at = None
        self.shown, self.shown_t = [], -1.0
        self.counts = (0, 0)
        # planning
        self.path = None                # odom positions to fly along
        self.goal = None
        self.plan_t = -1e9
        self.best, self.best_t = None, 0.0
        self.black = []                 # blacklisted goals
        self.anchor, self.anchor_t = None, 0.0   # watchdog: where the drone was, and since when
        self.near_target_t = None       # when the drone first came near info["target"]
        # survivor and home
        self.survivor = None
        self.seen_t = None
        self.crumbs = []
        self.crumb_i = 0                # on the way back: next breadcrumb (reversed list)
        self.gps_off = None
        self.landing = False
        # localization: corrected pose = Rz(c_yaw) @ odom pose + c_t
        self.c_yaw, self.c_t = 0.0, np.zeros(3)
        self.loc_t = -1e9
        self.loc_ok = self.loc_tried = 0
        self.raw_pos = self.base.copy()

    # ================================================================== main loop
    def step(self, obs):
        if obs.landed:
            return Command()
        obs = replace(obs, lidar=no_self_hits(obs))
        self.raw_pos = np.asarray(obs.pos, dtype=float).copy()
        if self.mode != "entrance" and obs.t - self.loc_t >= LOC_T:
            self.loc_t = obs.t
            self.localize(obs)
        obs = self.corrected(obs)
        cmd = self.act(obs)
        # The command was worked out in the corrected frame; the flight controller wants odom.
        c, s = np.cos(-self.c_yaw), np.sin(-self.c_yaw)
        v = np.asarray(cmd.vel, dtype=float)
        cmd.vel = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])
        return cmd

    def act(self, obs):
        dt = 0.1 if self.last_t is None else obs.t - self.last_t
        self.last_t = obs.t
        self.pos = obs.pos.copy()
        self.update_map(obs)

        keys = PILOT["keys"]
        if keys:
            self.path = None
            return self.hand(obs, keys)
        if self.landing:
            return Command(land=True)

        if self.mode in ("entrance", "explore", "approach"):
            if not self.crumbs or np.linalg.norm(obs.pos - self.crumbs[-1]) >= CRUMB_STEP:
                self.crumbs.append(obs.pos.copy())
            self.look_for_survivor(obs)
            if self.mode != "approach" and obs.t > GIVE_UP_T:
                self.go_back(obs, f"no survivor by {GIVE_UP_T:.0f} s")

        if self.mode == "entrance":
            goal = self.legs[self.leg]
            if np.linalg.norm(goal - obs.pos) < ACCEPT_R:
                if self.leg < len(self.legs) - 1:
                    self.leg += 1
                    self.pid.reset()
                else:
                    self.mode = "explore"
                    print(f"[team1] t={obs.t:.1f} s: at the entrance, exploring")
            return self.fly_to(obs, goal, dt)

        if self.mode == "approach":
            return self.fly_to(obs, self.survivor + [0.0, 0.0, HOVER_Z], dt, look=self.survivor)

        if self.mode == "home" or (self.mode == "return" and self.update_homing(obs)):
            error = self.base - (obs.pos + np.r_[self.gps_off, 0.0])
            rd = getattr(obs, "range_down", None)
            rd = float(rd) if rd is not None and np.isfinite(rd) else np.inf
            if np.isfinite(rd):
                self.rd_last = rd
            elif self.rd_last < LAND_H:
                rd = 0.0                                          # under the rangefinder's minimum: on the floor
            over = np.linalg.norm(error[:2]) < LAND_R_GO
            if np.linalg.norm(error[:2]) > LAND_R_SINK or self.over_t is None:
                self.over_t = obs.t
            vh = np.linalg.norm(np.asarray(obs.vel[:2], float))
            # On the floor: pressed down yet not sinking, two ticks running (v19r13 te 6 landed at
            # rd 0.11 still 3 cm up; land() then floated it 0.4 m up and about for 7 s).
            self.press_n = self.press_n + 1 if rd < TOUCH_H and abs(float(obs.vel[2])) < 0.15 else 0
            if over and ((self.press_n >= 2 and vh < LAND_V) or (obs.t - self.over_t > 15.0 and vh < 2 * LAND_V)):
                print(f"[team1] t={obs.t:.1f} s: over the base by GPS, landing")
                self.landing = True
                return Command(land=True)
            self.update_homing(obs)
            if np.linalg.norm(error[:2]) < LAND_R_SINK and np.isfinite(rd):
                # The sim's landing sinks with no hold sideways (v18s std seed 17 drifted 3 m):
                # sink under GPS hold to LAND_H first, briskly (v18v took 15 s from 2.3 m).
                # Plain GPS hold, not fly_to: rotor dust near the floor gave its wall logic phantom
                # rock, and v19r10 swung +-1 m/s at 0.3 m for 15-30 s (open staging area: no rock).
                vxy = HOLD_K * error[:2]
                n = np.linalg.norm(vxy)
                if n > HOLD_V:
                    vxy *= HOLD_V / n
                vz = -float(np.clip(SINK_K * (rd - 0.8 * LAND_H), SINK_MIN, SINK_V[1]))   # ground effect held v19r11 at 0.5 m
                if rd < LAND_H:
                    # land() sinks at only 0.5 m/s: ground effect held v19r12 std 4 hovering 0.1 m up for
                    # 5 s, sliding 0.3-0.9 m/s out of the home radius. Press onto the floor first.
                    vz = -PRESS_V
                return Command(vel=np.r_[vxy, vz], yaw_rate=0.0)
            return self.fly_to(obs, obs.pos + error, dt)

        # explore / return: plan in the map, fly along the path
        if self.anchor is None or np.linalg.norm(obs.pos - self.anchor) > STAY_R:
            self.anchor, self.anchor_t = obs.pos.copy(), obs.t
        elif obs.t - self.anchor_t > STAY_T and self.goal is not None:
            print(f"[team1] t={obs.t:.1f} s: no headway in {STAY_T:.0f} s, dropping the goal")
            self.black.append(self.goal.copy())
            self.path, self.goal = None, None
            self.anchor_t = obs.t
        if self.goal is not None:
            dist = float(np.linalg.norm(self.goal - obs.pos))
            if self.best is None or dist < self.best - STALL_GAIN:
                self.best, self.best_t = dist, obs.t
            if dist < GOAL_R:
                self.goal_reached(obs)
            elif obs.t - self.best_t > STALL_T:
                print(f"[team1] t={obs.t:.1f} s: stuck {dist:.1f} m from the goal, dropping it")
                self.black.append(self.goal.copy())
                self.path = None
                # Restart the stall clock; on the way back skip the breadcrumb (the blacklist does not
                # apply there, so the same one came back and this fired every tick: 197 times in 36 s,
                # each a replan, on seed 1 at target error 20).
                self.best, self.best_t = None, obs.t
                if self.mode == "return":
                    self.crumb_i += 1
        # No goal in reach (holding): retry only every HOLD_REPLAN_T; each try can cost ~2 s
        # (window x2), and replanning every tick froze the drone (seed 6: step median 2.2 s).
        holding = self.path is None and self.hold_at is not None
        if (self.path is None and not holding) or obs.t - self.plan_t >= (HOLD_REPLAN_T if holding else REPLAN_T):
            self.replan(obs)
        if self.path is None:
            return self.fly_to(obs, self.hold_at if self.hold_at is not None else obs.pos, dt,
                               look=obs.pos + [np.cos(obs.yaw + 1), np.sin(obs.yaw + 1), 0])  # turn, look
        self.hold_at = None
        return self.fly_to(obs, self.carrot(obs.pos), dt, look=self.look_dir(obs),
                           remain=self.remaining(obs.pos))   # path cruise at target error too

    # ================================================================== localization
    def corrected(self, obs):
        """obs with pos, vel and yaw moved from the odom frame into the map frame."""
        c, s = np.cos(self.c_yaw), np.sin(self.c_yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return replace(obs, pos=R @ np.asarray(obs.pos, dtype=float) + self.c_t,
                       vel=R @ np.asarray(obs.vel, dtype=float), yaw=obs.yaw + self.c_yaw)

    def localize(self, raw):
        """Align this sweep to the map (ICP) and nudge the odom -> map correction toward it."""
        pts = raw.lidar[np.all(np.isfinite(raw.lidar), axis=1)]
        r = np.linalg.norm(pts, axis=1)
        pts = pts[(r > LOC_RANGE[0]) & (r < LOC_RANGE[1])]
        if len(pts) < 100:
            return
        if len(pts) > LOC_PTS:
            pts = pts[np.random.default_rng(int(raw.t * 10)).choice(len(pts), LOC_PTS, replace=False)]
        obs = self.corrected(raw)
        ref = self.map.occupied_near(obs.pos, LOC_REF_R, LOC_REF_N)
        ref = ref[self.map.old(ref, raw.t - LOC_AGE)]
        if len(ref) < 500:
            return
        self.loc_tried += 1
        tree = cKDTree(ref)
        P = pts @ body_rotation(obs.roll, obs.pitch, obs.yaw).T + obs.pos     # sweep in the map frame
        pivot = obs.pos
        yaw, t = 0.0, np.zeros(3)                                            # step found so far
        for _ in range(LOC_ITERS):
            c, s = np.cos(yaw), np.sin(yaw)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            Q = (P - pivot) @ Rz.T + pivot + t
            d, k = tree.query(Q, distance_upper_bound=LOC_MATCH)
            ok = np.isfinite(d)
            if ok.mean() < LOC_MIN_MATCH:
                return
            a, b = Q[ok] - pivot, ref[k[ok]] - pivot
            am, bm = a.mean(0), b.mean(0)
            # 2D Kabsch for yaw, then the translation that lines up the means.
            h = (a[:, :2] - am[:2]).T @ (b[:, :2] - bm[:2])
            dyaw = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
            c, s = np.cos(dyaw), np.sin(dyaw)
            Rd = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            dt_ = bm - Rd @ am
            yaw += dyaw
            t = Rd @ t + dt_
        # Take part of the step, clamped: drift is slow, so a big jump is more likely a bad match.
        yaw = float(np.clip(LOC_GAIN * yaw, -LOC_MAX_YAW, LOC_MAX_YAW))
        t = LOC_GAIN * t
        n = np.linalg.norm(t)
        if n > LOC_MAX_T:
            t *= LOC_MAX_T / n
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.c_yaw += yaw
        self.c_t = Rz @ (self.c_t - pivot) + pivot + t
        self.loc_ok += 1

    # ================================================================== mapping
    def update_map(self, obs):
        if len(obs.lidar) == 0:
            return
        R = body_rotation(obs.roll, obs.pitch, obs.yaw)
        self.map.update(obs.pos + R @ self.mount, obs.lidar @ R.T + obs.pos, obs.t)

    # ================================================================== planning
    def replan(self, obs):
        self.plan_t = obs.t
        for grow in (1, 2):
            plan = Plan(self.map, obs.pos, np.array(WINDOW) * grow)
            if not plan.ok:
                break
            k = self.choose(plan, obs)
            if k is not None:
                path = plan.path_to(k)
                goal = path[-1]
                if self.goal is None or np.linalg.norm(goal - self.goal) > GOAL_R:
                    self.best, self.best_t = None, obs.t          # new goal: restart the stall clock
                self.goal, self.path = goal, path
                return
        if self.path is not None or self.hold_at is None:
            print(f"[team1] t={obs.t:.1f} s: no goal in reach ({self.mode}), turning to look around")
        self.path, self.goal = None, None
        if self.hold_at is None:
            self.hold_at = obs.pos.copy()

    def choose(self, plan, obs):
        """Index of the goal voxel in this plan, or None."""
        if self.mode == "return":
            # The farthest of the next few breadcrumbs that the map has a path to.
            back = self.crumbs[::-1]
            # Skip loops of the way in: if a breadcrumb further down the list than CRUMB_AHEAD is
            # already reachable in this plan, jump to it (seed 1 at target error 20 flew back through
            # a 40 s detour into a side chamber, 12 crumbs ahead only cover 24 m).
            reach = np.flatnonzero(np.isfinite(plan.dist))
            if len(reach) and self.crumb_i < len(back):
                dd, _ = cKDTree(plan.points(reach)).query(np.array(back[self.crumb_i:]), distance_upper_bound=1.5)
                ok = np.flatnonzero(np.isfinite(dd))
                if len(ok) and ok[-1] > CRUMB_AHEAD:
                    self.crumb_i += int(ok[-1]) - CRUMB_AHEAD
            d = [np.linalg.norm(c - obs.pos) for c in back[self.crumb_i:self.crumb_i + CRUMB_AHEAD]]
            if d:
                self.crumb_i += int(np.argmin(d))                 # the nearest one: passed those before it
            for j in range(min(self.crumb_i + CRUMB_AHEAD, len(back)) - 1, self.crumb_i - 1, -1):
                k = plan.reachable_near(back[j], 1.5)
                if k is not None:
                    return k
            return None
        # Explore: frontiers, plus the voxels around the given survivor position.
        cand = list(plan.frontiers(self.staging))
        near_t = plan.reachable_near(self.target + [0.0, 0.0, HOVER_Z], 3.0)
        if near_t is not None and self.near_target_t is None:
            cand.append(near_t)
        if self.target_gap(obs.pos[None])[0] < self.search_r() + 5.0:
            cand.extend(self.search_points(plan))
        cand = np.array(cand, dtype=int)
        if len(cand) == 0:
            return None
        pts = plan.points(cand)
        current = np.zeros(len(cand), dtype=bool) if self.goal is None \
            else np.linalg.norm(pts - self.goal, axis=1) < GOAL_R
        # Near frontiers are not worth a plan, except the goal already being flown to: dropping it
        # when 3 m short had the drone swing between a frontier above and one below.
        keep = (np.linalg.norm(pts - obs.pos, axis=1) >= GOAL_MIN) | current
        for b in self.black:
            keep &= np.linalg.norm(pts - b, axis=1) > BLACK_R
        # Not down into tall open space with no roof mapped (out of course if none within 30 m).
        low = np.flatnonzero(keep & (pts[:, 2] < obs.pos[2] - COVER_DROP))
        if len(low):
            keep[low[plan.open_sky(cand[low])]] = False
        # v19r40, te only: not up under the roof. The ceiling effect (0.35 g within 0.8 m) held the
        # drone to it at -0.8 m/s asked, it slid up the roof until out of course (te20 seeds 12, 16, 20).
        if self.terr > 0 and keep.any():
            idx = np.flatnonzero(keep)
            keep[idx[plan.under_roof(cand[idx])]] = False
            idx = np.flatnonzero(keep)                            # v19r41 (as v19r36): nor over tall known air
            keep[idx[plan.air_below(cand[idx]) >= AIR_GOAL]] = False
            idx = np.flatnonzero(keep)                            # v19r42: nor low under a tall shaft
            keep[idx[plan.air_above(cand[idx]) >= AIR_UP_GOAL]] = False
        if not keep.any():
            return None
        cand, pts, current = cand[keep], pts[keep], current[keep]
        score = plan.dist[cand] + (W_GOAL if self.terr <= 0 else W_SHELL) * self.shell_cost(pts)
        # Keep to the current goal while it is still a candidate, unless another is clearly better.
        score = score - SWITCH * current
        return int(cand[np.argmin(score)])

    def goal_reached(self, obs):
        if self.mode == "explore" and np.linalg.norm(self.goal - self.target) < 4.0 and self.near_target_t is None:
            self.near_target_t = obs.t
            print(f"[team1] t={obs.t:.1f} s: at the given survivor position, nothing seen yet; exploring around it")
        self.path = None                                          # plan the next one now

    def remaining(self, pos):
        """Path length from the drone to the end of the path, m."""
        path = self.path
        i = int(np.argmin(np.linalg.norm(path - pos, axis=1)))
        return float(np.linalg.norm(path[i] - pos) + np.linalg.norm(np.diff(path[i:], axis=0), axis=1).sum())

    def carrot(self, pos):
        """The point LOOKAHEAD m along the path from where the drone is."""
        path = self.path
        i = int(np.argmin(np.linalg.norm(path - pos, axis=1)))
        ahead = np.linalg.norm(path[i:] - pos, axis=1)
        j = np.flatnonzero(ahead >= LOOKAHEAD)
        return path[i + j[0]] if len(j) else path[-1]

    def search_points(self, plan):
        """Reachable voxels within SEARCH_R of the given survivor position that the drone has not
        yet passed within SEARCH_GAP of. With odometry off by 7-9 m the survivor is not where the
        map says (seed 8 hovered 8-16 m from it for 100 s; seed 4 passed it at 6 m)."""
        P = plan.points(np.arange(plan.n))
        idx = np.flatnonzero(np.isfinite(plan.dist) & (self.target_gap(P) < self.search_r())
                             & (plan.clear[tuple(plan.cells.T)] >= FRONT_CLEAR))
        if len(idx) and self.crumbs:
            d, _ = cKDTree(np.array(self.crumbs)).query(P[idx])
            idx = idx[d > SEARCH_GAP]
        return idx[::max(1, len(idx) // 400)]

    def searching(self, obs):
        return self.mode == "explore" and self.target_gap(obs.pos[None])[0] < self.search_r()

    def shell_cost(self, P):
        """target_gap for choosing frontiers; with target_error_m > 0 the inside of the sphere costs
        IN_K of it: crossing it is the way to the far side (v19r49: te20 seed 50 searched the near
        side of the sphere for 600 s, the corridor to the survivor ran through its middle)."""
        if self.terr <= 0:
            return self.target_gap(P)
        d = np.linalg.norm(np.asarray(P, dtype=float) - self.target, axis=1)
        return np.where(d >= self.terr, d - self.terr, IN_K * (self.terr - d))

    def target_gap(self, P):
        """How far points are from where the survivor can be: from info["target"] itself, or with
        target_error_m > 0 from the sphere of that radius round it (the survivor is on it; aiming at
        the centre put the search 20 m off, and the centre can be inside rock)."""
        d = np.linalg.norm(np.asarray(P, dtype=float) - self.target, axis=1)
        return d if self.terr <= 0 else np.abs(d - self.terr)

    def escape_wall(self, obs, v, band):
        """Last word on the command next to rock: away from it at ESCAPE_V, along it at ESCAPE_TAN
        or less, up / down at ESCAPE_Z or less. The LiDAR sees nothing closer than 0.3 m and the
        frame is 0.2 m wide, so the rock the drone touches is not in the sweep (v11 seed 0 at target
        error 20 ground along a wall for 3 s, 'away from the returns' pushed it in, broke at 2.7 m/s):
        the direction comes from the map's rock around the drone as well as the sweep."""
        r = np.linalg.norm(band[:, :2], axis=1) if len(band) else np.zeros(0)
        map_rock = self.rock_near(obs.pos)
        dm = np.linalg.norm(map_rock[:, :2], axis=1) if len(map_rock) else np.zeros(0)
        if not ((r < ESCAPE_R).any() or (dm < ESCAPE_MAP_R).any()):
            return v
        P = np.vstack([band[r < ESCAPE_LOOK, :2], map_rock[dm < ESCAPE_LOOK + VOXEL, :2]])
        d = np.linalg.norm(P, axis=1)
        keep = d > 1e-3
        if not keep.any():
            return v
        n = -(P[keep] / d[keep, None] ** 3).sum(0)                # 1/d^2, away from the rock
        if np.linalg.norm(n) < 1e-9:
            return v
        n /= np.linalg.norm(n)
        v = v.copy()
        out = float(v[:2] @ n)
        tan = v[:2] - out * n
        h = np.linalg.norm(tan)
        if h > ESCAPE_TAN:
            tan *= ESCAPE_TAN / h
        v[:2] = tan + ESCAPE_V * n
        v[2] = float(np.clip(v[2], -ESCAPE_Z, ESCAPE_Z))
        return v

    def rock_near(self, pos):
        """Mapped rock voxel centres within ESCAPE_LOOK + 1 voxel sideways and ESCAPE_DZ up / down,
        relative to pos."""
        m = self.map
        ijk, ok = m.index([pos])
        if not ok[0]:
            return np.zeros((0, 3))
        i, j, k = ijk[0]
        a, c = int(np.ceil(ESCAPE_LOOK / m.res)) + 1, int(np.ceil(ESCAPE_DZ / m.res))
        lo = np.maximum([i - a, j - a, k - c], 0)
        sub = m.L[lo[0]:i + a + 1, lo[1]:j + a + 1, lo[2]:k + c + 1] > OCC_T
        idx = np.argwhere(sub)
        if not len(idx):
            return np.zeros((0, 3))
        P = m.center(idx + lo) - pos
        return P[np.abs(P[:, 2]) < ESCAPE_DZ]

    def cone_limit(self, obs, v):
        """3-D stop distance (v19r34, te only): every other limiter looks at rock at flight level, so
        a climb on a slant into an overhang went unseen (te20 seed 24: 2.4 m/s across, 1.5 m/s up,
        broke at 2.1 m/s). Rock within CONE_R of the line along the command or the drone's own
        velocity caps the speed to stop CONE_GAP m short at CONE_A."""
        if not len(obs.lidar):
            return v
        P = obs.lidar @ body_rotation(obs.roll, obs.pitch, obs.yaw).T
        P = P[np.all(np.isfinite(P), axis=1)]
        P = P[np.linalg.norm(P, axis=1) > SELF_R]                 # not the frame's own returns
        if not len(P):
            return v
        cap = np.inf
        for w in (np.asarray(v, dtype=float), np.asarray(obs.vel, dtype=float)):
            n = np.linalg.norm(w)
            if n < 0.5 or abs(w[2]) < CONE_VZ:              # v19r37: slant climbs / dives only
                continue
            u = w / n
            along = P @ u
            perp = np.linalg.norm(P - along[:, None] * u, axis=1)
            hit = (along > 0) & (perp < CONE_R)
            if hit.sum() > SIDE_K:
                d = kth(along[hit], SIDE_K)
                cap = min(cap, max(CONE_VMIN, float(np.sqrt(2.0 * CONE_A * max(d - CONE_GAP, 0.0)))))
        n = np.linalg.norm(v)
        if n > cap:
            v = v * (cap / n)
        return v

    def roof_contact(self, obs):
        """Rock within ROOF_GAP over the drone: LiDAR roof returns (steep beams) or the map's rock
        straight over it, with a floor more than ROOF_FLOOR m below (not in a low tunnel)."""
        gap_up, gap_dn = np.inf, np.inf
        if len(obs.lidar):
            P = obs.lidar @ body_rotation(obs.roll, obs.pitch, obs.yaw).T
            P = P[np.all(np.isfinite(P), axis=1)]
            h = np.linalg.norm(P[:, :2], axis=1)
            up = (P[:, 2] > 0.2) & (P[:, 2] > STEEP * h)
            dn = (P[:, 2] < -0.2) & (-P[:, 2] > STEEP * h)
            if up.any():
                gap_up = float(P[up, 2].min())
            if dn.any():
                gap_dn = float(-P[dn, 2].max())
        rd = getattr(obs, "range_down", None)
        if rd is not None and np.isfinite(rd):
            gap_dn = min(gap_dn, float(rd))
        if gap_dn < ROOF_FLOOR:
            return False
        if gap_up < ROOF_GAP:
            return True
        m = self.map
        ijk, ok = m.index([obs.pos])
        if not ok[0]:
            return False
        i, j, k = ijk[0]
        n = int(np.ceil(ROOF_GAP / m.res))
        return bool((m.L[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2, k + 1:k + 1 + n] > OCC_T).any())

    def open_overhead(self, obs):
        """No rock mapped within COVER_M straight over the drone (within COVER_XY)."""
        m = self.map
        ijk, ok = m.index([obs.pos])
        if not ok[0]:
            return False
        i, j, k = ijk[0]
        r, n = int(np.ceil(COVER_XY / m.res)), int(COVER_M / m.res)
        return not (m.L[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1, k + 1:k + 1 + n] > OCC_T).any()

    def search_r(self):
        return SEARCH_R if self.terr <= 0 else SHELL_W

    def look_dir(self, obs):
        if self.searching(obs):
            # Turn round and round: the detector sees +-60 deg, and where the survivor really is
            # can be the drift (and --target-error) away from self.target.
            return obs.pos + [np.cos(obs.yaw + 1.0), np.sin(obs.yaw + 1.0), 0.0]
        if self.mode == "explore" and np.linalg.norm((self.target - obs.pos)[:2]) < SEEK_R:
            return self.target                                    # let the detector see the survivor
        return self.carrot(obs.pos)

    # ================================================================== flight
    def fly_to(self, obs, goal, dt, look=None, remain=None):
        """PID to a point, with the speed limit and wall sliding of agents.team1_pid."""
        error = goal - obs.pos
        vxy = min(self.vmax[0], speed_limit_k(obs, error, AHEAD_COS if self.terr <= 0 else 0.5))
        if self.searching(obs):
            vxy = min(vxy, SEARCH_SPEED[self.terr > 0])                          # time in the detector's 6 m
        # speed_limit only looks ahead; rock beside the drone also counts (wall turbulence).
        band = flight_band(obs) if self.terr > 0 else np.zeros((0, 3))
        if len(band):
            vxy = min(vxy, float(np.interp(kth(np.linalg.norm(band[:, :2], axis=1), SIDE_K), *NEAR_WALL)))
        v = self.pid.update(error, dt, obs.vel, out_limit=np.array([vxy, vxy, self.vmax[2]]))
        if remain is not None and np.linalg.norm(error[:2]) > CRUISE_MIN:
            # Along a path: toward the carrot at the speed limit, braking for the path's end and turns
            # (the PID on a carrot 2.5 m ahead flew ~1.5 m/s). Side caps below still apply.
            u = error[:2] / np.linalg.norm(error[:2])
            speed = min(vxy, float(np.sqrt(2.0 * BRAKE_A[self.terr > 0] * remain)))
            vh = np.asarray(obs.vel[:2], dtype=float)
            if np.linalg.norm(vh) > 0.5:
                cos = float(vh @ u) / np.linalg.norm(vh)
                speed = min(speed, float(np.interp(cos, [0.0, 0.9], [CRUISE_TURN[self.terr > 0], vxy])))
            v[:2] = u * max(speed, float(np.linalg.norm(v[:2])))
        h = np.linalg.norm(v[:2])
        if h > vxy:
            v[:2] *= vxy / h
        up, down = self.vertical_limits(obs)
        if self.terr > 0 and getattr(self, "gap_up", np.inf) < ROOF_STOP:
            up = 0.0                                              # v19r40: stop short of the ceiling effect
        v[2] = float(np.clip(v[2], -down, up))
        side = self.side_points(obs)                              # rock beside the drone, last scans
        dwall = np.inf
        v = slide(obs, v)                                         # this scan only: remembered rock stalled v18u-z
        if len(side):
            r = np.linalg.norm(side[:, :2], axis=1)
            level = np.abs(side[:, 2]) < WALL_XY_BAND             # not floor / roof under or over the drone
            wall = float(np.interp(kth(r[level], SIDE_K), *WALL_XY)) if level.any() else WALL_XY[1][1]
            dwall = kth(r[level], SIDE_K) if level.any() else np.inf
            h = np.linalg.norm(v[:2])
            if h > wall:
                v[:2] *= wall / h
            near = r[np.abs(side[:, 2]) < WALL_Z_BAND]
            if len(near):
                vz = float(np.interp(kth(near, SIDE_K), *WALL_Z))
                v[2] = float(np.clip(v[2], -vz, vz))
        if self.terr > 0:
            v = self.guard(obs, v, band)
        vh = np.asarray(obs.vel[:2], dtype=float)              # v19r3 std 12: 1 m/s asked, gusts 2.4 m/s
        if np.linalg.norm(vh) > OVER_V and np.linalg.norm(vh) > np.linalg.norm(v[:2]) + OVER_DV and dwall < OVER_WALL and self.terr <= 0:
            v[:2] = v[:2] - OVER_K * (vh - v[:2])
            h = np.linalg.norm(v[:2])
            if h > self.vmax[0]:
                v[:2] *= self.vmax[0] / h
        aim = (goal if look is None else look) - obs.pos
        want = np.arctan2(aim[1], aim[0])
        turn = (want - obs.yaw + np.pi) % (2 * np.pi) - np.pi
        yaw_rate = float(np.clip(1.5 * turn, -0.8, 0.8)) if np.hypot(*aim[:2]) > 0.5 else 0.0
        return Command(vel=v, yaw_rate=yaw_rate)

    def side_points(self, obs):
        """Flight-level rock of the last SIDE_MEM scans, relative to the drone now (odom frame).
        A wall nearer than the LiDAR's 0.3 m start drops in and out scan to scan."""
        pos = np.asarray(obs.pos, float)
        cur = flight_band(obs)
        cur = cur[np.linalg.norm(cur[:, :2], axis=1) < 2.0] if len(cur) else np.zeros((0, 3))
        self.side_mem.append(cur + pos)
        del self.side_mem[:-SIDE_MEM]
        pts = np.concatenate(self.side_mem) - pos
        return pts[np.abs(pts[:, 2]) < 0.6]

    def guard(self, obs, v, band):
        """With the survivor position off (target_error_m > 0) the drone goes where it was not
        tuned: off rock it cannot see, and up off a floor under open sky (out of course)."""
        v = self.escape_wall(obs, v, band)
        v = self.cone_limit(obs, v)
        if self.mode in ("explore", "return"):
            ijk, ok = self.map.index([obs.pos])
            if ok[0]:
                air = air_run(self.map.L, *ijk[0]) * self.map.res
                if air >= AIR_SINK:
                    v[2] = min(v[2], -AIR_V)                      # v19r41: back down over tall air
                elif air >= AIR_CLIMB:
                    v[2] = min(v[2], 0.0)                         # v19r41: no higher over tall air
                elif air_run_up(self.map.L, *ijk[0]) * self.map.res >= AIR_UP_CLIMB:
                    v[2] = max(v[2], AIR_V)                       # v19r42: up off the foot of a tall shaft
        if self.mode in ("explore", "return") and self.roof_contact(obs):
            v[2] = min(v[2], -ROOF_V)                             # v19r33: off the roof, see ROOF_V
        if self.mode in ("explore", "return") and self.open_overhead(obs):          # in the cave only
            rd = getattr(obs, "range_down", np.inf)
            if np.isfinite(rd) and rd < OPEN_FLOOR:
                v[2] = max(v[2], OPEN_CLIMB)
        return v

    def vertical_limits(self, obs):
        """Climb / sink speed limits from the gap to rock above / below. The speed limit of
        team1_pid only looks sideways; seed 4 climbed at full speed into a ceiling (sucked up
        to 2.25 m/s by the ceiling effect) and broke at 2.1 m/s. The LiDAR's steepest beams
        (+-45 deg) give the roof and floor, the rangefinder the floor straight down."""
        gap_up = gap_down = np.inf
        if len(obs.lidar):
            P = obs.lidar @ body_rotation(obs.roll, obs.pitch, obs.yaw).T
            P = P[np.all(np.isfinite(P), axis=1)]
            h = np.linalg.norm(P[:, :2], axis=1)
            steep_up = (P[:, 2] > 0.2) & (P[:, 2] > STEEP * h)
            steep_dn = (P[:, 2] < -0.2) & (-P[:, 2] > STEEP * h)
            if steep_up.any():
                gap_up = float(P[steep_up, 2].min())
            if steep_dn.any():
                gap_down = float(-P[steep_dn, 2].max())
        self.gap_up = gap_up
        rd = getattr(obs, "range_down", None)
        if rd is not None and np.isfinite(rd):
            gap_down = min(gap_down, float(rd))
        (d0, v0), (d1, v1) = SLOW_Z
        lim = lambda g: float(np.interp(g, [d0, d1], [v0, min(v1, self.vmax[2])]))
        return lim(gap_up), lim(gap_down)

    def hand(self, obs, keys):
        """Keyboard flight, same keys as agents.manual, with wall sliding."""
        if "l" in keys:
            return Command(land=True)
        fwd = ("arrowup" in keys) - ("arrowdown" in keys)
        side = ("a" in keys) - ("d" in keys)
        c, s = np.cos(obs.yaw), np.sin(obs.yaw)
        v = np.array([c * fwd - s * side, s * fwd + c * side, 0.0]) * HAND_SPEED * (2 if "shift" in keys else 1)
        v[2] = ("w" in keys) - ("s" in keys)
        self.pid.reset()
        return Command(vel=slide(obs, v), yaw_rate=0.8 * (("arrowleft" in keys) - ("arrowright" in keys)))

    # ================================================================== survivor, home
    def look_for_survivor(self, obs):
        seen = [d for d in obs.detections if d.type == "survivor"]
        if seen:
            rel = body_rotation(obs.roll, obs.pitch, obs.yaw) @ np.asarray(seen[0].rel_pos, dtype=float)
            fix = obs.pos + rel
            self.survivor = fix if self.survivor is None else 0.7 * self.survivor + 0.3 * fix
            if self.seen_t is None:
                self.seen_t = obs.t
                self.mode = "approach"
                self.pid.reset()
                print(f"[team1] t={obs.t:.1f} s: survivor seen {np.linalg.norm(rel):.1f} m away, approaching")
            if np.linalg.norm(rel) < REACH_R:
                self.go_back(obs, f"survivor reached ({np.linalg.norm(rel):.1f} m)")
        if self.mode == "approach" and obs.t - self.seen_t > APPROACH_T:
            self.go_back(obs, f"survivor not reached in {APPROACH_T:.0f} s")

    def go_back(self, obs, why):
        self.mode = "return"
        self.crumb_i = 0
        self.path, self.goal, self.black = None, None, []
        self.pid.reset()
        print(f"[team1] t={obs.t:.1f} s: {why}, heading back ({len(self.crumbs)} breadcrumbs)")

    def update_homing(self, obs):
        """On the way back: True once GPS is seen (outside the cave); keeps the GPS - odometry offset."""
        if self.gps_off is None:
            if obs.gps is None:
                return False
            self.gps_off = (obs.gps - obs.pos)[:2]
            self.mode = "home"
            self.pid.reset()
            print(f"[team1] t={obs.t:.1f} s: GPS back, odometry off by {np.linalg.norm(self.gps_off):.1f} m, "
                  f"flying home")
        elif obs.gps is not None:
            self.gps_off = 0.95 * self.gps_off + 0.05 * (obs.gps - obs.pos)[:2]
        return True

    # ================================================================== viewer
    def debug(self):
        if self.last_t is not None and self.last_t - self.shown_t >= 1.0:   # map: once a second
            self.shown_t = self.last_t
            self.shown = np.round(self.map.occupied_near(self.pos, MAP_SHOW_R, MAP_SHOW_N), 2).tolist()
            self.counts = self.map.counts()
        out = {"mode": f"{self.mode} | map {self.counts[0]} rock / {self.counts[1]} air", "map": self.shown}
        if self.mode == "entrance":
            out["goal"] = self.legs[self.leg].tolist()
            out["path"] = [p.tolist() for p in self.legs[self.leg:]]
        elif self.mode == "approach" and self.survivor is not None:
            out["goal"] = self.survivor.tolist()
        elif self.mode == "home" and self.gps_off is not None:
            out["goal"] = (self.base - np.r_[self.gps_off, 0.0]).tolist()
        elif self.path is not None:
            out["goal"] = self.goal.tolist()
            out["path"] = np.round(self.path[::2], 2).tolist()
        return out


Agent = Team1Agent
