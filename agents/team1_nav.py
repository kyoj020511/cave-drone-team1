"""Team 1 final agent: fly the rescue on the drone's own LiDAR map, no recorded route.

    python -m cavesim.run --agent agents.team1_nav --map rescue_easy --drones 1 --lidar lite --wait
    python eval_seeds.py --agent agents.team1_nav

Mission (states)
----------------
  ENTRANCE  base -> cave mouth along info["entrance_route"] (official info, straight legs outdoors)
  SEEK      toward info["target"] on the map: A* through free voxels to the target if it is reachable,
            else to the frontier (edge of the map) that best trades distance-to-target against path cost.
            info["target"] is only a rough aim (off by up to info["target_error_m"]); near it, frontiers
            around it are explored until the detector sees the survivor.
  APPROACH  to the survivor's position from obs.detections (relative, so no odometry drift in it)
  RETURN    back along this flight's breadcrumbs, re-planned on the map leg by leg
  HOME      outside, on GPS-corrected odometry, to info["base"]; hover still over it, then land
  BACKOFF   stuck (no progress for STUCK_S): back up BACKOFF_M along the way we came, drop that goal,
            re-plan -- instead of skipping waypoints on a timer

Planning (Planner)
------------------
A box of voxels around the drone is copied out of the map as a dense array. Free voxels are graph
nodes, linked to their 26 neighbours; a voxel next to rock costs NEAR_COST times more, so paths keep
off walls but can still squeeze through a passage one voxel wide. scipy's Dijkstra gives the cost
to every reachable voxel at once, and the goal is picked from those. Unknown space is never entered:
outside the cave there is no rock to see, and "unknown = free" would send the drone over the
hill. For the same reason, outside info["staging_box"] a voxel is only usable with rock mapped
above it (the course rule: out of the staging box with no rock above and below = out of course).
The path is shortened by line-of-sight shortcuts and flown with agents/team1_control.PurePursuit.

Homing (GpsFix)
---------------
GPS wanders ~1-2 m (correlated over ~30 s); after a flight the odometry may be off by 1-8 m. The
GPS - odometry offset is averaged over GPS_TAU seconds and only used once it is larger than
GPS_TRUST (smaller, the odometry is likely the better of the two), and then the applied correction
moves toward it at GPS_RATE m/s instead of jumping. Seed 0 of the route follower landed 4.45 m off
the base by taking one GPS reading as truth while its odometry was only 1.2 m off.
"""
import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cavesim.api import Agent, Command, body_rotation
from agents.team1_control import PurePursuit
from agents.team1_map import FREE_T, OCC_T, OccupancyMap, sweep_in_odom

# ---- planning box and costs
HALF_XY = 60          # voxels (30 m at 0.5 m) each way around the drone
DOWN_Z, UP_Z = 16, 40 # voxels below / above the drone (8 m / 20 m: a shaft to the level above fits)
NEAR_COST = 4.0       # cost factor for a free voxel next to rock
Z_COST = 0.3          # extra cost factor on steps that change height
LAMBDA = 0.3          # frontier score = distance to target (height weighted DZ_W) + LAMBDA * path cost
DZ_W = 3.0            # height counts this much in the distance a frontier leaves to the target: caves are stacked
                      # levels (idea from agents/planner.py, its DZ_W). It replaces a penalty on the height
                      # difference to the *drone*, which kept every goal at the drone's own level: seed 0 spent
                      # 193 s at z 2.4-3.9 under a step up to the passage at z 4.7, climbing > 0.3 m/s in 1 % of
                      # ticks, with the survivor 18 m higher (target z 20, entrance z 1.6)
COVER_NBR = 4         # voxels (2 m): "rock mapped above" counts the columns this close around too (idea from
                      # agents/planner.py, its COLUMN): straight up is the LiDAR's blind cone, so inside a
                      # shaft the rock above shows only in the shaft's walls
# ---- vertical shafts (the survivor's level is ~18 m up a shaft on rescue_easy)
LEVEL_XY = 80.0       # m: height to the target only matters this close to it horizontally. Farther off, frontiers
                      # are scored flat (height relative to the drone, weight 1) and no shafts are looked for:
                      # with the target's height in the score from the start, the drone climbed into the first
                      # chambers' ceilings and took them for shafts (seed 0: 261 m from the survivor at 400 s)
SHAFT_DZ = 5.0        # m: the target this much higher than the drone makes shafts worth looking for
SHAFT_FREE_VOX = 12   # voxels (6 m): free straight above the flight level for a column to count as a shaft
                      # (3 m let tall chamber ceilings in: the blind cone above leaves them ending in unknown)...
SHAFT_MAX_COST = 40.0 # ... reachable for at most this path cost
SHAFT_MOUTH_M = 10.0  # m: no shafts this close (horizontally) to the cave mouth
V_CLIMB = 0.5         # m/s up a shaft (below V_MAX_Z: wall turbulence, ceiling effect)
CLIMB_HOLD_KP = 0.8   # (m/s)/m holding the shaft's centre while climbing
CLIMB_STALL_S = 1.5   # s commanding up without rising 0.15 m: rock above (felt, as agents/planner.py does)
SIDE_OPEN_DZ = 1.5    # m: a frontier within this of the climbing height, off to the side, ends the climb...
SIDE_OPEN_MIN = 3.0   # ... once we are this far above the shaft's bottom
HYST_M = 3.0          # keep the current goal unless another scores better by this much (no flip-flopping)
GOAL_R = 1.5          # m: voxels this close to a point goal count as reaching it
MIN_GOAL_M = 4.0      # m: frontiers closer than this to the drone are not worth a plan
REPLAN_S = 2.0        # s between routine re-plans
SHORT_PATH_M = 1.5    # re-plan sooner once less than this is left of the current path
# A frontier is a free voxel with unknown beside it horizontally. Unknown above/below does not count:
# the LiDAR cannot see above ~33 deg (propellers), so the space over the drone stays unknown everywhere,
# and counting it made frontiers of every ceiling -- the drone climbed into them and hit the rock.
BLACKLIST_R = 4.0     # m around a dropped goal where no new goal is picked
FLOOR_VOX = 6         # voxels (3 m): a frontier needs mapped rock this close below it
VISITED_R = 3.0       # m: frontiers this close to anywhere the drone has already flown are blind spots, not
                      # passages (it was right there and still could not see in). Without this the drone spent
                      # 100+ s in a pocket 4 m nearer the target than the real way on (seed 0, x 50-67)
MIN_CLUSTER = 4       # voxels: smaller frontier clusters (cracks, wall shadows) are not goals. With them the
                      # drone dived into a dead-end pocket closer to the target and kept hitting it (seed 0)
# ---- stuck handling
STUCK_S = 4.0         # s without STUCK_GAIN of progress toward the goal = stuck
STUCK_GAIN = 0.3      # m
BACKOFF_M = 2.0       # m backed up along the recent track
BACKOFF_S = 3.0       # s at most spent backing up
# ---- mission
HOVER_Z = 1.0         # m above the survivor / target point to aim at
SEEK_LOOK_R = 12.0    # m from the target: nose toward it so the detector (6 m, +-60 deg) can see it
SEARCH_R = 8.0        # m: explore frontiers within target_error + this of the target once there
REACH_R = 2.0         # m from the detected survivor = reached (rescue needs 3 m and line of sight)
CRUMB_STEP = 2.0      # m between breadcrumbs
RETURN_LEG_M = 12.0   # m along the breadcrumbs per return leg
ENTRANCE_R = 1.5      # m from the mouth: entrance done
MOUTH_R = 4.0         # m around the mouth where voxels without mapped rock above are still usable
COVER_MARGIN = 0      # voxels: also require rock mapped above every voxel this close around (odometry error).
                      # 4 (2 m) left almost no usable voxels -- the LiDAR cannot see straight up, so the ceiling
                      # right over a passage is often unmapped -- and the drone stalled. Open sky is handled by
                      # the GPS reaction instead (seed 0 went out under a shaft at t=611 s)
NOGO_R = 4.0          # m around a spot where GPS came through (open sky inside the cave): never planned again
LOW_VOX = 5           # voxels (2.5 m): free voxels with the floor this close below are "low"...
LOW_COST = 3.0        # ... cost this many times more to fly through ...
LOW_GOAL_M = 3.0      # ... and score this much worse as goals. The course needs rock within 30 m above;
                      # in a tall chamber (seed 0, t=611 s) the drone sank from 3.9 to 2.3 m toward floor-level
                      # frontiers and the ceiling went out of that 30 m (no GPS there: rock within 200 m)
YAW_RATE_MAX = 0.8    # rad/s
V_MAX = 2.0           # m/s horizontal: the speeds the control module was checked at (route flights averaged
                      # 1.9-2.0 m/s); at the airframe's 3 m/s seeds 0 and 2 broke on rock at 2.1 and 2.5 m/s
V_MAX_Z = 0.6         # m/s climb/descent: the LiDAR cannot see above ~33 deg, so climbing steeply the braking
                      # check sees nothing; seed 2 rose at 1.6 m/s into a sloping ceiling and broke (t=287.5 s)
# ---- viewer: the map goes out every DEBUG_EVERY ticks at a phase cavesim.run's replay history skips
DEBUG_EVERY, DEBUG_PHASE, DEBUG_MAX_PTS = 20, 5, 15000
# ---- homing
GPS_TAU = 5.0         # s: averaging time of the GPS - odometry offset
GPS_MIN_S = 3.0       # s of fixes before the offset is used at all
GPS_TRUST = 0.3       # m: offsets smaller than this are left alone (odometry trusted). 1.5 m let seed 7 land
                      # on its odometry alone, 2.93 m adrift, 3.52 m from the base (home radius 3 m): the GPS
                      # (~1-2 m off) is the better of the two after a flight
GPS_RATE = 0.3        # m/s the applied correction may move
LAND_R = 0.4          # m (corrected) over the base ...
LAND_V = 0.25         # m/s ... and slower than this ...
LAND_HOLD_S = 1.0     # s ... for this long: land
# ---- safety: go home while the battery and the clock still allow it
RET_MARGIN = 1.5      # go home when battery (or time) left < this x what the way home is estimated to take
V_RET_EST = 1.0       # m/s: average speed along the breadcrumbs on the way home, re-planning and backing off
                      # included (a guess on the slow side; see the "home budget" prints at RETURN)
T_LAND_EST = 30.0     # s: from the mouth over the base and down
BUDGET_EVERY = 1.0    # s between checks
LOOP_R = 1.5          # m: a crumb this close to an earlier one closes a loop (cut from the budget estimate)

N26 = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])
HALF13 = N26[[tuple(d) > (0, 0, 0) for d in N26]]          # one of each opposite pair


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _pair_slices(off, shape):
    """Slices (src, dst) so that dst cells are src cells + off, both inside shape."""
    src, dst = [], []
    for d, n in zip(off, shape):
        src.append(slice(max(0, -d), n - max(0, d)))
        dst.append(slice(max(0, d), n - max(0, -d)))
    return tuple(src), tuple(dst)


class Plan:
    def __init__(self, path, goal, kind, cost):
        self.path, self.goal, self.kind, self.cost = path, goal, kind, cost


class Planner:
    """Dijkstra over the free voxels of a box around the drone."""

    def __init__(self, vmap: OccupancyMap, staging_box=None):
        self.map = vmap
        self.res = vmap.res
        self.last = {}            # diagnostics of the latest plan (why it failed, what each filter left)
        self.staging = None if staging_box is None else np.asarray(staging_box, dtype=float)

    def plan(self, pos, goal_point, mode="goal", avoid=(), search_center=None, search_r=None, prefer=None,
             cave_only=True, mouth=None, visited=None, nogo=(), want_shaft=False, dz_w=DZ_W):
        """mode "goal": reach goal_point if reachable, else the best frontier toward it.
        mode "search": the nearest reachable frontier within search_r of search_center.
        prefer: the current goal; kept while it scores within HYST_M of the best.
        cave_only: voxels need rock mapped above them everywhere (also in the staging box), except
        within MOUTH_R of `mouth`. Without it, frontiers in the open air of the staging box south of
        the base outscored the real passage (the target is to the south) and the drone flew outdoors.
        Returns a Plan or None."""
        res = self.res
        c = np.floor(np.asarray(pos) / res).astype(np.int64)
        lo = c - np.array([HALF_XY, HALF_XY, DOWN_Z])
        shape = np.array([2 * HALF_XY + 1, 2 * HALF_XY + 1, DOWN_Z + UP_Z + 1])
        L = self.map.dense(lo, shape)
        free, occ = L < FREE_T, L > OCC_T
        if self.staging is not None:
            # outside the staging box, only voxels with rock mapped somewhere above them
            above = np.flip(np.cumsum(np.flip(occ, axis=2), axis=2), axis=2) > 0
            centers_lo = (lo + 0.5) * res
            xs = centers_lo[0] + res * np.arange(shape[0])
            ys = centers_lo[1] + res * np.arange(shape[1])
            zs = centers_lo[2] + res * np.arange(shape[2])
            (x0, y0, z0), (x1, y1, z1) = self.staging
            if cave_only:
                inside = np.zeros(free.shape, dtype=bool)
                if mouth is not None:
                    m = np.asarray(mouth, dtype=float)
                    inside = ((xs - m[0]) ** 2)[:, None, None] + ((ys - m[1]) ** 2)[None, :, None] \
                        + ((zs - m[2]) ** 2)[None, None, :] <= MOUTH_R ** 2
            else:
                inside = ((xs >= x0) & (xs <= x1))[:, None, None] & ((ys >= y0) & (ys <= y1))[None, :, None] \
                    & ((zs >= z0) & (zs <= z1))[None, None, :]
            # rock above this voxel and above all voxels within COVER_MARGIN horizontally (odometry error)
            k = 2 * COVER_MARGIN + 1
            yy, xx = np.mgrid[-COVER_MARGIN:COVER_MARGIN + 1, -COVER_MARGIN:COVER_MARGIN + 1]
            disk = (xx ** 2 + yy ** 2 <= COVER_MARGIN ** 2).reshape(k, k, 1)
            covered = ~binary_dilation(~above, structure=disk)
            if COVER_NBR:                                       # rock above in a column close by counts too
                n = COVER_NBR
                yy2, xx2 = np.mgrid[-n:n + 1, -n:n + 1]
                covered = binary_dilation(covered, structure=(xx2 ** 2 + yy2 ** 2 <= n * n).reshape(2 * n + 1, 2 * n + 1, 1))
            in_box = ((xs >= x0) & (xs <= x1))[:, None, None] & ((ys >= y0) & (ys <= y1))[None, :, None] \
                & ((zs >= z0) & (zs <= z1))[None, None, :]
            if cave_only:
                # In the cave the staging box is outside: only the mouth is usable there, whatever rock is
                # mapped above. The cliffs beside the mouth put "rock above" over open air, and the drone
                # flew up the outside into the box's fences, which the LiDAR cannot see: seeds 5 and 6
                # broke on them at 2.0 m/s (y = -29.9, z 18-30), seed 9 was stuck there till the battery died.
                free &= np.where(in_box, inside, inside | covered)
            else:
                free &= inside | covered
            # Shafts only in the cave: out of the staging box, away from the mouth, rock mapped above (no
            # mouth exemption). The open sky in front of the mouth is "free straight up, ending in unknown"
            # too: both seeds climbed it to z 20 at t=16-70 s, then broke on the cliff.
            shaft_ok = covered & ~in_box
            if mouth is not None:
                m = np.asarray(mouth, dtype=float)
                shaft_ok &= (((xs - m[0]) ** 2)[:, None, None] + ((ys - m[1]) ** 2)[None, :, None]) > SHAFT_MOUTH_M ** 2
            for p in nogo:                                      # open sky seen here: keep well away
                q = np.asarray(p, dtype=float)
                free &= ((xs - q[0]) ** 2)[:, None, None] + ((ys - q[1]) ** 2)[None, :, None] > NOGO_R ** 2
        else:
            shaft_ok = np.ones(free.shape, dtype=bool)
        near = binary_dilation(occ, structure=np.ones((3, 3, 3), dtype=bool)) & free
        low = np.zeros_like(free)
        for k in range(1, LOW_VOX + 1):
            low[:, :, k:] |= occ[:, :, :-k]
        low &= free
        cost = (np.where(near, NEAR_COST, 1.0) * np.where(low, LOW_COST, 1.0)).astype(np.float32)

        # start: the drone's voxel, or the nearest free one within 2 voxels
        s_loc = c - lo
        if not free[tuple(s_loc)]:
            best = None
            for d in np.array([[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]):
                q = s_loc + d
                if np.all(q >= 0) and np.all(q < shape) and free[tuple(q)]:
                    if best is None or np.linalg.norm(d) < np.linalg.norm(best - s_loc):
                        best = q
            if best is None:
                self.last = {"reason": "start not in usable free space"}
                return None
            s_loc = best

        node_of = -np.ones(free.shape, dtype=np.int64)
        cells = np.flatnonzero(free)
        node_of.flat[cells] = np.arange(len(cells))
        ia, ib, w = [], [], []
        for off in HALF13:
            a, b = _pair_slices(off, free.shape)
            both = free[a] & free[b]
            if both.any():
                ia.append(node_of[a][both])
                ib.append(node_of[b][both])
                w.append(np.linalg.norm(off) * res * 0.5 * (cost[a][both] + cost[b][both])
                         * (1.0 + Z_COST * (off[2] != 0)))
        if not ia:
            self.last = {"reason": "no free voxels linked"}
            return None
        n = len(cells)
        G = coo_matrix((np.concatenate(w), (np.concatenate(ia), np.concatenate(ib))), shape=(n, n)).tocsr()
        start = int(node_of[tuple(s_loc)])
        dist, pred = dijkstra(G, directed=False, indices=start, return_predecessors=True)
        reach = np.isfinite(dist)
        loc = np.stack(np.unravel_index(cells, free.shape), axis=1)
        ctr = (lo + loc + 0.5) * res
        d_drone = np.linalg.norm(ctr - pos, axis=1)
        ok = reach.copy()
        for p in avoid:
            ok &= np.linalg.norm(ctr - p, axis=1) > BLACKLIST_R

        goal_node, kind = None, None
        self.shaft_top = None
        if want_shaft:
            # A shaft: a reachable voxel near our level with SHAFT_FREE_VOX or more free voxels stacked straight
            # above it, the stack ending in unknown (the way goes on up) rather than in mapped rock (a ceiling).
            run = np.zeros(free.shape, dtype=np.int32)
            for z in range(free.shape[2] - 2, -1, -1):
                run[:, :, z] = np.where(free[:, :, z], run[:, :, z + 1] + 1, 0)
            zi = np.arange(free.shape[2])[None, None, :]
            top = np.minimum(zi + run, free.shape[2] - 1)
            ends_unknown = ~occ[np.arange(free.shape[0])[:, None, None], np.arange(free.shape[1])[None, :, None], top]
            shaft = (run >= SHAFT_FREE_VOX) & ends_unknown & ~near & shaft_ok
            zl = np.abs(loc[:, 2] - s_loc[2]) <= 2
            cand_s = ok & shaft.flat[cells] & zl & (dist <= SHAFT_MAX_COST)
            if cand_s.any():
                run_m = run.flat[cells] * res
                score_s = dist - 2.0 * run_m
                goal_node = int(np.flatnonzero(cand_s)[np.argmin(score_s[cand_s])])
                kind = "shaft"
                self.shaft_top = float(ctr[goal_node, 2] + run_m[goal_node])
        if goal_node is None and mode == "goal":
            gp = np.asarray(goal_point, dtype=float)
            dg = np.linalg.norm(ctr - gp, axis=1)
            at_goal = ok & (dg <= GOAL_R)
            if at_goal.any():
                goal_node, kind = int(np.flatnonzero(at_goal)[np.argmin(dg[at_goal])]), "goal"
        if goal_node is None:
            # frontier: free with an unknown face neighbour; voxels on the box faces count too
            # (the map goes on beyond the box)
            unknown = ~(L < FREE_T) & ~occ
            fr = np.zeros_like(free)
            for off in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):     # horizontal only (see above)
                a, b = _pair_slices(off, free.shape)
                fr[a] |= unknown[b]
            fr &= free
            # ... with a mapped floor within FLOOR_VOX below: frontiers at the bottom of a chamber whose
            # floor sits in the LiDAR's blind cone never resolve, and the drone circled among them
            floor = np.zeros_like(free)
            for k in range(1, FLOOR_VOX + 1):
                floor[:, :, k:] |= occ[:, :, :-k]
            fr &= floor
            open_fr = fr & ~near                                   # goals off the rock...
            lab, n_lab = label(open_fr, structure=np.ones((3, 3, 3), dtype=bool))
            if n_lab:
                sizes = np.bincount(lab.ravel())
                big = sizes >= MIN_CLUSTER
                big[0] = False
                open_fr = big[lab]                                 # ... in clusters of MIN_CLUSTER or more
            face = np.zeros_like(free)
            face[[0, -1], :, :] = face[:, [0, -1], :] = True
            face &= free & ~near
            fresh = np.ones(len(cells), dtype=bool)
            if visited is not None and len(visited):
                fresh = cKDTree(visited).query(ctr, distance_upper_bound=VISITED_R)[0] > VISITED_R
            cand = ok & (open_fr | face).flat[cells] & (d_drone > MIN_GOAL_M) & fresh
            if not cand.any():                                     # nothing open: allow any fresh frontier
                cand = ok & (fr | face).flat[cells] & (d_drone > MIN_GOAL_M) & fresh
            if mode == "search":
                cand &= np.linalg.norm(ctr - search_center, axis=1) <= search_r
                score = dist
            else:
                gp = np.asarray(goal_point, dtype=float)
                dxy = np.linalg.norm((ctr - gp)[:, :2], axis=1)
                score = (np.sqrt(dxy ** 2 + (dz_w * (ctr[:, 2] - gp[2])) ** 2) + LAMBDA * dist
                         + LOW_GOAL_M * low.flat[cells])
            # what each filter leaves (reachable voxels only), for diagnosing an empty choice
            self.last = {"reason": "", "reachable": int(reach.sum()),
                         "frontier_any": int((ok & fr.flat[cells]).sum()),
                         "frontier_off_rock": int((ok & open_fr.flat[cells]).sum()),
                         "frontier_fresh": int((ok & (fr | face).flat[cells] & fresh).sum()),
                         "candidates": int(cand.sum())}
            if not cand.any():
                self.last["reason"] = "no frontier candidate"
                return None
            goal_node, kind = int(np.flatnonzero(cand)[np.argmin(score[cand])]), "frontier"
            if prefer is not None:
                dp = np.linalg.norm(ctr - np.asarray(prefer), axis=1)
                keep = cand & (dp <= 1.0)
                if keep.any():
                    k = int(np.flatnonzero(keep)[np.argmin(dp[keep])])
                    if score[k] <= score[goal_node] + HYST_M:
                        goal_node = k

        # path back from the goal
        seq = [goal_node]
        while seq[-1] != start and pred[seq[-1]] >= 0:
            seq.append(int(pred[seq[-1]]))
        seq.reverse()
        pts = np.vstack([np.asarray(pos, dtype=float)[None], ctr[seq]])
        pts = self._shortcut(pts, free & ~near, lo)
        return Plan(pts, ctr[goal_node], kind, float(dist[goal_node]))

    def _shortcut(self, pts, ok_mask, lo):
        """Greedy line-of-sight smoothing over voxels in ok_mask (free, not next to rock)."""
        res = self.res
        shape = np.array(ok_mask.shape)

        def clear(p, q):
            n = max(int(np.linalg.norm(q - p) / (0.5 * res)), 1)
            s = p + (q - p) * np.linspace(0, 1, n + 1)[:, None]
            idx = np.floor(s / res).astype(np.int64) - lo
            if np.any(idx < 0) or np.any(idx >= shape):
                return False
            return bool(ok_mask[idx[:, 0], idx[:, 1], idx[:, 2]][1:].all())

        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = min(i + 40, len(pts) - 1)
            while j > i + 1 and not clear(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return np.array(out)


class GpsFix:
    """Correction to add to the odometry (horizontal), from GPS averaged and rate-limited."""

    def __init__(self):
        self.offset = None        # averaged GPS - odometry
        self.seen_s = 0.0
        self.applied = np.zeros(2)
        self.active = False
        self.last_t = None

    def update(self, t, pos, gps):
        dt = 0.1 if self.last_t is None else max(t - self.last_t, 1e-3)
        self.last_t = t
        if gps is not None and pos is not None:
            d = (np.asarray(gps) - pos)[:2]
            a = min(1.0, dt / GPS_TAU) if self.offset is not None else 1.0
            self.offset = d if self.offset is None else (1 - a) * self.offset + a * d
            self.seen_s += dt
        if self.offset is not None and self.seen_s >= GPS_MIN_S:
            if np.linalg.norm(self.offset) > GPS_TRUST:
                self.active = True                    # once trusted, stay trusted (no toggling at the edge)
            want = self.offset if self.active else np.zeros(2)
            step = want - self.applied
            n = np.linalg.norm(step)
            if n > GPS_RATE * dt:
                step *= GPS_RATE * dt / n
            self.applied = self.applied + step
        return self.applied


class Team1Nav(Agent):
    def __init__(self, drone_id, n_drones, info):
        super().__init__(drone_id, n_drones, info)
        self.info = info
        self.map = OccupancyMap()
        self.planner = Planner(self.map, info.get("staging_box"))
        self.vmax = np.array([info["max_speed_xy"], info["max_speed_xy"], info["max_speed_z"]])
        self.base = np.array(info["base"], dtype=float)
        self.target = np.array(info["target"], dtype=float)
        self.target_err = float(info.get("target_error_m") or 0.0)
        route = info.get("entrance_route") or [info.get("entrance")]
        self.entrance_route = np.array([p for p in route if p is not None], dtype=float)
        self.pp = None
        self.plan = None
        self.state = "ENTRANCE"
        self.prev_state = None
        self.last_plan_t = -1e9
        self.goal = None
        self.avoid = []
        self.best_d, self.best_t = None, 0.0
        self.track = []              # (t, pos) every 0.5 s, for backing off
        self.visited = []            # every 1 m flown, the whole flight: frontiers near these are blind spots
        self.nogo = []               # spots where GPS came through inside the cave (open sky = out of course)
        self.shaft = None            # the shaft being climbed: {"xy", "bottom", "t"}
        self.shafts = []             # shafts climbed (xy, bottom, top): the way home goes down the same ones
        self.covered_pos = None      # last position with no GPS (rock overhead), to flee back to
        self.staging = None if info.get("staging_box") is None else np.asarray(info["staging_box"], dtype=float)
        self.crumbs = []             # every CRUMB_STEP m on the way in
        self.crumb_i = 0             # return: progress along the reversed crumbs
        self.route = []              # the crumbs with loops erased: how far home really is (budget estimate)
        self.route_len = [0.0]       # m along self.route up to each point
        self.budget_t = -1e9
        self.survivor = None
        self.seen_t = None
        self.backoff_to, self.backoff_t = None, 0.0
        self.gps = GpsFix()
        self.hold_t = None
        self.last_t = None
        self.events = []
        self.prev_goal = None
        # diagnostics: plans made, failures by reason (with what each filter left), goal changes
        self.stats = {"plans": 0, "fails": {}, "fail_log": [], "goal_switches": 0, "goal_flipbacks": 0,
                      "kinds": {}, "backoffs": 0}
        self._dbg_tick, self._ticks = -1, 0

    # ------------------------------------------------------------------ helpers
    def set_state(self, s, t, why=""):
        self.events.append((round(t, 1), s, why))
        print(f"[team1_nav] t={t:6.1f}s {self.state} -> {s} {why}")
        self.prev_state, self.state = self.state, s
        self.plan, self.pp, self.last_plan_t = None, None, -1e9
        self.best_d, self.best_t = None, t

    def follow(self, obs, path):
        if self.pp is None:
            self.pp = PurePursuit(path, min(self.vmax[0], V_MAX), min(self.vmax[2], V_MAX_Z))
        else:
            self.pp.set_path(path)

    def drive(self, obs):
        """Velocity command along the current path; (vel, carrot)."""
        self.pp.update_progress(obs.pos)
        return self.pp.command(obs, obs.pos)

    def yaw_cmd(self, obs, look):
        if np.hypot(look[0], look[1]) < 0.5:
            return 0.0
        return float(np.clip(1.5 * wrap(np.arctan2(look[1], look[0]) - obs.yaw), -YAW_RATE_MAX, YAW_RATE_MAX))

    def progress(self, obs, goal):
        """Stuck check toward goal: True when no STUCK_GAIN of progress for STUCK_S."""
        d = float(np.linalg.norm(goal - obs.pos))
        if self.best_d is None or d < self.best_d - STUCK_GAIN:
            self.best_d, self.best_t = d, obs.t
        return obs.t - self.best_t > STUCK_S

    def start_backoff(self, obs, why):
        back = obs.pos
        walked = 0.0
        prev = obs.pos
        for _, p in reversed(self.track):
            walked += np.linalg.norm(p - prev)
            prev = p
            back = p
            if walked >= BACKOFF_M:
                break
        if self.goal is not None:
            self.avoid.append(np.asarray(self.goal))
        self.stats["backoffs"] += 1
        self.backoff_to, self.backoff_t = back, obs.t
        self.resume = self.state
        self.set_state("BACKOFF", obs.t, why)
        self.follow(obs, np.vstack([obs.pos, back]))

    def replan(self, obs, goal_point, mode="goal", **kw):
        p = self.planner.plan(obs.pos, goal_point, mode=mode, avoid=self.avoid, prefer=self.goal,
                              mouth=self.entrance_route[-1], visited=np.array(self.visited) if self.visited else None,
                              nogo=self.nogo, **kw)
        self.last_plan_t = obs.t
        st = self.stats
        st["plans"] += 1
        if p is None:
            why = self.planner.last.get("reason", "?")
            st["fails"][why] = st["fails"].get(why, 0) + 1
            if len(st["fail_log"]) < 200:
                st["fail_log"].append((round(obs.t, 1), self.state, np.round(obs.pos, 1).tolist(), dict(self.planner.last)))
            return False
        if self.goal is not None and np.linalg.norm(p.goal - self.goal) > 3.0:
            st["goal_switches"] += 1
            if self.prev_goal is not None and np.linalg.norm(p.goal - self.prev_goal) < 3.0:
                st["goal_flipbacks"] += 1                  # back to the goal before last: flip-flopping
            self.prev_goal = np.asarray(self.goal)
        st["kinds"][p.kind] = st["kinds"].get(p.kind, 0) + 1
        if self.goal is None or np.linalg.norm(p.goal - self.goal) > 1.0:
            self.best_d, self.best_t = None, obs.t        # a new goal: progress is measured afresh
        self.plan, self.goal = p, p.goal
        self.follow(obs, p.path)
        return True

    def need_plan(self, obs):
        return (self.pp is None or obs.t - self.last_plan_t >= REPLAN_S
                or self.pp.remaining() < SHORT_PATH_M)

    # ------------------------------------------------------------------ main loop
    def step(self, obs):
        if obs.landed:
            return Command()
        if obs.pos is None:
            return Command(land=True)
        self.last_t = obs.t
        self._ticks += 1
        if obs.lidar_ranges is not None:
            self.map.integrate(*sweep_in_odom(obs))
        if not self.track or obs.t - self.track[-1][0] >= 0.5:
            self.track.append((obs.t, obs.pos.copy()))
            self.track = self.track[-60:]
        if not self.visited or np.linalg.norm(obs.pos - self.visited[-1]) >= 1.0:
            self.visited.append(obs.pos.copy())
        if self.state in ("ENTRANCE", "SEEK", "APPROACH", "BACKOFF", "CLIMB") and self.prev_state != "RETURN" \
                and (not self.crumbs or np.linalg.norm(obs.pos - self.crumbs[-1]) >= CRUMB_STEP):
            self.add_route_point(obs.pos)
            self.crumbs.append(obs.pos.copy())
        corr = self.gps.update(obs.t, obs.pos, obs.gps)
        if self.state in ("ENTRANCE", "SEEK", "BACKOFF", "CLIMB") and self.survivor is None:
            self.look_for_survivor(obs)

        # Open sky inside the cave: a GPS fix comes only with no rock straight up, and outside the
        # staging box that is out of course after 1 s. Flee back under rock at once and never return.
        in_staging = self.staging is not None and np.all(obs.pos >= self.staging[0]) and np.all(obs.pos <= self.staging[1])
        if obs.gps is None or in_staging:
            self.covered_pos = obs.pos.copy()
        elif self.state not in ("ENTRANCE", "HOME") and self.covered_pos is not None:
            if not self.nogo or np.linalg.norm(np.asarray(self.nogo[-1]) - obs.pos) > 1.0:
                self.nogo.append(obs.pos.copy())
                print(f"[team1_nav] t={obs.t:.1f}s open sky inside the cave at {np.round(obs.pos, 1)}: backing out")
                self.pp, self.plan, self.last_plan_t = None, None, -1e9
                if self.goal is not None:
                    self.avoid.append(np.asarray(self.goal))
            away = self.covered_pos - obs.pos
            n = np.linalg.norm(away)
            v = np.zeros(3) if n < 1e-6 else away / n * min(V_MAX, 3.0 * n + 1.0)
            return Command(vel=v)

        if self.state in ("SEEK", "CLIMB", "APPROACH", "BACKOFF") and self.prev_state != "RETURN" \
                and obs.t - self.budget_t >= BUDGET_EVERY:
            self.budget_t = obs.t
            why = self.out_of_budget(obs)
            if why:
                self.start_return(obs, why)
                return self.step_return(obs, corr)

        handler = getattr(self, "step_" + self.state.lower())
        return handler(obs, corr)

    # ------------------------------------------------------------------ safety
    def add_route_point(self, p):
        """Loop-erased crumbs: back within LOOP_R of an earlier point, the loop since then is cut off."""
        p = np.asarray(p, dtype=float).copy()
        if len(self.route) > 2:
            d = np.linalg.norm(np.asarray(self.route[:-2]) - p, axis=1)
            k = np.flatnonzero(d < LOOP_R)
            if len(k):
                del self.route[k[0] + 1:]
                del self.route_len[k[0] + 1:]
        if self.route:
            self.route_len.append(self.route_len[-1] + float(np.linalg.norm(p - self.route[-1])))
        self.route.append(p)

    def home_need(self, obs):
        """(seconds, battery fraction) the way home is estimated to take: the loop-erased crumbs at V_RET_EST."""
        tail = float(np.linalg.norm(obs.pos - self.route[-1])) if self.route else 0.0
        t = (self.route_len[-1] + tail) / V_RET_EST + T_LAND_EST
        drain = (1.0 + 0.3 * (V_RET_EST / self.vmax[0]) ** 2) / float(self.info.get("hover_endurance_s", 1200.0))
        return t, t * drain

    def out_of_budget(self, obs):
        """Reason to give up the search and go home now, or ''."""
        t_need, bat_need = self.home_need(obs)
        t_left = float(self.info.get("mission_time_s", 1200.0)) - obs.t
        if obs.battery is not None and obs.battery < RET_MARGIN * bat_need:
            return f"battery {obs.battery:.2f} < {RET_MARGIN} x {bat_need:.2f} needed to get home"
        if t_left < RET_MARGIN * t_need:
            return f"time left {t_left:.0f} s < {RET_MARGIN} x {t_need:.0f} s needed to get home"
        return ""

    def start_return(self, obs, why):
        self.crumbs.append(obs.pos.copy())
        self.home_path = np.array(self.crumbs[::-1])
        self.crumb_cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.home_path, axis=0), axis=1))]
        self.crumb_i = 0
        self.avoid = []
        t_need, bat_need = self.home_need(obs)
        self.set_state("RETURN", obs.t, why)
        print(f"[team1_nav] t={obs.t:.1f}s home budget: {self.crumb_cum[-1]:.0f} m of crumbs, "
              f"{self.route_len[-1]:.0f} m loop-erased, est {t_need:.0f} s / "
              f"battery {bat_need:.2f}; have battery {obs.battery:.2f}, time "
              f"{float(self.info.get('mission_time_s', 1200.0)) - obs.t:.0f} s")

    # ------------------------------------------------------------------ states
    def step_entrance(self, obs, corr):
        if self.pp is None:
            self.follow(obs, np.vstack([obs.pos, self.entrance_route]))
        if np.linalg.norm(self.entrance_route[-1] - obs.pos) < ENTRANCE_R:
            self.mouth_crumbs = len(self.crumbs)         # crumbs up to here are outdoors
            self.set_state("SEEK", obs.t, "at the cave mouth")
            return self.step_seek(obs, corr)
        v, carrot = self.drive(obs)
        return Command(vel=v, yaw_rate=self.yaw_cmd(obs, carrot - obs.pos))

    def step_seek(self, obs, corr):
        if self.survivor is not None:
            self.set_state("APPROACH", obs.t, "survivor seen")
            return self.step_approach(obs, corr)
        aim = self.target + [0.0, 0.0, HOVER_Z]
        near_target = (np.linalg.norm((aim - obs.pos)[:2]) < max(GOAL_R + 1.0, self.target_err)
                       and abs(aim[2] - obs.pos[2]) < 4.0)           # not from the level below
        if self.plan is not None and self.plan.kind == "shaft":
            off = self.goal - obs.pos
            if np.linalg.norm(off[:2]) < 0.7 and abs(off[2]) < 1.0:
                self.shaft = {"xy": self.goal[:2].copy(), "bottom": float(obs.pos[2]), "t": obs.t}
                self.set_state("CLIMB", obs.t, f"under a shaft at ({self.goal[0]:.0f}, {self.goal[1]:.0f}), "
                               f"free up to ~{self.planner.shaft_top or 0:.0f} m")
                return self.step_climb(obs, corr)
        elif self.plan is not None and self.plan.kind != "goal" and np.linalg.norm(self.goal - obs.pos) < GOAL_R:
            self.avoid.append(np.asarray(self.goal))   # reached a frontier that stays a frontier (blind spots): drop it
            self.pp = None
        if self.need_plan(obs):
            if near_target or (self.plan is not None and self.plan.kind == "search"):
                ok = self.replan(obs, aim, mode="search", search_center=aim, search_r=self.target_err + SEARCH_R)
                if ok:
                    self.plan.kind = "search"
            elif np.linalg.norm((aim - obs.pos)[:2]) > LEVEL_XY:
                # far off: score frontiers flat (height relative to our own), no shafts
                ok = self.replan(obs, np.r_[aim[:2], obs.pos[2]], dz_w=1.0)
            else:
                # near: the survivor's level counts; well above ours, a shaft up before any frontier
                ok = self.replan(obs, aim, want_shaft=aim[2] - obs.pos[2] > SHAFT_DZ)
            if not ok and self.pp is None:
                return Command(vel=np.zeros(3), yaw_rate=0.4)       # nothing to go to yet: turn and look
        if self.pp is None:
            return Command(vel=np.zeros(3), yaw_rate=0.4)
        if self.goal is not None and self.progress(obs, self.goal):
            self.start_backoff(obs, "no progress toward the goal")
            return self.step_backoff(obs, corr)
        v, carrot = self.drive(obs)
        look = aim - obs.pos if np.linalg.norm(aim - obs.pos) < SEEK_LOOK_R else carrot - obs.pos
        if self.plan is not None and self.plan.kind == "search":
            return Command(vel=v, yaw_rate=0.5)                       # sweep the detector around
        return Command(vel=v, yaw_rate=self.yaw_cmd(obs, look))

    def step_climb(self, obs, corr):
        """Up a shaft: hold its centre, rise at V_CLIMB, the height rules of the planner off. Stop when
        a way on opens to the side at this height (and we are SIDE_OPEN_MIN above the bottom), when the
        survivor's level is reached, or when rising stalls (rock above, felt: mapped so)."""
        sh = self.shaft
        if not hasattr(self, "climb_ref") or self.climb_ref[0] < sh["t"]:
            self.climb_ref = (obs.t, float(obs.pos[2]))           # stall check: height at the last check
            self.climb_side_t = obs.t
        z, bottom = float(obs.pos[2]), sh["bottom"]
        done = None
        if z >= self.target[2] + HOVER_Z - 0.5:
            done = "at the survivor's level"
        elif obs.t - self.climb_ref[0] >= CLIMB_STALL_S:
            if z - self.climb_ref[1] < 0.15:
                # rising stalled: rock right above, in the LiDAR's blind cone. Map it, drop this shaft.
                k = self.map.keys_of(obs.pos[None] + [0.0, 0.0, 0.75])
                self.map._add(k, 10.0, -2.0, 3.5)
                self.avoid.append(np.r_[sh["xy"], bottom])
                done = f"stopped rising at z {z:.1f} (rock above)"
            self.climb_ref = (obs.t, z)
        if done is None and z - bottom >= SIDE_OPEN_MIN and obs.t - self.climb_side_t >= 1.0:
            self.climb_side_t = obs.t
            aim = self.target + [0.0, 0.0, HOVER_Z]
            p = self.planner.plan(obs.pos, aim, avoid=self.avoid, mouth=self.entrance_route[-1],
                                  visited=np.array(self.visited) if self.visited else None, nogo=self.nogo)
            if p is not None and abs(p.goal[2] - z) < SIDE_OPEN_DZ and np.linalg.norm(p.goal[:2] - sh["xy"]) >= 3.0:
                done = f"way on to the side at z {z:.1f}"
        if done is not None:
            sh["top"] = z
            self.shafts.append(dict(sh))
            self.set_state("SEEK", obs.t, f"shaft climbed {z - bottom:.1f} m: {done}")
            return Command(vel=np.zeros(3))
        v = np.zeros(3)
        v[:2] = np.clip(CLIMB_HOLD_KP * (sh["xy"] - obs.pos[:2]), -0.5, 0.5)
        v[2] = min(V_CLIMB, V_MAX_Z)
        # rock mapped close overhead: no climbing into it
        above = self.map.values(self.map.keys_of(obs.pos[None] + np.c_[np.zeros(3), np.zeros(3), [0.5, 1.0, 1.5]]))
        if (above > OCC_T).any():
            v[2] = 0.0
        return Command(vel=v, yaw_rate=0.4)                           # turn: the LiDAR sweeps the shaft's walls

    def step_backoff(self, obs, corr):
        done = np.linalg.norm(self.backoff_to - obs.pos) < 0.5 or obs.t - self.backoff_t > BACKOFF_S
        if done:
            self.set_state(self.resume, obs.t, "backed off, re-planning")
            return Command(vel=np.zeros(3))
        v, carrot = self.drive(obs)
        return Command(vel=v, yaw_rate=0.0)

    def step_approach(self, obs, corr):
        self.look_for_survivor(obs)
        if self.state != "APPROACH":                                 # reached inside look_for_survivor
            return self.step_return(obs, corr)
        aim = self.survivor + [0.0, 0.0, HOVER_Z]
        if self.need_plan(obs):
            if not self.replan(obs, aim):
                self.follow(obs, np.vstack([obs.pos, aim]))           # straight at it as a last resort
                self.last_plan_t = obs.t
        if self.seen_t is not None and obs.t - self.seen_t > 40.0:
            self.survivor, self.seen_t = None, None                   # lost it: look again
            self.set_state("SEEK", obs.t, "survivor not reached in 40 s")
            return Command(vel=np.zeros(3))
        v, carrot = self.drive(obs)
        return Command(vel=v, yaw_rate=self.yaw_cmd(obs, self.survivor - obs.pos))

    def look_for_survivor(self, obs):
        seen = [d for d in obs.detections if d.type == "survivor"]
        if not seen:
            return
        rel = body_rotation(obs.roll, obs.pitch, obs.yaw) @ np.asarray(seen[0].rel_pos, dtype=float)
        fix = obs.pos + rel
        self.survivor = fix if self.survivor is None else 0.7 * self.survivor + 0.3 * fix
        if self.seen_t is None:
            self.seen_t = obs.t
            print(f"[team1_nav] t={obs.t:.1f}s survivor seen {np.linalg.norm(rel):.1f} m away")
        if np.linalg.norm(rel) < REACH_R and self.state == "APPROACH":
            self.start_return(obs, f"survivor reached ({np.linalg.norm(rel):.1f} m)")

    def step_return(self, obs, corr):
        hp = self.home_path
        # progress: nearest crumb at or after the current one, within the next 15
        j1 = min(self.crumb_i + 15, len(hp))
        k = self.crumb_i + int(np.argmin(np.linalg.norm(hp[self.crumb_i:j1] - obs.pos, axis=1)))
        self.crumb_i = max(self.crumb_i, k)
        mouth_i = len(hp) - getattr(self, "mouth_crumbs", 1)       # first outdoor crumb on the way back
        at_mouth = self.crumb_i >= mouth_i - 1 or np.linalg.norm(obs.pos - self.entrance_route[-1]) < MOUTH_R
        if at_mouth and obs.gps is not None:
            self.set_state("HOME", obs.t, "GPS back at the mouth")
            return self.step_home(obs, corr)
        if at_mouth:                                                  # no GPS yet: fly the outdoor crumbs
            if self.pp is None or self.plan is not None:
                self.plan = None
                self.follow(obs, np.vstack([obs.pos, hp[max(self.crumb_i, mouth_i - 1):]]))
            v, carrot = self.drive(obs)
            return Command(vel=v, yaw_rate=self.yaw_cmd(obs, carrot - obs.pos))
        target_s = self.crumb_cum[self.crumb_i] + RETURN_LEG_M
        leg_end = int(min(np.searchsorted(self.crumb_cum, target_s), len(hp) - 1))
        aim = hp[leg_end]
        if self.need_plan(obs):
            if not self.replan(obs, aim):
                self.follow(obs, hp[self.crumb_i:leg_end + 1] if leg_end > self.crumb_i else np.vstack([obs.pos, aim]))
                self.last_plan_t = obs.t
                self.goal = aim
        if self.progress(obs, self.goal if self.goal is not None else aim):
            self.crumb_i = min(self.crumb_i + 2, len(hp) - 1)           # the crumb itself may be in rock now
            self.start_backoff(obs, "no progress on the way back")
            return self.step_backoff(obs, corr)
        v, carrot = self.drive(obs)
        return Command(vel=v, yaw_rate=self.yaw_cmd(obs, carrot - obs.pos))

    def step_home(self, obs, corr):
        est = obs.pos.copy()
        est[:2] += corr
        base_in_odom = self.base.copy()
        base_in_odom[:2] -= corr                                      # where the base is in odometry terms
        base_in_odom[2] = max(obs.pos[2], self.base[2])               # keep height until over it
        if self.pp is None or obs.t - self.last_plan_t >= REPLAN_S:
            self.follow(obs, np.vstack([obs.pos, base_in_odom]))
            self.last_plan_t = obs.t
        err = (self.base - est)[:2]
        speed = float(np.linalg.norm(obs.vel[:2])) if obs.vel is not None else 0.0
        if np.linalg.norm(err) < LAND_R and speed < LAND_V:
            self.hold_t = obs.t if self.hold_t is None else self.hold_t
            if obs.t - self.hold_t >= LAND_HOLD_S:
                if not getattr(self, "landing_said", False):
                    self.landing_said = True
                    print(f"[team1_nav] t={obs.t:.1f}s over the base ({np.linalg.norm(err):.2f} m by GPS-corrected "
                          f"odometry, correction {np.linalg.norm(corr):.2f} m), landing")
                return Command(land=True)
        else:
            self.hold_t = None
        if np.linalg.norm(err) < 1.5:
            v = np.zeros(3)                                           # final metre: plain P hold, gentle
            v[:2] = np.clip(0.8 * err, -0.5, 0.5)
            v[2] = np.clip(0.8 * (base_in_odom[2] - obs.pos[2]), -0.5, 0.5)
            return Command(vel=v)
        v, carrot = self.drive(obs)
        return Command(vel=v, yaw_rate=self.yaw_cmd(obs, carrot - obs.pos))

    def debug(self):
        """Viewer: planned path (white line), current goal (white point: the target frontier, or the
        survivor / return leg end), the agent's rock voxels ("지도" checkbox), and the state."""
        kind = "" if self.plan is None else f" {self.plan.kind}"
        g = "" if self.goal is None else f" -> ({self.goal[0]:.0f}, {self.goal[1]:.0f}, {self.goal[2]:.1f})"
        d = {"mode": f"{self.state}{kind}{g} | plans {self.stats['plans']} fails {sum(self.stats['fails'].values())} "
                     f"switches {self.stats['goal_switches']}"}
        if self.pp is not None:
            d["path"] = self.pp.path[self.pp.segment():].tolist()
        if self.goal is not None:
            d["goal"] = np.asarray(self.goal).tolist()
        if self._ticks % DEBUG_EVERY == DEBUG_PHASE and self._dbg_tick != self._ticks:
            self._dbg_tick = self._ticks
            keys = self.map.occupied_keys()
            if len(keys) > DEBUG_MAX_PTS:
                keys = keys[np.linspace(0, len(keys) - 1, DEBUG_MAX_PTS).astype(int)]
            if len(keys):
                d["map"] = self.map.centers(keys).astype(np.float32).round(2).tolist()
        return d


Agent = Team1Nav
