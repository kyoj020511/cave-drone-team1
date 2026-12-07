"""Step 3: build a 3D occupancy grid from the LiDAR while flying the recorded route.

    python -m cavesim.run --agent agents.team1_map --map rescue_easy --drones 1 --lidar ideal --aero off --odom perfect

Flying is agents.team1_pid unchanged (the recorded route); this file only adds the map on top, so
map bugs can be found on their own. Start with --odom perfect: then a wall drawn in the wrong
place is a bug here, not odometry drift. Tick "지도" in the viewer to see the occupied voxels over
the cave; they should sit on the rock. At landing the map is saved to runs/team1_map.npz.

The map (OccupancyMap)
----------------------
* Sparse voxels of RES metres, keyed by their integer index, each holding a log-odds value:
  0 = unknown, > 0 = rock more likely, < 0 = free more likely.
* Per sweep, every beam marks the voxel it hit (+L_HIT) and the voxels it passed through on the
  way (+L_MISS, negative). Values are clamped to [L_MIN, L_MAX] so the map can change its mind.
* A single return does not make rock (OCC_T needs two hits): rotor dust near the floor makes
  short spurious returns, and a passage closed by one of them would be closed for good.

* Empty beams (np.inf) below the airframe's shadow carve open space INF_FREE_R out, weakly
  (see INF_*); above it they are the airframe and are dropped.

Queries for the planner (agents/team1_nav.py): is_free / is_occupied, near_rock (rock within
INFLATE voxels), passable (free and not near rock), traversable (free), free_keys_near, and
frontiers (free voxels with an unknown face neighbour: where the map ends).

TODO:
  1. No deskew: the whole sweep uses the pose at the tick. Use obs.lidar_t + obs.imu when walls
     look smeared during fast turns.
  2. With --odom default the map doubles on revisits: register scans to the old map (agents/lio.py
     describes one way -- read for ideas, cite it, do not copy). Step B5.
"""
import numpy as np

from cavesim.api import body_rotation
from agents.team1_pid import PIDFollower

# 0.5 m voxels, as agents/planner.py (vDEMO) uses: passages are at least 0.9 m and the airframe is
# 0.4 m across, so 0.5 m still tells a passage from rock, with 1/8 the voxels of 0.25 m.
RES = 0.5             # m: voxel edge
RAY_MAX = 12.0        # m: free space is carved only this far along a beam (far beams: heading error)
CHUNK = 16            # voxels per chunk edge: the map is stored as 16^3 float32 blocks (8 m cubes at 0.5 m)
BEAM_STRIDE = 1       # use every n-th beam (2-4 for os0-32 if a tick takes too long)
UPDATE_EVERY = 1      # integrate every n-th tick
L_HIT, L_MISS = 0.85, -0.4
L_MIN, L_MAX = -2.0, 3.5
OCC_T = 1.2           # log-odds above this = rock (needs two hits)
FREE_T = -0.7         # below this = free (needs two passes)
# The viewer state goes out every tick and cavesim.run keeps every 10th tick's debug() in its replay
# history for good, so a full map in every debug() ran the PC out of memory within minutes. The map
# is sent only on every DEBUG_EVERY-th tick, at a phase that is never a multiple of 10 (history
# skips it); between sends the viewer keeps drawing the last one.
DEBUG_EVERY = 20      # ticks (2 s at 10 Hz)
DEBUG_PHASE = 5
DEBUG_MAX_PTS = 15000
SAVE = "runs/team1_map.npz"

# Beams with no return. Below the propellers' shadow (~33 deg up, docs/student_guide.md section 5) an
# empty beam is open space beyond the sensor's reach, or a dropout (~1-3 % of beams); above it, it is
# the airframe in the way. Only the first kind carves free space, only INF_FREE_R far, and at the
# weaker L_MISS_INF, so a dropout through a wall cannot undo the wall's many hits.
INF_ELEV = (-50.0, 25.0)   # deg, body frame: elevation window where an empty beam counts as open space
INF_FREE_R = 8.0           # m carved along such a beam
L_MISS_INF = -0.2
INFLATE = 1                # voxels: free voxels this close (26-neighbourhood) to rock are "near rock"

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
N6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
N26 = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])
_OFF = 1 << 20        # index offset so packed keys stay positive (+-262 km at 0.25 m)


def pack(idx):
    """(N, 3) int voxel indices -> (N,) int64 keys."""
    i = idx.astype(np.int64) + _OFF
    return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]


def unpack(keys):
    keys = np.asarray(keys, dtype=np.int64)
    return np.stack([(keys >> 42) & 0x1FFFFF, (keys >> 21) & 0x1FFFFF, keys & 0x1FFFFF], axis=1) - _OFF


class OccupancyMap:
    """Log-odds voxels in CHUNK^3 float32 blocks, one dict entry per block.

    A dict entry per voxel cost ~100 bytes (key, float object, hash slot) and a Python loop per
    update: 1.7 M voxels after 120 s of flight at 0.25 m, ~94 ms of a 100 ms tick. A block holds
    4096 voxels at 4 bytes each, and an update is a handful of numpy operations per block touched.
    """

    def __init__(self, res=RES, chunk=CHUNK):
        self.res = res
        self.chunk = chunk
        self.shift = int(np.log2(chunk))
        assert 1 << self.shift == chunk, "CHUNK must be a power of two"
        self.blocks = {}           # packed chunk index -> (chunk, chunk, chunk) float32 log-odds

    def _split(self, keys):
        """Packed voxel keys -> (packed chunk keys, local (N, 3) indices inside the chunk)."""
        idx = unpack(keys)
        return pack(idx >> self.shift), idx & (self.chunk - 1)

    def _add(self, keys, delta, lo, hi):
        """Add delta to each voxel in keys (unique), clamped to [lo, hi]."""
        if len(keys) == 0:
            return
        ck, loc = self._split(keys)
        order = np.argsort(ck, kind="stable")
        ck, loc = ck[order], loc[order]
        cuts = np.flatnonzero(np.diff(ck)) + 1
        for c, part in zip(ck[np.r_[0, cuts]].tolist(), np.split(loc, cuts)):
            blk = self.blocks.get(c)
            if blk is None:
                blk = self.blocks[c] = np.zeros((self.chunk,) * 3, dtype=np.float32)
            i, j, k = part.T
            blk[i, j, k] = np.clip(blk[i, j, k] + delta, lo, hi)

    def values(self, keys):
        """Log-odds of each packed voxel key (0 where never seen)."""
        keys = np.asarray(keys, dtype=np.int64)
        out = np.zeros(len(keys), dtype=np.float32)
        if len(keys) == 0:
            return out
        ck, loc = self._split(keys)
        for c in np.unique(ck).tolist():
            blk = self.blocks.get(c)
            if blk is not None:
                sel = ck == c
                i, j, k = loc[sel].T
                out[sel] = blk[i, j, k]
        return out

    def known_count(self):
        return int(sum(np.count_nonzero(b) for b in self.blocks.values()))

    def nbytes(self):
        return sum(b.nbytes for b in self.blocks.values())

    def _select(self, test):
        """Packed keys of all voxels whose log-odds pass test (a function of a block)."""
        out = []
        for c, blk in self.blocks.items():
            i, j, k = np.nonzero(test(blk))
            if len(i):
                base = unpack(np.array([c], dtype=np.int64))[0] << self.shift
                out.append(pack(np.stack([i, j, k], axis=1) + base))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

    def keys_of(self, pts):
        return pack(np.floor(np.asarray(pts) / self.res).astype(np.int64))

    def centers(self, keys):
        return (unpack(keys) + 0.5) * self.res

    def _carve(self, origin, ends, stop_short):
        """Unique keys of the voxels sampled every half voxel from origin toward each end, stopping
        just short of the end where stop_short (a hit), at RAY_MAX at most. The hit's own voxel is
        taken out by the caller (a hit beats a pass). Stopping a whole voxel short, as before, left a
        0.5-1 m band of unknown in front of every wall, and free voxels beside it never looked near rock."""
        d = ends - origin
        r = np.linalg.norm(d, axis=1)
        dirs = d / np.maximum(r, 1e-9)[:, None]
        t = np.arange(0.0, RAY_MAX, 0.5 * self.res)
        stop = np.minimum(np.where(stop_short, r - 0.05, r), RAY_MAX)
        ray, step = np.nonzero(t[None, :] < stop[:, None])
        return np.unique(self.keys_of(origin + dirs[ray] * t[step][:, None]))

    def integrate(self, origin, ends, hit):
        """One sweep. origin: (3,) sensor position. ends: (M, 3) beam end points.
        hit: (M,) bool. True: the beam returned, its end voxel is rock and the way to it is free.
        False: an empty beam (see INF_*), the whole way to its end is free, at the weaker L_MISS_INF."""
        origin = np.asarray(origin, dtype=float)
        ends = np.asarray(ends, dtype=float)
        hit = np.asarray(hit, dtype=bool)
        if len(ends) == 0:
            return
        hit_keys = np.unique(self.keys_of(ends[hit])) if hit.any() else np.zeros(0, dtype=np.int64)
        free_keys = self._carve(origin, ends[hit], True) if hit.any() else np.zeros(0, dtype=np.int64)
        free_keys = np.setdiff1d(free_keys, hit_keys, assume_unique=True)   # a hit beats a pass
        open_keys = self._carve(origin, ends[~hit], False) if (~hit).any() else np.zeros(0, dtype=np.int64)
        open_keys = np.setdiff1d(open_keys, np.union1d(free_keys, hit_keys), assume_unique=True)

        self._add(free_keys, L_MISS, L_MIN, L_MAX)
        self._add(open_keys, L_MISS_INF, L_MIN, L_MAX)
        self._add(hit_keys, L_HIT, L_MIN, L_MAX)

    # ------------------------------------------------------------------ queries for the planner
    def key_of(self, p):
        return int(self.keys_of(np.atleast_2d(p))[0])

    def offsets(self, keys, deltas):
        """(N,) keys -> (N, len(deltas)) keys of the neighbours keys + deltas."""
        idx = unpack(keys)
        return pack((idx[:, None, :] + deltas[None, :, :]).reshape(-1, 3)).reshape(len(keys), len(deltas))

    def is_free(self, keys):
        return self.values(keys) < FREE_T

    def is_occupied(self, keys):
        return self.values(keys) > OCC_T

    def near_rock(self, keys, r=INFLATE):
        """True where a rock voxel lies within r voxels (cube) of the key."""
        keys = np.asarray(keys, dtype=np.int64)
        if len(keys) == 0 or r <= 0:
            return np.zeros(len(keys), dtype=bool)
        rng = range(-r, r + 1)
        deltas = np.array([[i, j, k] for i in rng for j in rng for k in rng if (i, j, k) != (0, 0, 0)])
        nb = self.offsets(keys, deltas)
        return self.is_occupied(nb.ravel()).reshape(nb.shape).any(axis=1)

    def passable(self, keys):
        """Free, and not next to rock: where the 0.4 m airframe fits with room to spare."""
        keys = np.asarray(keys, dtype=np.int64)
        return self.is_free(keys) & ~self.near_rock(keys)

    def traversable(self, keys):
        """Free (rock nearby allowed): the last resort for passages one voxel wide."""
        return self.is_free(np.asarray(keys, dtype=np.int64))

    def free_keys_near(self, center, radius):
        """Keys of free voxels within radius (m) of center."""
        center = np.asarray(center, dtype=float)
        lo = np.floor((center - radius) / self.res).astype(np.int64) >> self.shift
        hi = np.floor((center + radius) / self.res).astype(np.int64) >> self.shift
        out = []
        for ci in range(lo[0], hi[0] + 1):
            for cj in range(lo[1], hi[1] + 1):
                for ck in range(lo[2], hi[2] + 1):
                    c = int(pack(np.array([[ci, cj, ck]]))[0])
                    blk = self.blocks.get(c)
                    if blk is None:
                        continue
                    i, j, k = np.nonzero(blk < FREE_T)
                    if len(i):
                        out.append(np.stack([i, j, k], axis=1) + (np.array([ci, cj, ck]) << self.shift))
        if not out:
            return np.zeros(0, dtype=np.int64)
        idx = np.concatenate(out)
        keep = np.linalg.norm((idx + 0.5) * self.res - center, axis=1) <= radius
        return pack(idx[keep])

    def dense(self, lo, shape):
        """Log-odds of the box of voxels lo .. lo + shape (integer voxel indices) as a dense float32
        array; 0 where never seen. Copies whole block slices, no per-voxel work."""
        lo = np.asarray(lo, dtype=np.int64)
        shape = np.asarray(shape, dtype=np.int64)
        hi = lo + shape
        out = np.zeros(tuple(shape), dtype=np.float32)
        clo, chi = lo >> self.shift, (hi - 1) >> self.shift
        for ci in range(clo[0], chi[0] + 1):
            for cj in range(clo[1], chi[1] + 1):
                for ck in range(clo[2], chi[2] + 1):
                    blk = self.blocks.get(int(pack(np.array([[ci, cj, ck]]))[0]))
                    if blk is None:
                        continue
                    base = np.array([ci, cj, ck]) << self.shift
                    a, b = np.maximum(lo, base), np.minimum(hi, base + self.chunk)
                    out[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]] = \
                        blk[a[0] - base[0]:b[0] - base[0], a[1] - base[1]:b[1] - base[1], a[2] - base[2]:b[2] - base[2]]
        return out

    def frontiers(self, center, radius):
        """Free voxels within radius of center with an unknown face neighbour: the edge of the map."""
        free = self.free_keys_near(center, radius)
        if len(free) == 0:
            return free
        nb = self.offsets(free, N6)
        v = self.values(nb.ravel()).reshape(nb.shape)
        unknown = (v >= FREE_T) & (v <= OCC_T)
        return free[unknown.any(axis=1)]

    def state(self, pts):
        """(N, 3) odom points -> (N,) UNKNOWN / FREE / OCCUPIED."""
        v = self.values(self.keys_of(np.atleast_2d(pts)))
        return np.where(v > OCC_T, OCCUPIED, np.where(v < FREE_T, FREE, UNKNOWN))

    def occupied_keys(self):
        return self._select(lambda b: b > OCC_T)

    def save(self, path):
        k = self._select(lambda b: b != 0)
        np.savez_compressed(path, res=self.res, idx=unpack(k).astype(np.int32), logodds=self.values(k))


def sweep_in_odom(obs, stride=1):
    """Sensor origin (3,), beam end points (M, 3) and hit mask (M,), all in the odom frame.
    Returned beams end on their hit (hit True); empty beams inside INF_ELEV end INF_FREE_R out
    (hit False); empty beams above it (the airframe's shadow) are dropped."""
    R = body_rotation(obs.roll, obs.pitch, obs.yaw)
    mount = np.asarray(obs.lidar_mount, dtype=float)
    dirs = np.asarray(obs.lidar_dirs)[::stride]
    rng = np.asarray(obs.lidar_ranges)[::stride]
    ok = np.isfinite(rng)
    elev = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
    empty = ~ok & (elev > INF_ELEV[0]) & (elev < INF_ELEV[1])
    r = np.where(ok, rng, INF_FREE_R)
    use = ok | empty
    ends_body = mount + dirs[use] * r[use][:, None]
    origin = R @ mount + obs.pos
    return origin, ends_body @ R.T + obs.pos, ok[use]


class MapAgent(PIDFollower):
    def __init__(self, drone_id, n_drones, info):
        super().__init__(drone_id, n_drones, info)
        self.map = OccupancyMap()
        self.ticks = 0
        self.saved = False
        self._dbg_tick = -1
        self._dbg_n = 0

    def step(self, obs):
        cmd = super().step(obs)
        self.ticks += 1
        if obs.pos is not None and not obs.landed and self.ticks % UPDATE_EVERY == 0 and obs.lidar_ranges is not None:
            self.map.integrate(*sweep_in_odom(obs, BEAM_STRIDE))
        if (cmd.land or obs.landed) and not self.saved:
            self.map.save(SAVE)
            self.saved = True
            print(f"[team1_map] {len(self.map.occupied_keys())} rock voxels, "
                  f"{self.map.known_count()} known, {self.map.nbytes() / 2**20:.0f} MB -> {SAVE}")
        return cmd

    def debug(self):
        d = super().debug()
        n_rock = None
        if self.ticks % DEBUG_EVERY == DEBUG_PHASE and self._dbg_tick != self.ticks:
            self._dbg_tick = self.ticks                  # once per tick even if called twice
            keys = self.map.occupied_keys()
            n_rock = len(keys)
            if len(keys) > DEBUG_MAX_PTS:
                keys = keys[np.linspace(0, len(keys) - 1, DEBUG_MAX_PTS).astype(int)]
            if len(keys):
                d["map"] = self.map.centers(keys).astype(np.float32).round(2).tolist()
            self._dbg_n = n_rock
        d["mode"] = f"{d.get('mode', '')} | map {self._dbg_n} vox"
        return d


Agent = MapAgent
