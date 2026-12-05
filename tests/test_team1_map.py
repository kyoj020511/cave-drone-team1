"""OccupancyMap on a synthetic scan: a flat wall 5 m ahead of the sensor."""
import numpy as np

from agents.team1_map import FREE, OCCUPIED, UNKNOWN, OccupancyMap, pack, unpack


def wall_scan(n=200, x=5.0):
    y, z = np.meshgrid(np.linspace(-2, 2, n // 10), np.linspace(-1, 1, 10))
    ends = np.stack([np.full(y.size, x), y.ravel(), z.ravel() + 1.5], axis=1)
    return np.array([0.0, 0.0, 1.5]), ends


def test_pack_roundtrip():
    idx = np.array([[0, 0, 0], [-5, 7, -1000], [123456, -98765, 42]])
    assert (unpack(pack(idx)) == idx).all()


def test_blocks_match_a_plain_per_voxel_reference():
    """Chunked storage must give exactly what a dict per voxel gives, across chunk edges and negative indices."""
    from agents.team1_map import L_MAX, L_MIN, L_HIT, L_MISS
    rng = np.random.default_rng(0)
    m = OccupancyMap(res=0.5, chunk=4)                 # small chunks: many chunk edges in play
    ref = {}
    for _ in range(20):
        free = np.unique(pack(rng.integers(-20, 20, (300, 3))))
        hit = np.unique(pack(rng.integers(-20, 20, (100, 3))))
        free = np.setdiff1d(free, hit)
        m._add(free, L_MISS, L_MIN, L_MAX)
        m._add(hit, L_HIT, L_MIN, L_MAX)
        for k in free.tolist():
            ref[k] = max(ref.get(k, 0.0) + L_MISS, L_MIN)
        for k in hit.tolist():
            ref[k] = min(ref.get(k, 0.0) + L_HIT, L_MAX)
    keys = np.array(list(ref), dtype=np.int64)
    np.testing.assert_allclose(m.values(keys), [ref[k] for k in keys.tolist()], atol=1e-5)
    assert m.known_count() == sum(1 for v in ref.values() if abs(v) > 1e-9)
    assert m.values(pack(np.array([[500, 500, 500]])))[0] == 0.0      # never seen


def test_empty_beams_carve_open_space_weakly_and_never_undo_a_wall():
    m = OccupancyMap(res=0.5)
    origin = np.array([0.0, 0.0, 1.5])
    open_end = np.array([[0.0, 8.0, 1.5]])              # an empty beam to the left
    for _ in range(4):
        m.integrate(origin, open_end, np.array([False]))
    assert m.state([[0.0, 4.0, 1.5]])[0] == FREE         # four weak passes make it free
    origin, ends = wall_scan()                           # wall at x = 5, hit twice
    hit = np.ones(len(ends), dtype=bool)
    m.integrate(origin, ends, hit)
    m.integrate(origin, ends, hit)
    m.integrate(origin, np.array([[8.0, 0.0, 1.5]]), np.array([False]))   # a dropout through the wall
    assert m.state([[5.05, 0.0, 1.5]])[0] == OCCUPIED


def test_passable_keeps_off_rock_and_frontiers_sit_on_the_map_edge():
    m = OccupancyMap(res=0.5)
    origin, ends = wall_scan()                           # free corridor x 0..4.5, rock at x = 5
    hit = np.ones(len(ends), dtype=bool)
    m.integrate(origin, ends, hit)
    m.integrate(origin, ends, hit)
    near_wall, open_air = m.keys_of([[4.6, 0.0, 1.5], [2.0, 0.0, 1.5]])
    assert m.is_free(np.array([near_wall]))[0] and not m.passable(np.array([near_wall]))[0]
    assert m.passable(np.array([open_air]))[0]
    fr = m.frontiers([0.0, 0.0, 1.5], 10.0)
    assert len(fr) > 0
    v = m.values(m.offsets(fr, np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])).ravel())
    assert ((v > -0.7) & (v <= 1.2)).any()               # each has an unknown neighbour somewhere
    # deep inside the carved fan (x = 4 m, where it is +-0.8 m tall and +-1.6 m wide) is not an edge;
    # near the sensor the fan is thin, and the voxels above and below it really are still unknown
    assert m.key_of([4.0, 0.0, 1.5]) not in set(fr.tolist())


def test_wall_needs_two_hits_and_carves_free_space():
    m = OccupancyMap(res=0.25)
    origin, ends = wall_scan()
    hit = np.ones(len(ends), dtype=bool)
    probe = np.array([[5.05, 0.0, 1.5], [2.5, 0.0, 1.5], [8.0, 0.0, 1.5]])

    m.integrate(origin, ends, hit)
    assert m.state(probe)[0] == UNKNOWN          # one return is not yet rock (dust)
    m.integrate(origin, ends, hit)
    assert list(m.state(probe)) == [OCCUPIED, FREE, UNKNOWN]   # wall, the way to it, behind it
