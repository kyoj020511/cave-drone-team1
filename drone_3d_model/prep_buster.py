"""Turn the Sketchfab "Buster Drone" GLB into a viewer drone model.

    python drone_3d_model/prep_buster.py <buster_drone.glb> drone_3d_model/buster_drone.glb [--pose 0..1]

Model: "Buster Drone" by LaVADraGoN, CC BY 4.0,
https://sketchfab.com/3d-models/buster-drone-294e79652f494130ad2ab00a13fdbafd

What it does (pure Python, no Blender):
- bakes one frame of the model's only animation ("Start_Liftoff") into the nodes, since the
  viewer does not play animations; --pose 1 (default) is the last frame, legs folded for flight
- drops the display stand ("Env": floor disc and sky) that Sketchfab exports with the model
- recentres, turns the eye to +x (the drone's nose), scales the widest side to SPAN metres and
  puts the leg tips at FOOT
- renames the two turbine blades prop_ccw_* / prop_cw_* so the viewer spins them (their local y
  is the shaft, as the viewer expects)
- re-encodes the textures as JPEG (PNG when they have alpha) at most MAX_TEX pixels across
"""
import io
import json
import struct
import sys

import numpy as np
from PIL import Image

SPAN = 0.5        # m, widest horizontal size, like the simulator's quad (rotor tips 0.25 m out)
FOOT = -0.09      # m, leg tips at the bottom of the simulator's 0.18 m hull, so it lands on its feet
PROPS = {"Drone_Turb_Blade_L": "prop_ccw_L", "Drone_Turb_Blade_R": "prop_cw_R"}   # spun by the viewer
MAX_TEX = 1024
DROP = {"Env"}
COMP = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8, 5120: np.int8, 5122: np.int16}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    b = open(path, "rb").read()
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    off = 20 + jl
    bl = struct.unpack("<I", b[off:off + 4])[0]
    return j, b[off + 8:off + 8 + bl]


def accessor(j, binary, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(COMP[a["componentType"]])
    n = NCOMP[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", dt.itemsize * n)
    rows = [np.frombuffer(binary, dt, n, start + k * stride) for k in range(a["count"])]
    return np.array(rows)


def quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    M = np.eye(4)
    M[:3, :3] = quat_mat(n.get("rotation", [0, 0, 0, 1])) * np.array(n.get("scale", [1, 1, 1]))
    M[:3, 3] = n.get("translation", [0, 0, 0])
    return M


def world_points(j, binary, roots, every=1):
    """Vertex positions of every mesh under roots, in scene space; also the named node origins."""
    pts, names = [], {}

    def walk(i, P):
        n = j["nodes"][i]
        W = P @ local(n)
        names[n.get("name", str(i))] = W[:3, 3]
        if "mesh" in n:
            for p in j["meshes"][n["mesh"]]["primitives"]:
                v = accessor(j, binary, p["attributes"]["POSITION"])[::every]
                pts.append(v @ W[:3, :3].T + W[:3, 3])
        for c in n.get("children", []):
            walk(c, W)

    for r in roots:
        walk(r, np.eye(4))
    return np.vstack(pts), names


def bake(j, binary, pose):
    for anim in j.get("animations", []):
        for ch in anim["channels"]:
            s = anim["samplers"][ch["sampler"]]
            t = accessor(j, binary, s["input"])[:, 0]
            out = accessor(j, binary, s["output"])
            node = j["nodes"][ch["target"]["node"]]
            path = ch["target"]["path"]
            want = t[0] + pose * (t[-1] - t[0])
            k = int(np.argmin(np.abs(t - want)))
            if path == "weights":
                m = len(out) // len(t)
                node["weights"] = [float(x) for x in out[k * m:(k + 1) * m, 0]]
            else:
                node.pop("matrix", None)
                node[path] = [float(x) for x in out[k]]
    j.pop("animations", None)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    pose = float(sys.argv[sys.argv.index("--pose") + 1]) if "--pose" in sys.argv else 1.0
    j, binary = read_glb(src)
    credit = j.get("asset", {}).get("extras", {})
    bake(j, binary, pose)
    for n in j["nodes"]:
        n["name"] = PROPS.get(n.get("name"), n.get("name"))
    for n in j["nodes"]:
        n["children"] = [c for c in n.get("children", []) if j["nodes"][c].get("name") not in DROP]
        if not n["children"]:
            n.pop("children")

    scene = j["scenes"][j.get("scene", 0)]
    pts, names = world_points(j, binary, scene["nodes"])
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    # Nose: from the body towards the eye, flattened to the horizontal (glTF y is up).
    eye = names.get("Drone_IEye", names.get("Eye_Pupil")) - names.get("Drone_Body", centre)
    yaw = np.arctan2(-eye[2], eye[0])                      # angle of the nose about +y
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])       # turns the nose onto +x
    flat = (pts - centre) @ R.T
    k = SPAN / max(np.ptp(flat[:, 0]), np.ptp(flat[:, 2]))
    M = np.eye(4)
    M[:3, :3] = k * R
    M[:3, 3] = -k * R @ centre
    M[1, 3] += FOOT - k * flat[:, 1].min()
    j["nodes"].append({"name": "BusterDrone_viewer", "matrix": [float(x) for x in M.T.ravel()],
                       "children": list(scene["nodes"])})
    scene["nodes"] = [len(j["nodes"]) - 1]

    # Rebuild the binary chunk: every buffer view in order, images re-encoded.
    img_views = {}
    for im in j.get("images", []):
        if "bufferView" not in im:
            continue
        bv = j["bufferViews"][im["bufferView"]]
        raw = binary[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        img = Image.open(io.BytesIO(raw))
        img.thumbnail((MAX_TEX, MAX_TEX))
        buf = io.BytesIO()
        if img.mode in ("RGBA", "LA") and np.asarray(img)[..., -1].min() < 255:
            img.save(buf, "PNG", optimize=True)
            im["mimeType"] = "image/png"
        else:
            img.convert("RGB").save(buf, "JPEG", quality=88)
            im["mimeType"] = "image/jpeg"
        img_views[im["bufferView"]] = buf.getvalue()
    out = bytearray()
    for i, bv in enumerate(j["bufferViews"]):
        data = img_views.get(i)
        if data is None:
            data = binary[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        while len(out) % 4:
            out.append(0)
        bv["byteOffset"] = len(out)
        bv["byteLength"] = len(data)
        bv["buffer"] = 0
        out += data
    while len(out) % 4:
        out.append(0)
    j["buffers"] = [{"byteLength": len(out)}]
    j["asset"]["extras"] = {**credit, "note": "baked pose, stand removed, rescaled for cave-drone-sim viewer"}

    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out))
    glb += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(out), 0x004E4942) + out
    open(dst, "wb").write(glb)

    size = np.ptp(flat, 0) * k
    print(f"pose {pose}: size x {size[0]:.3f} m (nose), y {size[1]:.3f} m (up), z {size[2]:.3f} m; "
          f"{len(glb) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
