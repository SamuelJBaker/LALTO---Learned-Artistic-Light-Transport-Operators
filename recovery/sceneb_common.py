# Atrium scene: cameras, trace and grade jobs, and an EXR writer for blended accumulations.

import json, os, struct
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))

L = 2.0
TAN_HALF_FOVY = 0.41421356
CAMS = {
    "camA": {"pos": [0.0, 0.9, 0.16], "dir": [0.0, 0.0, 1.0], "right": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},
    "camB": {"pos": [1.35, 1.0, 0.3], "dir": [-0.20594221, 0.025742777, 0.97822547], "right": [0.9785498, -0.0, 0.20601048], "up": [0.005303282, 0.9996686, -0.025190588]},
    "camC": {"pos": [0.3, 0.35, 4.15], "dir": [0.27071926, 0.07383253, -0.95982283], "right": [-0.96244967, 0.0, -0.27146018], "up": [-0.020042589, 0.99727064, 0.07106009]},
    "camD": {"pos": [-1.35, 1.6, 4.1], "dir": [0.34486276, -0.6897255, -0.63666975], "right": [-0.87929195, 0.0, -0.47628316], "up": [0.32850465, 0.7240709, -0.6064701]},
}
CAM_ORDER = ["camA", "camB", "camC", "camD"]
EMISSION = 180.0
EDGES = [16.0, 38.3, 64.5, 92.0, 128.9, 156.6, 172.4, 182.1, 191.0, 202.0, 227.2]
LUMA_LO, LUMA_HI = 16.0, 240.0
BANDS_CLASSES = [0, 2, 3, 4, 5, 6, 7, 8]
POST7 = ["value_remap", "shadow_crush", "saturation_vs_luminance", "warmth", "split_hue_axis", "split_shadow_strength", "split_highlight_strength"]
PINNED = {"transport_fidelity": 1.0, "indirect_suppression": 0.0, "edge_policy": 2.0}
DEFAULTS7 = {"value_remap": 1.0, "shadow_crush": 0.0, "saturation_vs_luminance": 1.0, "warmth": 0.0, "split_hue_axis": 0.083,
             "split_shadow_strength": 0.0, "split_highlight_strength": 0.0}


def camera_json(cam):
    c = CAMS[cam]
    return {"pos": list(c["pos"]), "dir": list(c["dir"]), "right": list(c["right"]), "up": list(c["up"]), "tan_half_fovy": TAN_HALF_FOVY}


def load_cornell_template():
    import sys
    sys.path.insert(0, os.path.join(REPO, "ml", "v1"))
    import make_fidelity_manifests as MF
    return MF.load_template()


def Q(x):
    return float(np.float32(x))


def make_trace_B(tmpl, tid, cam, seed, bands, fill, postaccum=None, outputs=("accum_exr",), resolution=None, dispatch_count=None):
    j = {k: v for k, v in tmpl.items() if k not in ("id", "seed", "knobs", "outputs", "scene", "camera")}
    j["id"] = tid
    j["scene"] = "atrium"
    j["camera"] = camera_json(cam)
    j["seed"] = int(seed)
    if resolution is not None: j["resolution"] = list(resolution)
    if dispatch_count is not None: j["dispatch_count"] = int(dispatch_count)
    pa = postaccum or DEFAULTS7
    j["knobs"] = {**{k: Q(pa[k]) for k in POST7}, "shading_bands": Q(bands), "ambient_fill": Q(fill), **PINNED}
    j["outputs"] = list(outputs)
    return j


def trace_id(cam, bands, seed, fill):
    return "sb_%s_b%d_s%d_f%d" % (cam, int(bands), int(seed), int(fill))


def blend_configs(bands_classes, cams, seeds):
    out = {}
    for cam in cams:
        out[cam] = [{"bands": float(b), "seed": int(s), "camera": cam, "trace_f0": trace_id(cam, b, s, 0), "trace_f1": trace_id(cam, b, s, 1)}
                    for b in bands_classes for s in seeds]
    return out


def make_grade_B(gid, accum_rel_path, theta8, resolution=(800, 800)):
    k = {kk: Q(theta8[kk]) for kk in POST7}
    k["edge_policy"] = 2.0
    return {"id": gid, "type": "grade", "denoiser": "none", "exposure_ev": 0.0, "inputs": {"accum_exr": accum_rel_path},
            "resolution": list(resolution), "render_scale": 1.0, "knobs": k, "outputs": ["ldr_png"]}


def mean_luma(png_path):
    a = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.float64)[::4, ::4]
    return float((a * np.array([0.2126, 0.7152, 0.0722])).sum(-1).mean())


def degenerate(luma):
    return luma < LUMA_LO or luma > LUMA_HI


def decile_of(luma):
    if luma < EDGES[0] or luma >= EDGES[-1]:
        return None
    return int(np.searchsorted(EDGES, luma, side="right") - 1)


def write_exr_rgba32f(path, rgba):
    rgba = np.ascontiguousarray(rgba, dtype=np.float32)
    h, w, c = rgba.shape; assert c == 4
    def attr(name, typ, payload):
        return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(payload)) + payload
    chl = b""
    for cn in ("A", "B", "G", "R"):
        chl += cn.encode() + b"\0" + struct.pack("<iBxxxii", 2, 0, 1, 1)
    chl += b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    hdr = b"\x76\x2f\x31\x01" + struct.pack("<I", 2)
    hdr += attr("channels", "chlist", chl)
    hdr += attr("compression", "compression", b"\x00")
    hdr += attr("dataWindow", "box2i", box)
    hdr += attr("displayWindow", "box2i", box)
    hdr += attr("lineOrder", "lineOrder", b"\x00")
    hdr += attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    hdr += attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    hdr += attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    hdr += b"\0"
    line_bytes = 4 * w * 4
    table_pos = len(hdr)
    data_start = table_pos + 8 * h
    offsets = np.arange(h, dtype=np.uint64) * (8 + line_bytes) + data_start
    planes = np.stack([rgba[:, :, 3], rgba[:, :, 2], rgba[:, :, 1], rgba[:, :, 0]], axis=1)
    body = bytearray()
    for y in range(h):
        body += struct.pack("<ii", y, line_bytes) + planes[y].tobytes()
    with open(path, "wb") as f:
        f.write(hdr); f.write(offsets.tobytes()); f.write(bytes(body))


def read_accum_rgba(path):
    import sys
    sys.path.insert(0, os.path.join(REPO, "ml", "v1"))
    import exr_reader as E
    ch, w, h = E.read_exr(path)
    return np.stack([ch["R"], ch["G"], ch["B"], ch["A"]], -1).astype(np.float32)
