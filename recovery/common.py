# Operator ranges, thresholds and masks, all read from bar_spec.json.

import json
import math
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
M5 = os.path.join(REPO, "dataset", "m5")
MANIFESTS = os.path.normpath(os.path.join(REPO, "..", "HarnessApp", "manifests"))
OUT_V1 = os.path.join(MANIFESTS, "out_v1")
CACHE_DIR = os.path.join(OUT_V1, "cache")
ML_DIR = os.path.join(REPO, "ml", "v1")

BAR_SPEC = json.load(open(os.path.join(ML_DIR, "bar_spec.json")))

MASTER_SEED = 20260827

CONT7 = [
    "value_remap",
    "shadow_crush",
    "saturation_vs_luminance",
    "warmth",
    "split_shadow_strength",
    "split_highlight_strength",
    "ambient_fill",
]
HUE = "split_hue_axis"
CONT8 = CONT7 + [HUE]

RANGES = {k: tuple(BAR_SPEC["targets"]["continuous"][k]["range"]) for k in CONT8}
DEFAULTS = {k: BAR_SPEC["targets"]["continuous"][k]["default"] for k in CONT8}

BANDS_CLASSES = BAR_SPEC["targets"]["classification"]["shading_bands"]["classes"]
BANDS_CLASS_TO_IDX = {c: i for i, c in enumerate(BANDS_CLASSES)}
N_BANDS = len(BANDS_CLASSES)

HUE_EPS = BAR_SPEC["identifiability"]["hue_mask"]["epsilon"]
LUMA_LO = BAR_SPEC["identifiability"]["degeneracy_mask"]["cut_low"]
LUMA_HI = BAR_SPEC["identifiability"]["degeneracy_mask"]["cut_high"]

THRESHOLDS = {k: BAR_SPEC["thresholds_mae_frac_of_range"][k] for k in CONT8}
DELTA_VISIBLE = BAR_SPEC["training_commitments"]["loss_weights_prop_to_inv_delta_visible"]
MARGIN = BAR_SPEC["baselines"]["margin"]

PINNED = BAR_SPEC["targets"]["pinned_excluded"]


def loss_weights():
    inv = {k: 1.0 / DELTA_VISIBLE[k] for k in CONT8}
    mean = sum(inv.values()) / len(inv)
    return {k: v / mean for k, v in inv.items()}


def norm_knob(k, v):
    lo, hi = RANGES[k]
    return (v - lo) / (hi - lo)


def unnorm_knob(k, v):
    lo, hi = RANGES[k]
    return lo + v * (hi - lo)


def bands_value_to_class_idx(v):
    r = round(v)
    if r < 2:
        return 0
    return BANDS_CLASS_TO_IDX[min(int(r), 8)]


def hue_to_cos_sin(h):
    return math.cos(2 * math.pi * h), math.sin(2 * math.pi * h)


# Hue is periodic: 0.99 and 0.01 are 0.02 apart.
def angular_error_frac(h_pred, h_true):
    d = abs(h_pred - h_true) % 1.0
    return min(d, 1.0 - d)


def quantize_f32(v):
    import struct
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def load_index():
    d = json.load(open(os.path.join(M5, "m5_corpus_index.json")))
    return d["records"]


def load_split():
    import csv
    fold = {}
    with open(os.path.join(M5, "split_v1.csv"), newline="") as f:
        for row in csv.DictReader(f):
            fold[row["job_id"]] = row["fold"]
    return fold


def load_image_stats():
    import csv
    luma = {}
    with open(os.path.join(M5, "verification", "image_stats.csv"), newline="") as f:
        for row in csv.DictReader(f):
            luma[row["job_id"]] = float(row["mean_luma"])
    return luma


def sha256_file(path, chunk=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
