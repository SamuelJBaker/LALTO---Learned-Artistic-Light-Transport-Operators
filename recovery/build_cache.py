# Decodes the corpus to 256x256 and builds the label arrays the predictor trains on.

import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SIZE = 256


def decode_row(args):
    row, png_rel = args
    img = Image.open(os.path.join(C.MANIFESTS, png_rel))
    a = np.asarray(img)
    assert a.shape == (800, 800, 4) and a.dtype == np.uint8, (png_rel, a.shape, a.dtype)
    rgb = Image.fromarray(a[:, :, :3])
    small = rgb.resize((SIZE, SIZE), Image.BOX)
    return row, np.asarray(small, dtype=np.uint8).tobytes()


def build_targets(recs, fold_map, luma_map):
    n = len(recs)
    y7 = np.zeros((n, 7), dtype=np.float64)
    hue_cs = np.zeros((n, 2), dtype=np.float64)
    hue_raw = np.zeros(n, dtype=np.float64)
    bands_idx = np.zeros(n, dtype=np.int64)
    theta_raw = np.zeros((n, 9), dtype=np.float64)
    hue_ident = np.zeros(n, dtype=bool)
    degenerate = np.zeros(n, dtype=bool)
    folds = np.empty(n, dtype="U8")
    seeds = np.zeros(n, dtype=np.int64)
    job_ids = np.empty(n, dtype="U32")
    parent_ids = np.empty(n, dtype="U32")
    mean_luma = np.zeros(n, dtype=np.float64)

    for i, r in enumerate(recs):
        th = r["theta"]
        job_ids[i] = r["job_id"]
        parent_ids[i] = r["parent_trace_id"]
        seeds[i] = r["seed"]
        folds[i] = fold_map[r["job_id"]]
        for j, k in enumerate(C.CONT7):
            v = C.norm_knob(k, th[k])
            y7[i, j] = v
            theta_raw[i, j] = th[k]
        h = th[C.HUE]
        hue_raw[i] = h
        c, s = C.hue_to_cos_sin(h)
        hue_cs[i] = (c, s)
        theta_raw[i, 7] = h
        theta_raw[i, 8] = th["shading_bands"]
        sc = r["split_hue_axis_sincos"]
        assert abs(sc[0] - s) < 1e-9 and abs(sc[1] - c) < 1e-9, (r["job_id"], sc, (s, c))
        bi = C.bands_value_to_class_idx(th["shading_bands"])
        assert C.BANDS_CLASSES[bi] == r["shading_bands_class"], (r["job_id"], bi, r["shading_bands_class"])
        bands_idx[i] = bi
        hue_ident[i] = bool(r["hue_identifiable"])
        rule = (th["split_shadow_strength"] < C.HUE_EPS) and (th["split_highlight_strength"] < C.HUE_EPS)
        assert (not rule) == hue_ident[i], (r["job_id"], rule, hue_ident[i])
        ml = luma_map[r["job_id"]]
        mean_luma[i] = ml
        degenerate[i] = (ml < C.LUMA_LO) or (ml > C.LUMA_HI)

    return dict(y7=y7, hue_cs=hue_cs, hue_raw=hue_raw, bands_idx=bands_idx,
                theta_raw=theta_raw, hue_ident=hue_ident, degenerate=degenerate,
                folds=folds, seeds=seeds, job_ids=job_ids, parent_ids=parent_ids,
                mean_luma=mean_luma)


def main():
    t0 = time.time()
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    recs = C.load_index()
    fold_map = C.load_split()
    luma_map = C.load_image_stats()
    n = len(recs)
    print(f"index records: {n}", flush=True)
    assert n == 33031

    tgt = build_targets(recs, fold_map, luma_map)
    np.savez_compressed(os.path.join(C.CACHE_DIR, "targets.npz"), **tgt)
    print(f"targets.npz written ({time.time()-t0:.1f}s)", flush=True)

    with open(os.path.join(C.CACHE_DIR, "cache_rows.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "job_id", "png"])
        for i, r in enumerate(recs):
            w.writerow([i, r["job_id"], r["png"]])

    cache_path = os.path.join(C.CACHE_DIR, "cache_256.u8")
    mm = np.memmap(cache_path, dtype=np.uint8, mode="w+", shape=(n, SIZE, SIZE, 3))
    args = [(i, r["png"]) for i, r in enumerate(recs)]
    done = 0
    with Pool(8) as pool:
        for row, buf in pool.imap_unordered(decode_row, args, chunksize=64):
            mm[row] = np.frombuffer(buf, dtype=np.uint8).reshape(SIZE, SIZE, 3)
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{n} ({time.time()-t0:.0f}s)", flush=True)
    mm.flush()
    del mm
    print(f"cache written ({time.time()-t0:.1f}s); hashing...", flush=True)
    sha = C.sha256_file(cache_path)
    meta = {
        "n": n, "size": SIZE, "dtype": "uint8", "layout": "N x 256 x 256 x 3, index order",
        "downsample": "Pillow Image.resize((256,256), Image.BOX) on RGB after alpha drop",
        "cache_sha256": sha,
        "build_seconds": round(time.time() - t0, 1),
        "pillow": Image.__version__ if hasattr(Image, "__version__") else None,
    }
    with open(os.path.join(C.CACHE_DIR, "cache_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
