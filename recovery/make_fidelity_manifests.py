import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

RUN_DIR = os.path.join(C.ML_DIR, "runs", "run1_20260827")
Q = C.quantize_f32
HALF_DELTA_FRAC = {k: C.DELTA_VISIBLE[k] / 2.0 for k in C.CONT8}
SIGN_ORDER = ["ambient_fill", "saturation_vs_luminance", "shadow_crush",
              "split_highlight_strength", "split_hue_axis", "split_shadow_strength",
              "value_remap", "warmth"]
TRACE_DEFAULT_POSTACCUM = {"value_remap": 1.0, "shadow_crush": 0.0,
                           "saturation_vs_luminance": 1.0, "warmth": 0.0,
                           "split_hue_axis": Q(0.06), "split_shadow_strength": 0.0,
                           "split_highlight_strength": 0.0}


def load_template():
    m = json.load(open(os.path.join(C.M5, "m5_corpus_manifest.json")))
    jobs = m["jobs"]
    tmpl = next(j for j in jobs if j["type"] == "trace" and j["id"].startswith("p_"))
    keys = [k for k in tmpl if k not in ("id", "seed", "knobs", "outputs")]
    for j in jobs:
        if j["type"] == "trace":
            for k in keys:
                assert j[k] == tmpl[k], (j["id"], k)
    return tmpl


def clamp(k, v):
    lo, hi = C.RANGES[k]
    return min(max(v, lo), hi)


def make_trace(tmpl, tid, seed, bands, fill, postaccum=None):
    j = {k: v for k, v in tmpl.items() if k not in ("id", "seed", "knobs", "outputs")}
    j["id"] = tid
    j["seed"] = int(seed)
    j["outputs"] = ["accum_exr"]
    pa = postaccum or TRACE_DEFAULT_POSTACCUM
    j["knobs"] = {
        **{k: Q(v) for k, v in pa.items()},
        "shading_bands": Q(bands), "ambient_fill": Q(fill),
        "transport_fidelity": 1.0, "indirect_suppression": 0.0, "edge_policy": 2.0,
    }
    return j


def make_grade(gid, parent, theta8):
    return {"id": gid, "type": "grade", "parent_trace_id": parent,
            "denoiser": "none", "exposure_ev": 0.0, "outputs": ["ldr_png"],
            "knobs": {**{k: Q(v) for k, v in theta8.items()}, "edge_policy": 2.0}}


def theta_hat_from_csv():
    rows = {}
    with open(os.path.join(RUN_DIR, "predictions_test.csv"), newline="") as f:
        for r in csv.DictReader(f):
            th = {k: clamp(k, float(r[f"{k}_pred_knob"])) for k in C.CONT7}
            th["split_hue_axis"] = float(r["split_hue_axis_pred_knob"]) % 1.0
            th["shading_bands"] = float(r["shading_bands_pred_knob"])
            rows[r["job_id"]] = (r["fold"], th)
    return rows


def perturb_theta(theta_true, signs_list):
    signs = dict(zip(SIGN_ORDER, signs_list))
    out = {}
    flips = []
    for k in ["value_remap", "shadow_crush", "saturation_vs_luminance", "warmth",
              "split_shadow_strength", "split_highlight_strength"]:
        lo, hi = C.RANGES[k]
        d = HALF_DELTA_FRAC[k] * (hi - lo)
        s = signs[k]
        v = theta_true[k] + s * d
        if v < lo or v > hi:
            s = -s
            flips.append(k)
            v = theta_true[k] + s * d
        out[k] = v
    out["split_hue_axis"] = (theta_true["split_hue_axis"] + signs["split_hue_axis"] * HALF_DELTA_FRAC["split_hue_axis"]) % 1.0
    lo, hi = C.RANGES["ambient_fill"]
    d = HALF_DELTA_FRAC["ambient_fill"] * (hi - lo)
    s = signs["ambient_fill"]
    fv = theta_true["ambient_fill"] + s * d
    if fv < lo or fv > hi:
        s = -s
        flips.append("ambient_fill")
        fv = theta_true["ambient_fill"] + s * d
    return out, fv, flips


def main():
    tmpl = load_template()
    tgt = dict(np.load(os.path.join(C.CACHE_DIR, "targets.npz")))
    job_ids = tgt["job_ids"]
    id2i = {str(j): i for i, j in enumerate(job_ids)}
    preds = theta_hat_from_csv()
    res = json.load(open(os.path.join(C.M5, "lpips_freeze", "results.json")))
    sec = res["secondary_bar_equivalent_ratio"]

    out_manifest_dir = C.MANIFESTS
    os.makedirs(os.path.join(C.OUT_V1, "fidelity"), exist_ok=True)
    record = {"trace_dedup": {}, "chunks": {}, "flips_secondary": {}}

    def emit(name, jobs, outdir):
        m = {"jobs": jobs, "output_dir": outdir}
        p = os.path.join(out_manifest_dir, name)
        with open(p, "w") as f:
            json.dump(m, f, indent=1)
        n_tr = sum(1 for j in jobs if j["type"] == "trace")
        n_gr = len(jobs) - n_tr
        record["chunks"][name] = {"traces": n_tr, "grades": n_gr, "output_dir": outdir}
        return p

    ids_sorted = sorted(preds.keys())
    per = (len(ids_sorted) + 7) // 8
    total_traces = 0
    for c in range(8):
        chunk_ids = ids_sorted[c * per:(c + 1) * per]
        jobs = []
        tkey2tid = {}
        for jid in chunk_ids:
            fold, th = preds[jid]
            i = id2i[jid]
            seed = int(tgt["seeds"][i])
            bands = Q(th["shading_bands"])
            fill = Q(th["ambient_fill"])
            tkey = (bands, fill, seed)
            if tkey not in tkey2tid:
                tid = f"fxt_{jid}"
                tkey2tid[tkey] = tid
                jobs.append(make_trace(tmpl, tid, seed, bands, fill))
            theta8 = {k: th[k] for k in C.CONT7 if k != "ambient_fill"}
            theta8["split_hue_axis"] = th["split_hue_axis"]
            jobs.append(make_grade(f"fx_{jid}", tkey2tid[tkey], theta8))
        total_traces += sum(1 for j in jobs if j["type"] == "trace")
        emit(f"v1_fid_model_{c:02d}.json", jobs, f"out_v1/fidelity/model_{c:02d}")

    jobs = []
    for jid in sec["members"]:
        i = id2i[jid]
        r_theta = {**{k: tgt["theta_raw"][i][j] for j, k in enumerate(C.CONT7)},
                   "split_hue_axis": float(tgt["theta_raw"][i][7]),
                   "shading_bands": float(tgt["theta_raw"][i][8])}
        theta8, fill, flips = perturb_theta(r_theta, sec["sign_vectors"][jid])
        record["flips_secondary"][jid] = flips
        seed = int(tgt["seeds"][i])
        tid = f"cxst_{jid}"
        jobs.append(make_trace(tmpl, tid, seed, r_theta["shading_bands"], fill))
        jobs.append(make_grade(f"cxs_{jid}", tid, theta8))
    emit("v1_fid_secondary.json", jobs, "out_v1/fidelity/secondary")

    bp = np.load(os.path.join(RUN_DIR, "baseline_preds_test.npz"))
    gm_y7 = bp["gm_y7_mean"]; gm_hue = float(bp["gm_hue"]); gm_bands_idx = int(bp["gm_bands"])
    gm_th = {k: clamp(k, C.unnorm_knob(k, float(gm_y7[j]))) for j, k in enumerate(C.CONT7)}
    gm_th["split_hue_axis"] = gm_hue % 1.0
    gm_bands_val = float(C.BANDS_CLASSES[gm_bands_idx])
    test_ids = sorted(str(job_ids[e]) for e in bp["eval_rows"])
    jobs = []
    tkey2tid = {}
    for jid in test_ids:
        i = id2i[jid]
        seed = int(tgt["seeds"][i])
        bands = Q(gm_bands_val); fill = Q(gm_th["ambient_fill"])
        tkey = (bands, fill, seed)
        if tkey not in tkey2tid:
            tid = f"gmt_s{seed}"
            tkey2tid[tkey] = tid
            jobs.append(make_trace(tmpl, tid, seed, bands, fill))
        theta8 = {k: gm_th[k] for k in C.CONT7 if k != "ambient_fill"}
        theta8["split_hue_axis"] = gm_th["split_hue_axis"]
        jobs.append(make_grade(f"gm_{jid}", tkey2tid[tkey], theta8))
    emit("v1_fid_gm.json", jobs, "out_v1/fidelity/gm")

    nb_rows = bp["nn_neighbor_rows"]; eval_rows = bp["eval_rows"]
    row2nb = {int(e): int(b) for e, b in zip(eval_rows, nb_rows)}
    nn_ids = sorted(str(job_ids[e]) for e in eval_rows)
    per = (len(nn_ids) + 3) // 4
    for c in range(4):
        chunk_ids = nn_ids[c * per:(c + 1) * per]
        jobs = []
        tkey2tid = {}
        for jid in chunk_ids:
            i = id2i[jid]
            nb = row2nb[i]
            seed = int(tgt["seeds"][i])
            nth = {**{k: float(tgt["theta_raw"][nb][j]) for j, k in enumerate(C.CONT7)},
                   "split_hue_axis": float(tgt["theta_raw"][nb][7]),
                   "shading_bands": float(tgt["theta_raw"][nb][8])}
            bands = Q(nth["shading_bands"]); fill = Q(nth["ambient_fill"])
            tkey = (bands, fill, seed)
            if tkey not in tkey2tid:
                tid = f"nnt_{jid}"
                tkey2tid[tkey] = tid
                jobs.append(make_trace(tmpl, tid, seed, bands, fill))
            theta8 = {k: nth[k] for k in C.CONT7 if k != "ambient_fill"}
            theta8["split_hue_axis"] = nth["split_hue_axis"]
            jobs.append(make_grade(f"nn_{jid}", tkey2tid[tkey], theta8))
        emit(f"v1_fid_nn_{c:02d}.json", jobs, f"out_v1/fidelity/nn_{c:02d}")

    record["total_model_traces"] = total_traces
    record["template_source"] = "first p_* trace of m5_corpus_manifest.json; all corpus traces asserted identical on forward-config fields"
    record["outputs_choice"] = "traces output accum_exr only (grade with denoiser none needs only accum_exr; manifest_run.cpp:622-626)"
    with open(os.path.join(RUN_DIR, "fidelity_manifest_record.json"), "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record["chunks"], indent=1))
    print("total model traces:", total_traces)


if __name__ == "__main__":
    main()
