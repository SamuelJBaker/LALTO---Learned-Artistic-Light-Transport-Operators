# Normalized parameterization, clamps and error functions, plus the first joint inversion with fill free.

import csv, json, os, sys, time
import numpy as np, torch
from PIL import Image
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ml", "v1"))
import common as C, exr_reader as E, postaccum_torch as P
H = r"C:\path\to\HarnessApp\manifests"; CORPUS = os.path.join(H, "out_m5_corpus"); TR = os.path.join(H, "out_seq2", "s3_traces")
SEQ = os.path.join(REPO, "ml", "sequence_20260911"); SEQ0 = os.path.join(REPO, "ml", "sequence_20260910")
POST = ["value_remap", "shadow_crush", "saturation_vs_luminance", "warmth", "split_hue_axis", "split_shadow_strength", "split_highlight_strength"]
K8 = POST + ["ambient_fill"]
dev = "cuda"; torch.manual_seed(20260911)
N_ADAM, N_LBFGS = 200, 50

plan = json.load(open(os.path.join(SEQ0, "s9c_plan.json")))
v0 = {r["job_id"]: r for r in json.load(open(os.path.join(SEQ0, "s9d_refinement.json")))["rows"]}
cfgs = {(float(c["bands"]), int(c["seed"])): c for c in json.load(open(os.path.join(SEQ, "s3_configs.json")))}
s2 = json.load(open(os.path.join(SEQ, "s2_linearity.json")))
floor_l1 = [r["l1_over_255"] for r in s2["rows"] if r["kind"] == "two_seed"]; FLOOR = float(np.median(floor_l1))
assert [e["job_id"] for e in plan] == list(v0.keys()) or set(e["job_id"] for e in plan) == set(v0), "S9 job list mismatch"


def norm(k, v):
    lo, hi = C.RANGES[k]; return (v - lo) / (hi - lo)


def denorm(k, u):
    lo, hi = C.RANGES[k]; return lo + u * (hi - lo)


def theta7(u):
    return {k: (u[i] - torch.floor(u[i])) if k == "split_hue_axis" else denorm(k, u[i]) for i, k in enumerate(POST)}


def clamp_(u):
    with torch.no_grad():
        for i, k in enumerate(K8[:u.numel()]):
            if k == "split_hue_axis": u[i] = u[i] - torch.floor(u[i])
            else: u[i].clamp_(0.0, 1.0)


# Hue error is the shorter arc on the circle.
def err(k, hat, true):
    if k == "split_hue_axis":
        d = abs(hat - true) % 1.0; return min(d, 1.0 - d)
    return abs(norm(k, hat) - norm(k, true))


def sres(k, hat, true):
    if k == "split_hue_axis":
        d = (hat - true + 0.5) % 1.0 - 0.5; return d
    return norm(k, hat) - norm(k, true)


def run(loss_fn, u0, n8):
    u = torch.tensor(u0[:n8], dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([u], lr=1e-2)
    for _ in range(N_ADAM):
        opt.zero_grad(); l = loss_fn(u); l.backward(); opt.step(); clamp_(u)
    lb = torch.optim.LBFGS([u], lr=1.0, max_iter=N_LBFGS, history_size=10, line_search_fn="strong_wolfe")
    def closure():
        lb.zero_grad(); l = loss_fn(u); l.backward(); return l
    lb.step(closure); clamp_(u)
    with torch.no_grad(): final = loss_fn(u).item()
    return u.detach().cpu().numpy(), final


cache = {}
def bases(key):
    if key not in cache:
        c = cfgs[key]
        A0 = torch.from_numpy(E.read_accum_rgb(os.path.join(TR, c["trace_f0"] + "_accum.exr"))).to(dev)
        A1 = torch.from_numpy(E.read_accum_rgb(os.path.join(TR, c["trace_f1"] + "_accum.exr"))).to(dev)
        cache[key] = (A0, A1 - A0)
    return cache[key]


t0 = time.time(); rows = []
for n, e in enumerate(plan):
    A0, D = bases((float(e["bands_hat"]), int(e["seed"])))
    tgt = torch.from_numpy(np.asarray(Image.open(os.path.join(CORPUS, e["job_id"] + ".png")).convert("RGB"), dtype=np.float32) / 255.0).to(dev)
    th0 = e["theta_hat"]; tt = e["theta_true"]
    u0 = [th0["split_hue_axis"] % 1.0 if k == "split_hue_axis" else float(np.clip(norm(k, th0[k]), 0, 1)) for k in K8]
    fhat = u0[7]
    with torch.no_grad():
        base_hat = A0 + fhat * D
        l_cnn = (P.grade(base_hat, theta7(torch.tensor(u0[:7], device=dev))) - tgt).abs().mean().item()
    u1, l1 = run(lambda u: (P.grade(base_hat, theta7(u)) - tgt).abs().mean(), u0, 7)
    u2, l2 = run(lambda u: (P.grade(A0 + u[7] * D, theta7(u[:7])) - tgt).abs().mean(), u0, 8)
    def th_of(u, fill):
        d = {k: (float(u[i]) % 1.0 if k == "split_hue_axis" else float(denorm(k, u[i]))) for i, k in enumerate(POST)}; d["ambient_fill"] = float(fill); return d
    T = {"cnn": th_of(u0, fhat), "v0": dict(v0[e["job_id"]]["theta_refined"], ambient_fill=fhat), "v1": th_of(u1, fhat), "v2": th_of(u2, u2[7])}
    r = {"job_id": e["job_id"], "decile": e["decile"], "hue_identifiable": e["hue_identifiable"], "bands_correct": e["bands_hat"] == e["bands_true"],
         "loss_cnn_blend": l_cnn, "loss_v0": v0[e["job_id"]]["loss_after"], "loss_v0_before": v0[e["job_id"]]["loss_before"], "loss_v1": l1, "loss_v2": l2}
    for v in ("cnn", "v0", "v1", "v2"):
        for k in K8:
            r[f"err_{v}_{k}"] = err(k, T[v][k], tt[k]); r[f"res_{v}_{k}"] = sres(k, T[v][k], tt[k])
    r["theta"] = T
    rows.append(r)
    if (n + 1) % 25 == 0:
        el = time.time() - t0
        open(os.path.join(SEQ, "progress.md"), "a").write("\n- S3 refine %d/300, %.0f s elapsed, ETA %.0f s\n" % (n + 1, el, el / (n + 1) * (300 - n - 1)))
        print("%d/300 %.0fs" % (n + 1, el), flush=True)


def mae(sel, v, k):
    vals = [r[f"err_{v}_{k}"] for r in rows if sel(r) and (k != "split_hue_axis" or r["hue_identifiable"])]
    return float(np.mean(vals)) if vals else None


def table(sel):
    return {k: {v: mae(sel, v, k) for v in ("cnn", "v0", "v1", "v2")} for k in K8}


def pct(a, b):
    return None if (a is None or b is None or b == 0) else 100.0 * (b - a) / b


ALL = lambda r: True; HI = lambda r: r["decile"] >= 5; LO = lambda r: r["decile"] in (0, 1)
res = {"n": len(rows), "wall_s": round(time.time() - t0, 1), "branch": "blend", "floor_l1_over_255": FLOOR, "floor_l1_per_config": floor_l1,
       "optimizer": "S9's: Adam lr 1e-2 x %d + L-BFGS x %d, normalized units, L1 vs PNG/255" % (N_ADAM, N_LBFGS),
       "mae_all": table(ALL), "mae_deciles_5_9": table(HI), "mae_deciles_0_1": table(LO), "mae_by_decile": {str(d): table(lambda r, d=d: r["decile"] == d) for d in range(10)},
       "loss_median": {v: float(np.median([r[f"loss_{v}"] for r in rows])) for v in ("cnn_blend", "v0_before", "v0", "v1", "v2")}}
R = {k: np.array([r[f"res_v2_{k}"] for r in rows]) for k in ("shadow_crush", "ambient_fill", "value_remap")}
cor = lambda a, b: float(np.corrcoef(R[a], R[b])[0, 1])
res["residual_corr_v2"] = {"crush_fill": cor("shadow_crush", "ambient_fill"), "remap_fill": cor("value_remap", "ambient_fill"), "remap_crush": cor("value_remap", "shadow_crush")}
res["residual_corr_cnn"] = {p: float(np.corrcoef(np.array([r[f"res_cnn_{a}"] for r in rows]), np.array([r[f"res_cnn_{b}"] for r in rows]))[0, 1]) for p, (a, b) in {"crush_fill": ("shadow_crush", "ambient_fill"), "remap_fill": ("value_remap", "ambient_fill"), "remap_crush": ("value_remap", "shadow_crush")}.items()}
M = np.stack([R["ambient_fill"], R["value_remap"], R["shadow_crush"]], 1); M = M - M.mean(0)
w, V = np.linalg.eigh(np.cov(M.T)); order = np.argsort(w)[::-1]
res["residual_pca_v2"] = {"order": ["ambient_fill", "value_remap", "shadow_crush"], "eigenvalues": [float(x) for x in w[order]], "pc1_loading": [float(x) for x in V[:, order[0]]], "pc1_variance_fraction": float(w[order[0]] / w.sum())}
null = [r for r in rows if r["loss_v2"] <= 2 * FLOOR and (r["err_v2_value_remap"] > C.THRESHOLDS["value_remap"] or r["err_v2_shadow_crush"] > C.THRESHOLDS["shadow_crush"])]
res["null_direction"] = {"count": len(null), "rule": "V2 loss <= 2x two-seed L1 floor AND (value_remap or shadow_crush error > threshold)",
                         "exemplars": [{"job_id": r["job_id"], "decile": r["decile"], "loss_v2": r["loss_v2"], "residual_fill_remap_crush": [r["res_v2_ambient_fill"], r["res_v2_value_remap"], r["res_v2_shadow_crush"]]} for r in null],
                         "n_loss_le_2x_floor": int(sum(r["loss_v2"] <= 2 * FLOOR for r in rows))}
res["bands_mispredicted"] = {"count": int(sum(not r["bands_correct"] for r in rows)), "mae_all": table(lambda r: not r["bands_correct"])}
hi = res["mae_deciles_5_9"]; al = res["mae_all"]
pred = {"deciles5_9_v2_remap_crush_fall_ge_40pct": {k: {"change_pct": pct(hi[k]["v2"], hi[k]["cnn"]), "pass": (pct(hi[k]["v2"], hi[k]["cnn"]) or 0) >= 40} for k in ("value_remap", "shadow_crush")},
        "deciles5_9_v2_fill_fall_ge_50pct": {"change_pct": pct(hi["ambient_fill"]["v2"], hi["ambient_fill"]["cnn"]), "pass": (pct(hi["ambient_fill"]["v2"], hi["ambient_fill"]["cnn"]) or 0) >= 50},
        "residual_crush_fill_corr_lt_0p2": {"value": res["residual_corr_v2"]["crush_fill"], "pass": abs(res["residual_corr_v2"]["crush_fill"]) < 0.2},
        "v1_within_10pct_of_v0_per_knob": {k: {"v0": al[k]["v0"], "v1": al[k]["v1"], "rel_pct": (100.0 * abs(al[k]["v1"] - al[k]["v0"]) / al[k]["v0"]) if al[k]["v0"] else None, "pass": bool(al[k]["v0"] and abs(al[k]["v1"] - al[k]["v0"]) / al[k]["v0"] <= 0.10)} for k in POST},
        "v2_preserves_v0_chroma_within_10pct": {k: {"v0": al[k]["v0"], "v2": al[k]["v2"], "pass": bool(al[k]["v0"] and (al[k]["v2"] - al[k]["v0"]) / al[k]["v0"] <= 0.10)} for k in ("saturation_vs_luminance", "warmth", "split_hue_axis", "split_highlight_strength")}}
res["predictions"] = pred
rows_out = [{k: v for k, v in r.items() if k != "theta"} for r in rows]
res["rows"] = rows_out
json.dump(res, open(os.path.join(SEQ, "s3_joint_refinement.json"), "w"), indent=1)
json.dump([{"job_id": r["job_id"], "theta": r["theta"]} for r in rows], open(os.path.join(SEQ, "s3_thetas.json"), "w"), indent=1)
with open(os.path.join(SEQ, "s3_per_exemplar.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
with open(os.path.join(SEQ, "s3_joint_refinement.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["subset", "knob", "cnn", "v0", "v1", "v2", "threshold"])
    for name, t in (("all", res["mae_all"]), ("deciles_0_1", res["mae_deciles_0_1"]), ("deciles_5_9", res["mae_deciles_5_9"])):
        for k in K8: w.writerow([name, k, t[k]["cnn"], t[k]["v0"], t[k]["v1"], t[k]["v2"], C.THRESHOLDS[k]])
print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "mae_by_decile")}, indent=1))
