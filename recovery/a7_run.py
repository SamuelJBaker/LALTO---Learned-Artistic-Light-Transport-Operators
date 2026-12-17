# Drivers for the hold-at-truth gate and the restart runs.

import json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a7_restart as R
from a7_restart import W, V, C, K8, SEQ, dev
import s7f_width_diagnostic as WD

def gate():
    items = [it for it in R.dev_items() if it["job_id"] in {e["job_id"] for e in R.gate_set()}]; assert len(items) == 120
    return R.run_set("gate_truth", items, ["A", "B", "AB"], W.val_bases(), trigger=True, start_from_truth=True)

def widthB():
    plan = [e for e in json.load(open(os.path.join(SEQ, "s4_freshB_plan.json"))) if e["decile"] <= 3]; cfg = json.load(open(os.path.join(SEQ, "s8_sceneB_blend_configs.json")))
    bases = W.val_bases(); rows = []; t0 = time.time()
    for n, e in enumerate(plan):
        A0, D = bases(e["bands_hat"], e["seed"]); tgt = V.target_png(e["job_id"]); tt = e["theta_true"]; u_true = W.u_true_of(tt); M = R.ValleyMap(float(u_true[R.IVR]), float(u_true[R.ISC]))
        ax = WD.Axis(A0, D, tgt, tt); Lt = ax.loss("value_remap", 0.0)
        def loss_z(i, t):
            z = M.z_of_np(u_true); z[i] += t; u = M.u_of_np(z); uc = R.clamp_u_np(u); th = V.theta_of_u(uc)
            with torch.no_grad(): return W.dz_loss(R.P.grade(A0 + float(uc[7]) * D, V.theta7_true(th)), tgt).item(), bool(np.any(np.abs(uc - u) > 1e-12))
        r = {"job_id": e["job_id"], "decile": e["decile"], "L_true": Lt, "axes": {}}
        for i, nm in ((R.IVR, "z1_long"), (R.ISC, "z2_short")):
            res = {}
            for N in (1, 10, 100):
                thr = Lt + N * WD.TAU1; side = {}
                for sg in (+1, -1):
                    t = 1e-5; last = 0.0; hit = False
                    while t < 0.5:
                        l, cl = loss_z(i, sg * t)
                        if l > thr or cl: break
                        last = t; t *= 2
                    else: hit = True
                    lo, hi = last, min(t, 0.5)
                    while hi - lo > 1e-6:
                        mid = 0.5 * (lo + hi); l, cl = loss_z(i, sg * mid)
                        if l > thr or cl: hi = mid
                        else: lo = mid
                    side[sg] = (lo, hit)
                res[str(N)] = {"w_z": side[1][0] + side[-1][0], "w_u_equiv": (side[1][0] + side[-1][0]) * (R.ASPECT if nm == "z1_long" else 1.0), "hits_range": side[1][1] or side[-1][1]}
            r["axes"][nm] = res
        rows.append(r)
        if (n + 1) % 20 == 0: print("widthB %d/120 %.0fs" % (n + 1, time.time() - t0), flush=True)
    p3 = json.load(open(os.path.join(SEQ, "s7f_width_diagnostic.json")))["rows"]; p3w = {r["job_id"]: r["width_true"] for r in p3}
    summ = {}
    for nm in ("z1_long", "z2_short"):
        w10 = np.array([r["axes"][nm]["10"]["w_u_equiv"] for r in rows]); wz = np.array([r["axes"][nm]["10"]["w_z"] for r in rows])
        summ[nm] = {"median_w10_u_equiv": float(np.median(w10)), "frac_le_0p001": float((w10 <= 0.001).mean()), "frac_gt_0p01": float((w10 > 0.01).mean()), "median_w10_z": float(np.median(wz)), "max_w10_u_equiv": float(w10.max())}
    for k in ("value_remap", "shadow_crush"):
        w = np.array([p3w[r["job_id"]][k]["10"]["w"] for r in rows]); summ["p3_" + k] = {"median_w10": float(np.median(w)), "frac_le_0p001": float((w <= 0.001).mean()), "frac_gt_0p01": float((w > 0.01).mean())}
    summ["pass"] = all(summ[nm]["frac_gt_0p01"] <= 0.05 for nm in ("z1_long", "z2_short"))
    json.dump({"summary": summ, "rows": rows, "phi_deg": R.PHI_DEG, "aspect": R.ASPECT}, open(os.path.join(SEQ, "a7_widthB.json"), "w"), indent=1); print(json.dumps(summ, indent=1))

def devrun():
    return R.run_set("dev", R.dev_items(), ["A", "B", "AB"], W.val_bases(), trigger=True)

def freshC(names):
    return R.run_set("freshC", R.freshC_items(), names, R.all_bases(), trigger=True)

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "gate": gate()
    elif st == "widthB": widthB()
    elif st == "dev": devrun()
    elif st == "freshC": freshC(sys.argv[2].split(","))
