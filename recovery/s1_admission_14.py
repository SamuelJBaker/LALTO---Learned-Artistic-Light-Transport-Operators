# Hold-at-truth gate: each solver candidate starts at the true vector and must stay there.

import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s14 as S
from s14 import W, V, C, K8

STAGE = "S1_guard_and_admission"; CANDS = ["Lp", "SC", "CFL"]; BUDGET_S = 60.0


def power_limit_w():
    import subprocess
    return subprocess.run(["nvidia-smi", "--query-gpu=enforced.power.limit", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()


def preflight():
    pl = power_limit_w()
    try:
        import host_preconditions as HP
        res = HP.check_all(render=False)
        print(HP.table(res), flush=True)
        failed = [r["check"] for r in res["rows"] if r["status"] == "FAIL"]
        if failed: print("WARNING: host precondition(s) not met -- continuing anyway (recorded): %s" % ", ".join(failed), flush=True)
        summary = {"host": res["host"], "os": res["os"], "release": res["release"], "PASS": res["PASS"], "failed": failed}
    except Exception as ex:
        print("WARNING: host preconditions unavailable (%r) -- continuing" % (ex,), flush=True)
        summary = {"error": repr(ex)}
    return summary, pl


def run():
    host, pl = preflight()
    torch.manual_seed(20260914); gate = S.gate_set(); bases = W.val_bases(); partial = os.path.join(S.SEQ, "s1_partial.jsonl"); done = {}
    if os.path.exists(partial):
        for line in open(partial): r = json.loads(line); done[(r["job_id"], r["candidate"])] = r
    aborted = {c: None for c in CANDS}; t0 = time.time(); order = sorted(gate, key=lambda e: (e["bands_hat"], e["seed"]))
    if not S.state()["stages"][STAGE].get("start"): S.set_stage(STAGE, status="running", start=S.now(), n_gate=len(gate), power_limit_w=pl, host_preconditions=host)
    with open(partial, "a") as out:
        for n, e in enumerate(order):
            need = [c for c in CANDS if (e["job_id"], c) not in done and aborted[c] is None]
            if not need: continue
            A0, D = bases(e["bands_hat"], e["seed"]); tt = e["theta_true"]; tgt = V.target_png(e["job_id"]); lt = W.loss_true_dz(A0, D, tt, tgt); ut = W.u_true_of(tt)
            for c in need:
                torch.cuda.synchronize(); ts = time.time()
                u, l, info = S.run_candidate(c, A0, D, tgt, ut); torch.cuda.synchronize(); wall = time.time() - ts
                u, l, fb = S.nan_fallback(u, l, ut); ee = S.errs(u, tt)
                r = {"job_id": e["job_id"], "candidate": c, "decile": e["decile"], "row": e["row"], "group": "dark" if e["decile"] <= 2 else "bright", "loss_true_dz": lt, "loss_final": l, "loss_excess": l - lt,
                     "loss_ok": bool(l <= lt + S.CRIT_LOSS_TOL), "err_ok": bool(max(ee.values()) <= S.CRIT_ERR), "max_err": max(ee.values()), "max_err_knob": max(ee, key=ee.get), "nan_fallback": fb, "wall_s": round(wall, 2),
                     "lbfgs_blocks": info["lbfgs"], "u_final": [float(x) for x in u], "u_true": [float(x) for x in ut]} | info["guard"]
                r["ok"] = r["loss_ok"] and r["err_ok"]; r.update({f"err_{k}": ee[k] for k in K8})
                if c == "CFL": r["u_after_stage1"] = info["u_after_stage1"]
                out.write(json.dumps(r) + "\n"); out.flush(); done[(e["job_id"], c)] = r
                walls = [x["wall_s"] for x in done.values() if x["candidate"] == c]
                if len(walls) >= 5 and float(np.mean(walls)) > BUDGET_S:
                    aborted[c] = {"n_done": len(walls), "mean_wall_s": float(np.mean(walls))}
                    S.decision("**S1 budget abort: candidate %s** running mean wall %.1f s/exemplar over %d exemplars > 60 s -> over_budget (rule 7)." % (c, aborted[c]["mean_wall_s"], len(walls)))
            if (n + 1) % 10 == 0:
                S.progress("S1 admission %d/%d exemplars, %.0f s elapsed; ok so far: %s" % (n + 1, len(order), time.time() - t0, {c: "%d/%d" % (sum(r["ok"] for r in done.values() if r["candidate"] == c), sum(1 for r in done.values() if r["candidate"] == c)) for c in CANDS}))
    S.dump("s1_aborted.json", aborted); return done


def rule():
    gate = S.gate_set(); rows = [json.loads(l) for l in open(os.path.join(S.SEQ, "s1_partial.jsonl"))]
    aborted = S.load("s1_aborted.json") if os.path.exists(os.path.join(S.SEQ, "s1_aborted.json")) else {c: None for c in CANDS}
    res = {"n_gate": len(gate), "criterion": "final mean frozen-dz loss <= loss_true_dz + 1e-6 AND every knob error <= 0.002 (hue angular)", "rule": "ADMITTED iff ok on >= 118/120 (>= 88/90 dark and >= 30/30 bright)", "guard": "clamp-in-forward (theta_eff = clamp(theta), hue wrapped); non-finite loss -> 1e6 sum units", "candidates": {}}
    q = lambda xs, p: float(np.quantile(xs, p)) if len(xs) else None
    for c in CANDS:
        R = [r for r in rows if r["candidate"] == c]; dark = [r for r in R if r["group"] == "dark"]; bright = [r for r in R if r["group"] == "bright"]
        ok, okd, okb = sum(r["ok"] for r in R), sum(r["ok"] for r in dark), sum(r["ok"] for r in bright); complete = len(R) == len(gate); admitted = bool(complete and ok >= 118 and okd >= 88 and okb >= 30)
        me = [r["max_err"] for r in R]; walls = [r["wall_s"] for r in R]
        res["candidates"][c] = {"definition": S.CANDIDATES[c], "n_run": len(R), "complete": complete, "over_budget": aborted.get(c), "ok": ok, "ok_dark": okd, "ok_bright": okb, "loss_ok": sum(r["loss_ok"] for r in R), "err_ok": sum(r["err_ok"] for r in R),
                                "ok_by_decile": {str(d): sum(r["ok"] for r in R if r["decile"] == d) for d in (0, 1, 2, 7, 8, 9)}, "nan_fallbacks": sum(r["nan_fallback"] for r in R),
                                "guard": {"exemplars_with_clamp": int(sum(r["guard_clamp"] > 0 for r in R)), "exemplars_with_nonfinite": int(sum(r["guard_nonfinite"] > 0 for r in R)), "exemplars_with_any": int(sum((r["guard_clamp"] + r["guard_nonfinite"]) > 0 for r in R)), "clamp_total": int(sum(r["guard_clamp"] for r in R)), "nonfinite_total": int(sum(r["guard_nonfinite"] for r in R)), "evals_mean": float(np.mean([r["guard_evals"] for r in R])) if R else None},
                                "worst_knob_drift": {"median": q(me, .5), "q75": q(me, .75), "q90": q(me, .9), "max": max(me) if me else None, "n_gt_0.002": int(sum(x > 0.002 for x in me)), "n_gt_0.01": int(sum(x > 0.01 for x in me)), "violating_knob_counts": {k: int(sum(1 for r in R if not r["err_ok"] and r["max_err_knob"] == k)) for k in K8}},
                                "per_knob_mean_drift": {k: float(np.mean([r[f"err_{k}"] for r in R])) for k in K8} if R else None, "loss_excess": {"median": q([r["loss_excess"] for r in R], .5), "max": max(r["loss_excess"] for r in R) if R else None},
                                "wall_s": {"mean": float(np.mean(walls)) if walls else None, "median": q(walls, .5), "max": max(walls) if walls else None, "total": float(np.sum(walls)) if walls else None},
                                "decision": "over_budget" if aborted.get(c) else ("ADMITTED" if admitted else "NOT ADMITTED")}
    cd = res["candidates"]
    pred = {"Lp_admitted": cd["Lp"]["decision"] == "ADMITTED", "SC_admitted": cd["SC"]["decision"] == "ADMITTED", "CFL_admitted": cd["CFL"]["decision"] == "ADMITTED", "Lp_guard_active_on_ge_5_exemplars": cd["Lp"]["guard"]["exemplars_with_any"] >= 5,
            "SC_wall_le_20s": bool(cd["SC"]["wall_s"]["mean"] is not None and cd["SC"]["wall_s"]["mean"] <= 20), "CFL_wall_le_12s": bool(cd["CFL"]["wall_s"]["mean"] is not None and cd["CFL"]["wall_s"]["mean"] <= 12)}
    res["predictions"] = pred; res["admitted"] = [c for c in CANDS if cd[c]["decision"] == "ADMITTED"]
    S.dump("s1_admission.json", res); S.write_csv("s1_admission.csv", [{k: v for k, v in r.items() if k not in ("u_final", "u_true", "lbfgs_blocks", "u_after_stage1")} for r in rows])
    S.set_stage(STAGE, status="done", end=S.now(), admitted=res["admitted"], summary={c: {k: cd[c][k] for k in ("ok", "ok_dark", "ok_bright", "decision", "nan_fallbacks")} | {"wall_mean_s": cd[c]["wall_s"]["mean"], "guard": cd[c]["guard"]} for c in CANDS}, predictions=pred)
    txt = "; ".join("%s ok %d/%d (dark %d/90, bright %d/30; loss ok %d, err ok %d; drift median %.5f q90 %.5f max %.4f; guard clamp on %d exemplars (%d evals), non-finite on %d (%d); NaN %d; wall mean %.1f s) -> **%s**" % (c, r_["ok"], r_["n_run"], r_["ok_dark"], r_["ok_bright"], r_["loss_ok"], r_["err_ok"], r_["worst_knob_drift"]["median"] or 0, r_["worst_knob_drift"]["q90"] or 0, r_["worst_knob_drift"]["max"] or 0, r_["guard"]["exemplars_with_clamp"], r_["guard"]["clamp_total"], r_["guard"]["exemplars_with_nonfinite"], r_["guard"]["nonfinite_total"], r_["nan_fallbacks"], r_["wall_s"]["mean"] or 0, r_["decision"]) for c, r_ in cd.items())
    S.decision("**S1 admission gate (120; criterion loss <= floor + 1e-6 and every knob <= 0.002; ADMITTED iff >= 118/120 with >= 88/90 dark and 30/30 bright).** " + txt + ". Predictions verbatim: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in pred.items()) + ". Admitted: %s." % (res["admitted"] or "none"))
    if not res["admitted"]:
        S.set_session(session_state="STOPPED_S1_no_candidate_admitted", stop_finding="no candidate admitted at the S1 gate"); S.decision("**HARD STOP at S1:** no candidate admitted; drift tables written to s1_admission.json/.csv.")
    print(json.dumps({c: {k: v for k, v in r_.items() if k not in ("definition", "per_knob_mean_drift")} for c, r_ in cd.items()} | {"predictions": pred, "admitted": res["admitted"]}, indent=1)); return res


if __name__ == "__main__":
    {"run": run, "rule": rule}[sys.argv[1]]()
