# Data loading and bookkeeping shared by the solver scripts.

import csv, json, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ml", "v1_1"))
import v11_common as V                       # noqa: E402
import v12_platform as PL                    # noqa: E402
PL.patch_v11_common(V)
from v11_common import C, P, E, M, K8, POST, dev, N_ADAM, N_LBFGS, norm, denorm, theta7, clamp_, err, sres, run, dz_loss, dz_pix, l1_loss, H_HALF, DZ_DELTA  # noqa: E402,F401

SEQ = os.path.join(HERE, "sequence_20260912")
SEQ11 = V.SEQ
RUN11 = os.path.join(REPO, "ml", "v1_1", "runs", "run1_20260911")
BLEND_TEST = os.path.join(V.MANIFESTS, "out_v1_1", "blend")
BLEND_VAL = V.BLEND_VAL
EDGES = V.EDGES
THR = C.THRESHOLDS
TARGET_KNOBS = ["value_remap", "saturation_vs_luminance", "warmth"]

for _n in ("progress", "decision", "dump", "write_csv", "set_stage", "set_session"):
    setattr(V, _n, None)

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def state():
    return json.load(open(os.path.join(SEQ, "sequence_state.json")))


def _save_state(st):
    st["updated"] = now(); json.dump(st, open(os.path.join(SEQ, "sequence_state.json"), "w"), indent=1, default=str)


def set_stage(name, **kw):
    st = state(); st["stages"][name].update(kw); _save_state(st)


def set_session(**kw):
    st = state(); st.update(kw); _save_state(st)


def stage_status(name):
    return state()["stages"][name].get("status")


def progress(text):
    with open(os.path.join(SEQ, "progress.md"), "a", encoding="utf-8") as f:
        f.write(f"\n- {now()} {text}\n")
    print(f"[{now()}] {text}", flush=True)


def decision(text):
    with open(os.path.join(SEQ, "decision_log.md"), "a", encoding="utf-8") as f:
        f.write(f"- {now()} {text}\n")


def dump(name, obj):
    json.dump(obj, open(os.path.join(SEQ, name), "w"), indent=1, default=float)


def load(name):
    return json.load(open(os.path.join(SEQ, name)))


def write_csv(name, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(os.path.join(SEQ, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def dev300():
    plan = V.load_s9_plan(); th = {t["job_id"]: t["theta"] for t in json.load(open(os.path.join(SEQ11, "s2_thetas.json")))}
    per = {r["job_id"]: r for r in csv.DictReader(open(os.path.join(SEQ11, "s2_per_exemplar.csv")))}
    for e in plan:
        e["theta_v3"] = th[e["job_id"]]["v3"]; e["theta_v2"] = th[e["job_id"]]["v2"]; e["s2"] = per[e["job_id"]]
        e["mean_luma"] = None
    return plan


def freshA300():
    plan = json.load(open(os.path.join(SEQ11, "s3_fresh_plan.json"))); th = {t["job_id"]: t["theta"] for t in json.load(open(os.path.join(SEQ11, "s3_thetas.json")))}
    per = {r["job_id"]: r for r in csv.DictReader(open(os.path.join(SEQ11, "s3_per_exemplar.csv")))}
    for e in plan:
        e["theta_v3"] = th[e["job_id"]]["v3"]; e["s3"] = per[e["job_id"]]
    return plan


def val_bases():
    return V.Bases(V.load_configs(os.path.join(V.SEQ1, "s3_configs.json"), os.path.join(SEQ11, "s3_configs_new.json")), BLEND_VAL)


def add_luma(plan):
    tgt = V.targets()
    for e in plan:
        e["mean_luma"] = float(tgt["mean_luma"][e["row"]])
    return plan


def loss_true_dz(A0, D, tt, tgt):
    with torch.no_grad():
        return dz_loss(P.grade(A0 + float(tt["ambient_fill"]) * D, V.theta7_true(tt)), tgt).item()


def u_true_of(tt):
    return np.array([tt["split_hue_axis"] % 1.0 if k == "split_hue_axis" else float(norm(k, tt[k])) for k in K8])


def closure_for(A0, D, tgt):
    return lambda u: dz_loss(P.grade(A0 + u[7] * D, theta7(u[:7])), tgt)


def judged_mae(plan, thetas, sel=lambda e: True):
    ex = [{"job_id": e["job_id"], "row": e["row"], "decile": e["decile"], "bands_hat": e["bands_hat"]} for e in plan if sel(e)]
    return V.mae_table(ex, thetas)


def mae_by_decile(plan, thetas):
    out = {"all": judged_mae(plan, thetas), "deciles_0_2": judged_mae(plan, thetas, lambda e: e["decile"] <= 2)}
    for d in range(10):
        out[str(d)] = judged_mae(plan, thetas, lambda e, d=d: e["decile"] == d)
    return out


def pct_fall(new, old):
    return V.pct_fall(new, old)

import hashlib as _hashlib
_EXE = PL.HARNESS_EXE
_EXE_SHA = None


def exe_sha():
    global _EXE_SHA
    if _EXE_SHA is None:
        _EXE_SHA = _hashlib.sha256(open(_EXE, "rb").read()).hexdigest()
    return _EXE_SHA


def check_sidecar_v12(path_json):
    _, e = V.check_sidecar(path_json)
    R = V.DEVICE_RECORD; reasons = []
    if e.get("pathtracer_source_fnv1a64") != R["pathtracer_source_fnv1a64"]: reasons.append("fnv %s != %s" % (e.get("pathtracer_source_fnv1a64"), R["pathtracer_source_fnv1a64"]))
    if exe_sha() != R["harness_exe_sha256"]: reasons.append("exe sha %s != device record" % exe_sha()[:16])
    if not str(e.get("gl_version", "")).endswith(R["driver"]): reasons.append("driver: gl_version %r" % e.get("gl_version"))
    if e.get("gl_renderer") != R["expected_gl_renderer"]: reasons.append("gl_renderer %r" % e.get("gl_renderer"))
    if e.get("git_dirty") is not False: reasons.append("git_dirty %r" % e.get("git_dirty"))
    return (not reasons), e, reasons
