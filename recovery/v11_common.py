# Dead-zone loss, blend bases and helpers shared by the inversion scripts.

import ast, csv, hashlib, json, os, sys, time, types
import numpy as np, torch
from PIL import Image

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REPO = os.path.normpath(os.path.join(REPO, ".."))
V1 = os.path.join(REPO, "ml", "v1")
sys.path.insert(0, V1)
import common as C, exr_reader as E, postaccum_torch as P, metrics as M  # noqa: E402

H = r"C:\path\to\HarnessApp"
MANIFESTS = os.path.join(H, "manifests")
CORPUS = os.path.join(MANIFESTS, "out_m5_corpus")
BLEND_VAL = os.path.join(MANIFESTS, "out_v1_1", "blend_val")
SEQ = os.path.join(REPO, "ml", "v1_1", "sequence_20260911")
SEQ0 = os.path.join(REPO, "ml", "sequence_20260910")
SEQ1 = os.path.join(REPO, "ml", "sequence_20260911")
RJ_PATH = os.path.join(V1, "refine_joint.py")
TWIN = os.path.join(MANIFESTS, "out_v1", "checkpoints", "twin_best.pt")
TWIN_SHA = "eb14f0b143cbfd908d54da739b2482ce676b67257b045d655439d3537b579b68"
DEVICE_RECORD = json.load(open(os.path.join(V1, "device_record.json")))
EDGES = [16.0, 38.3, 64.5, 92.0, 128.9, 156.6, 172.4, 182.1, 191.0, 202.0, 227.2]

_KEEP_NAMES = {"POST", "K8", "dev", "N_ADAM", "N_LBFGS"}


def load_refine_joint_defs():
    src = open(RJ_PATH, encoding="utf-8").read()
    tree = ast.parse(src, RJ_PATH)
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            keep.append(n)
        elif isinstance(n, ast.Assign):
            names = [t for tgt in n.targets for t in (tgt.elts if isinstance(tgt, ast.Tuple) else [tgt])]
            if all(isinstance(t, ast.Name) and t.id in _KEEP_NAMES for t in names):
                keep.append(n)
    mod = types.ModuleType("refine_joint_defs"); mod.__file__ = RJ_PATH
    exec(compile(ast.Module(body=keep, type_ignores=[]), RJ_PATH, "exec"), mod.__dict__)
    mod.SOURCE_SHA256 = hashlib.sha256(src.encode("utf-8")).hexdigest()
    mod.KEPT = [n.name if isinstance(n, ast.FunctionDef) else ast.unparse(n.targets[0]) for n in keep if not isinstance(n, (ast.Import, ast.ImportFrom))]
    return mod


RJ = load_refine_joint_defs()
POST, K8, dev, N_ADAM, N_LBFGS = RJ.POST, RJ.K8, RJ.dev, RJ.N_ADAM, RJ.N_LBFGS
norm, denorm, theta7, clamp_, err, sres, run = RJ.norm, RJ.denorm, RJ.theta7, RJ.clamp_, RJ.err, RJ.sres, RJ.run
assert POST == ["value_remap", "shadow_crush", "saturation_vs_luminance", "warmth", "split_hue_axis", "split_shadow_strength", "split_highlight_strength"]
assert (N_ADAM, N_LBFGS, dev) == (200, 50, "cuda")

# The target is an 8-bit image, so a prediction within half a quantization step of it is
# as consistent with the data as an exact match; the loss is flat on that interval. The
# quadratic join is narrow against h: it makes the loss C1 without widening the dead zone.
H_HALF = 0.5 / 255.0
DZ_DELTA = 0.1 * H_HALF


def dz_pix(d):
    a = torch.abs(d)
    x = torch.clamp(a - H_HALF, min=0.0)
    quad = x * x / DZ_DELTA
    return torch.where(a >= H_HALF + DZ_DELTA, a - H_HALF, torch.where(a <= H_HALF, torch.zeros_like(a), quad))


def dz_loss(pred, tgt):
    return dz_pix(pred - tgt).mean()


def l1_loss(pred, tgt):
    return (pred - tgt).abs().mean()


LOSS_FORMULA = ("d = port(theta) - target/255 per pixel and channel; h = 0.5/255; delta = 0.1*h; "
                "dz(d) = 0 for |d| <= h; dz(d) = (|d|-h)^2/delta for h < |d| < h + delta; dz(d) = |d| - h for |d| >= h + delta; "
                "loss = mean over all pixels and channels of dz(d)")

def target_png(job_id, device=dev):
    a = np.asarray(Image.open(os.path.join(CORPUS, job_id + ".png")).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).to(device)


def target_u8(job_id):
    return np.asarray(Image.open(os.path.join(CORPUS, job_id + ".png")).convert("RGB"), dtype=np.uint8)


# Ambient fill is additive in the integrand, so A(f) = A0 + f * (A1 - A0) from two traces
# at fill 0 and fill 1 with the same bands and seed.
class Bases:

    def __init__(self, configs, trace_dir=BLEND_VAL):
        self.cfg = {(float(c["bands"]), int(c["seed"])): c for c in configs}
        self.dir = trace_dir; self.cache = {}

    def __call__(self, bands, seed):
        key = (float(bands), int(seed))
        if key not in self.cache:
            c = self.cfg[key]
            A0 = torch.from_numpy(E.read_accum_rgb(os.path.join(self.dir, c["trace_f0"] + "_accum.exr"))).to(dev)
            A1 = torch.from_numpy(E.read_accum_rgb(os.path.join(self.dir, c["trace_f1"] + "_accum.exr"))).to(dev)
            if len(self.cache) >= 6:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = (A0, A1 - A0)
        return self.cache[key]


def load_configs(*files):
    out = []
    for f in files:
        if os.path.exists(f):
            out += json.load(open(f))
    return out


def check_sidecar(path_json):
    e = json.load(open(path_json))["environment"]
    ok = (e["git_dirty"] is False and e["gl_renderer"] == DEVICE_RECORD["expected_gl_renderer"]
          and e["gl_version"].endswith(DEVICE_RECORD["driver"]) and e["git_commit"] == DEVICE_RECORD["lib_git_commit"]
          and e["pathtracer_source_fnv1a64"] == DEVICE_RECORD["pathtracer_source_fnv1a64"])
    return ok, e

def u0_from_theta(th):
    return [th["split_hue_axis"] % 1.0 if k == "split_hue_axis" else float(np.clip(norm(k, th[k]), 0, 1)) for k in K8]


def theta_of_u(u):
    d = {k: (float(u[i]) % 1.0 if k == "split_hue_axis" else float(denorm(k, u[i]))) for i, k in enumerate(POST)}
    d["ambient_fill"] = float(u[7]) if len(u) > 7 else None
    return d


def theta7_true(tt, device=dev):
    return {k: torch.tensor(float(tt[k]), dtype=torch.float32, device=device) for k in POST}


def refine(loss_kind, A0, D, tgt, u0):
    lf = l1_loss if loss_kind == "l1" else dz_loss
    u, final = run(lambda u: lf(P.grade(A0 + u[7] * D, theta7(u[:7])), tgt), u0, 8)
    return u, final

_TGT = None


def targets():
    global _TGT
    if _TGT is None:
        _TGT = dict(np.load(os.path.join(C.CACHE_DIR, "targets.npz")))
    return _TGT


def pred_arrays(exemplars, thetas):
    tgt = targets(); order = np.argsort([e["row"] for e in exemplars])
    p7 = np.zeros((len(exemplars), 7)); ph = np.zeros(len(exemplars)); pb = np.zeros(len(exemplars), dtype=np.int64)
    sel = np.zeros(len(tgt["y7"]), dtype=bool)
    for n, i in enumerate(order):
        e = exemplars[i]; th = thetas[e["job_id"]]
        p7[n] = [np.clip(C.norm_knob(k, th[k]), 0, 1) for k in C.CONT7]
        ph[n] = th["split_hue_axis"] % 1.0
        pb[n] = C.bands_value_to_class_idx(e["bands_hat"])
        sel[e["row"]] = True
    assert sel.sum() == len(exemplars)
    return p7, ph, pb, sel


def mae_table(exemplars, thetas):
    p7, ph, pb, sel = pred_arrays(exemplars, thetas)
    t = M.per_knob_table(p7, ph, pb, targets(), sel)
    return {k: t["per_knob"][k] for k in C.CONT8} | {"bands": t["bands"], "aggregate": t["aggregate"], "n": t["n"]}


def mae_tables_by_subset(exemplars, thetas_by_variant):
    subsets = {"all": lambda e: True, "deciles_0_1": lambda e: e["decile"] in (0, 1), "deciles_5_9": lambda e: e["decile"] >= 5}
    out = {}
    for name, f in subsets.items():
        ex = [e for e in exemplars if f(e)]
        out[name] = {v: mae_table(ex, th) for v, th in thetas_by_variant.items()}
    out["by_decile"] = {}
    for d in range(10):
        ex = [e for e in exemplars if e["decile"] == d]
        out["by_decile"][str(d)] = {v: mae_table(ex, th) for v, th in thetas_by_variant.items()}
    return out


def judged(tbl, v, k):
    return tbl[v][k]["judged"]


def residual_stats(rows, prefix):
    R = {k: np.array([r[f"res_{prefix}_{k}"] for r in rows]) for k in ("shadow_crush", "ambient_fill", "value_remap")}
    cor = lambda a, b: float(np.corrcoef(R[a], R[b])[0, 1])
    Mx = np.stack([R["ambient_fill"], R["value_remap"], R["shadow_crush"]], 1); Mx = Mx - Mx.mean(0)
    w, V = np.linalg.eigh(np.cov(Mx.T)); o = np.argsort(w)[::-1]
    pc1 = V[:, o[0]]
    if pc1[1] < 0: pc1 = -pc1
    return {"corr": {"crush_fill": cor("shadow_crush", "ambient_fill"), "remap_fill": cor("value_remap", "ambient_fill"), "remap_crush": cor("value_remap", "shadow_crush")},
            "pca": {"order": ["ambient_fill", "value_remap", "shadow_crush"], "eigenvalues": [float(x) for x in w[o]], "pc1_loading": [float(x) for x in pc1], "pc1_variance_fraction": float(w[o[0]] / w.sum())}}


def pct_fall(new, old):
    return None if (new is None or old in (None, 0)) else 100.0 * (old - new) / old

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def state():
    return json.load(open(os.path.join(SEQ, "sequence_state.json")))


def set_stage(name, **kw):
    st = state(); st["stages"][name].update(kw); st["updated"] = now()
    json.dump(st, open(os.path.join(SEQ, "sequence_state.json"), "w"), indent=1, default=str)


def set_session(**kw):
    st = state(); st.update(kw); st["updated"] = now()
    json.dump(st, open(os.path.join(SEQ, "sequence_state.json"), "w"), indent=1, default=str)


def progress(text):
    with open(os.path.join(SEQ, "progress.md"), "a", encoding="utf-8") as f:
        f.write(f"\n- {now()} {text}\n")


def decision(text):
    with open(os.path.join(SEQ, "decision_log.md"), "a", encoding="utf-8") as f:
        f.write(f"- {now()} {text}\n")


def dump(name, obj):
    json.dump(obj, open(os.path.join(SEQ, name), "w"), indent=1, default=float)


def write_csv(name, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(os.path.join(SEQ, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def load_s9_plan():
    return json.load(open(os.path.join(SEQ0, "s9c_plan.json")))


def load_s3_per_exemplar():
    return {r["job_id"]: r for r in csv.DictReader(open(os.path.join(SEQ1, "s3_per_exemplar.csv")))}


def load_s3_thetas():
    return {e["job_id"]: e["theta"] for e in json.load(open(os.path.join(SEQ1, "s3_thetas.json")))}


def decile_of(luma):
    if luma < EDGES[0] or luma >= EDGES[-1]:
        return None
    return int(np.searchsorted(EDGES, luma, side="right") - 1)
