# L-BFGS block runner and the hold-at-truth criterion.

import math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_common as W
from v12_common import V, C, P, E, M, K8, POST, dev, norm, denorm, theta7, clamp_, err, sres, dz_loss, dz_pix, l1_loss, H_HALF, DZ_DELTA  # noqa: F401

W.SEQ = os.path.join(W.HERE, "sequence_20260913")
SEQ = W.SEQ; SEQ12 = os.path.join(W.HERE, "sequence_20260912")
now, state, set_stage, set_session, stage_status, progress, decision, dump, load, write_csv = W.now, W.state, W.set_stage, W.set_session, W.stage_status, W.progress, W.decision, W.dump, W.load, W.write_csv
THR = C.THRESHOLDS; TARGET_KNOBS = W.TARGET_KNOBS
N_ELEM = 800 * 800 * 3
CRIT_LOSS_TOL = 1e-6
CRIT_ERR = 0.002
HISTORY = 20; BLOCK = 50

# Summed, not averaged: L-BFGS tolerances and curvature tests then see usable magnitudes.
# The argmin is the same.
def closure_sum_for(A0, D, tgt):
    return lambda u: dz_pix(P.grade(A0 + u[7] * D, theta7(u[:7])) - tgt).sum()


def box4(x):
    H_, W_, C_ = x.shape
    return x.reshape(H_ // 4, 4, W_ // 4, 4, C_).mean(dim=(1, 3))


def closure_l1_box4_sum_for(A0, D, tgt):
    t4 = box4(tgt)
    return lambda u: (box4(P.grade(A0 + u[7] * D, theta7(u[:7]))) - t4).abs().sum()


def mean_loss(fn_sum, u):
    with torch.no_grad():
        return fn_sum(torch.tensor(np.asarray(u), dtype=torch.float32, device=dev)).item() / N_ELEM


def errs(u, tt):
    th = V.theta_of_u(u); return {k: V.err(k, th[k], tt[k]) for k in K8}


# Hold-at-truth: started at the true vector, a solver may neither raise the loss nor move
# any operator. One that walks away from the truth is not compared from a predicted start.
def criterion(loss_mean, e, loss_true):
    return bool(loss_mean <= loss_true + CRIT_LOSS_TOL and max(e.values()) <= CRIT_ERR)

def cosine_lrs(n, lr_max, lr_min):
    return [lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * k / (n - 1))) for k in range(n)]


def adam_cosine(fn, u, n, lr_max, lr_min, log=None):
    lrs = cosine_lrs(n, lr_max, lr_min); opt = torch.optim.Adam([u], lr=lrs[0])
    for k in range(n):
        for g in opt.param_groups: g["lr"] = lrs[k]
        opt.zero_grad(); l = fn(u); l.backward(); opt.step(); clamp_(u)
        if log is not None: log.append(float(l.item()))
    return u


def lbfgs_blocks(fn, u, max_iter, log=None):
    info = []
    for b in range(0, max_iter, BLOCK):
        m = min(BLOCK, max_iter - b)
        lb = torch.optim.LBFGS([u], lr=1.0, max_iter=m, max_eval=None, tolerance_grad=0.0, tolerance_change=0.0, history_size=HISTORY, line_search_fn="strong_wolfe")
        def closure():
            lb.zero_grad(); l = fn(u); l.backward()
            if log is not None: log.append(float(l.item()))
            return l
        lb.step(closure); clamp_(u)
        st = lb.state_dict()["state"][0]; info.append((int(st.get("n_iter", -1)), int(st.get("func_evals", -1))))
    return info


def new_u(u0):
    return torch.tensor(np.asarray(u0, dtype=np.float64), dtype=torch.float32, device=dev, requires_grad=True)

CANDIDATES = {
    "L": "L-BFGS only, max_iter 300 in blocks of 50 (re-clamp between blocks); tol_change 0, tol_grad 0, strong Wolfe, history 20; sum-scaled dz objective",
    "A": "Adam 300 steps, lr cosine 1e-3 -> 1e-5 (beta defaults), re-clamp every step; then L-BFGS 100 as in L; sum-scaled dz objective",
    "CF": "stage 1 at 200^2 (BOX x4 on target and port output), plain L1 (sum-scaled), Adam 200 lr cosine 3e-3 -> 3e-4; stage 2 at 800^2 dz (sum-scaled), Adam 100 lr cosine 3e-4 -> 1e-5; then L-BFGS 100 as in L",
}


def run_candidate(name, A0, D, tgt, u0, trace=None):
    fn = closure_sum_for(A0, D, tgt); u = new_u(u0); info = {}
    if name == "L":
        info["lbfgs"] = lbfgs_blocks(fn, u, 300, trace)
    elif name == "A":
        adam_cosine(fn, u, 300, 1e-3, 1e-5, trace); info["lbfgs"] = lbfgs_blocks(fn, u, 100, trace)
    elif name == "CF":
        f1 = closure_l1_box4_sum_for(A0, D, tgt)
        adam_cosine(f1, u, 200, 3e-3, 3e-4, None); info["u_after_stage1"] = u.detach().cpu().numpy().tolist()
        adam_cosine(fn, u, 100, 3e-4, 1e-5, trace); info["lbfgs"] = lbfgs_blocks(fn, u, 100, trace)
    else:
        raise ValueError(name)
    uf = u.detach().cpu().numpy(); l = mean_loss(fn, uf)
    return uf, l, info


def nan_fallback(u, l, u0):
    fb = bool(not np.isfinite(l) or not np.all(np.isfinite(u)))
    return (np.asarray(u0, dtype=np.float32), float("nan"), True) if fb else (u, l, False)

def gate_set():
    plan = W.dev300(); dark = [e for e in plan if e["decile"] <= 2]; assert len(dark) == 90
    bright = []
    for d in (7, 8, 9):
        bright += sorted([e for e in plan if e["decile"] == d], key=lambda e: e["job_id"])[:10]
    assert len(bright) == 30; return dark + bright


def half_way_u(u_true, u_cnn):
    u_h = np.array(u_true, dtype=np.float64).copy()
    for i, k in enumerate(K8):
        if k == "split_hue_axis": u_h[i] = (u_true[i] + 0.5 * V.sres(k, u_cnn[i], u_true[i])) % 1.0
        else: u_h[i] = float(np.clip(u_true[i] + 0.5 * (u_cnn[i] - u_true[i]), 0, 1))
    return u_h
