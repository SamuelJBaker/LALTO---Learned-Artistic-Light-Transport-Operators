# Continuation solver: clamp-in-forward guard and the join-width schedule.

import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s13
from s13 import W, V, C, P, K8, POST, dev, theta7, clamp_, H_HALF, N_ELEM, CRIT_LOSS_TOL, CRIT_ERR, lbfgs_blocks, new_u, box4, errs, criterion, nan_fallback, gate_set, half_way_u, closure_sum_for, mean_loss  # noqa: F401

W.SEQ = os.path.join(W.HERE, "sequence_20260914")
SEQ = W.SEQ; SEQ13 = os.path.join(W.HERE, "sequence_20260913"); SEQ12 = os.path.join(W.HERE, "sequence_20260912")
now, state, set_stage, set_session, stage_status, progress, decision, dump, load, write_csv = W.now, W.state, W.set_stage, W.set_session, W.stage_status, W.progress, W.decision, W.dump, W.load, W.write_csv
THR = C.THRESHOLDS; TARGET_KNOBS = W.TARGET_KNOBS
GUARD_BIG = 1e6
DELTAS_SC = (16.0, 4.0, 0.1)


# A wide join smooths the loss for the early phases. The dead zone itself never widens,
# and the last phase runs at the width of the reported loss.
def dz_pix_delta(d, delta_h):
    delta = delta_h * H_HALF; a = torch.abs(d); x = torch.clamp(a - H_HALF, min=0.0); quad = x * x / delta
    return torch.where(a >= H_HALF + delta, a - H_HALF, torch.where(a <= H_HALF, torch.zeros_like(a), quad))


# The line search may propose points outside the box. Clamping inside the forward pass
# keeps the loss defined there, with zero gradient, so the search backs off.
def u_eff(u):
    parts = []
    for i, k in enumerate(K8):
        parts.append((u[i] - torch.floor(u[i])) if k == "split_hue_axis" else torch.clamp(u[i], 0.0, 1.0))
    return torch.stack(parts)


class Guard:
    def __init__(self, f):
        self.f = f; self.n_eval = 0; self.n_clamp = 0; self.n_nonfinite = 0

    def __call__(self, u):
        self.n_eval += 1
        with torch.no_grad():
            outside = bool(((u[:7][[i for i, k in enumerate(POST) if k != "split_hue_axis"]] < 0.0) | (u[:7][[i for i, k in enumerate(POST) if k != "split_hue_axis"]] > 1.0)).any() or u[7] < 0.0 or u[7] > 1.0)
        if outside: self.n_clamp += 1
        l = self.f(u_eff(u))
        if not torch.isfinite(l):
            self.n_nonfinite += 1; l = torch.where(torch.isfinite(l), l, torch.full_like(l, GUARD_BIG))
        return l

    def counts(self):
        return {"guard_evals": self.n_eval, "guard_clamp": self.n_clamp, "guard_nonfinite": self.n_nonfinite}


def raw_dz(A0, D, tgt, delta_h=0.1):
    return lambda u: dz_pix_delta(P.grade(A0 + u[7] * D, theta7(u[:7])) - tgt, delta_h).sum()


def raw_l1_box4(A0, D, tgt):
    t4 = box4(tgt); return lambda u: (box4(P.grade(A0 + u[7] * D, theta7(u[:7]))) - t4).abs().sum()


CANDIDATES = {
    "Lp": "L' = L-BFGS 300 (blocks of 50, tol 0/0, strong Wolfe, history 20, re-clamp between blocks) on the frozen dz (delta 0.1h) with the clamp-in-forward guard",
    "SC": "smoothing continuation on the full 800^2 dz objective, join width delta = 16h (L-BFGS 100) -> 4h (L-BFGS 100) -> 0.1h frozen (L-BFGS 300); dead zone +-h fixed; guard on every phase",
    "CFL": "coarse-to-fine: 200^2 (BOX x4 on target and port output) plain L1 in sum units, L-BFGS 100; then 800^2 frozen dz, L-BFGS 300; guard on both stages",
}


def run_candidate(name, A0, D, tgt, u0, trace=None):
    u = new_u(u0); info = {"lbfgs": [], "guard": {"guard_evals": 0, "guard_clamp": 0, "guard_nonfinite": 0}}
    def phase(raw, n):
        g = Guard(raw); info["lbfgs"].append(lbfgs_blocks(g, u, n, trace))
        for k, v in g.counts().items(): info["guard"][k] += v
    if name == "Lp":
        phase(raw_dz(A0, D, tgt, 0.1), 300)
    elif name == "SC":
        phase(raw_dz(A0, D, tgt, DELTAS_SC[0]), 100); phase(raw_dz(A0, D, tgt, DELTAS_SC[1]), 100); phase(raw_dz(A0, D, tgt, DELTAS_SC[2]), 300)
    elif name == "CFL":
        phase(raw_l1_box4(A0, D, tgt), 100); info["u_after_stage1"] = u.detach().cpu().numpy().tolist(); phase(raw_dz(A0, D, tgt, 0.1), 300)
    else:
        raise ValueError(name)
    uf = u.detach().cpu().numpy()
    with torch.no_grad():
        l = raw_dz(A0, D, tgt, 0.1)(torch.tensor(uf, dtype=torch.float32, device=dev)).item() / N_ELEM
    return uf, l, info
