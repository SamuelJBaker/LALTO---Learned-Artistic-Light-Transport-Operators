# Restart stage: residual-count trigger, grid seeds, lowest final loss wins.

import json, os, sys, time, math, csv
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s14 as S
from s14 import W, V, C, P, K8, POST, dev, theta7, clamp_, H_HALF, N_ELEM, Guard, raw_dz, DELTAS_SC, lbfgs_blocks, new_u, errs, criterion, nan_fallback, gate_set
SEQ = os.path.join(HERE, "sequence_20260914"); FRESHC = os.path.join(HERE, "freshC")
# 0.55 LSB is h + delta: residuals from rounding mismatch stay inside the join.
LSB = 1.0 / 255.0; EDGE_LSB = 0.55; K_RESTART = 3; GRID_N = 33; MIN_SEP = 3
TREC = os.path.join(SEQ, "a7_trigger_record.json")
# Restarts run only when the count of pixel-channels past the join exceeds the largest
# count seen at the true vector on the gate set. No true vector is needed at inference.
S_TRIGGER = json.load(open(TREC))["s_trigger"] if os.path.exists(TREC) else None
_s7f = json.load(open(os.path.join(SEQ, "s7f_width_diagnostic.json")))["grid_value_remap_d0"]["summary"]["sublevel"]["0.05"]
PHI_DEG = float(_s7f["median_angle_deg"]); ASPECT = float(_s7f["median_elongation"])
IVR, ISC = K8.index("value_remap"), K8.index("shadow_crush")
torch.manual_seed(20260913)

def stat_s(A0, D, tgt, u):
    with torch.no_grad():
        d = (P.grade(A0 + float(u[7]) * D, theta7(torch.tensor(np.asarray(u, dtype=np.float32), device=dev)[:7])) - tgt).abs() * 255.0
        return int((d > EDGE_LSB).sum())

def mean_loss(A0, D, tgt, u):
    with torch.no_grad():
        return raw_dz(A0, D, tgt, 0.1)(torch.tensor(np.asarray(u, dtype=np.float32), device=dev)).item() / N_ELEM

def grid_losses(A0, D, tgt, u_hat):
    g = np.linspace(0.0, 1.0, GRID_N); L = np.zeros((GRID_N, GRID_N)); base = torch.tensor(np.asarray(u_hat, dtype=np.float32), device=dev)
    f = raw_dz(A0, D, tgt, 0.1)
    with torch.no_grad():
        for i, a in enumerate(g):
            for j, b in enumerate(g):
                u = base.clone(); u[IVR] = a; u[ISC] = b; L[i, j] = f(u).item() / N_ELEM
    return g, L

# Seeds are kept apart on the grid so the restarts start in distinct parts of the valley.
def pick_seeds(L, k=K_RESTART, sep=MIN_SEP):
    order = np.argsort(L, axis=None); chosen = []
    for flat in order:
        i, j = divmod(int(flat), L.shape[1])
        if all(math.hypot(i - a, j - b) >= sep for a, b in chosen): chosen.append((i, j))
        if len(chosen) == k: break
    return chosen

def run_sc(A0, D, tgt, u0):
    uf, l, info = S.run_candidate("SC", A0, D, tgt, u0); uf, l, fb = nan_fallback(uf, l, u0); return uf, l, {"guard": info["guard"], "nan_fallback": fb}

class ValleyMap:
    def __init__(self, c_vr, c_sc, phi_deg=PHI_DEG, aspect=ASPECT):
        ph = math.radians(phi_deg); R = np.array([[math.cos(ph), -math.sin(ph)], [math.sin(ph), math.cos(ph)]]); A = R @ np.diag([aspect, 1.0])
        self.A = torch.tensor(A, dtype=torch.float32, device=dev); self.Ainv = torch.tensor(np.linalg.inv(A), dtype=torch.float32, device=dev); self.c = torch.tensor([c_vr, c_sc], dtype=torch.float32, device=dev)
        self.A_np, self.Ainv_np, self.c_np = A, np.linalg.inv(A), np.array([c_vr, c_sc])
    def u_of(self, z):
        vs = self.c + self.A @ torch.stack([z[IVR], z[ISC]]); parts = [z[i] for i in range(8)]; parts[IVR] = vs[0]; parts[ISC] = vs[1]; return torch.stack(parts)
    def z_of_np(self, u):
        u = np.asarray(u, dtype=np.float64); z = u.copy(); zz = self.Ainv_np @ (u[[IVR, ISC]] - self.c_np); z[IVR] = zz[0]; z[ISC] = zz[1]; return z
    def u_of_np(self, z):
        z = np.asarray(z, dtype=np.float64); u = z.copy(); uu = self.c_np + self.A_np @ z[[IVR, ISC]]; u[IVR] = uu[0]; u[ISC] = uu[1]; return u

def clamp_u_np(u):
    u = np.asarray(u, dtype=np.float64).copy()
    for i, k in enumerate(K8): u[i] = (u[i] % 1.0) if k == "split_hue_axis" else float(np.clip(u[i], 0.0, 1.0))
    return u

def lbfgs_blocks_z(fn, z, M, max_iter):
    info = []
    for b in range(0, max_iter, S.s13.BLOCK):
        m = min(S.s13.BLOCK, max_iter - b)
        lb = torch.optim.LBFGS([z], lr=1.0, max_iter=m, max_eval=None, tolerance_grad=0.0, tolerance_change=0.0, history_size=S.s13.HISTORY, line_search_fn="strong_wolfe")
        def closure():
            lb.zero_grad(); l = fn(z); l.backward(); return l
        lb.step(closure)
        with torch.no_grad():
            zc = M.z_of_np(clamp_u_np(M.u_of_np(z.detach().cpu().numpy()))); z.copy_(torch.tensor(zc, dtype=torch.float32, device=dev))
        st = lb.state_dict()["state"][0]; info.append((int(st.get("n_iter", -1)), int(st.get("func_evals", -1))))
    return info

def run_sc_B(A0, D, tgt, u0, M):
    z = torch.tensor(M.z_of_np(u0), dtype=torch.float32, device=dev, requires_grad=True); info = {"lbfgs": [], "guard": {"guard_evals": 0, "guard_clamp": 0, "guard_nonfinite": 0}}
    for delta_h, n in zip(DELTAS_SC, (100, 100, 300)):
        g = Guard(raw_dz(A0, D, tgt, delta_h)); fz = lambda zz, g=g: g(M.u_of(zz))
        info["lbfgs"].append(lbfgs_blocks_z(fz, z, M, n))
        for k, v in g.counts().items(): info["guard"][k] += v
    uf = clamp_u_np(M.u_of_np(z.detach().cpu().numpy())).astype(np.float32); l = mean_loss(A0, D, tgt, uf); uf, l, fb = nan_fallback(uf, l, u0)
    return uf, l, {"guard": info["guard"], "nan_fallback": fb}

def candidate(name, A0, D, tgt, u0, trigger=True):
    t0 = time.time(); rec = {"candidate": name}
    if name in ("SC", "A"):
        u, l, inf = run_sc(A0, D, tgt, u0)
    else:
        M = ValleyMap(float(u0[IVR]), float(u0[ISC])); u, l, inf = run_sc_B(A0, D, tgt, u0, M)
    rec.update({"u0": [float(x) for x in u0], "u_start": [float(x) for x in u], "loss_start": l, "info_start": inf, "t_start_s": time.time() - t0})
    s = stat_s(A0, D, tgt, u); rec["s_start"] = s; rec["triggered"] = bool(trigger and S_TRIGGER is not None and s > S_TRIGGER)
    best_u, best_l, best_from = u, l, "start"; rec["restarts"] = []
    if name in ("A", "AB") and rec["triggered"]:
        tg = time.time(); g, L = grid_losses(A0, D, tgt, u0); rec["t_grid_s"] = time.time() - tg; seeds = pick_seeds(L)
        rec["grid_min"] = float(L.min()); rec["grid_argmin"] = [float(g[np.unravel_index(L.argmin(), L.shape)[0]]), float(g[np.unravel_index(L.argmin(), L.shape)[1]])]
        for (i, j) in seeds:
            us = np.array(u0, dtype=np.float64).copy(); us[IVR] = g[i]; us[ISC] = g[j]; tr = time.time()
            if name == "A": ur, lr, infr = run_sc(A0, D, tgt, us)
            else: M = ValleyMap(float(us[IVR]), float(us[ISC])); ur, lr, infr = run_sc_B(A0, D, tgt, us, M)
            rec["restarts"].append({"seed_vr_sc": [float(g[i]), float(g[j])], "seed_grid_loss": float(L[i, j]), "u": [float(x) for x in ur], "loss": lr, "t_s": time.time() - tr, "nan_fallback": infr["nan_fallback"]})
            if lr < best_l: best_u, best_l, best_from = ur, lr, "restart_%d" % len(rec["restarts"])
    rec.update({"u": [float(x) for x in best_u], "loss": best_l, "from": best_from, "from_restart": best_from != "start", "s_final": stat_s(A0, D, tgt, best_u), "t_total_s": time.time() - t0})
    return rec

def dev_items():
    plan = W.dev300(); th = {t["job_id"]: t["theta"] for t in json.load(open(os.path.join(SEQ, "s2_thetas.json")))}
    return [{"job_id": e["job_id"], "decile": e["decile"], "bands": e["bands_hat"], "seed": e["seed"], "theta_true": e["theta_true"], "hue_identifiable": e.get("hue_identifiable", True),
             "u0": V.u0_from_theta(th[e["job_id"]]["CNN"]), "u_sc_recorded": V.u0_from_theta(th[e["job_id"]]["SC"]), "loss_sc_recorded": None} for e in plan]

def freshC_items():
    plan = json.load(open(os.path.join(FRESHC, "manifest.json")))
    return [{"job_id": e["job_id"], "decile": e["decile"], "bands": e["bands_hat"], "seed": e["seed"], "theta_true": e["theta_true"], "hue_identifiable": e["hue_identifiable"], "u0": V.u0_from_theta(e["theta_hat"])} for e in plan]

def all_bases():
    import p5_freshC as P5
    return V.Bases(list(P5.existing_configs().values()), W.BLEND_VAL)

def run_set(tag, items, names, bases, trigger=True, start_from_truth=False):
    path = os.path.join(SEQ, "a7_%s.jsonl" % tag); done = {}
    if os.path.exists(path):
        for line in open(path): r = json.loads(line); done.setdefault(r["job_id"], {})[r["candidate"]] = r
    t0 = time.time(); n = 0
    with open(path, "a") as out:
        for it in items:
            A0, D = bases(float(it["bands"]), int(it["seed"])); tgt = V.target_png(it["job_id"]); lt = W.loss_true_dz(A0, D, it["theta_true"], tgt)
            u0 = W.u_true_of(it["theta_true"]) if start_from_truth else it["u0"]
            for name in names:
                if name in done.get(it["job_id"], {}): continue
                rec = candidate(name, A0, D, tgt, u0, trigger=trigger); rec.update({"job_id": it["job_id"], "decile": it["decile"], "loss_true": lt, "err": errs(rec["u"], it["theta_true"]), "err_start": errs(rec["u_start"], it["theta_true"]),
                                                                                "ratio_loss_over_true": rec["loss"] / lt if lt > 0 else None, "ratio_start_over_true": rec["loss_start"] / lt if lt > 0 else None})
                if start_from_truth: rec["held"] = criterion(rec["loss"], rec["err"], lt); rec["s_at_truth"] = rec["s_start"]
                out.write(json.dumps(rec) + "\n"); out.flush(); done.setdefault(it["job_id"], {})[name] = rec; n += 1
                print("%s %s %s d%d loss %.3e s %d trig %s from %s %.1fs" % (tag, it["job_id"], name, it["decile"], rec["loss"], rec["s_start"], rec["triggered"], rec["from"], rec["t_total_s"]), flush=True)
    return done

if __name__ == "__main__":
    print("S_TRIGGER", S_TRIGGER, "phi", PHI_DEG, "aspect", ASPECT)
