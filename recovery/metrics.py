import numpy as np

import common as C


def hue_angle_from_cs(cs):
    a = np.arctan2(cs[:, 1], cs[:, 0]) / (2 * np.pi)
    return np.mod(a, 1.0)


def per_knob_table(pred_y7, pred_hue_angle, pred_bands_idx, tgt, sel):
    y7 = tgt["y7"][sel]
    hue = tgt["hue_raw"][sel]
    bands = tgt["bands_idx"][sel]
    degen = tgt["degenerate"][sel]
    hue_id = tgt["hue_ident"][sel]

    p7 = pred_y7[sel] if pred_y7.shape[0] == tgt["y7"].shape[0] else pred_y7
    ph = pred_hue_angle[sel] if pred_hue_angle.shape[0] == tgt["y7"].shape[0] else pred_hue_angle
    pb = pred_bands_idx[sel] if pred_bands_idx.shape[0] == tgt["y7"].shape[0] else pred_bands_idx

    out = {"per_knob": {}, "n": int(sel.sum()), "n_degenerate": int(degen.sum())}
    err7 = np.abs(p7 - y7)
    nondeg = ~degen
    for j, k in enumerate(C.CONT7):
        raw = float(err7[:, j].mean())
        judged = float(err7[nondeg, j].mean()) if nondeg.any() else float("nan")
        out["per_knob"][k] = {"judged": judged, "raw": raw, "threshold": C.THRESHOLDS[k]}

    ang = np.minimum(np.abs(ph - hue) % 1.0, 1.0 - (np.abs(ph - hue) % 1.0))
    hue_mask = nondeg & hue_id
    out["per_knob"][C.HUE] = {
        "judged": float(ang[hue_mask].mean()) if hue_mask.any() else float("nan"),
        "raw": float(ang.mean()),
        "threshold": C.THRESHOLDS[C.HUE],
        "n_judged": int(hue_mask.sum()),
    }

    correct = (pb == bands)
    out["bands"] = {
        "acc_raw": float(correct.mean()),
        "acc_judged": float(correct[nondeg].mean()) if nondeg.any() else float("nan"),
        "err_raw": float(1.0 - correct.mean()),
        "err_judged": float(1.0 - correct[nondeg].mean()) if nondeg.any() else float("nan"),
    }

    out["aggregate"] = {
        "judged": float(np.mean([out["per_knob"][k]["judged"] for k in C.CONT8])),
        "raw": float(np.mean([out["per_knob"][k]["raw"] for k in C.CONT8])),
        "definition": "mean of the 8 per-knob normalized MAEs (hue angular); each knob masked per its own rule",
    }
    return out


def confusion(pred_bands_idx, true_bands_idx, n=C.N_BANDS):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(true_bands_idx, pred_bands_idx):
        m[t, p] += 1
    return m
