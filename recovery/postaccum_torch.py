# Differentiable port of the grade chain in the tonemap shader of PathTracerGL.cpp: same constants, order and clamps.

import torch

LUMA_W = (0.2126, 0.7152, 0.0722)
K_WARM = (1.0, 0.45, 0.13)
K_COOL = (0.13, 0.45, 1.0)
K_LIFT_RATIO_MAX = 4.0


def _luma(c):
    w = torch.tensor(LUMA_W, dtype=c.dtype, device=c.device)
    return (c * w).sum(-1, keepdim=True)


def _t(v, ref):
    return v if torch.is_tensor(v) else torch.tensor(float(v), dtype=ref.dtype, device=ref.device)


def tonemap_aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return torch.clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _safe(L):
    return torch.where(L <= 1e-6, torch.ones_like(L), L)


def tonemap_hue_preserving(c):
    L = _luma(c)
    Lt = tonemap_aces(L)
    out = c * (Lt / _safe(L))
    return torch.where(L <= 1e-6, torch.zeros_like(c), out)


def to_srgb(c):
    return torch.where(c <= 0.0, torch.zeros_like(c), torch.pow(torch.clamp(c, min=1e-12), 1.0 / 2.2))


def scale_to_luma(c, L, Lp):
    out = c * (Lp / _safe(L))
    return torch.where(L <= 1e-6, torch.zeros_like(c), out)


def restore_luma(tinted, L):
    Lt = _luma(tinted)
    out = tinted * (L / _safe(Lt))
    return torch.where(Lt <= 1e-6, L.expand_as(tinted), out)


def smoothstep(e0, e1, x):
    t = torch.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hue_to_rgb(h):
    h = h - torch.floor(h)
    r = torch.abs(h * 6.0 - 3.0) - 1.0
    g = 2.0 - torch.abs(h * 6.0 - 2.0)
    b = 2.0 - torch.abs(h * 6.0 - 4.0)
    return torch.clamp(torch.stack([r, g, b], -1), 0.0, 1.0)


def grade(accum_rgb, theta, exposure_ev=0.0):
    c = accum_rgb
    vr = _t(theta["value_remap"], c); sc = _t(theta["shadow_crush"], c)
    sat = _t(theta["saturation_vs_luminance"], c); wm = _t(theta["warmth"], c)
    hue = _t(theta["split_hue_axis"], c); ss = _t(theta["split_shadow_strength"], c); sh = _t(theta["split_highlight_strength"], c)

    outc = torch.clamp(c, min=0.0)

    L = _luma(outc)
    Lp = torch.pow(_safe(L), vr)
    outc = scale_to_luma(outc, L, Lp)

    L = _luma(outc)
    if float(sc) < 0.0:
        k = -sc
        Lp = (L + k) / (1.0 + k)
        # Capped ratio and neutral top-up, as in the shader's lift branch.
        r = torch.clamp(Lp / torch.clamp(L, min=1e-6), max=K_LIFT_RATIO_MAX)
        outc = outc * r + (Lp - r * L)
    else:
        Lp = torch.clamp(L - sc, min=0.0) / torch.clamp(1.0 - sc, min=1e-3)
        outc = scale_to_luma(outc, L, Lp)

    if float(wm) != 0.0:
        L = _luma(outc)
        tint = torch.tensor(K_WARM if float(wm) > 0.0 else K_COOL, dtype=c.dtype, device=c.device)
        gains = 1.0 + (tint - 1.0) * torch.abs(wm)
        outc = restore_luma(outc * gains, L)

    if float(ss) > 0.0 or float(sh) > 0.0:
        L = _luma(outc)
        wS = (1.0 - smoothstep(0.0, 0.25, L)) * ss
        wH = smoothstep(0.25, 2.0, L) * sh
        tinted = outc + (L * hue_to_rgb(hue + 0.5) - outc) * wS
        tinted = tinted + (L * hue_to_rgb(hue) - tinted) * wH
        outc = restore_luma(tinted, L)

    lum = _luma(outc)
    outc = lum + (outc - lum) * sat

    bad = torch.isnan(outc) | torch.isinf(outc)
    outc = torch.where(bad.any(-1, keepdim=True), torch.zeros_like(outc), outc)
    outc = outc * (2.0 ** float(exposure_ev))
    bad = torch.isnan(outc) | torch.isinf(outc)
    outc = torch.where(bad.any(-1, keepdim=True), torch.zeros_like(outc), outc)

    outc = tonemap_hue_preserving(outc)
    return torch.clamp(to_srgb(outc), 0.0, 1.0)


def to_u8(x):
    return torch.clamp(torch.round(x * 255.0), 0, 255).to(torch.uint8)
