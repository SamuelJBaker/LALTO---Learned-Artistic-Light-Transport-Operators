# ResNet-18 predictor: model and training loop.

import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import metrics as M

RUN_DIR = os.path.join(C.ML_DIR, "runs", "run1_20260827")
CKPT_DIR = os.path.join(C.OUT_V1, "checkpoints")
SEED = C.MASTER_SEED
EPOCHS = 40
BATCH = 64
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Model(nn.Module):
    def __init__(self, hetero):
        super().__init__()
        trunk = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        trunk.fc = nn.Identity()
        self.trunk = trunk
        self.head_cont = nn.Linear(512, 7)
        # Hue is regressed as (cos, sin) so the periodic target has no seam.
        self.head_hue = nn.Linear(512, 2)
        self.head_bands = nn.Linear(512, C.N_BANDS)
        self.hetero = hetero
        if hetero:
            self.head_logb = nn.Linear(512, 9)

    def forward(self, x):
        f = self.trunk(x)
        out = {"cont": self.head_cont(f), "hue": self.head_hue(f), "bands": self.head_bands(f)}
        if self.hetero:
            out["logb"] = self.head_logb(f.detach())
        return out


def make_loader_arrays(tgt, fold):
    sel = tgt["folds"] == fold
    rows = np.arange(len(sel))[sel]
    y7 = torch.from_numpy(tgt["y7"][sel].astype(np.float32))
    hue_cs = torch.from_numpy(tgt["hue_cs"][sel].astype(np.float32))
    bands = torch.from_numpy(tgt["bands_idx"][sel])
    hue_id = torch.from_numpy(tgt["hue_ident"][sel].astype(np.float32))
    return rows, y7, hue_cs, bands, hue_id


def batch_images(mm, rows, dev):
    a = torch.from_numpy(np.ascontiguousarray(mm[rows]))
    x = a.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


def weights_vec():
    w = C.loss_weights()
    w7 = torch.tensor([w[k] for k in C.CONT7], dtype=torch.float32)
    return w7, float(w[C.HUE]), 1.0


@torch.no_grad()
def evaluate(model, mm, tgt, fold, dev):
    model.eval()
    sel = tgt["folds"] == fold
    rows = np.arange(len(sel))[sel]
    n_all = len(tgt["folds"])
    p7 = np.zeros((n_all, 7)); phue = np.zeros(n_all); pb = np.zeros(n_all, dtype=np.int64)
    logb_all = np.zeros((n_all, 9)) if model.hetero else None
    for s in range(0, len(rows), 256):
        r = rows[s:s + 256]
        x = batch_images(mm, r, dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            out = model(x)
        p7[r] = out["cont"].float().cpu().numpy()
        cs = out["hue"].float().cpu().numpy()
        phue[r] = np.mod(np.arctan2(cs[:, 1], cs[:, 0]) / (2 * np.pi), 1.0)
        pb[r] = out["bands"].float().argmax(dim=1).cpu().numpy()
        if model.hetero:
            logb_all[r] = out["logb"].float().cpu().numpy()
    table = M.per_knob_table(np.clip(p7, 0, 1), phue, pb, tgt, sel)
    return table, (p7, phue, pb, logb_all)


def main(kind):
    assert kind in ("twin", "hetero")
    hetero = kind == "hetero"
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    tgt = dict(np.load(os.path.join(C.CACHE_DIR, "targets.npz")))
    n = tgt["y7"].shape[0]
    mm = np.memmap(os.path.join(C.CACHE_DIR, "cache_256.u8"), dtype=np.uint8, mode="r",
                   shape=(n, 256, 256, 3))

    model = Model(hetero).to(dev)
    hub = torch.hub.get_dir()
    wpath = os.path.join(hub, "checkpoints", "resnet18-f37072fd.pth")
    w_sha = C.sha256_file(wpath) if os.path.exists(wpath) else None

    trunk_params = list(model.trunk.parameters())
    head_params = [p for name, p in model.named_parameters() if not name.startswith("trunk.")]
    opt = torch.optim.AdamW([
        {"params": trunk_params, "lr": 1e-4},
        {"params": head_params, "lr": 3e-4},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    w7, w_hue, w_bands = weights_vec()
    w7d = w7.to(dev)

    rows_tr, y7_tr, cs_tr, bands_tr, hueid_tr = make_loader_arrays(tgt, "train")
    n_tr = len(rows_tr)
    g = torch.Generator().manual_seed(SEED)

    curves = []
    best = {"epoch": -1, "judged": float("inf")}
    ckpt_path = os.path.join(CKPT_DIR, f"{kind}_best.pt")
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr, generator=g).numpy()
        tot_loss = 0.0; tot_n = 0
        for s in range(0, n_tr, BATCH):
            idx = perm[s:s + BATCH]
            r = rows_tr[idx]
            order = np.argsort(r)
            inv = np.argsort(order)
            x = batch_images(mm, r[order], dev)
            x = x[torch.from_numpy(inv).to(dev)]
            y7 = y7_tr[idx].to(dev); cs = cs_tr[idx].to(dev)
            bands = bands_tr[idx].to(dev); hid = hueid_tr[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                e7 = (out["cont"] - y7).abs()
                ehue = (out["hue"] - cs).abs()
                l1 = (e7 * w7d).sum(dim=1) + w_hue * ehue.mean(dim=1) * hid
                ce = F.cross_entropy(out["bands"], bands, reduction="none")
                loss_vec = l1 + w_bands * ce
                loss = loss_vec.mean()
                if hetero:
                    logb = out["logb"].float().clamp(-7, 5)
                    err = torch.cat([e7.detach(), ehue.detach()], dim=1).float()
                    nll = err / logb.exp() + logb
                    wfull = torch.cat([w7d, torch.full((2,), w_hue, device=dev)])
                    mask = torch.cat([torch.ones(7, device=dev).expand(len(idx), 7),
                                      hid.unsqueeze(1).expand(len(idx), 2)], dim=1)
                    loss = loss + (nll * wfull * mask).sum(dim=1).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {s}")
            tot_loss += float(loss) * len(idx); tot_n += len(idx)
        sched.step()

        table, _ = evaluate(model, mm, tgt, "val", dev)
        judged = table["aggregate"]["judged"]
        row = {"epoch": epoch, "train_loss": tot_loss / tot_n,
               "val_judged_agg": judged, "val_raw_agg": table["aggregate"]["raw"],
               "val_bands_acc_judged": table["bands"]["acc_judged"],
               "val_bands_acc_raw": table["bands"]["acc_raw"],
               "sec": round(time.time() - t0, 1)}
        for k in C.CONT8:
            row[f"val_{k}_judged"] = table["per_knob"][k]["judged"]
        curves.append(row)
        marker = ""
        if judged < best["judged"]:
            best = {"epoch": epoch, "judged": judged}
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "kind": kind,
                        "val_table": table}, ckpt_path)
            marker = " *best"
        print(f"[{kind}] epoch {epoch:02d} loss {row['train_loss']:.4f} "
              f"val judged {judged:.5f} raw {table['aggregate']['raw']:.5f} "
              f"bands {table['bands']['acc_raw']:.4f} ({row['sec']}s){marker}", flush=True)

    with open(os.path.join(RUN_DIR, f"curves_{kind}.csv"), "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(curves[0].keys()))
        wtr.writeheader(); wtr.writerows(curves)

    ckpt_sha = C.sha256_file(ckpt_path)
    rec = {
        "kind": kind, "seed": SEED, "epochs": EPOCHS, "batch": BATCH,
        "optimizer": "AdamW trunk lr 1e-4 / heads lr 3e-4, wd 1e-4, cosine T_max=40",
        "amp": "float16 autocast + GradScaler",
        "input": "256x256 uint8 cache, /255, ImageNet mean/std, no augmentation",
        "loss_weights": {**{k: float(w7[i]) for i, k in enumerate(C.CONT7)},
                         C.HUE: w_hue, "bands": w_bands,
                         "hue_sharing": "w_hue * mean(|dcos|,|dsin|), zero where hue unidentifiable"},
        "hetero_form": "Laplace NLL on detached err + detached features; logb clamped [-7,5]" if hetero else None,
        "best_epoch": best["epoch"], "best_val_judged": best["judged"],
        "checkpoint": ckpt_path, "checkpoint_sha256": ckpt_sha,
        "pretrained_weights_sha256": w_sha,
        "wall_seconds": round(time.time() - t0, 1),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "cudnn_nondeterminism": "accepted and recorded; checkpoint SHA-256 is the reproducibility artifact",
    }
    with open(os.path.join(RUN_DIR, f"train_record_{kind}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("best_epoch", "best_val_judged", "checkpoint_sha256", "wall_seconds")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
