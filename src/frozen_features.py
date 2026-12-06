"""Frozen pretrained backbone + exact heads (review 3, Q4 / S3T discussion). Post hoc design point.

A ViT-B/16 pretrained outside the service (torchvision IMAGENET1K_SWAG_LINEAR_V1: weakly supervised on 3.6 B
Instagram images, trunk meant to be used frozen) embeds every CIFAR-10 image once (32x32 -> 224x224 bicubic, ImageNet
normalisation, class token). On these fixed features two heads are trained only on the service's data:
  ncm     per-class prototypes (mean of L2-normalised features of the class; cosine nearest-mean). Each class's
          component sees only its own images (ARCANE's positives-only rule); deletion drops one prototype.
  linear  multinomial linear probe on L2-normalised features (full-batch Adam, fixed recipe), retrained from scratch
          on D \\ D_c after a deletion (exact; TTC = head training time).
Exactness here is relative to the service's data: the backbone never saw CIFAR-10 training images through the
service, but its own training set lies outside the registry (external lineage).
Also: ten-shot relearning of c on the frozen features (src.audit_residual.relearn), which is the same for the
unlearned system and its oracle because both share the backbone.
Writes results/raw/cifar10__frozen__vitb16swag_v1__del-none__s<seed>.json (all 10 deletions inside).
Usage: .venv/bin/python -m src.frozen_features --seed 0
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from src import common as C
from src.audit_residual import relearn
from src.system import Pool, derive_seed

FEAT_DIR = C.CKPT_DIR / "frozen"
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def extract(pool):
    """Class-token features for train/val/test (cached; extraction time recorded once)."""
    path = FEAT_DIR / "vitb16swag.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    m = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1)
    m.heads = torch.nn.Identity()
    m = m.to(C.DEVICE).eval()
    mean, std = IMNET_MEAN.to(C.DEVICE), IMNET_STD.to(C.DEVICE)
    out = {"params": sum(p.numel() for p in m.parameters())}
    C.sync(); t0 = time.perf_counter()
    for name, data in (("train", pool.train), ("val", pool.val), ("test", pool.test)):
        feats = []
        for i in range(0, len(data.y), 128):
            x = data.x[i:i + 128].float().div(255.0)
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            feats.append(m((x - mean) / std).float().cpu())
            if C.PAUSE_FILE.exists():
                raise C.PauseRequested("pause during feature extraction")
        out[name] = torch.cat(feats); out[f"y_{name}"] = data.y.cpu()
    C.sync(); out["seconds"] = time.perf_counter() - t0
    FEAT_DIR.mkdir(parents=True, exist_ok=True); torch.save(out, path)
    return out


def ncm(Xtr, ytr, classes):
    P = torch.stack([F.normalize(Xtr[ytr == k], dim=1).mean(0) for k in classes])
    return F.normalize(P, dim=1)


def linear_probe(Xtr, ytr, classes, seed, steps=500, lr=1e-2, wd=1e-4):
    lut = torch.full((10,), -1, dtype=torch.long); lut[torch.tensor(classes)] = torch.arange(len(classes))
    m = torch.isin(ytr, torch.tensor(classes))
    X, Y = Xtr[m].to(C.DEVICE), lut[ytr[m]].to(C.DEVICE)
    g = torch.Generator().manual_seed(derive_seed("frozen-linear", seed, tuple(classes)))
    W = (torch.randn(len(classes), X.shape[1], generator=g) * 0.01).to(C.DEVICE).requires_grad_(True)
    b = torch.zeros(len(classes), device=C.DEVICE, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); F.cross_entropy(16.0 * X @ W.t() + b, Y).backward(); opt.step()
    return W.detach().cpu(), b.detach().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eid = C.exp_id(C.DATASET, "frozen", "vitb16swag_v1", None, a.seed)
    if C.result_exists(eid):
        return
    pool = Pool(C.load_split("repo"))
    fe = extract(pool)
    Xtr, Xte, Xva = (F.normalize(fe[k], dim=1) for k in ("train", "test", "val"))
    ytr, yte, yva = fe["y_train"], fe["y_test"], fe["y_val"]
    res = {"backbone": "vit_b_16 IMAGENET1K_SWAG_LINEAR_V1 (torchvision)", "backbone_params": fe["params"],
           "extract_seconds_all_splits": fe["seconds"], "requests": {}}
    for c in [None] + list(range(10)):
        keep = [k for k in range(10) if k != c]
        r = {}
        C.sync(); t0 = time.perf_counter(); P = ncm(Xtr, ytr, keep); t_ncm = time.perf_counter() - t0
        p = torch.tensor(keep)[(Xte @ P.t()).argmax(1)]
        C.sync(); t0 = time.perf_counter(); W, b = linear_probe(Xtr, ytr, keep, a.seed); C.sync(); t_lin = time.perf_counter() - t0
        q = torch.tensor(keep)[(16.0 * Xte @ W.t() + b).argmax(1)]
        mask = yte != c if c is not None else torch.ones_like(yte, dtype=torch.bool)
        for name, pred, t in (("ncm", p, t_ncm), ("linear", q, t_lin)):
            r[name] = {"retain_acc": float((pred[mask] == yte[mask]).float().mean()), "head_seconds": t}
            if c is not None:
                r[name]["forget_acc"] = float((pred[yte == c] == c).float().mean())
        if c is not None:  # ten-shot relearning of c on the frozen features (identical for system and oracle)
            accs = []
            vids = {k: np.flatnonzero(yva.numpy() == k) for k in range(10)}
            for ps in (0, 1, 2):
                pr = np.random.default_rng(derive_seed("audit-shots", a.seed, c, 10, ps) % 2**32)
                ids = np.r_[pr.choice(vids[c], 10, replace=False),
                            np.concatenate([pr.choice(vids[j], 100, replace=False) for j in range(10) if j != c])]
                accs.append(relearn(Xva[ids].numpy(), yva.numpy()[ids], Xte.numpy(), yte.numpy(), c, ps))
            r["relearn10_forget_acc"] = float(np.mean([x[0] for x in accs]))
        res["requests"]["none" if c is None else str(c)] = r
        print(c, {k: (round(v["retain_acc"], 4) if isinstance(v, dict) else v) for k, v in r.items()}, flush=True)
    C.write_result(eid, res)
    print(f"wrote {eid}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
