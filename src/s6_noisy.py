"""Noisy fine-tuning in the style of certified unlearning (Koloskova et al., ICML 2025; review 3, Q10). APPROXIMATE.

Starting from the S0 model trained on all classes (as S6), the deleted class's head row is removed and the model is
fine-tuned on retain data with the gradient-clipping update of Koloskova et al. (Eq. 3):
    x_{t+1} = x_t - gamma * clip(g_t, C1) + xi_{t+1},   xi ~ N(0, sigma^2 I),   clip(g, C) = g * min(1, C / ||g||)
(plain SGD on mini-batches of retain data, lambda = 0, no initial projection: C0 = ||x_0||, so Pi_C0 is the identity).
Their Theorem 4.1 (lambda = 0) certifies (eps, delta)-unlearning for
    sigma^2 = 9 log(1/delta) (C0 + C1 gamma T)^2 / (eps^2 T)   <=>   eps = 3 sqrt(log(1/delta)) (C0 + C1 gamma T) / (sigma sqrt T),
valid for eps < 3 log(1/delta). We report the eps implied for each sigma (delta = 1e-5); eps outside the valid range
means no guarantee. sigma = 0 is the same clipped SGD without noise (control).
Per run: retain/forget accuracy, max-probability MIA scores, and the residual audit of src.audit_residual (ten-shot
head-only relearning of c on frozen features, embedding MIA).
Writes results/raw/cifar10__S6noisy__sgd_c1_s<sigma>__del-<c>__s<seed>.json.
Usage: .venv/bin/python -m src.s6_noisy --seed 0 [--sigmas 0,1e-4,3e-4,1e-3,3e-3]
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn

from src import common as C
from src.audit_residual import N_MIA, mia, mono_feats, relearn
from src.run_s0 import Mono
from src.run_s3 import evaluate, mia_scores
from src.system import Pool, Specialist, derive_seed, seed_all

EPOCHS, LR, CLIP, DELTA = 5, 0.05, 1.0, 1e-5
PROBE_SEEDS = (0, 1, 2)


def implied_eps(sigma, c0, c1, gamma, T, delta=DELTA):
    if sigma <= 0:
        return float("inf")
    return 3 * math.sqrt(math.log(1 / delta)) * (c0 + c1 * gamma * T) / (sigma * math.sqrt(T))


def noisy_finetune(pool, ck, seed, c, sigma):
    t0 = time.perf_counter(); C.sync()
    m = Specialist(seed, 99)
    for k in ck["order"]:
        m.head.add_class(k, seed)
    m.load_state_dict(ck["state"])
    del m.head.rows[str(c)]; m.head.order.remove(c)
    m.to(C.DEVICE)
    keep = sorted(m.head.order)
    lut = torch.full((10,), -1, dtype=torch.long, device=C.DEVICE)
    for i, k in enumerate(m.head.order):
        lut[k] = i
    params = [p for p in m.parameters() if p.requires_grad]
    c0 = float(torch.sqrt(sum((p.detach() ** 2).sum() for p in params)))
    tr = torch.cat([pool.tr_idx[k] for k in keep])
    seed_all(derive_seed(seed, "s6noisy", c, sigma))
    gn = torch.Generator(device=C.DEVICE).manual_seed(derive_seed(seed, "s6noisy-noise", c, sigma) % 2**63)
    crit = nn.CrossEntropyLoss(label_smoothing=0.15)
    T = 0
    for ep in range(EPOCHS):
        m.train()
        g = torch.Generator().manual_seed(derive_seed(seed, "s6-order", c, ep))
        perm = tr[torch.randperm(len(tr), generator=g).to(tr.device)]
        for i in range(0, len(perm), 64):
            ids = perm[i:i + 64]
            xb = C.augment_crop_flip(pool.norm(pool.train, ids))
            for p in params:
                p.grad = None
            crit(m(xb), lut[pool.train.y[ids]]).backward()
            with torch.no_grad():
                gnorm = torch.sqrt(sum((p.grad ** 2).sum() for p in params))
                f = min(1.0, CLIP / (float(gnorm) + 1e-12))
                for p in params:
                    p.add_(p.grad, alpha=-LR * f)
                    if sigma > 0:
                        p.add_(torch.randn(p.shape, generator=gn, device=p.device), alpha=sigma)
            T += 1
        if C.PAUSE_FILE.exists():
            raise C.PauseRequested("pause during S6noisy")
    C.sync()
    return m, keep, time.perf_counter() - t0, {"T": T, "C0": c0, "C1": CLIP, "gamma": LR,
                                               "eps_implied": implied_eps(sigma, c0, CLIP, LR, T)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigmas", default="0,1e-4,3e-4,1e-3,3e-3")
    ap.add_argument("--classes", default="all")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    pool = Pool(C.load_split("repo"))
    ck = torch.load(C.CKPT_DIR / f"S0_seed{a.seed}" / "base.pt", map_location="cpu", weights_only=False)
    yte = pool.test.y.cpu().numpy(); yva = pool.val.y.cpu().numpy()
    te_all = torch.arange(len(pool.test.y), device=C.DEVICE)
    for sigma in [float(x) for x in a.sigmas.split(",")]:
        cfg = f"sgd_c1_s{sigma:g}"
        for c in (range(10) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
            eid = C.exp_id("cifar10", "S6noisy", cfg, C.CIFAR10_CLASSES[c], a.seed)
            if C.result_exists(eid):
                continue
            m, keep, ttc, cert = noisy_finetune(pool, ck, a.seed, c, sigma)
            m.eval(); sysm = Mono(m, keep)
            ev = evaluate(sysm, pool, deleted=[c], modes=("gate",))
            # residual audit (same images and probes as src.audit_residual)
            g = torch.Generator().manual_seed(1234 + c)
            mem = pool.tr_idx[c][torch.randperm(len(pool.tr_idx[c]), generator=g)[:N_MIA].to(C.DEVICE)]
            non = torch.nonzero(pool.test.y == c).flatten()[:N_MIA]
            Em, Pm = mono_feats(m, pool, pool.train, mem); En, Pn = mono_feats(m, pool, pool.test, non)
            Et, _ = mono_feats(m, pool, pool.test, te_all)
            va_ids = {k: pool.va_idx[k].cpu().numpy() for k in range(10)}
            accs = []
            for ps in PROBE_SEEDS:
                pr = np.random.default_rng(derive_seed("audit-shots", a.seed, c, 10, ps) % 2**32)
                ids = np.r_[pr.choice(va_ids[c], 10, replace=False),
                            np.concatenate([pr.choice(va_ids[j], 100, replace=False) for j in range(10) if j != c])]
                Ev, _ = mono_feats(m, pool, pool.val, torch.tensor(ids, device=C.DEVICE))
                accs.append(relearn(Ev, yva[ids], Et, yte, c, ps))
            C.write_result(eid, {"approximate": True, "sigma": sigma, "deleted": [c], "certificate": cert,
                                 "deletion": {"ttc_seconds": ttc, "epochs": EPOCHS},
                                 "eval": ev, "mia_scores": mia_scores(sysm, pool, c),
                                 "residual": {"relearn10_forget_acc": float(np.mean([x[0] for x in accs])),
                                              "relearn10_per_probe": [x[0] for x in accs],
                                              "mia": mia(Em, Pm, En, Pn, a.seed)},
                                 "dependency_audit": {"monolithic_trunk": list(range(10)), "head": keep}})
            log(f"wrote {eid}: retain {ev['gate']['retain_acc']:.3f} relearn10 {np.mean([x[0] for x in accs]):.3f} "
                f"eps {cert['eps_implied']:.3g} ({ttc:.0f}s)")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
