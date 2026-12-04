"""Extra audits for Stanford review 2 (ICML framing, 4 Dec 2026); inference only, no training.

1. S0full per-class MIA scores: max-probability of the all-class monolith on the SAME 1000 training (member) and 1000
   test (non-member) images of each class c as every other system's mia_scores (run_s3.mia_scores, generator 1234+c).
   Input to the reference-model attack in src.audit_lira (the other systems' scores are already in results/raw).
2. Router calibration (review Q5): routing accuracy, expected calibration error (15 equal-width bins of the max
   softmax), NLL and mean confidence of the gate on the test set, for the original system and after each deletion
   (retain images only), K=2 (main) and K=5; plus the stale gate (S4) evaluated on the post-deletion plan. Gates are
   loaded from the lineage stores; the script asserts that nothing is trained.

Writes results/raw/cifar10__auditx__extra_v1__del-none__s<seed>.json.
Usage: .venv/bin/python -m src.audit_extra --seed 0
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from src import common as C
from src.audit_oracle import load_mono
from src.run_s0 import Mono
from src.run_s3 import mia_scores
from src.system import ErasureSystem, Pool, Store, SystemConfig


@torch.no_grad()
def routing_stats(gate, pool, plan, deleted=()):
    y = pool.test.y
    keep = ~torch.isin(y, torch.tensor(list(deleted), device=y.device)) if deleted else torch.ones_like(y, dtype=torch.bool)
    shard_of = torch.full((C.NUM_CLASSES,), -1, dtype=torch.long, device=y.device)
    for s, g in enumerate(plan):
        for c in g:
            shard_of[c] = s
    gate.eval()
    logits = torch.cat([gate(xb) for xb, _ in pool.test.batches(1000, False, False)])[keep]
    t = shard_of[y[keep]]
    p = F.softmax(logits, 1); conf, pred = p.max(1); ok = (pred == t).float()
    edges = torch.linspace(0, 1, 16, device=p.device); ece = torch.zeros((), device=p.device)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean() * (conf[m].mean() - ok[m].mean()).abs()
    return {"routing_acc": ok.mean().item(), "ece": ece.item(), "nll": F.cross_entropy(logits, t).item(),
            "mean_conf": conf.mean().item(), "n": int(keep.sum().item())}


def gate_block(pool, seed, k, store_dir):
    cfg = SystemConfig(seed=seed, num_shards=k)
    store = Store(C.CKPT_DIR / store_dir)
    orig = ErasureSystem(cfg, pool, store, log=lambda s: None); r0 = orig.build()
    assert r0["slices_trained"] == 0 and not r0["gate_trained"], f"{store_dir}: store incomplete"
    out = {"original": routing_stats(orig.gate, pool, orig.plan()), "after": {}, "stale_after": {}}
    for c in range(C.NUM_CLASSES):
        s = ErasureSystem(cfg, pool, store, log=lambda s: None); r = s.delete([c])
        assert r["slices_trained"] == 0 and not r["gate_trained"], f"{store_dir}: deletion {c} not in store"
        out["after"][C.CLASSES[c]] = routing_stats(s.gate, pool, s.plan(), [c])
        if len(s.plan()) == len(orig.plan()):  # stale gate routes over the same shards
            out["stale_after"][C.CLASSES[c]] = routing_stats(orig.gate, pool, s.plan(), [c])
    return out


def main():
    assert C.DATASET == "cifar10"
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eid = C.exp_id("cifar10", "auditx", "extra_v1", None, a.seed)
    if C.result_exists(eid):
        return
    pool = Pool(C.load_split("repo"))
    s0full = load_mono(C.CKPT_DIR / f"S0_seed{a.seed}" / "base.pt")
    mono = Mono(s0full, list(range(C.NUM_CLASSES)))
    res = {"s0full_mia_scores": {C.CLASSES[c]: mia_scores(mono, pool, c) for c in range(C.NUM_CLASSES)},
           "gate_calibration": {"K2": gate_block(pool, a.seed, 2, f"S3cap875nat_seed{a.seed}"),
                                "K5": gate_block(pool, a.seed, 5, f"S3cap875natK5sem_seed{a.seed}")}}
    C.write_result(eid, res)
    g = res["gate_calibration"]
    print(f"wrote {eid}: K2 routing {g['K2']['original']['routing_acc']:.4f} ECE {g['K2']['original']['ece']:.4f}; "
          f"K5 routing {g['K5']['original']['routing_acc']:.4f} ECE {g['K5']['original']['ece']:.4f}", flush=True)


if __name__ == "__main__":
    main()
