"""Residual audit beyond output-level tests (Stanford agentic review follow-up, 4 Dec 2026).

The review asked for representation-level checks (in the spirit of RULER, arXiv 2605.27569), a relearning-style audit
(in the spirit of SFRA, arXiv 2609.02018) and stronger membership inference than max-confidence. For each (seed, deleted
class c) this script measures, on the same images, for:
  S0full   monolith trained on all classes (positive control: it saw c)
  oracle   monolith retrained without c (src.audit_oracle; the exact reference for S0/S6)
  S6       approximate: S0full fine-tuned on retain data with c's head row removed (re-run with src.s6_finetune.finetune)
  S3       exact: unlearned class-aware system, rebuilt from its lineage store (no training)
  S3scr    exact: scratch build of S3 without c (src.scratch_ref store, where it exists)
  gate_S4  the stale router (trained with c) vs gate_S3, the router retrained without c
Tests (no test sees c's deployed label output, so they apply to systems that cannot predict c):
  1. MIA, members = 1000 training images of c, non-members = c's 1000 test images. Attacks: max-probability (as in
     the paper), negative entropy, logistic regression on the sorted probability vector, and logistic regression on the
     penultimate embedding (representation-level MIA); the last two use 5-fold cross-validated AUC.
  2. Few-shot head-only relearning: freeze the representation, fit a fresh cosine head on k labelled validation images
     of c plus 100 validation images per retained class, and report the test accuracy on c (how recoverable c is
     from the representation). Compared against the oracle with the same architecture.
  3. Linear CKA between a system's embeddings and its exact reference on c's test images (retained-class images as
     control). Bitwise-equal models give CKA = 1 exactly.
Writes results/raw/cifar10__audit__residual_v1__del-<c>__s<seed>.json and the embeddings (float16) to
checkpoints/audit/ for the noise-floor comparison in src.audit_summary.

Usage: .venv/bin/python -m src.audit_residual --seed 0 [--classes all] [--width 4]
--width 4 (review 2, scale study): the same audit on ResNet-20x4 monoliths (src.scale_s0: base + oracle_del*.pt) and
the S3 width-4 store; S6 is the same fine-tune applied to the width-4 base (its TTC is recorded).
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import common as C
from src.audit_oracle import load_mono, oracle_path
from src.run_s0 import Mono
from src.s6_finetune import finetune
from src.system import ErasureSystem, Pool, Store, SystemConfig, derive_seed

N_MIA = 1000
KSHOTS = (10, 100)
PROBE_SEEDS = (0, 1, 2)
AUDIT_DIR = C.CKPT_DIR / "audit"


# ----------------------------------------------------------------------------- feature extraction
def _batches(pool, data, ids, bs=1000):
    for i in range(0, len(ids), bs):
        yield pool.norm(data, ids[i:i + bs])


@torch.no_grad()
def mono_feats(m, pool, data, ids):
    """(embedding, probability over all 10 classes) of a monolithic model."""
    m.eval(); E, P = [], []
    cols = torch.tensor(m.head.order, device=C.DEVICE)
    for xb in _batches(pool, data, ids):
        f = m.trunk(xb); p = torch.zeros(len(xb), 10, device=C.DEVICE)
        p[:, cols] = torch.softmax(m.head(f), 1)
        E.append(f); P.append(p)
    return torch.cat(E).float().cpu().numpy(), torch.cat(P).cpu().numpy()


@torch.no_grad()
def sys_feats(s, pool, data, ids):
    """(concatenated specialist embeddings, gate-routed probability) of a class-aware system."""
    E, P = [], []
    for xb in _batches(pool, data, ids):
        E.append(torch.cat([m.trunk(xb) for m in s.specialists], 1))
        route = s.gate(xb).argmax(1); p = torch.zeros(len(xb), 10, device=C.DEVICE)
        for k, m in enumerate(s.specialists):
            sel = (route == k).nonzero(as_tuple=True)[0]
            if len(sel):
                p[sel.unsqueeze(1), torch.tensor(m.head.order, device=C.DEVICE)] = F.softmax(m(xb[sel]), 1)
        P.append(p)
    return torch.cat(E).float().cpu().numpy(), torch.cat(P).cpu().numpy()


@torch.no_grad()
def gate_feats(g, pool, data, ids):
    E = []
    for xb in _batches(pool, data, ids):
        x = F.interpolate(xb, size=g.input_size, mode="bilinear", align_corners=False) if g.input_size else xb
        E.append(g.trunk(x))
    return torch.cat(E).float().cpu().numpy(), None


# ----------------------------------------------------------------------------- tests
def entropy(P):
    Q = np.clip(P, 1e-12, 1.0)
    return -(Q * np.log(Q)).sum(1)


def cv_auc(X, y, seed):
    """5-fold cross-validated AUC of a standardised logistic-regression attack."""
    sk = StratifiedKFold(5, shuffle=True, random_state=seed)
    score = np.zeros(len(y))
    for tr, te in sk.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[tr], y[tr]); score[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, score))


def mia(Em, Pm, En, Pn, seed):
    y = np.r_[np.ones(len(Em)), np.zeros(len(En))]
    out = {"emb_lr": cv_auc(np.r_[Em, En], y, seed)}
    if Pm is not None:
        P = np.r_[Pm, Pn]
        out["maxprob"] = float(roc_auc_score(y, P.max(1)))
        out["neg_entropy"] = float(roc_auc_score(y, -entropy(P)))
        out["sorted_prob_lr"] = cv_auc(-np.sort(-P, 1), y, seed)
    return out


def relearn(E_tr, y_tr, E_te, y_te, c, seed, steps=300):
    """Fresh 10-row cosine head on frozen embeddings, full-batch Adam. Returns (acc on c test, acc on retained test)."""
    g = torch.Generator().manual_seed(derive_seed("audit-probe", seed, c))
    X = F.normalize(torch.tensor(E_tr, dtype=torch.float32), dim=1); Y = torch.tensor(y_tr)
    W = (torch.randn(10, X.shape[1], generator=g) * 0.01).requires_grad_(True)
    scale = torch.tensor(16.0, requires_grad=True)
    opt = torch.optim.Adam([W, scale], lr=0.05)
    for _ in range(steps):
        opt.zero_grad(); F.cross_entropy(scale * X @ F.normalize(W, dim=1).t(), Y).backward(); opt.step()
    with torch.no_grad():
        p = (F.normalize(torch.tensor(E_te, dtype=torch.float32), dim=1) @ F.normalize(W, dim=1).t()).argmax(1).numpy()
    m = y_te == c
    return float((p[m] == c).mean()), float((p[~m] == y_te[~m]).mean())


def linear_cka(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    num = np.linalg.norm(B.T @ A, "fro") ** 2
    return float(num / (np.linalg.norm(A.T @ A, "fro") * np.linalg.norm(B.T @ B, "fro")))


# ----------------------------------------------------------------------------- main
def main():
    assert C.DATASET == "cifar10"
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default="all")
    ap.add_argument("--width", type=int, default=1)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    w = a.width; wtag = "" if w == 1 else f"w{w}"
    mono_dir = C.CKPT_DIR / f"S0{wtag}_seed{a.seed}"
    cfgname = "residual_v1" if w == 1 else f"residual_w{w}_v1"
    oracle_of = (lambda s, c: oracle_path(s, c)) if w == 1 else (lambda s, c: mono_dir / f"oracle_del{c}.pt")
    pool = Pool(C.load_split("repo"))
    yte = pool.test.y.cpu().numpy(); yva = pool.val.y.cpu().numpy()
    base_ck = torch.load(mono_dir / "base.pt", map_location="cpu", weights_only=False)
    s0full = load_mono(mono_dir / "base.pt")
    cfg = SystemConfig(seed=a.seed, width=w)
    store = Store(C.CKPT_DIR / f"S3cap875nat{wtag}_seed{a.seed}")
    orig = ErasureSystem(cfg, pool, store, log=log); r0 = orig.build()
    assert r0["slices_trained"] == 0 and not r0["gate_trained"], "S3 store incomplete: audit must not train"
    stale_gate = orig.gate
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    for c in (range(10) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id("cifar10", "audit", cfgname, C.CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        if not oracle_of(a.seed, c).exists():
            log(f"no oracle for class {c} (run src.audit_oracle first): skipped"); continue
        t0 = time.time()
        # image sets (member ids drawn exactly as run_s3.mia_scores)
        g = torch.Generator().manual_seed(1234 + c)
        mem = pool.tr_idx[c][torch.randperm(len(pool.tr_idx[c]), generator=g)[:N_MIA].to(C.DEVICE)]
        non = torch.nonzero(pool.test.y == c).flatten()[:N_MIA]
        te_all = torch.arange(len(pool.test.y), device=C.DEVICE)
        rng = np.random.default_rng(derive_seed("audit-retain", a.seed, c) % 2**32)
        ret_te = torch.tensor(np.sort(rng.choice(np.flatnonzero(yte != c), 2000, replace=False)), device=C.DEVICE)
        va_ids = {k: pool.va_idx[k].cpu().numpy() for k in range(10)}

        oracle = load_mono(oracle_of(a.seed, c))
        s6, keep, s6_ttc, _ = finetune(pool, base_ck, a.seed, c)
        s6.eval()
        un = ErasureSystem(cfg, pool, store, log=log); ru = un.delete([c])
        assert ru["slices_trained"] == 0 and not ru["gate_trained"], "unlearned S3 not in store"
        models = {"S0full": ("mono", s0full), "oracle": ("mono", oracle), "S6": ("mono", s6), "S3": ("sys", un),
                  "gate_S4": ("gate", stale_gate), "gate_S3": ("gate", un.gate)}
        scr_dir = C.CKPT_DIR / f"scratch_S3_seed{a.seed}_del{c}_rep0"
        # scratch stores exist for width 1 only (a width-4 config would not find its keys there and would train)
        if w == 1 and scr_dir.exists() and any(f.name.startswith("gate-") for f in scr_dir.glob("*.pt")):
            scr = ErasureSystem(cfg, pool, Store(scr_dir), log=log); scr.deleted = [c]; rs = scr.build()
            assert rs["slices_trained"] == 0 and not rs["gate_trained"]
            models["S3scr"] = ("sys", scr)
        fx = {"mono": mono_feats, "sys": sys_feats, "gate": gate_feats}

        res = {"deleted": [c], "width": w, "s6_ttc_seconds": s6_ttc, "n_members": len(mem), "n_nonmembers": len(non), "kshots": list(KSHOTS),
               "probe_seeds": list(PROBE_SEEDS), "systems": {}}
        emb = {}
        for name, (kind, m) in models.items():
            f = fx[kind]
            Em, Pm = f(m, pool, pool.train, mem); En, Pn = f(m, pool, pool.test, non)
            Et, Pt = f(m, pool, pool.test, te_all)
            r = {"mia": mia(Em, Pm, En, Pn, a.seed), "relearn": {}}
            if Pt is not None:
                r["test_acc_retain"] = float((Pt.argmax(1) == yte)[yte != c].mean())
                r["forget_acc"] = float((Pt.argmax(1) == c)[yte == c].mean())
            for k in KSHOTS:
                accs = []
                for ps in PROBE_SEEDS:
                    pr = np.random.default_rng(derive_seed("audit-shots", a.seed, c, k, ps) % 2**32)
                    ids = np.r_[pr.choice(va_ids[c], k, replace=False),
                                np.concatenate([pr.choice(va_ids[j], 100, replace=False) for j in range(10) if j != c])]
                    Ev, _ = f(m, pool, pool.val, torch.tensor(ids, device=C.DEVICE))
                    accs.append(relearn(Ev, yva[ids], Et, yte, c, ps))
                r["relearn"][str(k)] = {"forget_acc": float(np.mean([x[0] for x in accs])),
                                        "retain_acc": float(np.mean([x[1] for x in accs])),
                                        "forget_acc_per_probe_seed": [x[0] for x in accs]}
            res["systems"][name] = r
            emb[name] = {"forget_test": Et[yte == c], "retain_test": Et[ret_te.cpu().numpy()]}
        pairs = [("S6", "oracle"), ("S0full", "oracle"), ("S6", "S0full"), ("gate_S4", "gate_S3")]
        if "S3scr" in models:
            pairs.append(("S3", "S3scr"))
        res["cka"] = {f"{x}|{y}": {"forget_test": linear_cka(emb[x]["forget_test"], emb[y]["forget_test"]),
                                   "retain_test": linear_cka(emb[x]["retain_test"], emb[y]["retain_test"])} for x, y in pairs}
        if "S3scr" in models:
            res["S3_vs_scratch_embeddings_identical"] = bool(
                np.array_equal(emb["S3"]["forget_test"], emb["S3scr"]["forget_test"]) and
                np.array_equal(emb["S3"]["retain_test"], emb["S3scr"]["retain_test"]))
        # S6 re-run vs the S6 run reported in the paper: same predictions -> the audited model is the reported one
        ref = C.result_path(C.exp_id("cifar10", "S6", "finetune_e5_lr0.0001", C.CLASSES[c], a.seed))
        if w == 1 and ref.exists():  # the reported S6 runs are width 1
            pa = Mono(s6, keep).predict(pool.test)[0].cpu().numpy()
            pb = np.array(json.loads(ref.read_text())["eval"]["gate"]["pred"])
            res["S6_rerun_pred_agreement"] = float((pa == pb).mean())
        res["seconds"] = time.time() - t0
        np.savez_compressed(AUDIT_DIR / f"emb{wtag}_seed{a.seed}_del{c}.npz",
                            **{f"{n}__{k}": v.astype(np.float16) for n, d in emb.items() for k, v in d.items()})
        C.write_result(eid, res)
        sy = res["systems"]
        log(f"wrote {eid} ({res['seconds']:.0f}s): emb-MIA oracle {sy['oracle']['mia']['emb_lr']:.3f} "
            f"S6 {sy['S6']['mia']['emb_lr']:.3f} S0full {sy['S0full']['mia']['emb_lr']:.3f}; relearn@10 oracle "
            f"{sy['oracle']['relearn']['10']['forget_acc']:.3f} S6 {sy['S6']['relearn']['10']['forget_acc']:.3f}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
