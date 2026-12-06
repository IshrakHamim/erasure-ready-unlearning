"""RULER metrics M2 / M4 (Cosma & Finke, arXiv:2605.27569; review 3, Q5) for class deletion. Post hoc.

Definitions (RULER Sec. 3-4): h = L2-normalised penultimate embedding; sim_{a,b}(x) = h_a(x)^T h_b(x).
  M1 = mean_{x in D_f} sim_{u,r}(x);  M2 = M1 - median_{x in D_r'} sim_{u,r}(x)   (D_r' = 500 retain records, seed 42)
       u = unlearned model, r = retrained oracle (same seed). 0 = oracle-level erasure, < 0 = residual memorisation.
  M4 (oracle-free): s_f(x) = max_{x'' in D_r*} h_u(x)^T h_u(x''); s_r(x') = max_{x'' in D_r* \\ {x'}} ...;
       M4 = mean_{x in D_f} mean_{x' in D_r*} 1[s_r(x') <= s_f(x)]   (D_r* = 2000 retain records).
       RULER's null 0.5 assumes randomly forgotten records; for a deleted CLASS the reference is the oracle's own M4.
D_f = the training images of the deleted class c; D_r = training images of the other classes.
Models (width 1, as in src.audit_residual): S0full (never unlearned; positive control), S6 (re-run, as in
audit_residual), oracle (S0 retrained without c; src.audit_oracle), S3 (rebuilt from its store, M4 only: its
embedding concatenates the specialists, so it has no same-space oracle except its scratch build, to which it is
bitwise identical, M2 = 0).
Writes results/raw/cifar10__auditruler__v1__del-none__s<seed>.json.  Usage: .venv/bin/python -m src.audit_ruler --seed 0
"""
import argparse

import numpy as np
import torch

from src import common as C
from src.audit_oracle import load_mono, oracle_path
from src.audit_residual import mono_feats, sys_feats
from src.s6_finetune import finetune
from src.system import ErasureSystem, Pool, Store, SystemConfig


def unit(E):
    E = torch.tensor(E, dtype=torch.float32)
    return torch.nn.functional.normalize(E, dim=1)


def m2(Uf, Rf, Ur, Rr):
    return float((Uf * Rf).sum(1).mean() - (Ur * Rr).sum(1).median())


def m4(Hf, Hr):
    S = Hr @ Hr.t(); S.fill_diagonal_(-2.0)
    s_r = S.max(1).values                       # nearest other retain record
    s_f = (Hf @ Hr.t()).max(1).values           # nearest retain record of each forget record
    return float((s_r.unsqueeze(0) <= s_f.unsqueeze(1)).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eid = C.exp_id("cifar10", "auditruler", "v1", None, a.seed)
    if C.result_exists(eid):
        return
    pool = Pool(C.load_split("repo")); log = lambda s: None
    base_ck = torch.load(C.CKPT_DIR / f"S0_seed{a.seed}" / "base.pt", map_location="cpu", weights_only=False)
    s0full = load_mono(C.CKPT_DIR / f"S0_seed{a.seed}" / "base.pt")
    cfg = SystemConfig(seed=a.seed); store = Store(C.CKPT_DIR / f"S3cap875nat_seed{a.seed}")
    out = {"definitions": "RULER M2 (oracle-comparative), M4 (oracle-free)", "requests": {}}
    for c in range(10):
        rng = np.random.default_rng(42)
        ret_all = torch.cat([pool.tr_idx[k] for k in range(10) if k != c]).cpu().numpy()
        r500 = torch.tensor(np.sort(rng.choice(ret_all, 500, replace=False)), device=C.DEVICE)
        r2000 = torch.tensor(np.sort(rng.choice(ret_all, 2000, replace=False)), device=C.DEVICE)
        fset = pool.tr_idx[c]
        oracle = load_mono(oracle_path(a.seed, c))
        s6, _, _, _ = finetune(pool, base_ck, a.seed, c); s6.eval()
        un = ErasureSystem(cfg, pool, store, log=log); ru = un.delete([c])
        assert ru["slices_trained"] == 0 and not ru["gate_trained"]
        H = {}
        for name, m, f in (("S0full", s0full, mono_feats), ("S6", s6, mono_feats), ("oracle", oracle, mono_feats),
                           ("S3", un, sys_feats)):
            H[name] = {k: unit(f(m, pool, pool.train, ids)[0]) for k, ids in (("f", fset), ("r500", r500), ("r2000", r2000))}
        r = {name: {"M4": m4(H[name]["f"], H[name]["r2000"])} for name in H}
        for name in ("S0full", "S6"):
            r[name]["M1"] = float((H[name]["f"] * H["oracle"]["f"]).sum(1).mean())
            r[name]["M2"] = m2(H[name]["f"], H["oracle"]["f"], H[name]["r500"], H["oracle"]["r500"])
        out["requests"][str(c)] = r
        print(c, {n: {k: round(v, 3) for k, v in d.items()} for n, d in r.items()}, flush=True)
        if C.PAUSE_FILE.exists():
            raise C.PauseRequested("pause in audit_ruler")
    C.write_result(eid, out)
    print(f"wrote {eid}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
