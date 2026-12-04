"""Reference-model membership inference (review 2, Q2: "shadow-model attacks"); CPU only, reads results/raw.

Offline per-example-calibrated attack in the style of LiRA (Carlini et al., IEEE S&P 2022, offline variant with a
global variance): for each candidate image x (1000 training images of the deleted class c = members, its 1000 test
images = non-members; the same images for every system, run_s3.mia_scores), the target's confidence is compared with
that of REFERENCE models that never trained on c:
    phi(x) = logit(max-probability),   score(x) = phi_target(x) - mean_r phi_ref_r(x)
and the AUC of score separates members from non-members. Calibrating per image removes the "easy image" confound
that limits a global-threshold attack. The reference models are the best shadows we can have: same architecture,
recipe and data, minus c, at the OTHER two seeds (leave-target-seed-out):
    monolithic targets (S0full, S6, oracle)  -> oracle = S0 retrained without c (results/raw ..S0__resnet20mono..del-c)
    class-aware targets (S3, S4)             -> S3 after deleting c (results/raw ..S3cap875nat..del-c)
A target with no membership signal scores AUC ~0.5 (oracle and S3 are such controls).
The sign of the signal is not assumed: a fine-tuned model can be LESS confident on its former training images. The
'directed' AUC orients each request's score by the sign of (AUC - 0.5) measured on the SAME target type at the other
two seeds for the same class (an attacker calibrating the direction on shadow targets); it never uses the request itself.
Writes results/raw/cifar10__auditlira__ref_v1__del-none__s0.json (all seeds pooled) and results/reference_mia.md.
Usage: .venv/bin/python -m src.audit_lira
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from src import common as C

RAW = C.ROOT / "results" / "raw"
SEEDS = (0, 1, 2)
SRC = {"oracle": ("S0", "resnet20mono"), "S6": ("S6", "finetune_e5_lr0.0001"),
       "S3": ("S3cap875nat", "K2sem_cap875_natural"), "S4": ("S4cap875", "K2sem_cap875_natural")}
REF = {"S0full": "oracle", "S6": "oracle", "oracle": "oracle", "S3": "S3", "S4": "S3"}


def phi(p):
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p) - np.log1p(-p)


def scores(system, c, seed):
    """(members, non-members) max-probabilities, or None."""
    if system == "S0full":
        f = RAW / C.exp_id("cifar10", "auditx", "extra_v1", None, seed).__add__(".json")
        if not f.exists():
            return None
        s = json.loads(f.read_text())["s0full_mia_scores"][C.CLASSES[c]]
    else:
        f = RAW / (C.exp_id("cifar10", *SRC[system], C.CLASSES[c], seed) + ".json")
        if not f.exists():
            return None
        s = json.loads(f.read_text())["mia_scores"]
    return np.asarray(s["members"]), np.asarray(s["nonmembers"])


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    rows = {}
    for t in ("S0full", "oracle", "S6", "S3", "S4"):
        for seed in SEEDS:
            for c in range(C.NUM_CLASSES):
                tg = scores(t, c, seed)
                refs = [scores(REF[t], c, s) for s in SEEDS if s != seed]
                if tg is None or any(r is None for r in refs):
                    continue
                mu_m = np.mean([phi(r[0]) for r in refs], 0); mu_n = np.mean([phi(r[1]) for r in refs], 0)
                sm, sn = phi(tg[0]) - mu_m, phi(tg[1]) - mu_n
                y = np.r_[np.ones(len(sm)), np.zeros(len(sn))]
                rows.setdefault(t, []).append({"seed": seed, "cls": c,
                                               "auc_ref": float(roc_auc_score(y, np.r_[sm, sn])),
                                               "auc_global": float(roc_auc_score(y, np.r_[tg[0], tg[1]]))})
    for t, r in rows.items():  # direction learned on the other seeds' requests for the same class
        for x in r:
            other = [y["auc_ref"] - 0.5 for y in r if y["cls"] == x["cls"] and y["seed"] != x["seed"]]
            x["auc_directed"] = x["auc_ref"] if np.mean(other) >= 0 else 1.0 - x["auc_ref"]
    out = {"systems": rows, "summary": {}}
    lines = ["# Reference-model MIA (src/audit_lira.py)", "",
             "AUC, members = 1000 training images of the deleted class, non-members = its 1000 test images; mean +- 95% CI "
             "over requests. 'global' = max-probability threshold (the paper's attack, no calibration); 'reference' = "
             "per-image calibrated against models trained without the class at the other two seeds.", "",
             "| target | references | n | global AUC | reference AUC | directed reference AUC |", "|---|---|---|---|---|---|"]
    for t, r in rows.items():
        g = ci([x["auc_global"] for x in r]); a = ci([x["auc_ref"] for x in r]); dd = ci([x["auc_directed"] for x in r])
        out["summary"][t] = {"n": len(r), "auc_global": g[0], "auc_global_ci": g[1], "auc_ref": a[0], "auc_ref_ci": a[1],
                             "auc_directed": dd[0], "auc_directed_ci": dd[1]}
        lines.append(f"| {t} | {REF[t]} (other seeds) | {len(r)} | {g[0]:.3f} ± {g[1]:.3f} | {a[0]:.3f} ± {a[1]:.3f} "
                     f"| {dd[0]:.3f} ± {dd[1]:.3f} |")
    # paired: S6 vs the oracle control on the same (seed, class)
    for t, ref in (("S6", "oracle"), ("S4", "S3"), ("S0full", "oracle")):
        if t in rows and ref in rows:
            A = {(x["seed"], x["cls"]): x["auc_directed"] for x in rows[t]}
            B = {(x["seed"], x["cls"]): x["auc_directed"] for x in rows[ref]}
            k = sorted(set(A) & set(B)); d = np.array([A[i] - B[i] for i in k])
            out["summary"][f"{t}-{ref}"] = {"n": len(k), "mean_diff": float(d.mean()), "n_above": int((d > 0).sum())}
            lines.append(f"\nPaired {t} − {ref} (directed reference AUC): {d.mean():+.3f}, higher in {(d > 0).sum()}/{len(k)}")
    (C.ROOT / "results" / "reference_mia.md").write_text("\n".join(lines) + "\n")
    p = RAW / (C.exp_id("cifar10", "auditlira", "ref_v1", None, 0) + ".json")
    p.write_text(json.dumps({"exp_id": p.stem, **out}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
