"""Summary of the residual audit (src.audit_residual) -> results/residual_audit.md (+ printed).

Per system: mean over (seed, class) of each MIA AUC, few-shot relearning accuracy on the deleted class, and paired
differences against the exact reference (oracle for S0full/S6; S3scr for S3; gate_S3 for gate_S4), with the number of
paired requests where the system exceeds its reference. CKA rows include a noise floor: oracle(seed a) vs
oracle(seed b) for the same class, from the saved embeddings (independently trained exact models).

Usage: .venv/bin/python -m src.audit_summary
"""
import itertools
import json
from collections import defaultdict

import numpy as np

from src import common as C
from src.audit_residual import AUDIT_DIR, linear_cka

REF = {"S0full": "oracle", "S6": "oracle", "S3": "S3scr", "gate_S4": "gate_S3"}


def load():
    R = {}
    for f in sorted(C.RESULTS_RAW.glob("cifar10__audit__residual_v1__*.json")):
        d = json.loads(f.read_text()); R[(int(d["exp_id"].rsplit("__s", 1)[1]), d["deleted"][0])] = d
    return R


def ci(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


def main():
    R = load()
    if not R:
        print("no audit results"); return
    seeds = sorted({s for s, _ in R}); n = len(R)
    metrics = [("mia", "maxprob"), ("mia", "neg_entropy"), ("mia", "sorted_prob_lr"), ("mia", "emb_lr"),
               ("relearn", "10"), ("relearn", "100")]
    vals = defaultdict(lambda: defaultdict(list))   # system -> metric -> list over requests
    paired = defaultdict(lambda: defaultdict(list))  # system -> metric -> (system - reference) per request
    for key, d in R.items():
        S = d["systems"]
        for sysn, r in S.items():
            for grp, m in metrics:
                v = r[grp].get(m)
                if isinstance(v, dict):
                    v = v["forget_acc"]
                if v is None:
                    continue
                vals[sysn][f"{grp}:{m}"].append(v)
                ref = REF.get(sysn)
                if ref in S:
                    rv = S[ref][grp].get(m); rv = rv["forget_acc"] if isinstance(rv, dict) else rv
                    if rv is not None:
                        paired[sysn][f"{grp}:{m}"].append(v - rv)
    out = [f"# Residual audit (src/audit_summary.py): {n} requests, seeds {seeds}", "",
           "Mean over requests (± 95% CI). MIA = attack AUC, members = training images of the deleted class, non-members ="
           " its test images. relearn:k = test accuracy on the deleted class after fitting a fresh head on k labelled"
           " images of it (+100 per retained class) on the frozen representation.", "",
           "| system | " + " | ".join(f"{g}:{m}" for g, m in metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    order = ["S0full", "oracle", "S6", "S3", "S3scr", "gate_S4", "gate_S3"]
    for s in [x for x in order if x in vals]:
        cells = []
        for g, m in metrics:
            v = vals[s].get(f"{g}:{m}", [])
            cells.append(f"{np.mean(v):.3f} ± {ci(v):.3f}" if v else "–")
        out.append(f"| {s} (n={len(vals[s]['mia:emb_lr'])}) | " + " | ".join(cells) + " |")
    out += ["", "## Paired difference vs the exact reference (system − reference; count where system > reference)", "",
            "| system − ref | " + " | ".join(f"{g}:{m}" for g, m in metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for s in [x for x in order if x in paired]:
        cells = []
        for g, m in metrics:
            v = np.asarray(paired[s].get(f"{g}:{m}", []))
            cells.append(f"{v.mean():+.3f} ({int((v > 0).sum())}/{len(v)})" if len(v) else "–")
        out.append(f"| {s} − {REF[s]} | " + " | ".join(cells) + " |")
    # CKA
    cka = defaultdict(lambda: defaultdict(list))
    for d in R.values():
        for pair, v in d["cka"].items():
            for k, x in v.items():
                cka[pair][k].append(x)
    floor = defaultdict(list)
    for c in range(10):
        files = {s: AUDIT_DIR / f"emb_seed{s}_del{c}.npz" for s in seeds}
        files = {s: f for s, f in files.items() if f.exists()}
        for a, b in itertools.combinations(sorted(files), 2):
            A, B = np.load(files[a]), np.load(files[b])
            for k in ("forget_test", "retain_test"):
                if k == "retain_test":
                    continue  # retain subsets are drawn per seed: not the same images
                floor[k].append(linear_cka(A[f"oracle__{k}"].astype(np.float32), B[f"oracle__{k}"].astype(np.float32)))
    out += ["", "## Linear CKA on the deleted class's test images (retained-class images as control)", "",
            "| pair | forget_test | retain_test |", "|---|---|---|"]
    for pair, v in cka.items():
        out.append(f"| {pair} | {np.mean(v['forget_test']):.4f} ± {ci(v['forget_test']):.4f} | "
                   f"{np.mean(v['retain_test']):.4f} ± {ci(v['retain_test']):.4f} |")
    if floor["forget_test"]:
        f = floor["forget_test"]
        out.append(f"| oracle seed a vs oracle seed b (noise floor, {len(f)} pairs) | {np.mean(f):.4f} ± {ci(f):.4f} | – |")
    ident = [d.get("S3_vs_scratch_embeddings_identical") for d in R.values() if "S3_vs_scratch_embeddings_identical" in d]
    s6a = [d["S6_rerun_pred_agreement"] for d in R.values() if "S6_rerun_pred_agreement" in d]
    out += ["", f"S3 vs scratch embeddings bitwise identical: {sum(ident)}/{len(ident)} requests.",
            f"S6 re-run vs reported S6 test predictions: mean agreement {np.mean(s6a):.4f}, identical in "
            f"{sum(a == 1.0 for a in s6a)}/{len(s6a)}." if s6a else ""]
    orc = sorted(C.RESULTS_RAW.glob("cifar10__S0oracle__*.json"))
    if orc:
        ag = [json.loads(f.read_text())["test_pred_agreement_with_reference"] for f in orc]
        out.append(f"Oracle re-runs vs run_s0 (25-27 Nov) test predictions: identical in {sum(a == 1.0 for a in ag)}/{len(ag)}, "
                   f"min agreement {min(ag):.4f}.")
    (C.ROOT / "results" / "residual_audit.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
