"""Oracle models for the residual audit (Stanford-review follow-up, 4 Dec): S0 retrained from scratch without class c,
WITH its checkpoint kept (run_s0 kept only the all-class base model, which S6 starts from).

Same code path, recipe and derived seeds as run_s0 (train_mono), so each model is a re-run of the S0 retrain already
reported. The script also compares its test predictions with those recorded by run_s0 (results/raw/..S0..): equal
predictions mean the MPS training was reproducible across days (25-27 Nov -> today), a second determinism check.
CIFAR-10 only. The timing is not used anywhere (TTC comes from run_s0).

Usage: .venv/bin/python -m src.audit_oracle --seed 0 [--classes all]
"""
import argparse
import json

import torch

from src import common as C
from src.run_s0 import Mono, train_mono
from src.run_s3 import evaluate
from src.system import Pool, Recipe


def oracle_path(seed: int, c: int):
    return C.CKPT_DIR / f"S0_seed{seed}" / f"oracle_del{c}.pt"


def load_mono(path):
    """Load a monolithic checkpoint (base.pt or oracle_del*.pt) as a Specialist on the device."""
    from src.system import Specialist
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Specialist(ck.get("seed", 0), 99, 3, ck.get("width", 1))
    for k in ck["order"]:
        m.head.add_class(k, ck.get("seed", 0))
    m.load_state_dict(ck["state"])
    return m.to(C.DEVICE).eval()


def main():
    assert C.DATASET == "cifar10"
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default="all")
    a = ap.parse_args()
    pool = Pool(C.load_split("repo")); r = Recipe(); log = lambda s: print(s, flush=True)
    for c in (range(10) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id("cifar10", "S0oracle", "resnet20mono", C.CLASSES[c], a.seed)
        ck = oracle_path(a.seed, c)
        if C.result_exists(eid) and ck.exists():
            continue
        keep = [k for k in range(10) if k != c]
        m, st = train_mono(pool, keep, a.seed, r, log)
        ck.parent.mkdir(parents=True, exist_ok=True)
        # head rows are initialised from derive_seed(seed, "head-row", c): the seed is stored so load_mono can rebuild them
        torch.save({"state": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "order": list(m.head.order),
                    "seed": a.seed, "deleted": [c]}, ck)
        ev = evaluate(Mono(m.eval(), keep), pool, deleted=[c])
        ref = json.loads(C.result_path(C.exp_id("cifar10", "S0", "resnet20mono", C.CLASSES[c], a.seed)).read_text())
        pa, pb = ev["gate"]["pred"], ref["eval"]["gate"]["pred"]
        same = sum(x == y for x, y in zip(pa, pb))
        C.write_result(eid, {"recipe": r.__dict__, "deleted": [c], "train": {k: v for k, v in st.items() if k != "history"},
                             "epochs_reference": ref["deletion"]["epochs"], "epochs": st["epochs"],
                             "retain_acc": ev["gate"]["retain_acc"], "retain_acc_reference": ref["eval"]["gate"]["retain_acc"],
                             "test_pred_agreement_with_reference": same / len(pa), "test_pred_identical": same == len(pa),
                             "reference_environment": ref.get("environment"), "checkpoint": str(ck.relative_to(C.ROOT))})
        log(f"wrote {eid}: {st['epochs']} ep (ref {ref['deletion']['epochs']}), agreement with run_s0 {same / len(pa):.4f}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
