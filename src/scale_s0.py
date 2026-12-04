"""Scale study, monolithic side: S0 with a wider trunk (ResNet-20 x width), full retrain per deleted class, AND the
time-budget curve of the same run (stopped S0) recorded on the fly.

Why one run gives both: the budget hook only evaluates; it does not change training (as src.s0_budget). After every
epoch E the best-so-far checkpoint (the _fit rule) is the current model if validation improved, otherwise the previous
best, so the test set is evaluated only when validation improves. TTC at E = training + validation time of epochs
1..E, minus the hook's own time; the full-retrain TTC subtracts the hook time as well. A stopped S0 at budget T is then
read off this curve (largest E with TTC(E) <= T), exactly the run src.s0_budget would make, without a second run.

Exact: trained on D \\ D_c only (same lineage argument as S0).
Usage: .venv/bin/python -m src.scale_s0 --seed 0 --width 4 [--classes all]
"""
import argparse
import time

import torch

from src import common as C
from src.run_s0 import Mono, train_mono
from src.run_s3 import mia_scores
from src.system import Pool, Recipe


def main():
    from src.run_s3 import evaluate
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--classes", default="all")
    a = ap.parse_args()
    pool = Pool(C.load_split("repo")); r = Recipe(); log = lambda s: print(s, flush=True)
    sysname, cfg = f"S0w{a.width}", f"resnet20x{a.width}mono"
    base = C.exp_id(C.DATASET, sysname, cfg, None, a.seed)
    ck = C.CKPT_DIR / f"{C.DS_TAG}{sysname}_seed{a.seed}" / "base.pt"
    if not C.result_exists(base) or not ck.exists():
        m, st = train_mono(pool, list(range(C.NUM_CLASSES)), a.seed, r, log, width=a.width)
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "order": list(m.head.order),
                    "seed": a.seed, "width": a.width}, ck)
        if not C.result_exists(base):
            C.write_result(base, {"recipe": r.__dict__, "width": a.width, "train": st,
                                  "eval": evaluate(Mono(m, list(range(C.NUM_CLASSES))), pool), "params": C.count_params(m)})
            log(f"wrote {base}: {st['epochs']} epochs {st['seconds']:.0f}s")
    for c in (range(C.NUM_CLASSES) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id(C.DATASET, sysname, cfg, C.CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        keep = [k for k in range(C.NUM_CLASSES) if k != c]
        st = {"best": -1.0, "epoch": 0, "overhead": 0.0, "t0": None, "last": None, "points": []}

        def hook(model, acc):
            C.sync(); t_in = time.perf_counter()
            st["epoch"] += 1
            if acc > st["best"] + r.min_delta:  # same rule as _fit: the current model becomes the best checkpoint
                st["best"] = acc
                was = model.training; model.eval()
                ev = evaluate(Mono(model, keep), pool, deleted=[c], modes=("gate",))["gate"]
                model.train(was)
                st["last"] = {"retain_acc": ev["retain_acc"], "forget_acc": ev[f"forget_acc_{c}"]}
            st["points"].append({"epochs": st["epoch"], "ttc_seconds": t_in - st["t0"] - st["overhead"],
                                 "best_val_acc": st["best"], **st["last"]})
            C.sync(); st["overhead"] += time.perf_counter() - t_in

        C.sync(); st["t0"] = time.perf_counter()
        m, fit = train_mono(pool, keep, a.seed, r, log, hook=hook, width=a.width)
        ttc = fit["seconds"] - st["overhead"]
        sysm = Mono(m, keep)
        torch.save({"state": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "order": list(m.head.order),
                    "seed": a.seed, "width": a.width}, ck.parent / f"oracle_del{c}.pt")  # exact reference for a scale audit
        C.write_result(eid, {"recipe": r.__dict__, "width": a.width, "deleted": [c],
                             "deletion": {**fit, "ttc_seconds": ttc, "hook_seconds": st["overhead"]},
                             "eval": evaluate(sysm, pool, deleted=[c]), "mia_scores": mia_scores(sysm, pool, c),
                             "budget_points": st["points"]})
        log(f"wrote {eid}: TTC {ttc:.0f}s ({fit['epochs']} ep, hook {st['overhead']:.0f}s)")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
