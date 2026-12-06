"""Exact routing without retraining (review 3, Q6): untrained routers on the stored class-aware systems.

For K=2 (main S3 store) and K=5 (S3 K=5 store), seeds 0-2, the original system and every single-class deletion are
rebuilt from the lineage store (assert: nothing is trained) and evaluated with the retrained gate and four untrained
routers: max-softmax (S2 in the paper), max-cosine, energy (logsumexp of the specialist logits; Liu et al. 2020) and
lowest normalised entropy. An untrained router never saw any data, so a system using it is exact by construction (no
gate to retrain). Inference only; writes results/raw/cifar10__routingalt__<cfg>__del-none__s<seed>.json.
Usage: .venv/bin/python -m src.routing_alt --seed 0
"""
import argparse
import time

from src import common as C
from src.run_s3 import evaluate
from src.system import ErasureSystem, Pool, Store, SystemConfig

MODES = ("gate", "msp", "cosine", "energy", "entropy")
CFGS = {"K2": ("S3cap875nat", dict(num_shards=2)), "K5": ("S3cap875natK5sem", dict(num_shards=5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pool = Pool(C.load_split("repo")); log = lambda s: None
    for tag, (store_name, kw) in CFGS.items():
        eid = C.exp_id(C.DATASET, "routingalt", f"{tag}_v1", None, a.seed)
        if C.result_exists(eid):
            continue
        t0 = time.time()
        cfg = SystemConfig(seed=a.seed, **kw)
        store = Store(C.CKPT_DIR / f"{store_name}_seed{a.seed}")
        out = {"store": store_name, "modes": list(MODES), "requests": {}}
        for c in [None] + list(range(C.NUM_CLASSES)):
            s = ErasureSystem(cfg, pool, store, log=log)
            r = s.build() if c is None else s.delete([c])
            assert r["slices_trained"] == 0 and not r["gate_trained"], f"{store_name} incomplete for {c}: would train"
            ev = evaluate(s, pool, deleted=[] if c is None else [c], modes=MODES)
            out["requests"]["none" if c is None else str(c)] = {
                m: {k: v for k, v in ev[m].items() if k in ("retain_acc", "test_acc_all", "routing_acc_retain")
                    or k.startswith("forget_acc_")} for m in MODES}
        out["seconds"] = time.time() - t0
        C.write_result(eid, out)
        print(f"wrote {eid} ({out['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
