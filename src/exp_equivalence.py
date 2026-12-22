"""Check that every engine/parallel backend gives bit-identical fronts for one seed."""
import json, sys, time
from pathlib import Path
import numpy as np, numba
from problem import CVRPInstance, CVRPProblem
from procpool import ProcessEvaluator
from qiea import QIEA

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"

def main():
    ok = True
    for f in sorted(DATA.glob("*.json")):
        data = json.load(open(f)); inst = CVRPInstance(data)
        for variation in ("angle", "angle+inv"):
            G = 60
            ref = QIEA(CVRPProblem(inst, "python"), engine="python", variation=variation, seed=3).run(G)
            res = {"numba": QIEA(CVRPProblem(inst), variation=variation, seed=3).run(G)}
            numba.set_num_threads(8)
            res["threads"] = QIEA(CVRPProblem(inst, "threads"), threads=8, variation=variation, seed=3).run(G)
            pool = ProcessEvaluator(data, 126, inst.n - 1, 4)
            res["processes"] = QIEA(CVRPProblem(inst), evaluator=pool, variation=variation, seed=3).run(G)
            pool.close()
            same = {k: bool(np.array_equal(ref.F, r.F) and np.array_equal(ref.X, r.X)) for k, r in res.items()}
            ok &= all(same.values()); print(inst.name, variation, len(ref.F), same, flush=True)
    print("ALL IDENTICAL" if ok else "MISMATCH"); sys.exit(not ok)

if __name__ == "__main__":
    main()
