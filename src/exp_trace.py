"""HV of the archive against evaluations for the QIEA variants, 10 seeds, 3 instances.
Curves are scaled by the best final mean per instance. Output: results/rev_trace.csv"""
from exp_common import *
from exp_final import QIEA_ARMS
from qiea import QIEA

ARMS = ["HQIEA default|none", "HQIEA default|none, no ARGC", "HQIEA default", "Perm default|none"]
EVERY = 20


def job(j):
    n, arm, seed = j
    a, out = QIEA(CVRPProblem(load(n)), seed=seed, **QIEA_ARMS[arm]), []
    k = [0]

    def cb(q):
        k[0] += 1
        if k[0] % EVERY == 1 or q.n_evals + q.H > BUDGET:
            out.append((q.n_evals, np.array(q.archive_F)))
    a.run(max_evals=BUDGET, callback=cb)
    return n, arm, seed, out


if __name__ == "__main__":
    import pandas as pd
    jobs = [(n, a, s) for n in ("A-n32-k5", "route2_199", "route1_334") for a in ARMS for s in range(10)]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(job, jobs))
        ref = {n: np.max([F.max(0) for m, _, _, o in res if m == n for _, F in o], axis=0) * 1.1 for n, _, _ in jobs}
        flat = [(n, a, s, e, F) for n, a, s, o in res for e, F in o]
        hv = list(ex.map(__import__("exp_common")._hv, [(F, ref[n]) for n, _, _, _, F in flat], chunksize=16))
    pd.DataFrame([(n, a, s, e, h) for (n, a, s, e, _), h in zip(flat, hv)],
                 columns=["instance", "arm", "seed", "evals", "hv"]).to_csv(RESULTS / "rev_trace.csv", index=False)
