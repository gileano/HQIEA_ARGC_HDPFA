"""Wall-clock time of one 63,000-evaluation run per algorithm, one at a time on one pinned
P-core, all with the same compiled evaluator (no front tracking). Median of 3 seeds."""
import os
os.sched_setaffinity(0, {0})
from exp_common import *

tuned = json.load(open(RESULTS / "rev_tuned.json"))


def once(name, alg, seed):
    from pymoo.optimize import minimize
    from qiea import QIEA
    prob = CVRPProblem(load(name))
    t = time.perf_counter()
    if alg == "HQIEA":
        QIEA(prob, seed=seed, **tuned["HQIEA"]).run(max_evals=BUDGET)
    else:
        a, pop = make_baseline(alg, **tuned[alg])
        minimize(prob, a, ("n_gen", BUDGET // pop), seed=seed, verbose=False)
    return time.perf_counter() - t


if __name__ == "__main__":
    out = {}
    for n in ("A-n32-k5", "route2_199", "route1_334"):
        once(n, "HQIEA", 0)
        for alg in ("HQIEA", "NSGA-II", "SPEA2", "MOEA/D", "RVEA"):
            t = [once(n, alg, s) for s in range(3)]
            out[f"{n}|{alg}"] = t
            print(n, alg, np.round(t, 2), flush=True)
    json.dump(out, open(RESULTS / "rev_runtime.json", "w"))
