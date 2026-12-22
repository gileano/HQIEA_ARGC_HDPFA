"""Robustness: the whole comparison re-optimized WITHOUT f3 (distance, time, emissions,
balance). Das-Dennis with 7 partitions in 4-D gives 120 weights; 63,000 evaluations."""
import sys
import exp_common as C
from exp_common import *


class Four(CVRPProblem):
    def __init__(self, inst):
        super().__init__(inst)
        self.n_obj = 4

    def _evaluate(self, X, out, *a, **k):
        super()._evaluate(X, out)
        out["F"] = np.ascontiguousarray(out["F"][:, [0, 1, 3, 4]])


def job(j):
    from pymoo.algorithms.moo import moead, rvea  # noqa: F401
    from pymoo.optimize import minimize
    from pymoo.util import ref_dirs as rd
    from qiea import QIEA
    name, alg, params, seed = j
    P = Four(load(name))
    if alg in ("HQIEA", "Perm|none"):
        F = QIEA(P, seed=seed, **params).run(max_evals=BUDGET).F
    else:
        orig = rd.get_reference_directions
        rd.get_reference_directions = lambda m, n, n_partitions: orig(m, n, n_partitions=7)
        algo, pop = make_baseline(alg, n_obj=4, **params)
        rd.get_reference_directions = orig
        pop = 120 if alg in ("MOEA/D", "RVEA") else pop
        F = minimize(P, algo, ("n_gen", BUDGET // pop), seed=seed, verbose=False).F
    return dict(instance=name, label=alg, seed=seed, F=np.atleast_2d(F), K=[0])


if __name__ == "__main__":
    t = json.load(open(RESULTS / "rev_tuned.json"))
    arms = {**{a: t[a] for a in ("MOEA/D", "SPEA2", "NSGA-II", "RVEA", "HQIEA")},
            "Perm|none": {**t["HQIEA"], "variation": "perm", "restart_patience": None}}
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else ALL
    jobs = [(n, a, p, s) for a, p in arms.items() for n in names[::-1] for s in range(seeds)]
    with ProcessPoolExecutor(14 if seeds > 2 else 4) as ex:
        runs = list(ex.map(job, jobs))
    df, _ = hv_table(runs, workers=4)
    if seeds > 2:
        df.to_csv(RESULTS / "rev_four.csv", index=False)
    five = [a for a in arms if a != "Perm|none"]
    m = df.pivot_table(index="instance", columns="label", values="hv").reindex(names)
    print(m.div(m[five].max(axis=1), axis=0).round(3).to_string())
