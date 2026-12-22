"""
Shared harness for the revision experiments (results/rev_*). One job = one run of one
algorithm configuration under a fixed EVALUATION budget; jobs run in parallel processes.

Each run is stored with two fronts: `F`, what the algorithm returns, and `U`, the
non-dominated set of everything it evaluated, recorded outside the algorithm in the same
way for all of them (so no algorithm profits from having its own external archive).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import fast  # noqa: E402
from problem import CVRPInstance, CVRPProblem  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
ALL = ["A-n32-k5", "A-n33-k5", "E-n101-k8", "M-n200-k16", "route2_199", "route3_202", "route1_334"]
TUNE = ["A-n32-k5", "E-n101-k8", "route2_199"]
BUDGET = 63000  # = 126 x 500
_cache = {}


class Tracked(CVRPProblem):
    """CVRPProblem that also keeps the non-dominated set of all evaluated points."""

    def reset(self):
        self.A, self.nA, self.count = np.empty((256, 5)), 0, 0

    def _evaluate(self, X, out, *args, **kwargs):
        super()._evaluate(X, out)
        self.count += len(X)
        self.A, self.nA, _ = fast.nd_insert(self.A, self.nA, out["F"])


def load(name):
    if name not in _cache:
        _cache[name] = CVRPInstance.from_file(BASE / "data" / "processed" / f"{name}.json")
    return _cache[name]


def make_baseline(kind, n_obj=5, pop=None, cx=1.0, mut=1.0, nb=15, pnb=0.9, decomp="pbi",
                  alpha=2.0, adapt=0.1):
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.rvea import RVEA
    from pymoo.algorithms.moo.spea2 import SPEA2
    from pymoo.decomposition.pbi import PBI
    from pymoo.decomposition.tchebicheff import Tchebicheff
    from pymoo.operators.crossover.ox import OrderCrossover
    from pymoo.operators.mutation.inversion import InversionMutation
    from pymoo.operators.sampling.rnd import PermutationRandomSampling
    from pymoo.util.ref_dirs import get_reference_directions

    ops = dict(sampling=PermutationRandomSampling(), crossover=OrderCrossover(prob=cx),
               mutation=InversionMutation(prob=mut))
    W = get_reference_directions("das-dennis", n_obj, n_partitions=5)
    if kind == "NSGA-II":
        return NSGA2(pop_size=pop or 126, **ops), pop or 126
    if kind == "SPEA2":
        return SPEA2(pop_size=pop or 126, **ops), pop or 126
    if kind == "MOEA/D":
        d = PBI() if decomp == "pbi" else Tchebicheff()
        return MOEAD(ref_dirs=W, n_neighbors=nb, prob_neighbor_mating=pnb, decomposition=d, **ops), 126
    return RVEA(ref_dirs=W, alpha=alpha, adapt_freq=adapt, **ops), 126


def run_job(job):
    """job = (instance, label, kind, params, seed, budget)"""
    name, label, kind, params, seed, budget = job
    inst = load(name)
    prob = Tracked(inst)
    prob.reset()
    t0 = time.perf_counter()
    extra = {}
    if kind == "QIEA":
        from qiea import QIEA

        a = QIEA(prob, seed=seed, **params)
        res = a.run(max_evals=budget)
        extra = dict(restarts=a.n_restarts, boosts=a.n_boosts, gens=a.n_gen)
    else:
        from pymoo.optimize import minimize

        algo, pop = make_baseline(kind, **params)
        res = minimize(prob, algo, ("n_gen", budget // pop), seed=seed, verbose=False)
    F, X = np.atleast_2d(res.F), np.atleast_2d(res.X)
    K = [len(inst.decode(x.astype(int))) for x in X]
    return dict(instance=name, label=label, seed=seed, F=F, U=prob.A[: prob.nA].copy(), K=K,
                evals=prob.count, time=time.perf_counter() - t0, **extra)


def run_all(jobs, out, workers=14):
    """Run jobs in parallel; results go to results/<out>.pkl. Finished jobs are reused."""
    path = RESULTS / f"{out}.pkl"
    done = {}
    if path.exists():
        done = {(r["instance"], r["label"], r["seed"]): r for r in pickle.load(open(path, "rb"))}
    todo = [j for j in jobs if (j[0], j[1], j[4]) not in done]
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(run_job, j) for j in todo]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                done[(r["instance"], r["label"], r["seed"])] = r
                if i % 200 == 0:
                    print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        pickle.dump(list(done.values()), open(path, "wb"))
    print(f"{out}: {len(todo)} runs in {time.time() - t0:.0f}s", flush=True)
    keys = {(j[0], j[1], j[4]) for j in jobs}
    return [r for k, r in done.items() if k in keys]


def _hv(args):
    from pymoo.indicators.hv import HV

    F, ref = args
    return float(HV(ref_point=ref)(F))


def hv_table(runs, front="F", workers=14):
    """DataFrame instance/label/seed/hv; reference = 1.1 x max over all runs given."""
    import pandas as pd

    refs = {}
    for n in {r["instance"] for r in runs}:
        refs[n] = np.max([r[front].max(0) for r in runs if r["instance"] == n], axis=0) * 1.1
    with ProcessPoolExecutor(workers) as ex:
        hv = list(ex.map(_hv, [(r[front], refs[r["instance"]]) for r in runs], chunksize=8))
    rows = [{k: v for k, v in r.items() if k not in ("F", "U", "K")} | dict(
        hv=h, size=len(r[front]), n_K=len(set(r["K"])), K_min=min(r["K"]), K_max=max(r["K"]))
        for r, h in zip(runs, hv)]
    return pd.DataFrame(rows), refs
