"""Equal tuning effort for all five algorithms: default + 11 random configurations each,
3 tuning instances x 6 tuning seeds, equal evaluations. Winner = best mean relative HV.
Usage: python exp_tune.py [algorithm ...]"""
import sys
from exp_common import *

SPACE = {
    "HQIEA": dict(theta_scale=[0.5, 1.0, 2.0], mutation_scale=[0.5, 1.0, 2.0], neighborhood_size=[10, 15, 20],
                  restart_patience=[5, 10, 20], restart_fraction=[0.25, 0.5, 0.75], normalize=[False, True],
                  restart_trigger=["size", "accept", "periodic"]),
    "NSGA-II": dict(pop=[80, 126, 200], cx=[0.7, 0.9, 1.0], mut=[0.2, 0.5, 0.8, 1.0]),
    "SPEA2": dict(pop=[80, 126, 200], cx=[0.7, 0.9, 1.0], mut=[0.2, 0.5, 0.8, 1.0]),
    "MOEA/D": dict(nb=[10, 15, 20, 30], pnb=[0.7, 0.9, 1.0], decomp=["pbi", "tch"], cx=[0.7, 0.9, 1.0],
                   mut=[0.2, 0.5, 0.8, 1.0]),
    "RVEA": dict(alpha=[1.0, 2.0, 4.0], adapt=[0.05, 0.1, 0.2], cx=[0.7, 0.9, 1.0], mut=[0.2, 0.5, 0.8, 1.0]),
}


def configs(alg, n=12):
    rng, out = np.random.default_rng(7), [{}]
    while len(out) < n:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE[alg].items()}
        if c not in out:
            out.append(c)
    return out


def jobs_for(alg):
    kind = "QIEA" if alg == "HQIEA" else alg
    return [(n, f"{alg}#{i}", kind, c, s, BUDGET) for n in TUNE for i, c in enumerate(configs(alg))
            for s in range(1000, 1006)]


if __name__ == "__main__":
    algs = sys.argv[1:] or list(SPACE)
    best = {}
    for alg in algs:
        runs = run_all(jobs_for(alg), "rev_tune_" + alg.replace("/", ""))
        df, _ = hv_table(runs)
        t = df.pivot_table(index="label", columns="instance", values="hv")
        t = (t / t.max()).mean(axis=1)
        i = int(t.idxmax().split("#")[1])
        best[alg] = configs(alg)[i]
        print(alg, "default", round(t[f"{alg}#0"], 3), "best", i, round(t.max(), 3), best[alg], flush=True)
    if len(algs) == len(SPACE):
        json.dump(best, open(RESULTS / "rev_tuned.json", "w"), indent=1)
