"""ARGC ablation and sensitivity to its multipliers (rotation, mutation), angle variation.
Restart off, so ARGC is the only stagnation escape. 3 instances x 30 tuning seeds."""
from exp_common import *
from scipy.stats import wilcoxon

M = [(1, 1), (2, 3), (3, 5), (5, 8)]
jobs = [(n, f"tol={tol:g} x{a}/x{b}", "QIEA", dict(restart_patience=None, diversity_stagnation_tol=tol,
         rotation_boost_multiplier=float(a), mutation_boost_multiplier=float(b)), s, BUDGET)
        for n in TUNE for tol in (1e-3, 3e-3) for a, b in M if not (tol > 1e-3 and (a, b) == (1, 1))
        for s in range(1000, 1030)]
if __name__ == "__main__":
    df, _ = hv_table(run_all(jobs, "rev_argc", 5), workers=5)
    df.to_csv(RESULTS / "rev_argc.csv", index=False)
    df["fire_pct"] = 100 * df.boosts / df.gens
    for n in TUNE:
        d = df[df.instance == n].pivot(index="seed", columns="label", values="hv")
        off = d["tol=0.001 x1/x1"]
        fire = df[df.instance == n].groupby("label").fire_pct.mean()
        for c in d:
            p = 1.0 if c == off.name else wilcoxon(d[c], off).pvalue
            print(f"{n:12s} {c:18s} HV vs off {100 * (d[c].mean() / off.mean() - 1):+6.1f}%  p={p:.3f}  fires {fire[c]:.1f}%")
