"""Does more time help? Tuned HQIEA with 10x the evaluations (630,000), scored with the
reference points of the final campaign and relative to its best 63,000-evaluation mean."""
from exp_common import *
from exp_final import T
from exp_report import MAIN

if __name__ == "__main__":
    runs = run_all([(n, "HQIEA x10", "QIEA", T, s, 10 * BUDGET) for n in ALL[::-1] for s in range(30)], "rev_long", 6)
    base = []
    for g in ("qiea", "NSGA-II", "SPEA2", "MOEAD", "RVEA"):
        base += pickle.load(open(RESULTS / f"rev_final_{g}.pkl", "rb"))
    _, refs = hv_table(base, workers=6)
    main = [r for r in base if r["label"] in MAIN]
    hv = lambda r: _hv((np.minimum(r["F"], refs[r["instance"]]), refs[r["instance"]]))
    from exp_common import _hv
    from scipy.stats import mannwhitneyu
    for n in ALL:
        m = {l: [hv(r) for r in main if r["label"] == l and r["instance"] == n] for l in MAIN}
        x = [hv(r) for r in runs if r["instance"] == n]
        best = max(np.mean(v) for v in m.values())
        print(f"{n:12s} x1 {np.mean(m['HQIEA'])/best:.3f}  x10 {np.mean(x)/best:.3f} ",
              {l: f"{np.mean(v)/best:.3f} p={mannwhitneyu(x, v).pvalue:.0e}" for l, v in m.items() if l != "HQIEA"})
