"""Design screen on the 3 tuning instances with tuning seeds (1000+), equal evaluations:
variation x objective normalization x restart trigger."""
from exp_common import *

V = ["angle", "angle+inv", "perm"]
R = {"none": dict(restart_patience=None), "size": {}, "accept": dict(restart_trigger="accept"),
     "periodic": dict(restart_trigger="periodic")}
jobs = [(n, f"{v}|{'norm' if z else 'raw'}|{r}", "QIEA", dict(variation=v, normalize=z, **kw), s, BUDGET)
        for n in TUNE for v in V for z in (False, True) for r, kw in R.items() for s in range(1000, 1015)]
if __name__ == "__main__":
    runs = run_all(jobs, "rev_design")
    for fr in ("F", "U"):
        df, _ = hv_table(runs, fr)
        t = df.pivot_table(index="label", columns="instance", values="hv")
        t = t / t.max()
        t["mean"] = t.mean(axis=1)
        print(fr, "\n", t.sort_values("mean", ascending=False).round(3).to_string())
    print(df.pivot_table(index="label", columns="instance", values="restarts").round(1).to_string())
    df.to_csv(RESULTS / "rev_design.csv", index=False)
