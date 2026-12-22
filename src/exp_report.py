"""All tables of the revised paper from results/rev_final_*.pkl. One reference point per
instance (1.1 x max over every final front of every arm) is shared by all tables."""
import sys
from exp_common import *
import pandas as pd
from scipy.stats import friedmanchisquare, kruskal, mannwhitneyu, spearmanr, wilcoxon

MAIN = ["HQIEA", "NSGA-II", "SPEA2", "MOEA/D", "RVEA"]


def holm(p):
    o, out, m = np.argsort(p), np.empty(len(p)), 0
    for r, i in enumerate(o):
        m = max(m, min(1, (len(p) - r) * p[i])); out[i] = m
    return out


def paired(d, a, b):
    """mean HV change of a over b [%] and Wilcoxon p, per instance (Holm over instances)."""
    rows = {n: (100 * (d[n][a].mean() / d[n][b].mean() - 1), wilcoxon(d[n][a], d[n][b]).pvalue) for n in d}
    ph = holm(np.array([v[1] for v in rows.values()]))
    return pd.DataFrame({n: [f"{v[0]:+.1f}%", f"{q:.1e}"] for (n, v), q in zip(rows.items(), ph)}, index=["change", "p"])


def main_table(d, names, title):
    print(f"\n== {title}")
    t = pd.DataFrame({n: d[n][names].mean() / d[n][names].mean().max() for n in d}).T
    print(t.round(3).to_string()); print("mean rank", t.rank(axis=1, ascending=False).mean().round(2).to_dict())
    for n in d:
        p = holm(np.array([mannwhitneyu(d[n][names[0]], d[n][b]).pvalue for b in names[1:]]))
        print(f"  {n:12s} KW p={kruskal(*[d[n][x] for x in names]).pvalue:.1e}  Holm MWU:", dict(zip(names[1:], [f"{x:.1e}" for x in p])))


if __name__ == "__main__":
    runs = []
    for g in ("qiea", "NSGA-II", "SPEA2", "MOEAD", "RVEA"):
        f = RESULTS / f"rev_final_{g}.pkl"
        if f.exists():
            runs += pickle.load(open(f, "rb"))
    print(len(runs), "runs; evaluations", {l: sorted({r["evals"] for r in runs if r["label"] == l})[:3] for l in {r["label"] for r in runs}})
    names = [m for m in MAIN if any(r["label"] == m for r in runs)]
    P = {}
    for front, tag in (("F", "returned front"), ("U", "all evaluated"), ("4", "returned front without f3")):
        if front == "4":
            for r in runs:
                r["4"] = r["F"][:, [0, 1, 3, 4]]
        df, refs = hv_table(runs, front)
        d = P[front] = {n: df[df.instance == n].pivot(index="seed", columns="label", values="hv") for n in ALL}
        if front == "F":
            df.to_csv(RESULTS / "rev_final.csv", index=False); keep = df
        main_table(d, names, f"tuned, {tag}")
        if front == "F":
            main_table(d, [names[0]] + [m + " default" for m in names[1:]], "tuned HQIEA vs DEFAULT baselines")
            main_table(d, ["HQIEA default"] + [m + " default" for m in names[1:]], "all default")
        for a, b in (("HQIEA default", "HQIEA default|none"), ("HQIEA default|accept", "HQIEA default|none"),
                     ("HQIEA default|periodic", "HQIEA default|none"), ("HQIEA default", "HQIEA default|periodic"),
                     ("HQIEA default|none, no ARGC", "HQIEA default|none"), ("HQIEA default|no ARGC", "HQIEA default"),
                     ("HQIEA default", "HQIEA default|none, no ARGC"),
                     ("HQIEA|no ARGC", "HQIEA"), ("HQIEA", "HQIEA|none"), ("HQIEA", "HQIEA default"),
                     ("Perm default", "HQIEA default"), ("Perm default|none", "HQIEA default|none"),
                     ("Perm", "HQIEA"), ("Perm|none", "HQIEA"), ("Perm|none", "Perm")):
            if front != "4":
                print(f"\n{a}  vs  {b}\n", paired(d, a, b).to_string())
        if len(names) == 5:
            print("\nPerm|none relative to best of the five:", {n: round(d[n]["Perm|none"].mean() / d[n][names].mean().max(), 3) for n in d})
    print("\n", keep.pivot_table(index="label", columns="instance", values="size").round(0).to_string())
    print("\nARGC firing % and restarts\n", keep.assign(f=100 * keep.boosts / keep.gens).pivot_table(index="label", columns="instance", values=["f", "restarts"]).round(0).to_string())
    print("\n== distinct vehicle counts per returned front (median, max) and range")
    for m in names:
        print(m, {n: (int(g.n_K.median()), int(g.n_K.max()), int(g.K_min.min()), int(g.K_max.max())) for n, g in keep[keep.label == m].groupby("instance")})
    print("\n== Spearman correlation, 20k random permutations | pooled front of the best baseline runs")
    for n in ALL:
        rng = np.random.default_rng(0); I = load(n); o = {}
        CVRPProblem(I)._evaluate(np.array([rng.permutation(I.n - 1) for _ in range(20000)]), o)
        fr = np.vstack([r["F"] for r in runs if r["instance"] == n and r["label"] == names[-1]])
        c1, c2 = spearmanr(o["F"]).statistic, spearmanr(fr).statistic
        pr = [(0, 1), (1, 2), (0, 3), (1, 3), (0, 4), (1, 4)]
        print(f"{n:12s}", " ".join(f"f{a+1}f{b+1}:{c1[a, b]:.2f}|{c2[a, b]:.2f}" for a, b in pr))
