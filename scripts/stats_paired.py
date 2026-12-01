"""stats_paired.py -- regenerate every p-value of the result tables (Tables 6-10 and 13-17) of the pSigLU manuscript from results/*.csv.

usage:  python scripts/stats_paired.py [results_dir]        (default: results)

Tests, as stated in Section 4 of the manuscript (revised version):
  * accuracies of activations trained in the same job      -> two-sided paired t-test matched by seed
  * error metrics (Sobolev, Eikonal) in the same job        -> two-sided Wilcoxon signed-rank test matched by seed
  * comparisons that cross training jobs (ResNet-18 arm of the two-by-two design, tail-index sweeps)
                                                            -> Welch's t-test (accuracy) / Mann-Whitney U (errors)
  * Holm-Bonferroni correction within each table (or within each column where the manuscript says so)
Output: a plain-text report on stdout; the same report is written to stats_paired_output.txt.
ASCII-only source."""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

R = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = []


def say(s=""):
    print(s); OUT.append(s)


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj


def load(name):
    return pd.read_csv(os.path.join(R, name))


def pivot(df, index="seed", col="activation", val="final_acc"):
    return df.pivot(index=index, columns=col, values=val)


def fmt(p):
    return "<0.001" if p < 0.001 else "%.3f" % p


BASE = ["laplu", "relu", "gelu", "swish", "elu"]
LAB = {"psiglu": "pSigLU", "laplu": "LapLU", "relu": "ReLU", "gelu": "GELU", "swish": "Swish", "elu": "ELU",
       "psiglus2": "pSigLU_2,2", "laplub05": "LapLU_1/2", "laplub0p5": "LapLU_1/2"}

# ----------------------------------------------------------------------------- Table 6: compact networks, paired t
say("=" * 100); say("TABLE 6  pSigLU (p = 2) against each baseline, compact networks: paired t-test, Holm across 30 tests")
frames = [load("main_mnist_cifar10_cifar100_15seeds.csv"), load("fashionmnist_svhn_15seeds.csv"), load("tinyimagenet_15seeds.csv")]
cls = pd.concat(frames)
rows = []
for ds in ["mnist", "fashionmnist", "svhn", "cifar10", "cifar100", "tinyimagenet"]:
    P = pivot(cls[cls.dataset == ds]) * 100
    for b in BASE:
        d = P["psiglu"] - P[b]
        rows.append(dict(dataset=ds, base=b, delta=d.mean(), p=stats.ttest_rel(P["psiglu"], P[b]).pvalue))
t6 = pd.DataFrame(rows); t6["p_holm"] = holm(t6.p); t6["sig"] = np.where(t6.p_holm < 0.05, "++", "")
for ds in t6.dataset.unique():
    s = t6[t6.dataset == ds]
    say("  %-13s " % ds + "  ".join("%s %+.2f (%s)%s" % (LAB[r.base], r.delta, fmt(r.p), r.sig) for r in s.itertuples()))

# ----------------------------------------------------------------------------- Table 7: ResNet-18, paired t
say("=" * 100); say("TABLE 7  ResNet-18: paired t-test pSigLU - baseline, Holm across 10 tests")
rn = load("resnet18_cifar_15seeds.csv"); rows = []
for ds in ["cifar10", "cifar100"]:
    P = pivot(rn[rn.dataset == ds]) * 100
    for b in BASE:
        rows.append(dict(dataset=ds, base=b, delta=(P["psiglu"] - P[b]).mean(), p=stats.ttest_rel(P["psiglu"], P[b]).pvalue))
t7 = pd.DataFrame(rows); t7["p_holm"] = holm(t7.p); t7["sig"] = np.where(t7.p_holm < 0.05, "++", "")
for ds in t7.dataset.unique():
    s = t7[t7.dataset == ds]
    say("  %-9s " % ds + "  ".join("%s %+.2f (%s)%s" % (LAB[r.base], r.delta, fmt(r.p), r.sig) for r in s.itertuples()))

# ----------------------------------------------------------------------------- Table 8: Sobolev, Wilcoxon per baseline column
say("=" * 100); say("TABLE 8  Sobolev gradient-matching MSE: Wilcoxon signed-rank vs pSigLU, Holm within each baseline column (15 tests)")
rows = []
for lam in ["0.1", "0.3", "1", "3", "10"]:
    d = load("sobolev_lambda%s_20seeds.csv" % lam)
    for task in ["sin1d", "gauss1d", "sincos2d"]:
        P = pivot(d[d.task == task], val="grad_mse")
        for b in BASE:
            rows.append(dict(lam=lam, task=task, base=b, ratio=P[b].mean() / P["psiglu"].mean(),
                             p=stats.wilcoxon(P["psiglu"], P[b]).pvalue))
t8 = pd.DataFrame(rows)
for b in BASE:
    m = t8.base == b; t8.loc[m, "p_holm"] = holm(t8.loc[m, "p"])
t8["sig"] = np.where(t8.p_holm < 0.05, "*", "")
for (lam, task), s in t8.groupby(["lam", "task"], sort=False):
    say("  lam=%-4s %-9s " % (lam, task) + "  ".join("%s x%.2f (%s)%s" % (LAB[r.base], r.ratio, fmt(r.p), r.sig) for r in s.itertuples()))

# ----------------------------------------------------------------------------- Tables 9, 10: Eikonal, Wilcoxon, Holm across 15 tests
for tab, shape in [(9, "circle"), (10, "roundedbox")]:
    say("=" * 100); say("TABLE %d  Eikonal %s: Wilcoxon signed-rank vs pSigLU, Holm across the 15 tests of the table" % (tab, shape))
    e = load("eikonal_%s_10seeds.csv" % shape); rows = []
    for met in ["sdf_mae", "eikonal_res", "surface_err"]:
        P = pivot(e, val=met)
        for b in BASE:
            rows.append(dict(metric=met, base=b, ratio=P[b].mean() / P["psiglu"].mean(), p=stats.wilcoxon(P["psiglu"], P[b]).pvalue))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); t["sig"] = np.where(t.p_holm < 0.05, "*", "")
    for met, s in t.groupby("metric", sort=False):
        say("  %-12s " % met + "  ".join("%s x%.2f (%s)%s" % (LAB[r.base], r.ratio, fmt(r.p), r.sig) for r in s.itertuples()))

# ----------------------------------------------------------------------------- Table 13: two-by-two, Eikonal (Wilcoxon, 16 tests) + ResNet (Welch, 4 tests)
say("=" * 100); say("TABLE 13  tail x curvature, Eikonal columns: Wilcoxon signed-rank, Holm across 16 tests (one job per shape)")
pairs = [("psiglu", "psiglus2", "curvature, power-law pair"), ("laplub0p5", "laplu", "curvature, exponential pair"),
         ("psiglu", "laplub0p5", "tail, f''(0) = 2"), ("psiglus2", "laplu", "tail, f''(0) = 1")]
rows = []
for shape in ["circle", "roundedbox"]:
    e = load("eikonal_%s_mirror_10seeds.csv" % shape)
    for met in ["sdf_mae", "eikonal_res"]:
        P = pivot(e, val=met)
        for a, b, lab in pairs:
            rows.append(dict(shape=shape, metric=met, pair="%s vs %s" % (LAB[a], LAB[b]), kind=lab,
                             ratio=P[a].mean() / P[b].mean(), p=stats.wilcoxon(P[a], P[b]).pvalue))
t13 = pd.DataFrame(rows); t13["p_holm"] = holm(t13.p); t13["sig"] = np.where(t13.p_holm < 0.05, "*", "")
for r in t13.itertuples():
    say("  %-10s %-12s %-26s %-28s ratio %.3f  p %s  Holm %s %s" % (r.shape, r.metric, r.pair, r.kind, r.ratio, fmt(r.p), fmt(r.p_holm), r.sig))
say("TABLE 13  ResNet-18 columns: Welch t-test across jobs, Holm across the 4 curvature tests")
main = load("resnet18_cifar_15seeds.csv"); sc = load("resnet18_cifar_scaled_15seeds.csv"); mi = load("resnet18_cifar_mirror_15seeds.csv")
allr = pd.concat([main, sc, mi]); rows = []
for ds in ["cifar10", "cifar100"]:
    g = allr[allr.dataset == ds]
    acc = lambda a: g[g.activation == a].final_acc.values * 100
    for a, b, lab in [("psiglu", "psiglus2", "power-law pair"), ("laplub05", "laplu", "exponential pair")]:
        rows.append(dict(dataset=ds, pair="%s vs %s" % (LAB[a], LAB[b]), kind=lab, delta=acc(a).mean() - acc(b).mean(),
                         p=stats.ttest_ind(acc(a), acc(b), equal_var=False).pvalue))
    for a, b, lab in [("psiglu", "laplub05", "tail, f''(0) = 2"), ("psiglus2", "laplu", "tail, f''(0) = 1")]:
        say("  %-9s %-26s %-18s delta %+.2f pp (tail difference, within the cross-job resolution, not tested)" % (ds, "%s vs %s" % (LAB[a], LAB[b]), lab, acc(a).mean() - acc(b).mean()))
tr = pd.DataFrame(rows); tr["p_holm"] = holm(tr.p); tr["sig"] = np.where(tr.p_holm < 0.05, "++", "")
for r in tr.itertuples():
    say("  %-9s %-26s %-18s delta %+.2f pp  Welch p %s  Holm %s %s" % (r.dataset, r.pair, r.kind, r.delta, fmt(r.p), fmt(r.p_holm), r.sig))

# ----------------------------------------------------------------------------- Table 14: two-by-two, compact network (paired t, 8 tests) + main effects
say("=" * 100); say("TABLE 14  tail x curvature, compact network: paired t-test, Holm across 8 tests; main effects with the seed as block")
c = load("compact_cifar_curvature_15seeds.csv"); rows = []
for ds in ["cifar10", "cifar100"]:
    P = pivot(c[c.dataset == ds]) * 100
    for a, b, lab in [("psiglus2", "psiglu", "curvature, power-law pair"), ("laplu", "laplub05", "curvature, exponential pair"),
                      ("psiglus2", "laplu", "tail, f''(0) = 1"), ("psiglu", "laplub05", "tail, f''(0) = 2")]:
        rows.append(dict(dataset=ds, pair="%s vs %s" % (LAB[a], LAB[b]), kind=lab, delta=(P[a] - P[b]).mean(), p=stats.ttest_rel(P[a], P[b]).pvalue))
t14 = pd.DataFrame(rows); t14["p_holm"] = holm(t14.p); t14["sig"] = np.where(t14.p_holm < 0.05, "+", "")
for r in t14.itertuples():
    say("  %-9s %-28s %-28s delta %+.2f pp  p %s  Holm %s %s" % (r.dataset, r.pair, r.kind, r.delta, fmt(r.p), fmt(r.p_holm), r.sig))
me = []
for ds in ["cifar10", "cifar100"]:
    P = pivot(c[c.dataset == ds]) * 100
    tail = ((P["psiglus2"] - P["laplu"]) + (P["psiglu"] - P["laplub05"])) / 2
    curv = ((P["psiglu"] - P["psiglus2"]) + (P["laplub05"] - P["laplu"])) / 2
    inter = (P["psiglu"] - P["psiglus2"]) - (P["laplub05"] - P["laplu"])
    me.append((ds, "tail (power law - exponential)", tail)); me.append((ds, "curvature (2 - 1)", curv))
    say("  %-9s interaction p = %.3f" % (ds, stats.ttest_1samp(inter, 0).pvalue))
pm = holm([stats.ttest_1samp(v, 0).pvalue for _, _, v in me])
for (ds, lab, v), ph in zip(me, pm):
    say("  %-9s main effect %-32s %+.2f +/- %.2f pp (%d of %d seeds positive)  p %s  Holm %s" % (ds, lab, v.mean(), v.std(ddof=1), (v > 0).sum(), len(v), fmt(stats.ttest_1samp(v, 0).pvalue), fmt(ph)))

# ----------------------------------------------------------------------------- Table 15: learning-rate sensitivity (paired t within each learning rate; descriptive)
say("=" * 100); say("TABLE 15  learning-rate sensitivity: mean +/- std (5 seeds) and paired t-test pSigLU - baseline at each learning rate")
lr = load("lr_sensitivity_cifar_5seeds.csv")
for ds in ["cifar100", "cifar10"]:
    s = lr[lr.dataset == ds]
    m = (s.groupby(["activation", "lr"]).final_acc.mean() * 100).unstack()
    sd = (s.groupby(["activation", "lr"]).final_acc.std(ddof=1) * 100).unstack()
    for a in ["psiglu", "laplu", "gelu", "elu", "relu"]:
        say("  %-9s %-7s " % (ds, LAB[a]) + "  ".join("lr %g: %.2f +/- %.2f" % (l, m.loc[a, l], sd.loc[a, l]) for l in m.columns) + "   best lr %g" % m.loc[a].idxmax())
    for l in sorted(s.lr.unique()):
        P = pivot(s[s.lr == l]) * 100
        say("  %-9s lr %-6g " % (ds, l) + "  ".join("pSigLU-%s %+.2f (%s)" % (LAB[b], (P["psiglu"] - P[b]).mean(), fmt(stats.ttest_rel(P["psiglu"], P[b]).pvalue)) for b in ["laplu", "gelu", "elu", "relu"]))

# ----------------------------------------------------------------------------- Table 16: no batch normalisation (paired t, Holm across 4 tests)
say("=" * 100); say("TABLE 16  compact network without batch normalisation, CIFAR-100: paired t-test pSigLU - baseline, Holm across 4 tests")
nb = load("compact_cifar100_nobn_15seeds.csv"); P = pivot(nb) * 100; rows = []
for a in ["elu", "gelu", "laplu", "psiglu", "relu"]:
    say("  %-7s %.2f +/- %.2f" % (LAB[a], P[a].mean(), P[a].std(ddof=1)))
for b in ["elu", "gelu", "laplu", "relu"]:
    rows.append(dict(base=b, delta=(P["psiglu"] - P[b]).mean(), p=stats.ttest_rel(P["psiglu"], P[b]).pvalue))
t16 = pd.DataFrame(rows); t16["p_holm"] = holm(t16.p); t16["sig"] = np.where(t16.p_holm < 0.05, "++", "")
for r in t16.itertuples():
    say("  pSigLU - %-6s %+.2f pp  p %s  Holm %s %s" % (LAB[r.base], r.delta, fmt(r.p), fmt(r.p_holm), r.sig))

# ----------------------------------------------------------------------------- Table 17: Eikonal learning-rate sensitivity (Wilcoxon, Holm across 18 tests)
say("=" * 100); say("TABLE 17  Eikonal (circle) learning-rate sensitivity: Wilcoxon signed-rank pSigLU vs baseline at each lr, Holm across 18 tests")
el = load("eikonal_circle_lr_sensitivity_10seeds.csv"); rows = []
for a in ["psiglu", "laplu", "laplub0p5", "gelu"]:
    for l in sorted(el.lr.unique()):
        v = el[(el.activation == a) & np.isclose(el.lr, l)]
        say("  %-10s lr %-6g  sdf %.2f +/- %.2f (x1e-3)   residual %.2f +/- %.2f (x1e-4)" % (LAB.get(a, a), l, v.sdf_mae.mean() * 1e3, v.sdf_mae.std(ddof=1) * 1e3, v.eikonal_res.mean() * 1e4, v.eikonal_res.std(ddof=1) * 1e4))
for l in sorted(el.lr.unique()):
    d = el[np.isclose(el.lr, l)]
    for met in ["sdf_mae", "eikonal_res"]:
        P = pivot(d, val=met)
        for b in ["laplu", "laplub0p5", "gelu"]:
            rows.append(dict(lr=l, metric=met, base=b, ratio=P[b].mean() / P["psiglu"].mean(), p=stats.wilcoxon(P["psiglu"], P[b]).pvalue))
t17 = pd.DataFrame(rows); t17["p_holm"] = holm(t17.p); t17["sig"] = np.where(t17.p_holm < 0.05, "+", "")
for r in t17.itertuples():
    say("  lr %-6g %-12s pSigLU vs %-10s ratio %.2f  p %s  Holm %s %s" % (r.lr, r.metric, LAB.get(r.base, r.base), r.ratio, fmt(r.p), fmt(r.p_holm), r.sig))
for l in sorted(el.lr.unique()):
    d = el[np.isclose(el.lr, l)]
    for met in ["sdf_mae", "eikonal_res"]:
        P = pivot(d, val=met)
        say("  lr %-6g %-12s LapLU_1/2 vs LapLU_1 ratio %.2f  p %s" % (l, met, P["laplub0p5"].mean() / P["laplu"].mean(), fmt(stats.wilcoxon(P["laplub0p5"], P["laplu"]).pvalue)))

say("=" * 100)
say("markers: ++ / + / * = survives the Holm-Bonferroni correction stated for the table")
with open("stats_paired_output.txt", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("written stats_paired_output.txt")
