"""Draw Figures 1 to 4 from the result files. Usage: python experiments/plot_figures.py results figures"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 300})
read = lambda f: pd.read_csv(os.path.join(RES, f))
NAMES = ["Digits", "COIL-100", "Indian Pines", "Pavia Centre"]; GRAD = r"$\|\mathrm{grad}f\|^2$"
def save(fig, name): fig.savefig(os.path.join(OUT, name)); plt.close(fig); print(name)
def letters(axes):
    for a, c in zip(np.ravel(axes), "abcd"): a.text(-.16, 1.03, c, transform=a.transAxes, weight="bold", size=11)
def bottom_legend(fig, ax, n): fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=n)

# Figure 1: critical step (exact expectation of one step) and noise level
fig, ax = plt.subplots(1, 2, figsize=(7, 3.3), layout="constrained")
eta = np.linspace(0, .24, 241); L = 10.; th = 1e-3
for s2, c, m, l in zip((0, 1, 4, 9), ("#1b4f72", "#b9770e", "#7d3c98", "#1e8449"), "os^D", ("-", "--", "-.", ":")):
    y = np.mean([np.sin(th-np.arctan(eta*L*(1+x)*np.sin(th)*np.cos(th)))**2 for x in (-np.sqrt(s2), np.sqrt(s2))], axis=0)/np.sin(th)**2
    ax[0].plot(eta, y, l, color=c, marker=m, markevery=[int(np.argmin(abs(eta-2/(L*(1+s2)))))], label=r"$\sigma_1^2=%d$" % s2)
ax[0].axhline(1, color="0.6", lw=.8); ax[0].set(xlim=(0, .24), ylim=(-.05, 2), xlabel=r"step $\eta$", ylabel="expected error ratio")
b = read("table_bias.csv"); x = np.linspace(0, 9.4, 100)
ax[1].plot(x, 1e3*.1*.01/(2-.1*(1+x)), color="0.25", label="bound (19)")
for n, c, m in (("Gr(2,1)", "#1b4f72", "o"), ("Gr(100,10)", "#b9770e", "s")):
    ax[1].errorbar(b.sigma1_sq, 1e3*b[n+"_mean"], 2e3*b[n+"_se"], fmt=m, color=c, capsize=2, label=n)
ax[1].set(ylim=(0, 1.2), xlabel=r"noise multiplier $\sigma_1^2$", ylabel="long-run "+GRAD+r" ($\times10^{-3}$)")
for a in ax: a.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
letters(ax); save(fig, "figure1_limits.png")

# Figure 2: constant steps
R = read("realdata_all_runs.csv"); fig, ax = plt.subplots(2, 2, figsize=(7, 5.2), layout="constrained")
for a, n in zip(ax.flat, NAMES):
    for q, c, l in ((1., "#1b4f72", "-o"), (.2, "#b9770e", "--s")):
        g = R[(R.dataset == n) & (R.q == q)]; h = g[g.step_rule.str.startswith("grid")].sort_values("step_times_L")
        a.plot(h.step_times_L, h.avg_grad_sq, l, color=c, ms=3.5, label="all steps, q = %g" % q)
        for r, m, s in (("rule 1", "D", 7), ("rule 2", "*", 13)):
            z = g[g.step_rule == r].iloc[0]; a.plot(z.step_times_L, z.avg_grad_sq, m, ms=s, mec=c, mfc="white" if m == "D" else c, label="%s, q = %g" % (r.capitalize(), q))
    a.set(xscale="log", yscale="log", title=n); a.set_xticks([1/256, 1/64, 1/16, 1/4, 1], ["1/256", "1/64", "1/16", "1/4", "1"]); a.xaxis.set_minor_locator(plt.NullLocator())
for a in ax[1]: a.set_xlabel(r"step $\eta L$")
for a in ax[:, 0]: a.set_ylabel("average "+GRAD)
letters(ax); bottom_legend(fig, ax[0, 0], 3); save(fig, "figure2_steps.png")

# Figure 3: runs with one fifth of the columns
C = read("realdata_curves.csv"); fig, ax = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
for a, n in zip(ax.flat, NAMES):
    for r, lab, c, l in (("1/L (noise ignored)", r"$1/L$, multiplier ignored", "#a93226", "-"), ("rule 1", "Rule 1", "#b9770e", "--"), ("rule 2", "Rule 2", "#1b4f72", "-.")):
        g = C[(C.dataset == n) & (C.q == .2) & (C.step_rule == r)]; a.plot(g.iteration, g.mean_grad_sq.rolling(5, min_periods=1, center=True).mean(), l, color=c, label=lab)
    a.set(yscale="log", title=n)
for a in ax[1]: a.set_xlabel("iteration")
for a in ax[:, 0]: a.set_ylabel("mean "+GRAD)
letters(ax); bottom_legend(fig, ax[0, 0], 3); save(fig, "figure3_runs.png")

# Figure 4: comparison of methods; the parameter with the smallest mean final distance is shown
M = read("methods_all_runs.csv"); V = read("methods_curves.csv"); fig, ax = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
for a, n in zip(ax.flat, NAMES):
    g = M[(M.dataset == n) & (M.start == "random") & (M.q == 1)]
    for f, lab, c, l in (("SGD", "best constant step", "#b9770e", "--"), ("Adam 2", "best Riemannian Adam", "#7d3c98", ":"), ("SVRG", "best Riemannian SVRG", "0.45", "-."), ("Rule 3", "Rule 3 (no tuning)", "#1b4f72", "-")):
        x = g[g.method.str.startswith(f)]; me = x.loc[x.mean_dist.idxmin()].method
        y = V[(V.dataset == n) & (V.start == "random") & (V.q == 1) & (V.method == me)]; a.plot(1.6*y.mark, y.mean_excess.where(y.mean_excess > 1e-9), l, color=c, lw=2 if f == "Rule 3" else 1.5, label=lab)
    a.set(yscale="log", title=n)
for a in ax[1]: a.set_xlabel("processed samples (thousands)")
for a in ax[:, 0]: a.set_ylabel(r"mean $f-f^\star$")
letters(ax); bottom_legend(fig, ax[0, 0], 2); save(fig, "figure4_methods.png")
