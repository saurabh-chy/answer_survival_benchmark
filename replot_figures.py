"""replot_figures.py - redraws Figs. 3 and 4 of the manuscript from the released CSV files with distinct
markers and line styles per strategy and estimator, so that they can be read without colour (Springer
accessibility guideline). Data and layout are those of survival_bench.run_figs; survival_bench.py is unchanged.

    python replot_figures.py          # rewrites results/full/fig3_hardening.pdf and fig4_cost_accuracy.pdf
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = Path(__file__).resolve().parent / "results" / "full"
h = pd.read_csv(d / "rq3_hardening.csv")
g = h.groupby(["config", "strategy", "k"]).saved.mean().reset_index()
cf = [x for x in ["T-sup", "T-ord", "T-clk", "L-ts", "L-yr", "L-sal"] if x in set(g.config)]
style = {"survival_greedy": ("survival-greedy", "o-"), "resilience": ("resilience-guided", "s--"),
         "frequency": ("frequency", "^-."), "random": ("random", "x:")}
fig, axs = plt.subplots(2, 3, figsize=(9, 5.4))
for ax, name in zip(axs.flat, cf):
    for s, (lab, ls) in style.items():
        x = g[(g.config == name) & (g.strategy == s)]
        if len(x): ax.plot(x.k, x.saved, ls, ms=4, label=lab)
    ax.set_title(name, fontsize=10); ax.set_xlabel("budget k")
for ax in axs[:, 0]: ax.set_ylabel("answers saved per refresh")
axs.flat[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(d / "fig3_hardening.pdf"); plt.close(fig)

r = pd.read_csv(d / "rq4_cost_accuracy.csv")
markers = ["o", "s", "^", "D", "v", "x", "+", "*", "P", "h"]
fig, ax = plt.subplots(figsize=(4, 3))
for i, m in enumerate(r.method.unique()):
    x = r[r.method == m]
    mk = markers[i % len(markers)]
    kw = dict(s=22, marker=mk, label=m)
    if mk not in ("x", "+"): kw.update(facecolors="none", edgecolors=f"C{i}", linewidths=1.0)
    else: kw.update(color=f"C{i}")
    ax.scatter(x.ms_per_answer, x.max_abs_err + 1e-16, **kw)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("ms per answer"); ax.set_ylabel("max |error|")
ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(d / "fig4_cost_accuracy.pdf"); plt.close(fig)
print("rewrote", d / "fig3_hardening.pdf", "and", d / "fig4_cost_accuracy.pdf")
