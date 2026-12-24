"""week_bootstrap.py - exploratory robustness check of the pre-registered replication (not part of the plan).

Re-creates the refreshes and placements of trace_confirm.py with the same seeds, checks that the registered
point estimates are reproduced, and then resamples the 25 evaluation weeks of 2026 with replacement, so that
the failure history shared by all answers and placements is preserved in each bootstrap sample.

    python week_bootstrap.py            # writes results/confirm_2025_to_2026/week_bootstrap*.csv / .json

trace_confirm.py, confirmatory_plan.md and the registered outputs are not modified.
"""
import json, time
import numpy as np, pandas as pd
from scipy.stats import kendalltau, wilcoxon
import survival_bench as sb
import trace as tr
import trace_confirm as tc

B_WEEK = 2000
SEED_WB = 20261224
OUT = tr.OUT.parent / "confirm_2025_to_2026"


def main():
    t0 = time.time()
    F, P, pods = tc.load_all(); vault = pods.vault_id.to_numpy()
    ftr, ptr = tc.weeks(F, P, pods, 2025, 52); th = tr.severities(ftr, ptr)
    fev, pev = tc.weeks(F, P, pods, 2026, 25)
    nW = len(fev)
    n_w, k_w = ptr.sum(0), ftr.sum(0); seen = n_w > 0
    pbar = k_w[seen].sum() / n_w[seen].sum(); rate = k_w[seen] / n_w[seen]
    vb = max(rate.var() - (pbar * (1 - pbar) / n_w[seen]).mean(), 1e-8); ab = pbar * (1 - pbar) / vb - 1
    a0, b0 = pbar * ab, (1 - pbar) * ab
    r_pod = np.where(seen, (k_w + a0) / (n_w + a0 + b0), pbar) / th.mean()
    lins = tc.load_lins()
    regA = pd.read_csv(OUT / "designA.csv").set_index("config")
    regB = pd.read_csv(OUT / "designB.csv")
    rngw = np.random.default_rng(SEED_WB)
    M = np.stack([np.bincount(rngw.integers(0, nW, nW), minlength=nW) for _ in range(B_WEEK)])   # B x weeks
    rng_ans = np.random.default_rng(SEED_WB + 1)
    checks, h1, h3, perweek = [], [], [], []
    for ci, name in enumerate(tc.CONFIGS):
        lin = lins[name]; st = tc.structural(lin)
        rng = np.random.default_rng(tc.SEED + ci)
        wins = rng.integers(0, nW, tc.N_REF)
        UF = np.zeros((lin.n_units, tc.N_REF), bool)
        for r, w in enumerate(wins):
            UF[:, r] = fev[w][tr.placement(lin.n_units, np.flatnonzero(pev[w]), vault, rng)]
        alive = tr.alive_given_units(lin, UF).astype(np.float32)          # answers x refreshes
        fail = 1 - alive.mean(1)
        S = tr.curves_q(lin, tr.HQ(lin.n_facts, np.ones(lin.n_units), th), np.random.default_rng(1)).mean(1)
        y = 1 - fail
        tau_s = kendalltau(S, y).statistic; tau_r = kendalltau(st["resilience_units"], y).statistic
        checks.append(dict(config=name, tau_survival=tau_s, registered=regA.loc[name, "tau_survival"],
                           tau_res_units=tau_r, registered_res=regA.loc[name, "tau_resilience_units"],
                           obs_lost=fail.sum(), registered_obs=regA.loc[name, "obs_lost"]))
        # per-week sums of survival per answer, so that a week-weighted mean is a matrix product
        sums = np.zeros((alive.shape[0], nW), np.float64)
        cnt = np.bincount(wins, minlength=nW).astype(float)
        for w in range(nW):
            sel = wins == w
            if sel.any(): sums[:, w] = alive[:, sel].sum(1)
        pred_lost = (1 - S).sum()
        for b in range(B_WEEK):
            wt = M[b].astype(float)
            den = (wt * cnt).sum()
            yb = (sums * wt).sum(1) / den
            rec = dict(config=name, b=b, obs_lost=float((1 - yb).sum()))
            if name in tc.SHARED:
                rec["diff_weeks"] = kendalltau(S, yb).statistic - kendalltau(st["resilience_units"], yb).statistic
                ix = rng_ans.integers(0, len(yb), len(yb))
                rec["diff_weeks_answers"] = (kendalltau(S[ix], yb[ix]).statistic -
                                             kendalltau(st["resilience_units"][ix], yb[ix]).statistic)
            h1.append(rec)
        h3.append(dict(config=name, pred_lost=pred_lost, obs_lost=fail.sum()))
        print(f"{name}: Design A done ({time.time()-t0:.0f}s)", flush=True)
        # ---- Design B with per-week savings
        freq, n_ans, res_order, pool0 = tc.hardening_inputs(lin)
        present = np.flatnonzero(pev.any(0))
        for j in range(tc.N_PLACE):
            rj = np.random.default_rng(tc.SEED + 1000 * ci + j)
            pod_of = tr.placement(lin.n_units, present, vault, rj)
            UFb = fev[:, pod_of].T
            base_lost = (~tr.alive_given_units(lin, UFb)).sum(0)
            r_u = r_pod[pod_of]
            risky = [u for u in np.argsort(-r_u) if u in n_ans.index][:sb.PROFILES["full"]["cand_pool"]]
            pool = list(dict.fromkeys(pool0 + risky))
            strategies = {"pod-aware": tc.greedy(lin, r_u, th, pool), "homogeneous": tc.greedy(lin, np.ones(lin.n_units), th, pool)}
            for s, order in strategies.items():
                saved_w = base_lost - (~tr.alive_given_units(lin, UFb, order[:tc.K])).sum(0)
                perweek.append(dict(config=name, placement=j, strategy=s, **{f"w{w}": float(saved_w[w]) for w in range(nW)}))
        print(f"{name}: Design B done ({time.time()-t0:.0f}s)", flush=True)
    C = pd.DataFrame(checks); H1 = pd.DataFrame(h1); PW = pd.DataFrame(perweek); H3 = pd.DataFrame(h3)
    C.to_csv(OUT / "week_bootstrap_checks.csv", index=False); PW.to_csv(OUT / "week_bootstrap_designB_perweek.csv", index=False)
    # ---- H2 under week resampling
    wcols = [f"w{w}" for w in range(nW)]
    pa = PW[PW.strategy == "pod-aware"].sort_values(["config", "placement"]); ho = PW[PW.strategy == "homogeneous"].sort_values(["config", "placement"])
    Xp, Xh = pa[wcols].to_numpy(), ho[wcols].to_numpy(); cfg = pa.config.to_numpy()
    # check point estimates against the registered Design B
    rb = regB.sort_values(["config", "placement"])
    chkB = dict(max_abs_diff_pod=float(np.abs(Xp.mean(1) - rb["saved_pod-aware"].to_numpy()).max()),
                max_abs_diff_hom=float(np.abs(Xh.mean(1) - rb["saved_homogeneous"].to_numpy()).max()))
    def h2stat(wt):
        sp, sh = Xp @ wt / wt.sum(), Xh @ wt / wt.sum()
        scale = pd.Series(sh).groupby(cfg).transform("mean").clip(lower=1e-9).to_numpy()
        d = (sp - sh) / scale
        return np.median(d), d.mean(), int((d > 0).sum())
    est = h2stat(np.ones(nW))
    bs = np.array([h2stat(M[b].astype(float)) for b in range(B_WEEK)])
    summary = dict(checks=C.round(6).to_dict("records"), designB_check=chkB, B=B_WEEK, seed=SEED_WB,
                   H2=dict(median=est[0], mean=est[1], wins=est[2],
                           median_ci=[float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
                           mean_ci=[float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
                           share_median_le_0=float((bs[:, 0] <= 0).mean())))
    sh = H1.dropna(subset=["diff_weeks"])
    summary["H1"] = {}
    for name, g in sh.groupby("config"):
        point = C.set_index("config").loc[name]
        summary["H1"][name] = dict(diff=float(point.tau_survival - point.tau_res_units),
                                   ci_weeks=[float(np.percentile(g.diff_weeks, 2.5)), float(np.percentile(g.diff_weeks, 97.5))],
                                   p_weeks=float((np.sum(g.diff_weeks <= 0) + 1) / (len(g) + 1)),
                                   ci_weeks_answers=[float(np.percentile(g.diff_weeks_answers, 2.5)), float(np.percentile(g.diff_weeks_answers, 97.5))],
                                   p_weeks_answers=float((np.sum(g.diff_weeks_answers <= 0) + 1) / (len(g) + 1)))
    summary["H3"] = {}
    for name, g in H1.groupby("config"):
        pl = H3.set_index("config").loc[name, "pred_lost"]
        re = (pl - g.obs_lost) / g.obs_lost
        summary["H3"][name] = dict(rel_err=float((pl - H3.set_index("config").loc[name, "obs_lost"]) / H3.set_index("config").loc[name, "obs_lost"]),
                                   ci=[float(np.percentile(re, 2.5)), float(np.percentile(re, 97.5))],
                                   share_abs_gt_030=float((re.abs() > 0.30).mean()))
    summary["seconds"] = time.time() - t0
    json.dump(summary, open(OUT / "week_bootstrap.json", "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
