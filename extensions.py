#!/usr/bin/env python3
"""extensions.py -- additional, exploratory experiments for the paper
"Which Query Answers Break First? Calibrated Survival Analysis of Relational Answers under Realistic Data Loss",
added after the main run.  Imports survival_bench.py unchanged.

    python extensions.py calib    # Task C: calibrated probabilities
    python extensions.py ceiling  # noise ceiling and within-tie ranking
    python extensions.py skew     # ranking and protection under unit-size skew
    python extensions.py bound    # greedy protection vs online submodular bound
    python extensions.py ties     # Kendall tau with ties broken at random
"""
import sys, time, json
import numpy as np, pandas as pd
import survival_bench as sb
from survival_bench import PLAN, PROFILES

PROF = PROFILES["full"]
OUT = sb.HERE / "results" / "full_ext"
OUT.mkdir(parents=True, exist_ok=True)
GRID = PLAN["grid"]


def isotonic_fit_predict(x_fit, y_fit, x_test, increasing):
    """Pool-adjacent-violators isotonic regression (no sklearn dependency)."""
    o = np.argsort(x_fit, kind="stable"); x = x_fit[o]; y = y_fit[o].astype(float)
    if not increasing:
        y = -y
    vals, wts, ends = [], [], []
    for xi, yi in zip(x, y):
        vals.append(yi); wts.append(1.0); ends.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            w = wts[-2] + wts[-1]; e = ends[-1]
            vals.pop(); wts.pop(); ends.pop(); vals[-1] = v; wts[-1] = w; ends[-1] = e
    vals = np.array(vals); ends = np.array(ends)
    if not increasing:
        vals = -vals
    idx = np.clip(np.searchsorted(ends, x_test, side="left"), 0, len(vals) - 1)
    return np.clip(vals[idx], 0, 1)


def ece(p, y, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    tot = 0.0
    for j in range(bins):
        m = b == j
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return tot


def config_data(name, lin0, i, worlds_seed_off=0):
    lin = sb.sample_answers(lin0, PROF["max_answers"], PLAN["seed_data"] + i)
    rng_w = np.random.default_rng(PLAN["seed_worlds"] + i + worlds_seed_off)
    thetas = sb.draw_thetas(PROF["n_worlds"], PLAN["H"], rng_w)
    alive = sb.simulate_worlds(lin, thetas, PLAN["kappa"], rng_w)
    return lin, 1 - alive.mean(axis=1)


def EH(S, H):
    return sb.expected_under_H(S, GRID, H)


# ---------------------------------------------------------------- Task C
def run_calib():
    t0 = time.time()
    cfgs = sb.load_configs(PROF)
    rows, dash = [], []
    for i, (name, lin0) in enumerate(cfgs.items()):
        lin, fail = config_data(name, lin0, i)           # identical worlds to RQ2
        curves = sb.model_curves(lin, PROF)
        base = sb.structural_baselines(lin)
        probs = {
            "survival, correct model": 1 - EH(curves["unit"], PLAN["H"]),
            "survival, assumed H=uniform(0,1)": 1 - EH(curves["unit"], ("uniform", 0.0, 1.0)),
            "survival, single guess theta0=0.3": 1 - sb.at_theta(curves["unit"], GRID, PLAN["theta0"]),
            "independence model": 1 - EH(curves["ind"], PLAN["H"]),
            "tuple-loss model": 1 - EH(curves["tuple"], PLAN["H"]),
        }
        # kappa misspecified: analyst ignores independent fact loss (kappa=0) or overstates it (kappa=0.5)
        for k in (0.0, 0.5):
            S_k = sb.survival_curves(lin, GRID, k, "unit", PROF["h_exact"], PROF["cmc_R"], np.random.default_rng(1))
            probs[f"survival, kappa={k}"] = 1 - EH(S_k, PLAN["H"])
        rng = np.random.default_rng(4242 + i)
        A = len(fail); perm = rng.permutation(A); fit, test = perm[: A // 2], perm[A // 2:]
        # structural scores: higher = more robust -> failure decreasing in score
        for bname in ["resilience_facts", "resilience_units", "witness_count", "banzhaf_max_neg", "wsms"]:
            s = np.asarray(base[bname], float)
            p = np.empty(A); p[test] = isotonic_fit_predict(s[fit], fail[fit], s[test], increasing=False)
            p[fit] = np.nan
            probs[f"{bname} + isotonic fit on labelled half"] = p
        # survival also recalibrated, for reference
        s = probs["survival, correct model"]
        p = np.empty(A); p[test] = isotonic_fit_predict(s[fit], fail[fit], s[test], increasing=True); p[fit] = np.nan
        probs["survival, correct model + isotonic fit"] = p
        y = fail[test]
        thr = 0.10
        for pname, p in probs.items():
            q = p[test]
            flag, truth = q > thr, y > thr
            tp = (flag & truth).sum()
            prec = tp / flag.sum() if flag.sum() else np.nan
            rec = tp / truth.sum() if truth.sum() else np.nan
            f1 = 2 * prec * rec / (prec + rec) if prec and rec and prec + rec > 0 else (0.0 if truth.sum() else np.nan)
            rows.append(dict(config=name, dataset=lin.dataset, predictor=pname,
                             brier=float(np.mean((q - y) ** 2)), ece=float(ece(q, y)),
                             expected_lost_pred=float(q.sum()), expected_lost_true=float(y.sum()),
                             rel_err_expected_lost=float(abs(q.sum() - y.sum()) / max(y.sum(), 1e-12)),
                             f1_at_0_10=f1, precision_at_0_10=prec, recall_at_0_10=rec,
                             truly_at_risk=int(truth.sum()), test_answers=len(test)))
        print(f"  calib {name} done ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).to_csv(OUT / "taskC_calibration.csv", index=False)
    json.dump(dict(seconds=time.time() - t0), open(OUT / "run_info_calib.json", "w"))


# ---------------------------------------------------------------- noise ceiling and ties
def run_ceiling():
    t0 = time.time()
    cfgs = sb.load_configs(PROF)
    rows, tie_rows = [], []
    for i, (name, lin0) in enumerate(cfgs.items()):
        lin, fail1 = config_data(name, lin0, i)
        _, fail2 = config_data(name, lin0, i, worlds_seed_off=5000)   # independent replicate of the truth
        P = pd.read_csv(sb.HERE / "results" / "full" / f"rq2_answers_{name}.csv")
        assert np.allclose(P.realised_fail.to_numpy(), fail1)
        ceil = sb.kendall(1 - fail1, 1 - fail2)
        r = dict(config=name, dataset=lin.dataset, replicate_tau=ceil,
                 frac_never_fail=float((fail1 == 0).mean()))
        for c in ["oracle_EH_unit", "logauc_unit", "resilience_facts", "witness_count"]:
            r[f"tau_{c}"] = sb.kendall(P[c].to_numpy(), 1 - fail1)
        rows.append(r)
        # within groups of tied fact-resilience
        g = P.groupby("resilience_facts")
        for val, grp in g:
            if len(grp) < 20 or grp.realised_fail.nunique() < 2:
                continue
            for c in ["oracle_EH_unit", "logauc_unit", "theta_star_unit", "witness_count", "wsms",
                      "banzhaf_max_neg", "S_theta0_tuple", "logauc_tuple"]:
                tie_rows.append(dict(config=name, resilience=val, n=len(grp), predictor=c,
                                     tau=sb.kendall(grp[c].to_numpy(), 1 - grp.realised_fail.to_numpy())))
        print(f"  ceiling {name}: replicate tau={ceil:.3f}")
    pd.DataFrame(rows).to_csv(OUT / "ranking_noise_ceiling.csv", index=False)
    t = pd.DataFrame(tie_rows)
    t.to_csv(OUT / "ranking_within_ties_groups.csv", index=False)
    w = t.assign(wt=t.tau * t.n).groupby(["config", "predictor"]).agg(wt=("wt", "sum"), n=("n", "sum"))
    w["tau_within_ties"] = w.wt / w.n
    w.reset_index()[["config", "predictor", "n", "tau_within_ties"]].to_csv(OUT / "ranking_within_ties.csv", index=False)
    json.dump(dict(seconds=time.time() - t0), open(OUT / "run_info_ceiling.json", "w"))


# ---------------------------------------------------------------- skew stress
def hardening_eval(lin, k, seed):
    """Frequency, resilience and survival-greedy hardening on one lineage (as in RQ3)."""
    kappa, H = PLAN["kappa"], PLAN["H"]
    inc = sb.units_of_answers(lin)
    freq = inc.groupby("u").size().sort_values(ascending=False)
    n_ans = inc.drop_duplicates().groupby("u").size()
    rho = sb.resilience(lin, units=False)
    low = np.flatnonzero(rho <= np.quantile(rho, 0.25))
    res_order = (inc[inc.a.isin(low)].drop_duplicates().groupby("u").size()
                 .reindex(freq.index, fill_value=0).sort_values(ascending=False, kind="stable").index.to_list())
    pool = list(dict.fromkeys(list(n_ans.sort_values(ascending=False).index[:PROF["cand_pool"]]) +
                              list(freq.index[:PROF["cand_pool"] // 2])))
    greedy = sb.greedy_saa(lin, k, PROF, kappa, H, pool)
    rng_e = np.random.default_rng(seed)
    thetas = sb.draw_thetas(PROF["n_worlds"], H, rng_e)
    es = int(rng_e.integers(0, 2 ** 31))
    ev = lambda hard: (~sb.simulate_worlds(lin, thetas, kappa, np.random.default_rng(es), hardened=hard)).sum(axis=0)
    base = ev([])
    out = {}
    for s, order in {"frequency": list(freq.index[:k]), "resilience": res_order[:k], "survival_greedy": greedy}.items():
        d = base - ev(order)
        out[s] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))))
    return out, float(base.mean())


def run_skew():
    t0 = time.time()
    rng = np.random.default_rng(PLAN["seed_data"])
    orders, li, ps = sb.tpch_frames(PROF["tpch_sf"])
    n_sup = int(li.s.max())
    custs = rng.choice(orders.c.unique(), min(PROF["rq1_customers"], orders.c.nunique()), replace=False)
    li_sub = li[li.o.isin(orders[orders.c.isin(custs)].o)]
    rows = []
    for s in [None, 1.0, 1.5, 2.0]:
        li_v = li_sub if s is None else sb.zipf_resample(li_sub, n_sup, s, np.random.default_rng(PLAN["seed_data"] + int(10 * s)))
        lin = sb.tpch_configs(PROF["tpch_sf"], li_override=li_v)["T-sup"]
        rw = np.random.default_rng(PLAN["seed_worlds"] + 77)
        th = sb.draw_thetas(PROF["n_worlds"], PLAN["H"], rw)
        fail = 1 - sb.simulate_worlds(lin, th, PLAN["kappa"], rw).mean(axis=1)
        P, _ = sb.predictors(lin, PROF)
        r = dict(zipf_s=s, answers=len(lin.answers), mean_fail=float(fail.mean()), frac_never_fail=float((fail == 0).mean()))
        for c in ["oracle_EH_unit", "logauc_unit", "logauc_ind", "logauc_tuple", "resilience_facts",
                  "resilience_units", "witness_count", "banzhaf_max_neg"]:
            r[f"tau_{c}"] = sb.kendall(P[c].to_numpy(), 1 - fail)
            r[f"p10_{c}"] = sb.precision_at(P[c].to_numpy(), fail, PLAN["top_frac"], np.random.default_rng(1))
        hard, base = hardening_eval(lin, 10, PLAN["seed_worlds"] + 900)
        r["lost_per_refresh_k0"] = base
        for st, (m, se) in hard.items():
            r[f"saved_k10_{st}"] = m; r[f"saved_k10_se_{st}"] = se
        rows.append(r)
        print(f"  skew s={s}: tau unit={r['tau_logauc_unit']:.3f} res={r['tau_resilience_facts']:.3f} "
              f"wit={r['tau_witness_count']:.3f}; saved greedy={r['saved_k10_survival_greedy']:.2f} "
              f"freq={r['saved_k10_frequency']:.2f} ({time.time()-t0:.0f}s)")
        pd.DataFrame(rows).to_csv(OUT / "skew_stress.csv", index=False)
    json.dump(dict(seconds=time.time() - t0), open(OUT / "run_info_skew.json", "w"))


# ---------------------------------------------------------------- greedy vs online bound
def run_bound():
    """For configurations meeting Theorem 7(2) of Choudhary et al. (2026), "The Complexity of Query-Answer Survival under Correlated Data Loss"
     (one unit atom per residual,
    at its root), the sample-average objective is a coverage function in every
    planning world, hence submodular; the online bound
    OPT_k <= f(G_k) + sum of the k largest marginal gains w.r.t. G_k
    then bounds the optimum on the planning worlds."""
    t0 = time.time()
    cfgs = sb.load_configs(PROF)
    rows = []
    for i, (name, lin0) in enumerate(cfgs.items()):
        lin = sb.sample_answers(lin0, PROF["max_answers"], PLAN["seed_data"] + i)
        submod = name in ("T-ord", "L-ts", "L-yr")
        rng = np.random.default_rng(PLAN["seed_plan"])
        thetas = sb.draw_thetas(PROF["n_plan_worlds"], PLAN["H"], rng)
        packed, W = sb.draw_states(lin, thetas, PLAN["kappa"], rng)
        inc = sb.units_of_answers(lin).drop_duplicates()
        by_u = {u: np.sort(g.a.to_numpy()) for u, g in inc.groupby("u")}
        ones = np.packbits(np.ones(W, bool))

        def total(hard):
            saved = {}
            for u in hard:
                saved[u] = packed[lin.n_facts + u].copy(); packed[lin.n_facts + u] = ones
            v = int(sb.alive_from_states(lin, packed, W).sum())
            for u, s in saved.items():
                packed[lin.n_facts + u] = s
            return v

        freq = inc.groupby("u").size().sort_values(ascending=False)
        n_ans = inc.groupby("u").size()
        pool = list(dict.fromkeys(list(n_ans.sort_values(ascending=False).index[:PROF["cand_pool"]]) +
                                  list(freq.index[:PROF["cand_pool"] // 2])))
        G = sb.greedy_saa(lin, 10, PROF, PLAN["kappa"], PLAN["H"], pool)   # same planning worlds (same seed)
        f0 = total([]); fG = total(G)
        # marginal gains of every unit (not only the pool) w.r.t. G
        for u in G:
            packed[lin.n_facts + u] = ones
        alive = sb.alive_from_states(lin, packed, W)
        gains = []
        for u, A_u in by_u.items():
            if u in G:
                continue
            A_u = A_u[~alive[A_u].all(axis=1)]
            if len(A_u) == 0:
                gains.append(0); continue
            row = lin.n_facts + u; sv = packed[row].copy(); packed[row] = ones
            new = sb.alive_from_states(lin.subset(A_u), packed, W); packed[row] = sv
            gains.append(int(new.sum() - alive[A_u].sum()))
        gains = np.sort(np.array(gains))[::-1]
        ub = fG + gains[:10].sum()
        rows.append(dict(config=name, theorem7_condition=submod, units=lin.n_units, planning_worlds=W,
                         greedy_gain=(fG - f0) / W, bound_gain=(ub - f0) / W if submod else np.nan,
                         certified_ratio=(fG - f0) / (ub - f0) if submod and ub > f0 else np.nan,
                         greedy_outside_pool_best_gain=int(gains[0]) if len(gains) else 0))
        print(f"  bound {name}: greedy={(fG-f0)/W:.3f}/refresh, bound={(ub-f0)/W:.3f} ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).to_csv(OUT / "protection_bound.csv", index=False)


# ---------------------------------------------------------------- random tie-breaking (added after review)
def run_ties():
    """Kendall tau with each predictor's ties broken at random (tiny jitter), from the
    confirmatory per-answer files; hierarchical bootstrap of the differences."""
    from scipy.stats import kendalltau as kt
    F = sb.HERE / "results" / "full"; C = ["T-sup", "T-ord", "T-clk", "L-ts", "L-yr", "L-sal"]
    P = ["logauc_unit", "oracle_EH_unit", "resilience_facts", "resilience_units",
         "witness_count", "banzhaf_max_neg", "logauc_tuple"]
    D = {c: pd.read_csv(F / f"rq2_answers_{c}.csv") for c in C}
    jit = lambda x, r: x + r.random(len(x)) * 1e-9 * (np.abs(x).max() + 1e-300)
    r = np.random.default_rng(7); rows = []
    for c in C:
        y = 1 - D[c].realised_fail.values; row = {"config": c}
        for p in P:
            row[p] = np.mean([kt(jit(D[c][p].values, r), y).statistic for _ in range(20)])
        rows.append(row)
    t = pd.DataFrame(rows).set_index("config"); t.loc["mean"] = t.mean()
    t.to_csv(OUT / "ranking_random_ties.csv")
    r = np.random.default_rng(11)
    J = {c: {p: jit(D[c][p].values, r) for p in ["logauc_unit", "resilience_facts", "witness_count"]} for c in C}
    diffs = {"resilience_facts": [], "witness_count": []}
    for _ in range(300):
        acc = {k: [] for k in diffs}
        for c in r.choice(C, 6):
            n = len(D[c]); i = r.integers(0, n, n); y = 1 - D[c].realised_fail.values[i]
            t0 = kt(J[c]["logauc_unit"][i], y).statistic
            for k in diffs:
                acc[k].append(t0 - kt(J[c][k][i], y).statistic)
        for k in diffs:
            diffs[k].append(np.mean(acc[k]))
    with open(OUT / "ranking_random_ties_bootstrap.txt", "w") as f:
        for k, v in diffs.items():
            v = np.array(v); lo, hi = np.percentile(v, [2.5, 97.5])
            f.write(f"logauc_unit - {k}: {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (B=300)\n")
    print(t.round(3))


if __name__ == "__main__":
    {"calib": run_calib, "ceiling": run_ceiling, "skew": run_skew, "bound": run_bound, "ties": run_ties}[sys.argv[1]]()
