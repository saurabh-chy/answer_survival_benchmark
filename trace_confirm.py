"""trace_confirm.py - pre-registered confirmatory replication on held-out failures.

Model fixed on Backblaze Drive Stats 2025 (weekly windows); evaluation on the
25 complete weeks of 1 January - 24 June 2026, which were not accessed before
the plan (confirmatory_plan.md) was registered.

    python trace_confirm.py dryrun     # same pipeline, trained on 2024 and evaluated on 2025 (code check only)
    python trace_confirm.py confirm    # the registered analysis
    python trace_confirm.py redecide <tag>   # recompute the hypothesis decisions from saved outputs
Inputs: trace/failures.csv, trace/population.csv (2024-2025) and
trace/failures_2026.csv, trace/population_2026.csv (2026 Q1-Q2).
"""
import sys, time, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import kendalltau, wilcoxon
import survival_bench as sb
import trace as tr
from survival_bench import PLAN, PROFILES

PROF = PROFILES["full"]
SEED = 20261217
N_REF, N_PLACE, K, B = 2000, 20, 10, 2000
CONFIGS = ["L-ts", "L-yr", "L-sal", "L-psal"]
SHARED = ["L-sal", "L-psal"]                     # configurations with units shared across supports (H1)
CAL_TOL = 0.30                                   # H3 tolerance on relative error of expected loss


# ---------------------------------------------------------------- data
def load_all():
    F = [pd.read_csv(tr.TR / "failures.csv")]; P = [pd.read_csv(tr.TR / "population.csv")]
    if (tr.TR / "failures_2026.csv").exists():
        F.append(pd.read_csv(tr.TR / "failures_2026.csv")); P.append(pd.read_csv(tr.TR / "population_2026.csv"))
    F = pd.concat(F, ignore_index=True); P = pd.concat(P, ignore_index=True)
    F = F[F.vault_id != 9999]; P = P[(P.vault_id != 9999) & (P.drive_days > 0)]
    pods = P[["vault_id", "pod_id"]].drop_duplicates().sort_values(["vault_id", "pod_id"]).reset_index(drop=True)
    pid = {(v, p): i for i, (v, p) in enumerate(zip(pods.vault_id, pods.pod_id))}
    F = F.assign(date=pd.to_datetime(F.date), pod=[pid.get((v, p), -1) for v, p in zip(F.vault_id, F.pod_id)])
    F = F[F.pod >= 0]
    P = P.assign(pod=[pid[(v, p)] for v, p in zip(P.vault_id, P.pod_id)])
    return F, P, pods


def weeks(F, P, pods, year, n_weeks):
    """Weekly windows from 1 January of `year`: window w = days [7w, 7w+7); n_weeks windows.
    For 52 windows the last absorbs the remaining day(s), as in trace.py."""
    f = F[F.date.dt.year == year]
    p = P[P.month.str[:4] == str(year)]
    n = len(pods)
    pres_m = np.zeros((12, n), bool)
    for m, g in p.groupby(p.month.str[5:7].astype(int)):
        pres_m[m - 1, g.pod.to_numpy()] = True
    doy = (f.date - pd.Timestamp(f"{year}-01-01")).dt.days.to_numpy()
    w = doy // 7
    if n_weeks == 52:
        w = np.minimum(w, 51); keep = np.ones(len(w), bool)
    else:
        keep = w < n_weeks
    start_month = np.array([(pd.Timestamp(f"{year}-01-01") + pd.Timedelta(days=7 * i)).month for i in range(n_weeks)])
    present = pres_m[start_month - 1]
    fail = np.zeros((n_weeks, n), bool)
    fail[w[keep], f.pod.to_numpy()[keep]] = True
    return fail & present, present


# ---------------------------------------------------------------- configurations
def lahman_psal(min_year):
    d = sb.lahman_dir()
    pit = pd.read_csv(d / "Pitching.csv", usecols=["playerID", "yearID", "stint", "teamID"])
    sal = pd.read_csv(d / "Salaries.csv", usecols=["yearID", "teamID", "playerID"])
    pit = pit[pit.yearID >= min_year].drop_duplicates(); sal = sal[sal.yearID >= min_year].drop_duplicates()
    pit["row"] = pit.playerID + "|" + pit.yearID.astype(str) + "|" + pit.stint.astype(str)
    pit["pyt"] = pit.playerID + "|" + pit.yearID.astype(str) + "|" + pit.teamID
    sal["pyt"] = sal.playerID + "|" + sal.yearID.astype(str) + "|" + sal.teamID
    sal = sal[sal.pyt.isin(pit.pyt)]
    br = sal.assign(fsal="s|" + sal.pyt, ut="team|" + sal.teamID, uy="season|" + sal.yearID.astype(str))
    lf = pit[pit.pyt.isin(sal.pyt)].assign(bk=lambda x: x.pyt)
    return sb.build_two_level("L-psal", "Lahman", "Q6(p) :- Pitching(p,y,t,i), Salaries(y,t,p)",
                              "Pitching by season, Salaries by team", False,
                              br, [("fsal", "fact"), ("ut", "unit"), ("uy", "unit")],
                              lf, [("row", "fact")], [], "playerID", "pyt")


def load_lins():
    cf = sb.lahman_configs(PROF["lahman_min_year"])
    cf["L-psal"] = lahman_psal(PROF["lahman_min_year"])
    out = {}
    for name in CONFIGS:
        i = {"L-ts": 3, "L-yr": 4, "L-sal": 5, "L-psal": 6}[name]
        out[name] = sb.sample_answers(cf[name], PROF["max_answers"], PLAN["seed_data"] + i)
    return out


def structural(lin):
    return dict(resilience_units=sb.resilience(lin, units=True).astype(float),
                resilience_facts=sb.resilience(lin, units=False).astype(float),
                witness_count=sb.witness_count(lin).astype(float))


def hardening_inputs(lin):
    inc = sb.units_of_answers(lin)
    freq = inc.groupby("u").size().sort_values(ascending=False)
    n_ans = inc.drop_duplicates().groupby("u").size()
    rho = sb.resilience(lin, units=False)
    low = np.flatnonzero(rho <= np.quantile(rho, 0.25))
    res_score = inc[inc.a.isin(low)].drop_duplicates().groupby("u").size().reindex(freq.index, fill_value=0)
    res_order = res_score.sort_values(ascending=False, kind="stable").index.to_list()
    pool = list(dict.fromkeys(list(n_ans.sort_values(ascending=False).index[:PROF["cand_pool"]]) +
                              list(freq.index[:PROF["cand_pool"] // 2])))
    return freq, n_ans, res_order, pool


def greedy(lin, rv, th, pool):
    orig_s, orig_t = sb.draw_states, sb.draw_thetas
    def ds(l, thetas, kappa, r):
        W = len(thetas); U = r.random((l.n_units, W), dtype=np.float32)
        uf = U < np.minimum(1.0, rv[:, None] * thetas[None])
        st = np.ones((l.n_factors + 1, W), bool); st[l.n_facts:l.n_factors] = ~uf
        return np.packbits(st, axis=1), W
    sb.draw_states = ds; sb.draw_thetas = lambda n, H, r: r.choice(th, n)
    try:
        return sb.greedy_saa(lin, K, dict(PROF, n_plan_worlds=2000), 0.0, ("emp",), pool)
    finally:
        sb.draw_states, sb.draw_thetas = orig_s, orig_t


# ---------------------------------------------------------------- analysis
def run(train_year, eval_year, eval_weeks, tag):
    t0 = time.time()
    out = tr.OUT.parent / f"confirm_{tag}"; out.mkdir(parents=True, exist_ok=True)
    F, P, pods = load_all(); vault = pods.vault_id.to_numpy()
    ftr, ptr = weeks(F, P, pods, train_year, 52); th = tr.severities(ftr, ptr)
    fev, pev = weeks(F, P, pods, eval_year, eval_weeks)
    assert pev.any(), "no evaluation data"
    # pod-level empirical-Bayes rates from the training year
    n_w, k_w = ptr.sum(0), ftr.sum(0); seen = n_w > 0
    pbar = k_w[seen].sum() / n_w[seen].sum(); rate = k_w[seen] / n_w[seen]
    vb = max(rate.var() - (pbar * (1 - pbar) / n_w[seen]).mean(), 1e-8); ab = pbar * (1 - pbar) / vb - 1
    a0, b0 = pbar * ab, (1 - pbar) * ab
    r_pod = np.where(seen, (k_w + a0) / (n_w + a0 + b0), pbar) / th.mean()
    lins = load_lins()
    rows_a, rows_b, h1 = [], [], []
    for ci, name in enumerate(CONFIGS):
        lin = lins[name]; st = structural(lin)
        rng = np.random.default_rng(SEED + ci)
        # ---- Design A: random placement, N_REF refreshes
        wins = rng.integers(0, len(fev), N_REF)
        UF = np.zeros((lin.n_units, N_REF), bool)
        for r, w in enumerate(wins):
            UF[:, r] = fev[w][tr.placement(lin.n_units, np.flatnonzero(pev[w]), vault, rng)]
        fail = 1 - tr.alive_given_units(lin, UF).mean(1)
        S = tr.curves_q(lin, tr.HQ(lin.n_facts, np.ones(lin.n_units), th), np.random.default_rng(1)).mean(1)
        # planned model (Beta(2,5), kappa = 0.1) expected survival for H3 comparison
        grid = PLAN["grid"]
        Spl = sb.expected_under_H(sb.survival_curves(lin, grid, PLAN["kappa"], "unit", rng=np.random.default_rng(2)),
                                  grid, PLAN["H"])
        pd.DataFrame(dict(answer=lin.answers, realised_fail=fail, EH_unit=S, EH_planned=Spl, **st)).to_csv(
            out / f"answers_{name}.csv", index=False)
        y = 1 - fail
        row = dict(config=name, answers=len(y), mean_fail=fail.mean(), never_fail=float((fail == 0).mean()),
                   tau_survival=kendalltau(S, y).statistic,
                   **{f"tau_{k}": kendalltau(v, y).statistic for k, v in st.items()},
                   obs_lost=fail.sum(), pred_lost=(1 - S).sum(), pred_lost_planned=(1 - Spl).sum())
        row["rel_err"] = (row["pred_lost"] - row["obs_lost"]) / row["obs_lost"]
        row["rel_err_planned"] = (row["pred_lost_planned"] - row["obs_lost"]) / row["obs_lost"]
        rows_a.append(row)
        if name in SHARED:                                           # H1 bootstrap over answers
            rb = np.random.default_rng(SEED + 100 + ci)
            for base in ["resilience_units", "resilience_facts", "witness_count"]:
                est = row["tau_survival"] - row[f"tau_{base}"]; bs = np.empty(B)
                for b in range(B):
                    ix = rb.integers(0, len(y), len(y))
                    bs[b] = kendalltau(S[ix], y[ix]).statistic - kendalltau(st[base][ix], y[ix]).statistic
                h1.append(dict(config=name, baseline=base, diff=est, ci_lo=np.percentile(bs, 2.5),
                               ci_hi=np.percentile(bs, 97.5), p_one_sided=float((np.sum(bs <= 0) + 1) / (B + 1))))
        # ---- Design B: fixed placement, pod history
        freq, n_ans, res_order, pool0 = hardening_inputs(lin)
        present = np.flatnonzero(pev.any(0))
        for j in range(N_PLACE):
            rj = np.random.default_rng(SEED + 1000 * ci + j)
            pod_of = tr.placement(lin.n_units, present, vault, rj)
            UFb = fev[:, pod_of].T
            base_lost = (~tr.alive_given_units(lin, UFb)).sum(0)
            r_u = r_pod[pod_of]
            risky = [u for u in np.argsort(-r_u) if u in n_ans.index][:PROF["cand_pool"]]
            pool = list(dict.fromkeys(pool0 + risky))
            strategies = {"pod-aware": greedy(lin, r_u, th, pool), "homogeneous": greedy(lin, np.ones(lin.n_units), th, pool),
                          "resilience": res_order[:K], "frequency": list(freq.index[:K])}
            rec = dict(config=name, placement=j, base_lost=base_lost.mean())
            for s, order in strategies.items():
                rec[f"saved_{s}"] = (base_lost - (~tr.alive_given_units(lin, UFb, order[:K])).sum(0)).mean()
            rows_b.append(rec)
        print(f"{name}: tau surv {row['tau_survival']:.3f} res_u {row['tau_resilience_units']:.3f}  rel_err {row['rel_err']:+.2f}  "
              f"B mean pod-aware {np.mean([r['saved_pod-aware'] for r in rows_b if r['config']==name]):.3f} "
              f"homog {np.mean([r['saved_homogeneous'] for r in rows_b if r['config']==name]):.3f}  ({time.time()-t0:.0f}s)", flush=True)
    A = pd.DataFrame(rows_a); Bd = pd.DataFrame(rows_b); H1 = pd.DataFrame(h1)
    A.to_csv(out / "designA.csv", index=False); Bd.to_csv(out / "designB.csv", index=False); H1.to_csv(out / "h1_bootstrap.csv", index=False)
    decide(out, A, Bd, H1, dict(tag=tag, train_year=train_year, eval_year=eval_year, eval_weeks=eval_weeks,
                                seconds=time.time() - t0, seed=SEED, prior_alpha=a0, prior_beta=b0))


def decide(out, A, Bd, H1, info):
    prim = H1[H1.baseline == "resilience_units"].copy()
    p = prim.p_one_sided.to_numpy(); order = np.argsort(p); holm = np.empty_like(p); m = len(p); run_max = 0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * p[i])); holm[i] = run_max
    prim["p_holm"] = holm
    # H2: gain of pod-aware over homogeneous greedy per placement, scaled by the configuration's
    # mean homogeneous saving (a per-placement ratio is undefined when a placement saves nothing)
    scale = Bd.groupby("config")["saved_homogeneous"].transform("mean").clip(lower=1e-9)
    d = (Bd["saved_pod-aware"] - Bd["saved_homogeneous"]) / scale
    w = wilcoxon(d, alternative="greater")
    decisions = dict(
        H1_supported=bool((prim.p_holm < 0.05).all() and (prim["diff"] > 0).all()),
        H1_detail=prim.to_dict("records"),
        H2_supported=bool(w.pvalue < 0.05 and d.median() > 0),
        H2_detail=dict(n_pairs=int(len(d)), median_scaled_gain=float(d.median()), mean_scaled_gain=float(d.mean()),
                       wins=int((d > 0).sum()), ties=int((d == 0).sum()), wilcoxon_p=float(w.pvalue),
                       per_config=Bd.groupby("config")[["saved_pod-aware", "saved_homogeneous", "saved_resilience",
                                                         "saved_frequency"]].mean().round(4).to_dict("index")),
        H3_supported=bool((A.rel_err.abs() <= CAL_TOL).all() and (A.rel_err.abs() < A.rel_err_planned.abs()).all()),
        H3_detail=A[["config", "obs_lost", "pred_lost", "rel_err", "rel_err_planned"]].to_dict("records"))
    plan = sb.HERE / "confirmatory_plan.md"
    json.dump(dict(**info,
                   plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest() if plan.exists() else None,
                   code_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                   decisions=decisions), open(out / "decisions.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in decisions.items() if k.endswith("supported")}, indent=1))
    print(json.dumps(decisions["H2_detail"], indent=1)); print(A.round(3).to_string()); print(prim.round(4).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "dryrun":
        run(2024, 2025, 25, "dryrun_2024_to_2025")
    elif sys.argv[1] == "confirm":
        run(2025, 2026, 25, "2025_to_2026")
    elif sys.argv[1] == "redecide":                 # recompute decisions from saved outputs: redecide <tag>
        out = tr.OUT.parent / f"confirm_{sys.argv[2]}"
        decide(out, pd.read_csv(out / "designA.csv"), pd.read_csv(out / "designB.csv"),
               pd.read_csv(out / "h1_bootstrap.csv"), dict(tag=sys.argv[2], redecided=True))
