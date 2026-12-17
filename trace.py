"""trace.py - exploratory validation of the paper
"Which Query Answers Break First? Calibrated Survival Analysis of Relational Answers under Realistic Data Loss"
on a real failure trace.

Backblaze Drive Stats 2024-2025 (failures.csv, population.csv produced by
summarise_backblaze.ipynb).  A storage server ("pod") counts as failed in a
window if at least one of its drives failed in that window.  2024 is used to
fix the analyst's model; 2025 provides the evaluation refreshes.

    python trace.py stats        # severity distribution, heterogeneity, clustering
    python trace.py replay       # Design A: random placement, ranking/calibration/hardening
    python trace.py fixed        # Design B: fixed placement, pod-aware model
    python trace.py boot         # bootstrap CIs for the weekly Design A ranking
Outputs go to results/trace/.
"""
import sys, time, json, hashlib
import numpy as np, pandas as pd
import survival_bench as sb
from survival_bench import PLAN, PROFILES

PROF = PROFILES["full"]
TR = sb.HERE / "trace"
OUT = sb.HERE / "results" / "trace"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 51225
CFG_ORDER = ["T-sup", "T-ord", "T-clk", "L-ts", "L-yr", "L-sal"]


# ---------------------------------------------------------------- trace loading
def load_trace():
    F = pd.read_csv(TR / "failures.csv"); P = pd.read_csv(TR / "population.csv")
    F = F[F.vault_id != 9999]; P = P[(P.vault_id != 9999) & (P.drive_days > 0)]
    pods = P[["vault_id", "pod_id"]].drop_duplicates().sort_values(["vault_id", "pod_id"]).reset_index(drop=True)
    pid = {(v, p): i for i, (v, p) in enumerate(zip(pods.vault_id, pods.pod_id))}
    F = F.assign(date=pd.to_datetime(F.date), pod=[pid.get((v, p), -1) for v, p in zip(F.vault_id, F.pod_id)])
    F = F[F.pod >= 0]
    P = P.assign(pod=[pid[(v, p)] for v, p in zip(P.vault_id, P.pod_id)])
    return F, P, pods


def windows(F, P, pods, year, kind):
    """fail (n_windows, n_pods) bool, present (n_windows, n_pods) bool."""
    f = F[F.date.dt.year == year]
    p = P[P.month.str[:4] == str(year)]
    n = len(pods)
    pres_m = np.zeros((12, n), bool)
    for m, g in p.groupby(p.month.str[5:7].astype(int)):
        pres_m[m - 1, g.pod.to_numpy()] = True
    doy = (f.date - pd.Timestamp(f"{year}-01-01")).dt.days.to_numpy()
    if kind == "week":
        w = np.minimum(doy // 7, 51); nw = 52
        start_month = np.array([(pd.Timestamp(f"{year}-01-01") + pd.Timedelta(days=7 * i)).month for i in range(nw)])
        present = pres_m[start_month - 1]
    elif kind == "month":
        w = f.date.dt.month.to_numpy() - 1; nw = 12; present = pres_m
    elif kind == "quarter":
        w = (f.date.dt.month.to_numpy() - 1) // 3; nw = 4
        present = np.stack([pres_m[3 * q:3 * q + 3].any(axis=0) for q in range(4)])
    fail = np.zeros((nw, n), bool)
    fail[w, f.pod.to_numpy()] = True
    fail &= present
    return fail, present


def severities(fail, present):
    return fail.sum(1) / present.sum(1)


# ---------------------------------------------------------------- stats
def run_stats():
    F, P, pods = load_trace()
    rows, clus = [], []
    vault = pods.vault_id.to_numpy()
    for year in (2024, 2025):
        for kind in ("week", "month", "quarter"):
            fail, pres = windows(F, P, pods, year, kind)
            th = severities(fail, pres)
            rows.append(dict(year=year, window=kind, n_windows=len(th), pods_mean=pres.sum(1).mean(),
                             theta_mean=th.mean(), theta_sd=th.std(ddof=1), theta_min=th.min(),
                             theta_median=np.median(th), theta_max=th.max(),
                             failures=int(((F.date.dt.year == year)).sum())))
        # heterogeneity and clustering on weekly windows
        fail, pres = windows(F, P, pods, year, "week")
        X = fail.astype(float); keep = pres.any(0)
        X = X[:, keep]; v = vault[keep]; p = X.mean(0)
        cnt = F[F.date.dt.year == year].groupby("pod").size().reindex(np.flatnonzero(keep), fill_value=0).to_numpy()
        dd = P[P.month.str[:4] == str(year)].groupby("pod").drive_days.sum().reindex(np.flatnonzero(keep), fill_value=0).to_numpy()
        lam = dd * cnt.sum() / dd.sum()
        disp = float(((cnt - lam) ** 2 / np.maximum(lam, 1e-9)).sum() / len(cnt))

        def lifts(weeks):
            Xw = X[weeks]; nW = len(weeks); pw = Xw.mean(0)
            S = Xw.sum(1)
            obs_all = (S * (S - 1)).sum()
            obs_same = 0.0; e_same = 0.0
            for vv in np.unique(v):
                c = v == vv
                if c.sum() < 2: continue
                s = Xw[:, c].sum(1); obs_same += (s * (s - 1)).sum()
                q = pw[c]; e_same += q.sum() ** 2 - (q ** 2).sum()
            e_all = pw.sum() ** 2 - (pw ** 2).sum()
            obs_diff = obs_all - obs_same; e_diff = e_all - e_same
            ls = obs_same / (nW * e_same); ld = obs_diff / (nW * e_diff)
            return ls, ld, ls / ld
        ls, ld, ratio = lifts(np.arange(52))
        rng = np.random.default_rng(SEED + year)
        boot = np.array([lifts(rng.integers(0, 52, 52)) for _ in range(400)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        clus.append(dict(year=year, pods=int(keep.sum()), weekly_pod_fail_prob=p.mean(),
                         pods_never_failing=float((p == 0).mean()), pod_overdispersion=disp,
                         lift_same_vault=ls, lift_same_lo=lo[0], lift_same_hi=hi[0],
                         lift_diff_vault=ld, lift_diff_lo=lo[1], lift_diff_hi=hi[1],
                         vault_effect=ratio, vault_effect_lo=lo[2], vault_effect_hi=hi[2],
                         weekly_count_var_ratio=float(X.sum(1).var(ddof=1) / (p * (1 - p)).sum())))
    pd.DataFrame(rows).to_csv(OUT / "trace_severity.csv", index=False)
    pd.DataFrame(clus).to_csv(OUT / "trace_clustering.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string()); print(pd.DataFrame(clus).round(3).T.to_string())


# ---------------------------------------------------------------- helpers
class HQ(sb.Q):
    """Retention with per-unit scale: unit u retained w.p. 1 - min(1, r_u * theta); facts always (kappa = 0)."""
    def __init__(self, n_facts, r, theta, hard=None):
        self.n_facts = n_facts; self.r = np.asarray(r, float); self.theta = np.asarray(theta, float)
        self.g = len(self.theta); self.hardset = None if hard is None else np.asarray(hard)

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        u = np.clip(idx - self.n_facts, 0, len(self.r) - 1)
        out = 1 - np.minimum(1.0, self.r[u][..., None] * self.theta)
        out[idx < self.n_facts] = 1.0
        out[idx < 0] = 1.0
        if self.hardset is not None:
            out[np.isin(idx, self.n_facts + self.hardset)] = 1.0
        return out

    def sub(self, j):
        return HQ(self.n_facts, self.r, self.theta[j], self.hardset)


def curves_q(lin, q, rng):
    S = sb.survival_independent(lin, q)
    bc, lc = sb.occurrence_counts(lin)
    sharing = np.zeros(len(lin.answers), bool)
    np.logical_or.at(sharing, lin.br_answer, (bc > 1).any(axis=1))
    if len(lc):
        np.logical_or.at(sharing, lin.br_answer[lin.lf_branch], (lc > 1).any(axis=1))
    for a in np.flatnonzero(sharing):
        H = sb.shared_factors(lin, a)
        H = H[q[H].min(axis=1) < 1.0]
        S[a] = sb.survival_exact_answer(lin, a, q, H) if len(H) <= 16 else sb.survival_cmc_answer(lin, a, q, 4000, rng, H)
    return np.clip(S, 0, 1)


def alive_given_units(lin, unit_fail, hardened=None, chunk=32):
    """unit_fail (n_units, W) bool -> alive (A, W); facts always present."""
    A, W = len(lin.answers), unit_fail.shape[1]
    alive = np.zeros((A, W), bool)
    has_leaf = lin.br_nleaf > 0
    for w0 in range(0, W, chunk):
        c = min(chunk, W - w0)
        st = np.ones((lin.n_factors + 1, c), bool)
        st[lin.n_facts:lin.n_factors] = ~unit_fail[:, w0:w0 + c]
        if hardened is not None and len(hardened):
            st[lin.n_facts + np.asarray(hardened)] = True
        br_ok = st[lin.br_f].all(axis=1)
        if len(lin.lf_f):
            lf_ok = st[lin.lf_f].all(axis=1).astype(np.int32)
            cs = np.vstack([np.zeros((1, c), np.int32), np.cumsum(lf_ok, axis=0)])
            anyleaf = (cs[lin.lf_off[1:]] - cs[lin.lf_off[:-1]]) > 0
            anyleaf[~has_leaf] = True
        else:
            anyleaf = np.ones_like(br_ok)
        b_ok = (br_ok & anyleaf).astype(np.int32)
        cs = np.vstack([np.zeros((1, c), np.int32), np.cumsum(b_ok, axis=0)])
        alive[:, w0:w0 + c] = (cs[lin.br_off[1:]] - cs[lin.br_off[:-1]]) > 0
    return alive


def placement(n_units, present_idx, vault, rng):
    """vault-block placement: vaults in random order, pods of a vault adjacent;
    units in random order mapped round-robin onto that pod order."""
    vo = rng.permutation(np.unique(vault[present_idx]))
    rank = {v: i for i, v in enumerate(vo)}
    order = present_idx[np.lexsort((present_idx, [rank[v] for v in vault[present_idx]]))]
    units = rng.permutation(n_units)
    pod_of = np.empty(n_units, np.int64)
    pod_of[units] = order[np.arange(n_units) % len(order)]
    return pod_of


def ranking_metrics(score, fail, rng):
    jit = score + rng.random(len(score)) * 1e-9 * (np.abs(score).max() + 1e-300)
    from scipy.stats import kendalltau as kt
    return dict(tau_b=sb.kendall(score, 1 - fail), tau_rand=float(kt(jit, 1 - fail).statistic),
                p_at_10=sb.precision_at(score, fail, PLAN["top_frac"], rng))


def calib_metrics(p_fail, fail):
    q = np.quantile(p_fail, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, p_fail, side="right") - 1, 0, 9)
    ece = sum(abs(p_fail[b == k].mean() - fail[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
    return dict(brier=float(((p_fail - fail) ** 2).mean()), ece=float(ece),
                pred_lost=float(p_fail.sum()), obs_lost=float(fail.sum()),
                rel_err_lost=float((p_fail.sum() - fail.sum()) / max(fail.sum(), 1e-12)))


def load_lins():
    cfgs = sb.load_configs(PROF)
    out = {}
    for i, (name, lin0) in enumerate(cfgs.items()):
        out[name] = (i, sb.sample_answers(lin0, PROF["max_answers"], PLAN["seed_data"] + i))
    return out


def planned_predictors(name, lin):
    d = pd.read_csv(sb.HERE / "results" / "full" / f"rq2_answers_{name}.csv")
    assert (d.answer.astype(str).to_numpy() == np.asarray(lin.answers).astype(str)).all(), name
    return d


def plan_hash():
    return hashlib.sha256((sb.HERE / "analysis_plan.md").read_bytes()).hexdigest()


# ---------------------------------------------------------------- Design A
def run_replay(kinds=("week", "month", "quarter"), n_ref=2000):
    t0 = time.time()
    F, P, pods = load_trace(); vault = pods.vault_id.to_numpy()
    lins = load_lins()
    rank_rows, cal_rows, hard_rows = [], [], []
    for kind in kinds:
        f24, p24 = windows(F, P, pods, 2024, kind); th24 = severities(f24, p24)
        f25, p25 = windows(F, P, pods, 2025, kind)
        for name in CFG_ORDER:
            i, lin = lins[name]
            rng = np.random.default_rng(SEED + 10 * i + len(kind))
            # evaluation refreshes from the 2025 trace
            wins = rng.integers(0, len(f25), n_ref)
            UF = np.zeros((lin.n_units, n_ref), bool)
            for r, w in enumerate(wins):
                pod_of = placement(lin.n_units, np.flatnonzero(p25[w]), vault, rng)
                UF[:, r] = f25[w][pod_of]
            alive = alive_given_units(lin, UF)
            fail = 1 - alive.mean(1)
            # predictors
            d = planned_predictors(name, lin)
            S24 = curves_q(lin, HQ(lin.n_facts, np.ones(lin.n_units), th24), np.random.default_rng(1))
            d["EH2024_unit"] = S24.mean(1)
            Sind = sb.survival_independent(lin, HQ(lin.n_facts, np.ones(lin.n_units), th24))
            d["EH2024_ind"] = Sind.mean(1)
            m = rng.random  # noqa
            r2 = np.random.default_rng(SEED + 99)
            for p in ["EH2024_unit", "EH2024_ind", "oracle_EH_unit", "logauc_unit", "S_theta0_unit",
                      "logauc_tuple", "resilience_facts", "resilience_units", "witness_count", "banzhaf_max_neg"]:
                rank_rows.append(dict(window=kind, config=name, predictor=p, **ranking_metrics(d[p].to_numpy(), fail, r2)))
            # calibration: probabilities of failure
            planned_pf = 1 - d["oracle_EH_unit"].to_numpy()
            for lab, pf in [("survival, model fixed from 2024", 1 - d["EH2024_unit"].to_numpy()),
                            ("independence, severities from 2024", 1 - d["EH2024_ind"].to_numpy()),
                            ("survival, planned model (Beta(2,5), kappa=0.1)", planned_pf)]:
                cal_rows.append(dict(window=kind, config=name, predictor=lab, **calib_metrics(pf, fail)))
            # isotonic fit of resilience_units on a labelled half (from the 2024 trace would be fairer; here same-year)
            print(f"  {kind:7s} {name:6s} mean fail {fail.mean():.4f}  never {np.mean(fail == 0):.2f}  "
                  f"tau unit {rank_rows[-10]['tau_b']:.3f} res_u {rank_rows[-3]['tau_b']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
            # hardening (weekly windows only)
            if kind == "week":
                hard_rows += harden(name, lin, th24, UF, f24, p24, vault, rng)
    pd.DataFrame(rank_rows).to_csv(OUT / "replay_ranking.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "replay_calibration.csv", index=False)
    pd.DataFrame(hard_rows).to_csv(OUT / "replay_hardening.csv", index=False)
    json.dump(dict(stage="replay", seconds=time.time() - t0, plan_sha256=plan_hash(), seed=SEED, n_ref=n_ref),
              open(OUT / "run_info_replay.json", "w"), indent=1)


def harden(name, lin, th24, UF, f24, p24, vault, rng, kmax=20):
    inc = sb.units_of_answers(lin)
    freq = inc.groupby("u").size().sort_values(ascending=False)
    n_ans = inc.drop_duplicates().groupby("u").size()
    rho = sb.resilience(lin, units=False)
    low = np.flatnonzero(rho <= np.quantile(rho, 0.25))
    res_score = inc[inc.a.isin(low)].drop_duplicates().groupby("u").size().reindex(freq.index, fill_value=0)
    res_order = res_score.sort_values(ascending=False, kind="stable").index.to_list()
    pool = list(dict.fromkeys(list(n_ans.sort_values(ascending=False).index[:PROF["cand_pool"]]) +
                              list(freq.index[:PROF["cand_pool"] // 2])))
    # survival-greedy on planning refreshes drawn from the model fixed from 2024 (kappa = 0, empirical severities)
    prof = dict(PROF, n_plan_worlds=2000 if lin.n_factors < 200_000 else 600)
    orig = sb.draw_thetas
    sb.draw_thetas = lambda n, H, r: r.choice(th24, n) if H[0] == "emp" else orig(n, H, r)
    try:
        g24 = sb.greedy_saa(lin, kmax, prof, 0.0, ("emp",), pool)
        gpl = sb.greedy_saa(lin, kmax, PROF, PLAN["kappa"], PLAN["H"], pool)
    finally:
        sb.draw_thetas = orig
    strategies = {"frequency": list(freq.index[:kmax]), "resilience": res_order[:kmax],
                  "survival-greedy (model from 2024)": g24, "survival-greedy (planned model)": gpl}
    base = (~alive_given_units(lin, UF)).sum(0)
    rows = []
    for k in (10, 20):
        for s, order in strategies.items():
            lost = (~alive_given_units(lin, UF, order[:k])).sum(0)
            rows.append(dict(config=name, k=k, strategy=s, base_lost=base.mean(), saved=(base - lost).mean(),
                             saved_se=(base - lost).std(ddof=1) / np.sqrt(len(base))))
        rr = np.random.default_rng(SEED + k)
        sv = []
        for _ in range(10):
            h = list(rr.choice(freq.index.to_numpy(), min(k, len(freq)), replace=False))
            sv.append((base - (~alive_given_units(lin, UF, h)).sum(0)).mean())
        rows.append(dict(config=name, k=k, strategy="random", base_lost=base.mean(), saved=float(np.mean(sv)),
                         saved_se=float(np.std(sv, ddof=1) / np.sqrt(len(sv)))))
    print("     hardening k=10: " + ", ".join(f"{r['strategy']}={r['saved']:.3f}" for r in rows if r["k"] == 10), flush=True)
    return rows


# ---------------------------------------------------------------- Design B
def run_fixed(n_place=20, kmax=10):
    """Fixed placement of units on pods.  The pod-aware analyst knows each pod's
    2024 weekly failure history; evaluation is the 52 weeks of 2025."""
    t0 = time.time()
    F, P, pods = load_trace(); vault = pods.vault_id.to_numpy()
    f24, p24 = windows(F, P, pods, 2024, "week"); th24 = severities(f24, p24)
    f25, p25 = windows(F, P, pods, 2025, "week")
    # empirical-Bayes weekly failure probability per pod from 2024
    n_w = p24.sum(0); k_w = f24.sum(0)
    seen = n_w > 0
    pbar = k_w[seen].sum() / n_w[seen].sum()
    rate = k_w[seen] / n_w[seen]
    var_between = max(rate.var() - (pbar * (1 - pbar) / n_w[seen]).mean(), 1e-8)
    ab = pbar * (1 - pbar) / var_between - 1          # alpha + beta of the beta prior (method of moments)
    a0, b0 = pbar * ab, (1 - pbar) * ab
    p_hat = np.where(seen, (k_w + a0) / (n_w + a0 + b0), pbar)
    r_pod = p_hat / th24.mean()
    present25 = np.flatnonzero(p25.any(0))
    lins = load_lins()
    rows, rank_rows = [], []
    for name in ["L-ts", "L-yr", "L-sal"]:      # TPC-H answers never fail at real weekly severities (Design A)
        i, lin = lins[name]
        S_hom = curves_q(lin, HQ(lin.n_facts, np.ones(lin.n_units), th24), np.random.default_rng(1)).mean(1)
        d = planned_predictors(name, lin)
        inc = sb.units_of_answers(lin)
        freq = inc.groupby("u").size().sort_values(ascending=False)
        n_ans = inc.drop_duplicates().groupby("u").size()
        pool0 = list(dict.fromkeys(list(n_ans.sort_values(ascending=False).index[:PROF["cand_pool"]]) +
                                   list(freq.index[:PROF["cand_pool"] // 2])))
        rho = sb.resilience(lin, units=False)
        low = np.flatnonzero(rho <= np.quantile(rho, 0.25))
        res_score = inc[inc.a.isin(low)].drop_duplicates().groupby("u").size().reindex(freq.index, fill_value=0)
        res_order = res_score.sort_values(ascending=False, kind="stable").index.to_list()
        for j in range(n_place):
            rng = np.random.default_rng(SEED + 1000 * i + j)
            pod_of = placement(lin.n_units, present25, vault, rng)
            UF = f25[:, pod_of].T                                    # (units, 52)
            alive = alive_given_units(lin, UF); fail = 1 - alive.mean(1)
            r_u = r_pod[pod_of]
            S_het = curves_q(lin, HQ(lin.n_facts, r_u, th24), np.random.default_rng(1)).mean(1)
            r2 = np.random.default_rng(SEED + j)
            for lab, sc in [("survival, pod-aware", S_het), ("survival, homogeneous", S_hom),
                            ("resilience_units", d.resilience_units.to_numpy()),
                            ("resilience_facts", d.resilience_facts.to_numpy()),
                            ("witness_count", d.witness_count.to_numpy())]:
                rank_rows.append(dict(config=name, placement=j, predictor=lab, **ranking_metrics(sc, fail, r2)))
            for lab, pf in [("survival, pod-aware", 1 - S_het), ("survival, homogeneous", 1 - S_hom)]:
                rows.append(dict(config=name, placement=j, kind="calibration", predictor=lab, **calib_metrics(pf, fail)))
            # hardening: pod-aware greedy vs homogeneous greedy vs frequency vs resilience
            # pod-aware candidate pool adds the units with the highest pod risk among units touching answers
            risky = [u for u in np.argsort(-r_u) if u in n_ans.index][:PROF["cand_pool"]]
            pool = list(dict.fromkeys(pool0 + risky))
            def greedy(rv):
                orig = sb.draw_states
                def ds(l, thetas, kappa, r):
                    W = len(thetas); U = r.random((l.n_units, W), dtype=np.float32)
                    uf = U < np.minimum(1.0, rv[:, None] * thetas[None])
                    st = np.ones((l.n_factors + 1, W), bool); st[l.n_facts:l.n_factors] = ~uf
                    return np.packbits(st, axis=1), W
                od = sb.draw_thetas
                sb.draw_states = ds; sb.draw_thetas = lambda n, H, r: r.choice(th24, n)
                try:
                    return sb.greedy_saa(lin, kmax, dict(PROF, n_plan_worlds=2000 if lin.n_factors < 200_000 else 600), 0.0, ("emp",), pool)
                finally:
                    sb.draw_states = orig; sb.draw_thetas = od
            strategies = {"survival-greedy, pod-aware": greedy(r_u),
                          "survival-greedy, homogeneous": greedy(np.ones(lin.n_units)),
                          "frequency": list(freq.index[:kmax]), "resilience": res_order[:kmax]}
            base = (~alive).sum(0)
            for s, order in strategies.items():
                lost = (~alive_given_units(lin, UF, order[:kmax])).sum(0)
                rows.append(dict(config=name, placement=j, kind="hardening", predictor=s,
                                 base_lost=base.mean(), saved=(base - lost).mean()))
        sub = pd.DataFrame([r for r in rows if r["config"] == name and r["kind"] == "hardening"])
        print(f"  {name}: " + ", ".join(f"{k}={v:.3f}" for k, v in sub.groupby("predictor").saved.mean().items())
              + f"  ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "fixed_placement.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(OUT / "fixed_ranking.csv", index=False)
    json.dump(dict(stage="fixed", seconds=time.time() - t0, plan_sha256=plan_hash(), seed=SEED,
                   n_place=n_place, prior_alpha=a0, prior_beta=b0, pbar=pbar),
              open(OUT / "run_info_fixed.json", "w"), indent=1)


# ---------------------------------------------------------------- bootstrap of Design A ranking (weekly)
def run_boot(n_ref=2000, B=1000):
    """Recreates the weekly Design A refreshes (same seeds) for the Lahman configurations,
    saves per-answer realised failure, and bootstraps answers for tau differences."""
    from scipy.stats import kendalltau as kt
    F, P, pods = load_trace(); vault = pods.vault_id.to_numpy()
    f24, p24 = windows(F, P, pods, 2024, "week"); th24 = severities(f24, p24)
    f25, p25 = windows(F, P, pods, 2025, "week")
    lins = load_lins(); rows = []
    for name in ["L-ts", "L-yr", "L-sal"]:
        i, lin = lins[name]
        rng = np.random.default_rng(SEED + 10 * i + len("week"))
        wins = rng.integers(0, len(f25), n_ref)
        UF = np.zeros((lin.n_units, n_ref), bool)
        for r, w in enumerate(wins):
            UF[:, r] = f25[w][placement(lin.n_units, np.flatnonzero(p25[w]), vault, rng)]
        fail = 1 - alive_given_units(lin, UF).mean(1)
        d = planned_predictors(name, lin)
        d["EH2024_unit"] = curves_q(lin, HQ(lin.n_facts, np.ones(lin.n_units), th24), np.random.default_rng(1)).mean(1)
        d["realised_fail_2025_week"] = fail
        d.to_csv(OUT / f"replay_answers_week_{name}.csv", index=False)
        y = 1 - fail; rb = np.random.default_rng(SEED + 7)
        jit = {p: d[p].to_numpy() + rb.random(len(d)) * 1e-9 * (np.abs(d[p]).max() + 1e-300)
               for p in ["EH2024_unit", "resilience_units", "resilience_facts", "witness_count"]}
        for base in ["resilience_units", "resilience_facts", "witness_count"]:
            for metric in ("tau_b", "tau_rand"):
                src = d if metric == "tau_b" else pd.DataFrame(jit)
                est = kt(src["EH2024_unit"], y).statistic - kt(src[base], y).statistic
                bs = []
                for _ in range(B):
                    ix = rb.integers(0, len(y), len(y))
                    bs.append(kt(np.asarray(src["EH2024_unit"])[ix], y[ix]).statistic - kt(np.asarray(src[base])[ix], y[ix]).statistic)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                rows.append(dict(config=name, metric=metric, baseline=base, diff=est, ci_lo=lo, ci_hi=hi))
        print(name, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "replay_ranking_bootstrap.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    {"stats": run_stats, "replay": run_replay, "fixed": run_fixed, "boot": run_boot}[sys.argv[1]]()
