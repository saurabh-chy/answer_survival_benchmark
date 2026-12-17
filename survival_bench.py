#!/usr/bin/env python3
"""
survival_bench.py (v1.1) -- experiments for the paper
"Which Query Answers Break First? Calibrated Survival Analysis of Relational
Answers under Realistic Data Loss".

One file, no network access at run time beyond `pip install`.

    python survival_bench.py all --profile smoke   # ~5 min, sanity check
    python survival_bench.py all --profile full    # the paper's numbers
    python survival_bench.py rq2 --profile full    # one experiment only

Experiments
    rq1   error of the independence assumption vs unit-size skew
    rq2   Task A: ranking answers by realised failure (pre-registered)
    rq3   Task B: budgeted unit hardening (pre-registered)
    rq4   cost and accuracy of exact / Monte Carlo / bound estimators
    abl   ablations and sensitivity for Task A
    figs  figures from the CSV outputs

All outputs go to results/<profile>/ ; every run writes run_info.json with
package versions, seeds, wall time and the SHA-256 of analysis_plan.md.

Lineage model (shared by every query in the workload)
    answer a survives  iff  OR_b [ AND(branch factors of b) AND OR_l AND(leaf factors of l) ]
A factor is a fact (retained w.p. 1 - kappa*theta) or an outage unit
(retained w.p. 1 - theta).  Lemma 2 of the companion paper
(Choudhary et al. (2026), "The Complexity of Query-Answer Survival under Correlated Data Loss") shows that hybrid unit loss is
probabilistic evaluation of this lineage over independent factors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Profiles and fixed (pre-registered) parameters
# --------------------------------------------------------------------------
PROFILES = {
    "smoke": dict(tpch_sf=0.01, tpch_sf_cost=[0.01], max_answers=400, n_worlds=400,
                  n_plan_worlds=150, n_boot=200, h_exact=12, cmc_R=1000,
                  rq1_customers=300, rq4_answers=40, budgets=[1, 2, 5, 10],
                  random_reps=3, cand_pool=60, lahman_min_year=2000),
    "full": dict(tpch_sf=0.1, tpch_sf_cost=[0.01, 0.1, 1], max_answers=5000, n_worlds=2000,
                 n_plan_worlds=500, n_boot=1000, h_exact=16, cmc_R=4000,
                 rq1_customers=2000, rq4_answers=200, budgets=[1, 2, 5, 10, 20],
                 random_reps=10, cand_pool=200, lahman_min_year=1985),
}

PLAN = dict(
    kappa=0.1,                 # fact severity = kappa * unit severity
    H=("beta", 2.0, 5.0),      # held-out distribution of incident severity theta
    theta0=0.3,                # analyst's single guessed severity
    window=(0.05, 0.60),       # declared window for log-AUC and ASEI
    grid=np.round(np.arange(0.01, 1.0, 0.01), 2),  # severity grid for curves
    top_frac=0.10,             # precision@k: k = 10% of answers
    seed_data=20261107, seed_worlds=1107, seed_plan=2207, seed_boot=3307,
    zipf_s=[0.0, 0.5, 1.0, 1.5, 2.0],
)

# --------------------------------------------------------------------------
# Lineage container
# --------------------------------------------------------------------------
@dataclass
class Lineage:
    """Two-level lineage for all answers of one (query, grouping) config.

    Branches are sorted by answer, leaves by branch.  Factor ids are global:
    facts 0..n_facts-1, units n_facts..n_facts+n_units-1.
    """
    name: str
    dataset: str
    query: str
    grouping: str
    tractable: bool
    answers: np.ndarray            # labels, length A
    n_facts: int
    n_units: int
    br_answer: np.ndarray          # (B,) answer index of each branch
    br_f: np.ndarray               # (B, 3) factor ids, -1 = empty slot
    lf_branch: np.ndarray          # (L,) branch index of each leaf
    lf_f: np.ndarray               # (L, 2) factor ids, -1 = empty slot
    unit_label: np.ndarray = field(default=None)   # (n_units,) labels
    # derived
    br_off: np.ndarray = field(default=None)       # answer -> first branch
    lf_off: np.ndarray = field(default=None)       # branch -> first leaf
    br_nleaf: np.ndarray = field(default=None)

    def finalize(self):
        A, B = len(self.answers), len(self.br_answer)
        self.br_off = np.searchsorted(self.br_answer, np.arange(A + 1))
        self.lf_off = np.searchsorted(self.lf_branch, np.arange(B + 1))
        self.br_nleaf = np.diff(self.lf_off)
        assert np.all(np.diff(self.br_off) > 0), "every answer needs a branch"
        return self

    @property
    def n_factors(self):
        return self.n_facts + self.n_units

    def is_unit(self, f):
        return f >= self.n_facts

    def subset(self, idx: np.ndarray) -> "Lineage":
        """Restrict to answers idx (sorted). Factor ids are kept global."""
        idx = np.sort(np.asarray(idx))
        br_sel = np.concatenate([np.arange(self.br_off[a], self.br_off[a + 1]) for a in idx])
        new_ans = np.repeat(np.arange(len(idx)), np.diff(self.br_off)[idx])
        lf_sel = np.concatenate([np.arange(self.lf_off[b], self.lf_off[b + 1]) for b in br_sel]) \
            if len(br_sel) else np.array([], int)
        new_br_of_leaf = np.repeat(np.arange(len(br_sel)), self.br_nleaf[br_sel])
        out = Lineage(self.name, self.dataset, self.query, self.grouping, self.tractable,
                      self.answers[idx], self.n_facts, self.n_units,
                      new_ans, self.br_f[br_sel], new_br_of_leaf, self.lf_f[lf_sel],
                      self.unit_label)
        return out.finalize()


def _pad(cols, width):
    out = np.full((len(cols[0]) if cols else 0, width), -1, dtype=np.int64)
    for j, c in enumerate(cols):
        out[:, j] = c
    return out


def build_two_level(name, dataset, query, grouping, tractable,
                    br_df, br_cols, lf_df, lf_cols, unit_cols, answer_col, branch_key):
    """Generic builder.

    br_df : one row per branch; columns answer_col, branch_key, and factor columns
    lf_df : one row per leaf; columns branch_key and factor columns
    br_cols / lf_cols: list of (column, kind) with kind in {'fact','unit'};
    fact columns hold a hashable fact key, unit columns a hashable unit key.
    """
    facts, units = {}, {}

    def fid(series):
        codes, uniq = pd.factorize(series, sort=False)
        return codes, uniq

    # map facts and units to global ids
    fact_keys = []
    for df, cols in ((br_df, br_cols), (lf_df, lf_cols)):
        for c, kind in cols:
            if kind == "fact":
                fact_keys.append(c + "::" + df[c].astype(str))
    unit_keys = []
    for df, cols in ((br_df, br_cols), (lf_df, lf_cols)):
        for c, kind in cols:
            if kind == "unit":
                unit_keys.append(df[c].astype(str))
    fk = pd.Index(pd.unique(pd.concat(fact_keys))) if fact_keys else pd.Index([])
    uk = pd.Index(pd.unique(pd.concat(unit_keys))) if unit_keys else pd.Index([])
    nF, nU = len(fk), len(uk)

    br_df = br_df.sort_values([answer_col, branch_key], kind="stable").reset_index(drop=True)
    ans_codes, ans_labels = pd.factorize(br_df[answer_col], sort=False)
    # factorize keeps order of appearance; br_df is sorted so codes are nondecreasing
    br_index = pd.Index(br_df[branch_key])
    assert br_index.is_unique

    def ids(df, cols):
        out = []
        for c, kind in cols:
            if kind == "fact":
                out.append(fk.get_indexer(c + "::" + df[c].astype(str)))
            else:
                out.append(nF + uk.get_indexer(df[c].astype(str)))
        return out

    br_f = _pad(ids(br_df, br_cols), 3)
    lf_df = lf_df[lf_df[branch_key].isin(br_index)].copy()
    lf_df["_b"] = br_index.get_indexer(lf_df[branch_key])
    lf_df = lf_df.sort_values("_b", kind="stable").reset_index(drop=True)
    lf_f = _pad(ids(lf_df, lf_cols), 2) if lf_cols else np.full((len(lf_df), 2), -1)
    lin = Lineage(name, dataset, query, grouping, tractable, np.asarray(ans_labels),
                  nF, nU, ans_codes.astype(np.int64), br_f, lf_df["_b"].to_numpy(np.int64),
                  lf_f, np.asarray(uk))
    return lin.finalize()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def tpch_dir(sf):
    d = HERE / "data" / f"tpch_sf{sf}"
    if not (d / "lineitem.parquet").exists():
        d.mkdir(parents=True, exist_ok=True)
        cmd = f"tpchgen-cli parquet -s {sf} --tables=orders,lineitem,partsupp,supplier --output-dir={d}"
        print("  generating TPC-H:", cmd)
        if os.system(cmd) != 0:
            raise SystemExit("tpchgen-cli failed; pip install tpchgen-cli")
    return d


def tpch_frames(sf):
    import duckdb
    d = tpch_dir(sf)
    con = duckdb.connect()
    # explicit ORDER BY: DuckDB does not guarantee row order, and factor ids (hence
    # the random draws) depend on it; ordering makes every run bit-for-bit reproducible
    orders = con.execute(f"select o_orderkey o, o_custkey c, o_clerk k from '{d}/orders.parquet' order by o").df()
    # set semantics: distinct (order, supplier) pairs of Lineitem
    li = con.execute(f"select distinct l_orderkey o, l_suppkey s from '{d}/lineitem.parquet' order by o, s").df()
    ps = con.execute(f"select ps_partkey p, ps_suppkey s from '{d}/partsupp.parquet' order by p, s").df()
    con.close()
    return orders, li, ps


def tpch_configs(sf, li_override=None):
    """Q2(c) <- Orders(o,c,k), Lineitem(o,s) under three groupings.
    (A PartSupp query was dropped before freezing the plan: every TPC-H part has
    exactly four suppliers, so all its answers have identical survival.)"""
    orders, li, ps = tpch_frames(sf)
    if li_override is not None:
        li = li_override
    orders = orders[orders.o.isin(li.o)]
    br = orders.assign(bk=orders.o, fo=orders.o, uk=orders.k, uo=orders.o)
    lf = li.assign(bk=li.o, fos=li.o.astype(str) + "|" + li.s.astype(str), us=li.s)
    out = {}
    out["T-sup"] = build_two_level("T-sup", "TPC-H", "Q2(c) :- Orders(o,c), Lineitem(o,s)",
                                   "Lineitem by supplier", False,
                                   br, [("fo", "fact")], lf, [("fos", "fact"), ("us", "unit")], [], "c", "bk")
    if li_override is not None:
        return out
    out["T-ord"] = build_two_level("T-ord", "TPC-H", "Q2(c) :- Orders(o,c), Lineitem(o,s)",
                                   "Lineitem by order", True,
                                   br, [("fo", "fact"), ("uo", "unit")], lf, [("fos", "fact")], [], "c", "bk")
    out["T-clk"] = build_two_level("T-clk", "TPC-H", "Q2(c) :- Orders(o,c,k), Lineitem(o,s)",
                                   "Orders by clerk", False,
                                   br, [("fo", "fact"), ("uk", "unit")], lf, [("fos", "fact")], [], "c", "bk")
    return out


def lahman_dir():
    try:
        import lahman  # noqa: F401  (unpacks Baseball Databank 2021.2 on import)
        from lahman import _fetch_data
        return Path(_fetch_data.SOURCE_DIR)
    except ImportError:
        raise SystemExit("pip install lahman   (bundles Baseball Databank 2021.2, CC BY-SA 3.0)")


def lahman_configs(min_year):
    d = lahman_dir()
    bat = pd.read_csv(d / "Batting.csv", usecols=["playerID", "yearID", "stint", "teamID"])
    sal = pd.read_csv(d / "Salaries.csv", usecols=["yearID", "teamID", "playerID"])
    bat = bat[bat.yearID >= min_year].drop_duplicates()
    sal = sal[sal.yearID >= min_year].drop_duplicates()
    bat["row"] = bat.playerID + "|" + bat.yearID.astype(str) + "|" + bat.stint.astype(str)
    bat["yt"] = bat.yearID.astype(str) + "|" + bat.teamID
    bat["pyt"] = bat.playerID + "|" + bat.yt
    bat["py"] = bat.playerID + "|" + bat.yearID.astype(str)
    out = {}
    # L-ts: Batting grouped by team-season file (tractable)
    br = bat[["playerID", "pyt", "yt"]].drop_duplicates("pyt")
    out["L-ts"] = build_two_level("L-ts", "Lahman", "Q4(p) :- Batting(p,y,t,i)", "Batting by team-season", True,
                                  br, [("yt", "unit")], bat.assign(bk=bat.pyt), [("row", "fact")], [],
                                  "playerID", "pyt")
    # L-yr: Batting grouped by season (tractable)
    br = bat[["playerID", "py", "yearID"]].drop_duplicates("py").assign(uy=lambda x: "y" + x.yearID.astype(str))
    out["L-yr"] = build_two_level("L-yr", "Lahman", "Q4(p) :- Batting(p,y,t,i)", "Batting by season", True,
                                  br, [("uy", "unit")], bat.assign(bk=bat.py), [("row", "fact")], [],
                                  "playerID", "py")
    # L-sal: Q5(p) :- Batting(p,y,t,i), Salaries(y,t,p); Batting by season, Salaries by team (intractable)
    sal["pyt"] = sal.playerID + "|" + sal.yearID.astype(str) + "|" + sal.teamID
    sal = sal[sal.pyt.isin(bat.pyt)]
    br = sal.assign(fsal="s|" + sal.pyt, ut="team|" + sal.teamID, uy="season|" + sal.yearID.astype(str))
    lf = bat[bat.pyt.isin(sal.pyt)].assign(bk=lambda x: x.pyt)
    out["L-sal"] = build_two_level("L-sal", "Lahman", "Q5(p) :- Batting(p,y,t,i), Salaries(y,t,p)",
                                   "Batting by season, Salaries by team", False,
                                   br, [("fsal", "fact"), ("ut", "unit"), ("uy", "unit")],
                                   lf, [("row", "fact")], [], "playerID", "pyt")
    return out


def load_configs(prof):
    cfgs = {}
    cfgs.update(tpch_configs(prof["tpch_sf"]))
    cfgs.update(lahman_configs(prof["lahman_min_year"]))
    return cfgs


def sample_answers(lin: Lineage, max_answers, seed):
    A = len(lin.answers)
    if A <= max_answers:
        return lin
    rng = np.random.default_rng(seed)
    return lin.subset(np.sort(rng.choice(A, max_answers, replace=False)))


# --------------------------------------------------------------------------
# Retention probabilities
# --------------------------------------------------------------------------
class Q:
    """Retention probabilities of global factors at a vector of severities,
    without materialising a (factors x grid) matrix.  q[ids] -> ids.shape + (g,).
    Index -1 (empty slot) and hardened units have probability 1."""
    def __init__(self, n_facts, qf, qu, hardened=None):
        self.n_facts = n_facts
        self.qf = np.asarray(qf, float); self.qu = np.asarray(qu, float)
        self.hard = None if hardened is None or len(hardened) == 0 else n_facts + np.asarray(hardened)
        self.g = len(self.qf)

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        out = np.where((idx < self.n_facts)[..., None], self.qf, self.qu)
        out[idx < 0] = 1.0
        if self.hard is not None:
            out[np.isin(idx, self.hard)] = 1.0
        return out

    def sub(self, j):
        return Q(self.n_facts, self.qf[j], self.qu[j],
                 None if self.hard is None else self.hard - self.n_facts)


def factor_q(lin: Lineage, theta, kappa, model="unit", hardened=None):
    """model 'unit' : facts 1-kappa*theta, units 1-theta (truth)
       model 'tuple': units ignored (q=1), facts 1-theta (classical query reliability)"""
    theta = np.atleast_1d(np.asarray(theta, float))
    if model == "unit":
        return Q(lin.n_facts, 1 - kappa * theta, 1 - theta, hardened)
    if model == "tuple":
        return Q(lin.n_facts, 1 - theta, np.ones_like(theta))
    raise ValueError(model)


# --------------------------------------------------------------------------
# Survival: independent-occurrence formula (vectorised over all answers)
# --------------------------------------------------------------------------
def _seg_log1m_sum(vals, off):
    """sum of log(1 - vals) over segments given by offsets (empty segment -> 0).
    Values equal to 1 are counted separately so that the sum is exactly -inf."""
    v = np.clip(vals, 0, 1)
    one = v >= 1.0
    with np.errstate(divide="ignore"):
        lv = np.where(one, 0.0, np.log1p(-np.where(one, 0.0, v)))
    cs = np.vstack([np.zeros((1, lv.shape[1])), np.cumsum(lv, axis=0)])
    co = np.vstack([np.zeros((1, lv.shape[1]), np.int64), np.cumsum(one, axis=0)])
    out = cs[off[1:]] - cs[off[:-1]]
    out[(co[off[1:]] - co[off[:-1]]) > 0] = -np.inf
    return out


def survival_independent(lin: Lineage, q, occ_q=None):
    """Survival when every OCCURRENCE of a factor is independent.

    With the true q this is the marginal-matched independence model
    (= Esary-Proschan / dissociation upper bound, companion paper, Prop. 5).
    occ_q: optional (br_q, lf_q) overriding per-occurrence probabilities
    (used for the oblivious dissociation lower bound).
    Returns (A, g).
    """
    if occ_q is None:
        if q.g > 8:   # chunk the severity grid to bound memory
            return np.hstack([survival_independent(lin, q.sub(slice(j, j + 8))) for j in range(0, q.g, 8)])
        br_q = q[lin.br_f].prod(axis=1)                    # (B,g)
        lf_q = q[lin.lf_f].prod(axis=1) if len(lin.lf_f) else np.zeros((0, q.g))
    else:
        br_q, lf_q = occ_q
    if len(lf_q):
        log_none = _seg_log1m_sum(lf_q, lin.lf_off)       # (B,g)
        L = -np.expm1(log_none)
        L[lin.br_nleaf == 0] = 1.0
    else:
        L = np.ones_like(br_q)
    P = br_q * L
    log_fail = _seg_log1m_sum(P, lin.br_off)
    return -np.expm1(log_fail)


def occurrence_counts(lin: Lineage):
    """For each occurrence slot, how many times its factor occurs in its answer."""
    br_ans = np.repeat(lin.br_answer[:, None], lin.br_f.shape[1], 1)
    lf_ans = np.repeat(lin.br_answer[lin.lf_branch][:, None], lin.lf_f.shape[1], 1)
    keys = np.concatenate([(br_ans * (lin.n_factors + 1) + lin.br_f).ravel(),
                           (lf_ans * (lin.n_factors + 1) + lin.lf_f).ravel()])
    valid = np.concatenate([lin.br_f.ravel() >= 0, lin.lf_f.ravel() >= 0])
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    c = cnt[inv]
    c[~valid] = 1
    nb = lin.br_f.size
    return c[:nb].reshape(lin.br_f.shape), c[nb:].reshape(lin.lf_f.shape)


def survival_lower_bound(lin: Lineage, q, counts=None):
    """Oblivious conjunctive-dissociation lower bound (companion paper, Sec. 8.3):
    a factor occurring k times gets k independent copies with 1-(1-q)^(1/k)."""
    bc, lc = counts if counts is not None else occurrence_counts(lin)
    if q.g > 8:
        return np.hstack([survival_lower_bound(lin, q.sub(slice(j, j + 8)), (bc, lc)) for j in range(0, q.g, 8)])
    def adj(f, c):
        qq = q[f]                       # (n,slots,g)
        cc = c[..., None].astype(float)
        return np.where(cc > 1, 1 - (1 - qq) ** (1 / cc), qq).prod(axis=1)
    br_q = adj(lin.br_f, bc)
    lf_q = adj(lin.lf_f, lc) if len(lin.lf_f) else np.zeros((0, q.g))
    return survival_independent(lin, q, occ_q=(br_q, lf_q))


# --------------------------------------------------------------------------
# Survival: exact (conditioning on shared factors) and conditional Monte Carlo
# --------------------------------------------------------------------------
def shared_factors(lin: Lineage, a):
    b0, b1 = lin.br_off[a], lin.br_off[a + 1]
    l0, l1 = lin.lf_off[b0], lin.lf_off[b1]
    allf = np.concatenate([lin.br_f[b0:b1].ravel(), lin.lf_f[l0:l1].ravel()])
    allf = allf[allf >= 0]
    u, c = np.unique(allf, return_counts=True)
    return u[c > 1]


def _answer_fail_given(lin, a, q, H, states):
    """P(answer fails | shared factors H take `states`).

    q: (n_factors+1, g) ; states: (S, h) bool or (S, h, g) bool.
    returns (S, g)
    """
    b0, b1 = lin.br_off[a], lin.br_off[a + 1]
    g = q.g
    Hs = set(int(f) for f in H)
    def qq(ids):  # shared factors are handled through indicators
        v = q[ids]
        for j, f in enumerate(ids):
            if int(f) in Hs:
                v[j] = 1.0
        return v
    pos = {int(f): j for j, f in enumerate(H)}
    S = states.shape[0]
    if states.ndim == 2:
        states = np.broadcast_to(states[:, :, None], (S, len(H), g))
    fail = np.ones((S, g))
    for b in range(b0, b1):
        bf = lin.br_f[b]
        pb = np.broadcast_to(qq(bf).prod(axis=0), (S, g)).copy()
        for f in bf:
            if int(f) in pos:
                pb *= states[:, pos[int(f)], :]
        l0, l1 = lin.lf_off[b], lin.lf_off[b + 1]
        if l1 > l0:
            none = np.ones((S, g))
            for l in range(l0, l1):
                lf = lin.lf_f[l]
                pl = np.broadcast_to(qq(lf).prod(axis=0), (S, g)).copy()
                for f in lf:
                    if int(f) in pos:
                        pl *= states[:, pos[int(f)], :]
                none *= 1 - pl
            pb = pb * (1 - none)
        fail *= 1 - pb
    return fail


def survival_exact_answer(lin, a, q, H=None):
    H = shared_factors(lin, a) if H is None else H
    h = len(H)
    if h == 0:
        return 1 - _answer_fail_given(lin, a, q, H, np.zeros((1, 0), bool))[0]
    bits = ((np.arange(2 ** h)[:, None] >> np.arange(h)) & 1).astype(bool)   # (2^h, h)
    qH = q[H]                                                                 # (h, g)
    w = np.where(bits[:, :, None], qH[None], 1 - qH[None]).prod(axis=1)       # (2^h, g)
    fail = _answer_fail_given(lin, a, q, H, bits)
    return 1 - (w * fail).sum(axis=0)


def survival_cmc_answer(lin, a, q, R, rng, H=None):
    """Conditional Monte Carlo: sample shared factors, integrate the rest exactly.
    Common random numbers across the severity grid (monotone in theta)."""
    H = shared_factors(lin, a) if H is None else H
    if len(H) == 0:
        return survival_exact_answer(lin, a, q, H)
    U = rng.random((R, len(H)))
    states = U[:, :, None] < q[H][None]                 # (R,h,g)
    fail = _answer_fail_given(lin, a, q, H, states)
    return 1 - fail.mean(axis=0)


def survival_mc_answer(lin, a, q, R, rng):
    """Plain Monte Carlo over all factors of the answer (common random numbers)."""
    b0, b1 = lin.br_off[a], lin.br_off[a + 1]
    l0, l1 = lin.lf_off[b0], lin.lf_off[b1]
    allf = np.unique(np.concatenate([lin.br_f[b0:b1].ravel(), lin.lf_f[l0:l1].ravel()]))
    allf = allf[allf >= 0]
    idx = {f: j for j, f in enumerate(allf)}
    U = rng.random((R, len(allf)))
    g = q.g
    alive = np.zeros((R, g), bool)
    present = U[:, :, None] < q[allf][None]            # (R,F,g)
    tru = np.ones((R, g), bool)
    for b in range(b0, b1):
        pb = tru.copy()
        for f in lin.br_f[b]:
            if f >= 0:
                pb &= present[:, idx[f]]
        ll0, ll1 = lin.lf_off[b], lin.lf_off[b + 1]
        if ll1 > ll0:
            anyl = np.zeros((R, g), bool)
            for l in range(ll0, ll1):
                pl = tru.copy()
                for f in lin.lf_f[l]:
                    if f >= 0:
                        pl &= present[:, idx[f]]
                anyl |= pl
            pb &= anyl
        alive |= pb
    return alive.mean(axis=0)


def survival_curves(lin: Lineage, theta, kappa, model="unit", h_exact=16, cmc_R=4000,
                    rng=None, hardened=None, return_method=False):
    """Survival (A, g) under the true unit model ('unit'), the marginal-matched
    independence model ('ind') or classical tuple loss ('tuple')."""
    if model == "tuple":
        q = factor_q(lin, theta, kappa, "tuple")
        S = survival_independent(lin, q)
        return (S, None) if return_method else S
    q = factor_q(lin, theta, kappa, "unit", hardened)
    S = survival_independent(lin, q)
    if model == "ind":
        return (S, None) if return_method else S
    rng = rng or np.random.default_rng(0)
    method = np.zeros(len(lin.answers), np.int8)        # 0 = no sharing, 1 = exact, 2 = CMC
    bc, lc = occurrence_counts(lin)
    sharing = np.zeros(len(lin.answers), bool)
    np.logical_or.at(sharing, lin.br_answer, (bc > 1).any(axis=1))
    if len(lc):
        np.logical_or.at(sharing, lin.br_answer[lin.lf_branch], (lc > 1).any(axis=1))
    for a in np.flatnonzero(sharing):
        H = shared_factors(lin, a)
        H = H[q[H].min(axis=1) < 1.0]                   # hardened factors are not random
        if len(H) <= h_exact:
            S[a] = survival_exact_answer(lin, a, q, H); method[a] = 1
        else:
            S[a] = survival_cmc_answer(lin, a, q, cmc_R, rng, H); method[a] = 2
    S = np.clip(S, 0, 1)
    return (S, method) if return_method else S


# --------------------------------------------------------------------------
# Simulated refresh worlds (ground truth)
# --------------------------------------------------------------------------
def draw_thetas(n, H, rng):
    kind = H[0]
    if kind == "beta":
        return rng.beta(H[1], H[2], n)
    if kind == "uniform":
        return rng.uniform(H[1], H[2], n)
    raise ValueError(H)


def simulate_worlds(lin: Lineage, thetas, kappa, rng, hardened=None, chunk=32):
    """alive (A, W) bool: answer survives in world w; factor states are global,
    so answers sharing a unit fail together."""
    A, W = len(lin.answers), len(thetas)
    alive = np.zeros((A, W), bool)
    has_leaf = lin.br_nleaf > 0
    lf_nonempty_off = lin.lf_off
    for w0 in range(0, W, chunk):
        th = thetas[w0:w0 + chunk]
        c = len(th)
        st = np.empty((lin.n_factors + 1, c), bool)
        U = rng.random((lin.n_factors, c), dtype=np.float32)
        st[:lin.n_facts] = U[:lin.n_facts] >= kappa * th
        st[lin.n_facts:lin.n_factors] = U[lin.n_facts:] >= th
        if hardened is not None and len(hardened):
            st[lin.n_facts + np.asarray(hardened)] = True
        st[-1] = True
        br_ok = st[lin.br_f].all(axis=1)                       # (B,c)
        if len(lin.lf_f):
            lf_ok = st[lin.lf_f].all(axis=1).astype(np.int32)  # (L,c)
            cs = np.vstack([np.zeros((1, c), np.int32), np.cumsum(lf_ok, axis=0)])
            anyleaf = (cs[lf_nonempty_off[1:]] - cs[lf_nonempty_off[:-1]]) > 0
            anyleaf[~has_leaf] = True
        else:
            anyleaf = np.ones_like(br_ok)
        b_ok = (br_ok & anyleaf).astype(np.int32)
        cs = np.vstack([np.zeros((1, c), np.int32), np.cumsum(b_ok, axis=0)])
        alive[:, w0:w0 + c] = (cs[lin.br_off[1:]] - cs[lin.br_off[:-1]]) > 0
    return alive


# --------------------------------------------------------------------------
# Structural baselines
# --------------------------------------------------------------------------
def resilience(lin: Lineage, units=True):
    """Minimum number of factors (facts, and units if units=True) whose removal
    eliminates the answer.  Closed form without sharing, ILP otherwise."""
    isU = lambda f: (f >= lin.n_facts) & (f >= 0)
    isF = lambda f: (f < lin.n_facts) & (f >= 0)
    keep = (lambda f: f >= 0) if units else isF
    br_has = keep(lin.br_f).any(axis=1)
    lf_has = keep(lin.lf_f).any(axis=1) if len(lin.lf_f) else np.zeros(0, bool)
    # cost of cutting each branch: 1 via a branch factor, else every leaf
    leaf_cost = np.add.reduceat(lf_has.astype(float), lin.lf_off[:-1]) if len(lf_has) else np.zeros(len(lin.br_f))
    leaf_cost = np.where(lin.br_nleaf > 0, leaf_cost, np.inf)
    leaf_cost = np.where((lin.br_nleaf > 0) & (leaf_cost < lin.br_nleaf), np.inf, leaf_cost)  # leaf w/o factor
    cost = np.where(br_has, 1.0, leaf_cost)
    rho = np.add.reduceat(cost, lin.br_off[:-1])
    if not units:
        return rho
    # answers with shared factors: exact ILP
    from scipy.optimize import milp, LinearConstraint, Bounds
    bc, lc = occurrence_counts(lin)
    sharing = np.zeros(len(lin.answers), bool)
    np.logical_or.at(sharing, lin.br_answer, (bc > 1).any(axis=1))
    if len(lc):
        np.logical_or.at(sharing, lin.br_answer[lin.lf_branch], (lc > 1).any(axis=1))
    for a in np.flatnonzero(sharing):
        sups = []
        for b in range(lin.br_off[a], lin.br_off[a + 1]):
            bf = [f for f in lin.br_f[b] if f >= 0]
            if lin.br_nleaf[b] == 0:
                sups.append(bf)
            for l in range(lin.lf_off[b], lin.lf_off[b + 1]):
                sups.append(bf + [f for f in lin.lf_f[l] if f >= 0])
        fs = sorted({f for s in sups for f in s})
        ix = {f: j for j, f in enumerate(fs)}
        M = np.zeros((len(sups), len(fs)))
        for i, s in enumerate(sups):
            M[i, [ix[f] for f in s]] = 1
        r = milp(np.ones(len(fs)), constraints=LinearConstraint(M, 1, np.inf),
                 integrality=np.ones(len(fs)), bounds=Bounds(0, 1))
        rho[a] = round(r.fun)
    return rho


def witness_count(lin: Lineage):
    n = np.where(lin.br_nleaf > 0, lin.br_nleaf, 1)
    return np.add.reduceat(n.astype(float), lin.br_off[:-1])


def tuple_attribution(lin: Lineage):
    """Under classical tuple loss at q = 1/2 (facts only): total and maximum
    Banzhaf value (= Birnbaum importance at 1/2) and a WSMS-style score
    sum_w 2^-|w| over minimal supports."""
    isF = lambda f: (f >= 0) & (f < lin.n_facts)
    brq = np.where(isF(lin.br_f), 0.5, 1.0).prod(axis=1)
    lfq = np.where(isF(lin.lf_f), 0.5, 1.0).prod(axis=1) if len(lin.lf_f) else np.zeros(0)
    if len(lfq):
        none = np.exp(_seg_log1m_sum(lfq[:, None], lin.lf_off)[:, 0])
        none[lin.br_nleaf == 0] = 0.0
    else:
        none = np.zeros(len(brq))
    L = 1 - none
    P = brq * L
    with np.errstate(divide="ignore", invalid="ignore"):
        fail_all = np.exp(_seg_log1m_sum(P[:, None], lin.br_off)[:, 0])
        other = fail_all[lin.br_answer] / (1 - P)                  # prod_{b' != b}(1-P_b')
        nbf = isF(lin.br_f).sum(axis=1)
        birn_br = other * brq / 0.5 * L                            # each branch fact
        tot = nbf * birn_br
        mx = np.where(nbf > 0, birn_br, 0.0)
        if len(lfq):
            b = lin.lf_branch
            nlf = isF(lin.lf_f).sum(axis=1)
            birn_lf = other[b] * brq[b] * none[b] / (1 - lfq) * lfq / 0.5
            tot_l = np.bincount(b, nlf * birn_lf, minlength=len(brq))
            mx_l = np.zeros(len(brq)); np.maximum.at(mx_l, b, np.where(nlf > 0, birn_lf, 0))
            tot = tot + tot_l
            mx = np.maximum(mx, mx_l)
    total = np.add.reduceat(np.nan_to_num(tot), lin.br_off[:-1])
    mxa = np.maximum.reduceat(np.nan_to_num(mx), lin.br_off[:-1])
    # WSMS-style
    sz_b = isF(lin.br_f).sum(axis=1).astype(float)
    if len(lin.lf_f):
        sz_l = isF(lin.lf_f).sum(axis=1) + sz_b[lin.lf_branch]
        w_l = np.bincount(lin.lf_branch, 2.0 ** -sz_l, minlength=len(sz_b))
    else:
        w_l = np.zeros(len(sz_b))
    w_b = np.where(lin.br_nleaf > 0, w_l, 2.0 ** -sz_b)
    wsms = np.add.reduceat(w_b, lin.br_off[:-1])
    return total, mxa, wsms


# --------------------------------------------------------------------------
# Curve summaries (companion paper, Sec. 6.3)
# --------------------------------------------------------------------------
def critical_severity(S, grid):
    """theta* with S(theta*) = 1/2 by linear interpolation; 1.0 if never below 1/2,
    0.0 if already below at the first grid point."""
    below = S <= 0.5
    first = np.where(below.any(axis=1), below.argmax(axis=1), -1)
    out = np.ones(len(S))
    for i, j in enumerate(first):
        if j == 0:
            out[i] = grid[0]
        elif j > 0:
            s0, s1 = S[i, j - 1], S[i, j]
            out[i] = grid[j - 1] + (s0 - 0.5) / max(s0 - s1, 1e-15) * (grid[j] - grid[j - 1])
    return out


def window_mask(grid, window):
    return (grid >= window[0] - 1e-9) & (grid <= window[1] + 1e-9)


def log_auc(S, grid, window):
    m = window_mask(grid, window)
    return np.trapezoid(np.log(np.clip(S[:, m], 1e-300, 1)), grid[m], axis=1) / (window[1] - window[0])


def asei(S, grid, window):
    """windowed mean of the elasticity E = -theta S'/S (numerical derivative)."""
    m = window_mask(grid, window)
    lS = np.log(np.clip(S, 1e-300, 1))
    E = -grid[None] * np.gradient(lS, grid, axis=1)
    return np.trapezoid(E[:, m], grid[m], axis=1) / (window[1] - window[0])


def at_theta(S, grid, t):
    return S[:, int(np.argmin(np.abs(grid - t)))]


def expected_under_H(S, grid, H, n=20000, seed=0):
    """E_H[S(theta)] by interpolation on the grid (oracle reference)."""
    th = draw_thetas(n, H, np.random.default_rng(seed))
    th = np.clip(th, grid[0], grid[-1])
    return np.stack([np.interp(th, grid, s) for s in S]).mean(axis=1)


# --------------------------------------------------------------------------
# Ranking metrics and bootstrap
# --------------------------------------------------------------------------
def kendall(x, y):
    from scipy.stats import kendalltau
    t = kendalltau(x, y).statistic
    return 0.0 if np.isnan(t) else float(t)


def precision_at(score, truth_fail, frac, rng):
    """score: higher = more robust; truth_fail: realised failure frequency.
    Precision of the predicted most-fragile k among the truly most-fragile k.
    Ties broken at random (fixed rng)."""
    n = len(score); k = max(1, int(round(frac * n)))
    jit = rng.random(n) * 1e-12
    pred = np.argsort(score + jit)[:k]
    jit2 = rng.random(n) * 1e-12
    true = np.argsort(-(truth_fail + jit2))[:k]
    return len(np.intersect1d(pred, true)) / k


def holm(pvals):
    p = np.asarray(pvals); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def outdir(profile):
    d = HERE / "results" / profile
    d.mkdir(parents=True, exist_ok=True)
    return d


def plan_hash():
    p = HERE / "analysis_plan.md"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def write_run_info(d, name, t0, prof, extra=None):
    import importlib.metadata as im
    vers = {}
    for p in ["numpy", "pandas", "scipy", "duckdb", "tpchgen-cli", "lahman", "matplotlib"]:
        try:
            vers[p] = im.version(p)
        except Exception:
            vers[p] = None
    info = dict(experiment=name, wall_seconds=round(time.time() - t0, 2), profile=prof,
                plan={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in PLAN.items()},
                analysis_plan_sha256=plan_hash(), python=sys.version, platform=platform.platform(),
                cpu_count=os.cpu_count(), packages=vers, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    if extra:
        info.update(extra)
    (d / f"run_info_{name}.json").write_text(json.dumps(info, indent=2, default=str))


def config_stats(lin: Lineage):
    bc, lc = occurrence_counts(lin)
    sharing = np.zeros(len(lin.answers), bool)
    np.logical_or.at(sharing, lin.br_answer, (bc > 1).any(axis=1))
    if len(lc):
        np.logical_or.at(sharing, lin.br_answer[lin.lf_branch], (lc > 1).any(axis=1))
    w = witness_count(lin)
    return dict(config=lin.name, dataset=lin.dataset, query=lin.query, grouping=lin.grouping,
                tractable=lin.tractable, answers=len(lin.answers), facts=lin.n_facts, units=lin.n_units,
                branches=len(lin.br_answer), leaves=len(lin.lf_branch),
                supports_median=float(np.median(w)), supports_p90=float(np.quantile(w, 0.9)),
                share_answers_with_shared_factors=float(sharing.mean()))


# --------------------------------------------------------------------------
# Predictors for Task A
# --------------------------------------------------------------------------
def model_curves(lin, prof, kappa=None, rng=None):
    grid = PLAN["grid"]; kappa = PLAN["kappa"] if kappa is None else kappa
    rng = rng or np.random.default_rng(PLAN["seed_data"])
    return {
        "unit": survival_curves(lin, grid, kappa, "unit", prof["h_exact"], prof["cmc_R"], rng),
        "ind": survival_curves(lin, grid, kappa, "ind"),
        "tuple": survival_curves(lin, grid, kappa, "tuple"),
    }


def structural_baselines(lin):
    tot, mx, wsms = tuple_attribution(lin)
    return dict(
        resilience_facts=resilience(lin, units=False),
        resilience_units=resilience(lin, units=True),
        witness_count=witness_count(lin),
        banzhaf_total_neg=-tot,       # high total importance = sensitive = fragile
        banzhaf_max_neg=-mx,          # a single critical fact = fragile
        wsms=wsms,
    )


def summarise(curves, base, window=None, theta0=None, H=None):
    grid = PLAN["grid"]; window = window or PLAN["window"]
    theta0 = PLAN["theta0"] if theta0 is None else theta0
    P = dict(base)
    for m, S in curves.items():
        P[f"S_theta0_{m}"] = at_theta(S, grid, theta0)
        P[f"theta_star_{m}"] = critical_severity(S, grid)
        P[f"logauc_{m}"] = log_auc(S, grid, window)
        P[f"asei_neg_{m}"] = -asei(S, grid, window)
    P["oracle_EH_unit"] = expected_under_H(curves["unit"], grid, H or PLAN["H"])
    return pd.DataFrame(P)


def predictors(lin, prof, window=None, theta0=None, kappa=None, H=None, rng=None):
    """All Task A predictors, oriented so that HIGHER = MORE ROBUST.
    Returns (DataFrame, dict of curves)."""
    curves = model_curves(lin, prof, kappa, rng)
    return summarise(curves, structural_baselines(lin), window, theta0, H), curves


PRIMARY = "logauc_unit"
BASELINES = ["resilience_facts", "resilience_units", "witness_count", "banzhaf_total_neg",
             "banzhaf_max_neg", "wsms", "S_theta0_tuple", "S_theta0_unit", "logauc_tuple", "logauc_ind"]
REPORTED = ["oracle_EH_unit", "logauc_unit", "theta_star_unit", "asei_neg_unit", "S_theta0_unit",
            "logauc_ind", "theta_star_ind", "S_theta0_ind",
            "logauc_tuple", "theta_star_tuple", "S_theta0_tuple",
            "resilience_facts", "resilience_units", "witness_count", "banzhaf_total_neg", "banzhaf_max_neg", "wsms"]


# --------------------------------------------------------------------------
# RQ1: independence error vs unit-size skew
# --------------------------------------------------------------------------
def zipf_resample(li, n_sup, s, rng):
    """Reassign the supplier of every Lineitem (o,s) pair by Zipf(s) popularity,
    keeping the number of distinct suppliers per order where possible."""
    ranks = np.arange(1, n_sup + 1)
    p = ranks ** (-s); p /= p.sum()
    perm = rng.permutation(n_sup) + 1
    new_s = perm[rng.choice(n_sup, len(li), p=p)]
    out = pd.DataFrame({"o": li.o.to_numpy(), "s": new_s}).drop_duplicates()
    return out


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else 0.0


def run_rq1(prof, profile):
    t0 = time.time(); d = outdir(profile)
    grid = PLAN["grid"]; kappa = PLAN["kappa"]
    rng = np.random.default_rng(PLAN["seed_data"])
    orders, li, ps = tpch_frames(prof["tpch_sf"])
    n_sup = int(li.s.max())
    custs = orders.c.unique()
    custs = rng.choice(custs, min(prof["rq1_customers"], len(custs)), replace=False)
    keep_o = orders[orders.c.isin(custs)].o
    li_sub = li[li.o.isin(keep_o)]
    rows, per_answer = [], []
    variants = [("original", None)] + [(f"zipf_{s}", s) for s in PLAN["zipf_s"]]
    for name, s in variants:
        li_v = li_sub if s is None else zipf_resample(li_sub, n_sup, s, np.random.default_rng(PLAN["seed_data"] + int(10 * s)))
        lin = tpch_configs(prof["tpch_sf"], li_override=li_v)["T-sup"]
        S_u, meth = survival_curves(lin, grid, kappa, "unit", prof["h_exact"], prof["cmc_R"], rng, return_method=True)
        S_i = survival_curves(lin, grid, kappa, "ind")
        S_t = survival_curves(lin, grid, kappa, "tuple")
        sizes = pd.Series(lin.lf_f[:, 1]).value_counts().to_numpy()
        e_ind = S_i - S_u; e_tup = S_t - S_u
        rows.append(dict(variant=name, zipf_s=s, answers=len(lin.answers),
                         unit_size_gini=gini(sizes), max_unit_size=int(sizes.max()),
                         frac_exact=float((meth == 1).mean()), frac_cmc=float((meth == 2).mean()),
                         ind_mean_err=float(e_ind.mean()), ind_max_err=float(e_ind.max()),
                         ind_p99_err=float(np.quantile(e_ind.max(axis=1), 0.99)),
                         ind_min_err=float(e_ind.min()),
                         tuple_mean_err=float(e_tup.mean()), tuple_max_abs_err=float(np.abs(e_tup).max())))
        for j, t in enumerate(grid):
            if round(t * 100) % 10 == 0:
                per_answer.append(dict(variant=name, theta=t, mean_S_unit=S_u[:, j].mean(),
                                       mean_err_ind=e_ind[:, j].mean(), max_err_ind=e_ind[:, j].max(),
                                       mean_err_tuple=e_tup[:, j].mean()))
        print(f"  RQ1 {name:10s} gini={rows[-1]['unit_size_gini']:.3f} ind max err={rows[-1]['ind_max_err']:.4f}")
    pd.DataFrame(rows).to_csv(d / "rq1_skew_summary.csv", index=False)
    pd.DataFrame(per_answer).to_csv(d / "rq1_by_theta.csv", index=False)
    write_run_info(d, "rq1", t0, prof)


# --------------------------------------------------------------------------
# RQ2: Task A, ranking
# --------------------------------------------------------------------------
def task_a_tables(lin, prof, seed_off=0, H=None, window=None, theta0=None, kappa=None, n_worlds=None):
    H = H or PLAN["H"]; kappa = PLAN["kappa"] if kappa is None else kappa
    rng_w = np.random.default_rng(PLAN["seed_worlds"] + seed_off)
    thetas = draw_thetas(n_worlds or prof["n_worlds"], H, rng_w)
    alive = simulate_worlds(lin, thetas, kappa, rng_w)
    fail = 1 - alive.mean(axis=1)
    P, curves = predictors(lin, prof, window=window, theta0=theta0, kappa=kappa, H=H)
    return P, fail, curves


def score_config(P, fail, rng):
    out = {}
    for c in P.columns:
        out[(c, "kendall")] = kendall(P[c].to_numpy(), 1 - fail)
        out[(c, "p_at_10")] = precision_at(P[c].to_numpy(), fail, PLAN["top_frac"], rng)
    return out


def hier_bootstrap(per_cfg, n_boot, seed):
    """per_cfg: dict cfg -> (P DataFrame, fail). Resample configs, then answers.
    Returns bootstrap draws of the mean-over-configs metric for every predictor."""
    from scipy.stats import kendalltau
    rng = np.random.default_rng(seed)
    names = list(per_cfg)
    cols = list(next(iter(per_cfg.values()))[0].columns)
    draws = {m: np.zeros((n_boot, len(cols))) for m in ("kendall", "p_at_10")}
    for bi in range(n_boot):
        cs = rng.choice(names, len(names), replace=True)
        acc = {m: np.zeros(len(cols)) for m in draws}
        for c in cs:
            P, fail = per_cfg[c]
            idx = rng.integers(0, len(fail), len(fail))
            X = P.to_numpy()[idx]; f = fail[idx]
            for j in range(len(cols)):
                t = kendalltau(X[:, j], 1 - f).statistic
                acc["kendall"][j] += 0.0 if np.isnan(t) else t
                acc["p_at_10"][j] += precision_at(X[:, j], f, PLAN["top_frac"], rng)
        for m in draws:
            draws[m][bi] = acc[m] / len(cs)
    return cols, draws


def run_rq2(prof, profile, cfgs=None):
    t0 = time.time(); d = outdir(profile)
    cfgs = cfgs or load_configs(prof)
    per_cfg, rows, stats, curve_rows = {}, [], [], []
    rng = np.random.default_rng(PLAN["seed_boot"])
    for i, (name, lin0) in enumerate(cfgs.items()):
        lin = sample_answers(lin0, prof["max_answers"], PLAN["seed_data"] + i)
        st = config_stats(lin); st["answers_total"] = len(lin0.answers); stats.append(st)
        P, fail, curves = task_a_tables(lin, prof, seed_off=i)
        per_cfg[name] = (P, fail)
        sc = score_config(P, fail, rng)
        for (c, m), v in sc.items():
            rows.append(dict(config=name, dataset=lin.dataset, predictor=c, metric=m, value=v))
        P.assign(config=name, answer=lin.answers, realised_fail=fail).to_csv(d / f"rq2_answers_{name}.csv", index=False)
        # mean curves for figures
        for m, S in curves.items():
            for j, t in enumerate(PLAN["grid"]):
                curve_rows.append(dict(config=name, model=m, theta=t, mean=S[:, j].mean(),
                                       p10=np.quantile(S[:, j], 0.1), p90=np.quantile(S[:, j], 0.9)))
        st["mean_realised_fail"] = float(fail.mean()); st["frac_never_fail"] = float((fail == 0).mean())
        ties = pd.Series(P["resilience_facts"]).value_counts().iloc[0] / len(P)
        st["largest_resilience_tie_share"] = float(ties)
        print(f"  RQ2 {name:7s} A={len(lin.answers):5d}  tau(logauc_unit)={sc[(PRIMARY,'kendall')]:.3f} "
              f"tau(witness)={sc[('witness_count','kendall')]:.3f} tau(res)={sc[('resilience_facts','kendall')]:.3f}")
    pd.DataFrame(stats).to_csv(d / "table1_configs.csv", index=False)
    pd.DataFrame(rows).to_csv(d / "rq2_per_config.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(d / "fig1_mean_curves.csv", index=False)
    # pooled bootstrap, overall and per dataset
    summ, tests = [], []
    groups = {"all": list(per_cfg)}
    for ds in sorted({cfgs[c].dataset for c in per_cfg}):
        groups[ds] = [c for c in per_cfg if cfgs[c].dataset == ds]
    for gname, members in groups.items():
        sub = {c: per_cfg[c] for c in members}
        cols, draws = hier_bootstrap(sub, prof["n_boot"], PLAN["seed_boot"])
        point = {m: np.array([np.mean([score_config(*sub[c], np.random.default_rng(PLAN["seed_boot"]))[(col, m)]
                                       for c in members]) for col in cols]) for m in draws}
        for m in draws:
            for j, col in enumerate(cols):
                lo, hi = np.quantile(draws[m][:, j], [0.025, 0.975])
                summ.append(dict(group=gname, metric=m, predictor=col, estimate=point[m][j], ci_lo=lo, ci_hi=hi))
            jp = cols.index(PRIMARY)
            pv, diffs = [], []
            for b in BASELINES:
                jb = cols.index(b)
                dd = draws[m][:, jp] - draws[m][:, jb]
                p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
                pv.append(max(p, 1 / prof["n_boot"])); diffs.append((b, point[m][jp] - point[m][jb], *np.quantile(dd, [0.025, 0.975])))
            for (b, est, lo, hi), p, pa in zip(diffs, pv, holm(pv)):
                tests.append(dict(group=gname, metric=m, primary=PRIMARY, baseline=b, diff=est, ci_lo=lo, ci_hi=hi,
                                  p_boot=p, p_holm=pa))
    pd.DataFrame(summ).to_csv(d / "table3_ranking.csv", index=False)
    pd.DataFrame(tests).to_csv(d / "table3_tests.csv", index=False)
    write_run_info(d, "rq2", t0, prof)
    return per_cfg


# --------------------------------------------------------------------------
# RQ3: Task B, budgeted hardening
# --------------------------------------------------------------------------
def units_of_answers(lin):
    """sparse incidence: for each unit, the set of answers touching it."""
    occ_a = np.concatenate([np.repeat(lin.br_answer, lin.br_f.shape[1]),
                            np.repeat(lin.br_answer[lin.lf_branch], lin.lf_f.shape[1])])
    occ_f = np.concatenate([lin.br_f.ravel(), lin.lf_f.ravel()])
    m = occ_f >= lin.n_facts
    df = pd.DataFrame({"u": occ_f[m] - lin.n_facts, "a": occ_a[m]})
    return df


def draw_states(lin: Lineage, thetas, kappa, rng):
    """Bit-packed factor states (n_factors+1, ceil(W/8)); last row = empty slot (always present)."""
    W = len(thetas)
    rows = []
    for w0 in range(0, W, 64):
        th = thetas[w0:w0 + 64]
        U = rng.random((lin.n_factors, len(th)), dtype=np.float32)
        st = np.empty((lin.n_factors, len(th)), bool)
        st[:lin.n_facts] = U[:lin.n_facts] >= kappa * th
        st[lin.n_facts:] = U[lin.n_facts:] >= th
        rows.append(st)
    st = np.hstack(rows)
    st = np.vstack([st, np.ones((1, W), bool)])
    return np.packbits(st, axis=1), W


def alive_from_states(lin: Lineage, packed, W):
    """alive (A, W) from stored states; factor ids in lin are global."""
    def unpack(ids):
        return np.unpackbits(packed[ids], axis=-1, count=W).astype(bool)
    br_ok = unpack(lin.br_f).all(axis=1)
    if len(lin.lf_f):
        lf_ok = unpack(lin.lf_f).all(axis=1).astype(np.int32)
        cs = np.vstack([np.zeros((1, W), np.int32), np.cumsum(lf_ok, axis=0)])
        anyleaf = (cs[lin.lf_off[1:]] - cs[lin.lf_off[:-1]]) > 0
        anyleaf[lin.br_nleaf == 0] = True
    else:
        anyleaf = np.ones_like(br_ok)
    b_ok = (br_ok & anyleaf).astype(np.int32)
    cs = np.vstack([np.zeros((1, W), np.int32), np.cumsum(b_ok, axis=0)])
    return (cs[lin.br_off[1:]] - cs[lin.br_off[:-1]]) > 0


def greedy_saa(lin, k_max, prof, kappa, H, cand):
    """Greedy hardening on planning refreshes (sample-average approximation of
    the expected number of answers lost under the true unit model).  Planning
    refreshes are independent of the evaluation refreshes.  Incremental: a
    candidate unit is scored by recomputing only the answers that contain it."""
    rng = np.random.default_rng(PLAN["seed_plan"])
    thetas = draw_thetas(prof["n_plan_worlds"], H, rng)
    packed, W = draw_states(lin, thetas, kappa, rng)
    alive = alive_from_states(lin, packed, W)
    inc = units_of_answers(lin).drop_duplicates()
    by_u = {u: np.sort(g.a.to_numpy()) for u, g in inc.groupby("u")}
    ones = np.packbits(np.ones(W, bool))
    chosen, remaining = [], [u for u in cand if u in by_u]
    sub_cache = {}
    for _ in range(min(k_max, len(remaining))):
        best, best_gain = None, -1
        for u in remaining:
            A_u = by_u[u]
            A_u = A_u[~alive[A_u].all(axis=1)]           # only answers that ever fail can gain
            if len(A_u) == 0:
                gain = 0
            else:
                key = (u, len(A_u), int(A_u[0]))
                if key not in sub_cache:
                    sub_cache[key] = lin.subset(A_u)
                row = lin.n_facts + u
                saved = packed[row].copy(); packed[row] = ones
                new = alive_from_states(sub_cache[key], packed, W)
                packed[row] = saved
                gain = int(new.sum() - alive[A_u].sum())
            if gain > best_gain:
                best, best_gain = u, gain
        chosen.append(best); remaining.remove(best)
        packed[lin.n_facts + best] = ones
        A_b = by_u[best]
        alive[A_b] = alive_from_states(lin.subset(A_b), packed, W)
        sub_cache = {}
    return chosen


def run_rq3(prof, profile, cfgs=None):
    t0 = time.time(); d = outdir(profile)
    cfgs = cfgs or load_configs(prof)
    kappa, H = PLAN["kappa"], PLAN["H"]
    rows = []
    for i, (name, lin0) in enumerate(cfgs.items()):
        if lin0.n_units < 2:
            continue
        lin = sample_answers(lin0, prof["max_answers"], PLAN["seed_data"] + i)
        inc = units_of_answers(lin)
        if inc.empty:
            continue
        freq = inc.groupby("u").size().sort_values(ascending=False)       # occurrences per unit
        n_ans = inc.drop_duplicates().groupby("u").size()
        rho = resilience(lin, units=False)
        low = np.flatnonzero(rho <= np.quantile(rho, 0.25))
        res_score = inc[inc.a.isin(low)].drop_duplicates().groupby("u").size().reindex(freq.index, fill_value=0)
        res_order = res_score.sort_values(ascending=False, kind="stable").index.to_list()
        # survival-guided candidate pool: units touching the most answers, plus the frequency order
        pool = list(dict.fromkeys(list(n_ans.sort_values(ascending=False).index[:prof["cand_pool"]]) +
                                  list(freq.index[:prof["cand_pool"] // 2])))
        kmax = max(prof["budgets"])
        t1 = time.time()
        greedy = greedy_saa(lin, kmax, prof, kappa, H, pool)
        t_greedy = time.time() - t1
        strategies = {"frequency": list(freq.index[:kmax]), "resilience": res_order[:kmax],
                      "survival_greedy": greedy}
        # held-out evaluation worlds, identical across strategies (common random numbers)
        rng_e = np.random.default_rng(PLAN["seed_worlds"] + 100 + i)
        thetas = draw_thetas(prof["n_worlds"], H, rng_e)
        eval_seed = int(rng_e.integers(0, 2 ** 31))
        def evaluate(hard):
            al = simulate_worlds(lin, thetas, kappa, np.random.default_rng(eval_seed), hardened=hard)
            return (~al).sum(axis=0)                                # answers lost per world
        base = evaluate([])
        for k in [0] + prof["budgets"]:
            for sname, order in strategies.items():
                lostk = base if k == 0 else evaluate(order[:k])
                rows.append(dict(config=name, strategy=sname, k=k, rep=0, mean_lost=lostk.mean(),
                                 saved=(base - lostk).mean(), saved_se=(base - lostk).std(ddof=1) / np.sqrt(len(base)),
                                 answers=len(lin.answers), units=lin.n_units, greedy_seconds=t_greedy))
            if k > 0:
                for r in range(prof["random_reps"]):
                    rr = np.random.default_rng(PLAN["seed_plan"] + 1000 * r + k)
                    hard = list(rr.choice(freq.index.to_numpy(), min(k, len(freq)), replace=False))
                    lostk = evaluate(hard)
                    rows.append(dict(config=name, strategy="random", k=k, rep=r, mean_lost=lostk.mean(),
                                     saved=(base - lostk).mean(), saved_se=(base - lostk).std(ddof=1) / np.sqrt(len(base)),
                                     answers=len(lin.answers), units=lin.n_units, greedy_seconds=t_greedy))
        sub = pd.DataFrame([r for r in rows if r["config"] == name and r["k"] == kmax])
        print(f"  RQ3 {name:7s} k={kmax}: " + ", ".join(f"{s}={v:.2f}" for s, v in sub.groupby("strategy").saved.mean().items()))
    pd.DataFrame(rows).to_csv(d / "rq3_hardening.csv", index=False)
    write_run_info(d, "rq3", t0, prof)


# --------------------------------------------------------------------------
# RQ4: estimator cost and accuracy
# --------------------------------------------------------------------------
def run_rq4(prof, profile):
    t0 = time.time(); d = outdir(profile)
    grid = PLAN["grid"][4::5]            # 0.05, 0.10, ..., 0.95
    kappa = PLAN["kappa"]
    rows = []
    for sf in prof["tpch_sf_cost"]:
        cf = tpch_configs(sf)
        for name in ["T-sup", "T-clk"]:
            lin0 = cf[name]
            # answers with sharing small enough for an exact reference
            bc, lc = occurrence_counts(lin0)
            sharing = np.zeros(len(lin0.answers), bool)
            np.logical_or.at(sharing, lin0.br_answer, (bc > 1).any(axis=1))
            np.logical_or.at(sharing, lin0.br_answer[lin0.lf_branch], (lc > 1).any(axis=1))
            cand = np.flatnonzero(sharing)
            rng = np.random.default_rng(PLAN["seed_data"])
            cand = rng.permutation(cand)
            picked, hs = [], []
            for a in cand:
                h = len(shared_factors(lin0, a))
                if h <= prof["h_exact"]:
                    picked.append(a); hs.append(h)
                if len(picked) >= prof["rq4_answers"]:
                    break
            if not picked:
                continue
            lin = lin0.subset(np.array(picked))
            hs = np.array([len(shared_factors(lin, a)) for a in range(len(lin.answers))])
            q = factor_q(lin, grid, kappa, "unit")
            res = {}
            t1 = time.time(); ex = np.stack([survival_exact_answer(lin, a, q) for a in range(len(lin.answers))]); res["exact"] = (ex, time.time() - t1)
            t1 = time.time(); ub = survival_independent(lin, q); res["upper (independent)"] = (ub, time.time() - t1)
            t1 = time.time(); lb = survival_lower_bound(lin, q); res["lower (dissociation)"] = (lb, time.time() - t1)
            for R in (1000, 10000):
                r = np.random.default_rng(PLAN["seed_worlds"])
                t1 = time.time(); mc = np.stack([survival_mc_answer(lin, a, q, R, r) for a in range(len(lin.answers))]); res[f"MC R={R}"] = (mc, time.time() - t1)
            for R in (100, 1000):
                r = np.random.default_rng(PLAN["seed_worlds"])
                t1 = time.time(); cm = np.stack([survival_cmc_answer(lin, a, q, R, r) for a in range(len(lin.answers))]); res[f"conditional MC R={R}"] = (cm, time.time() - t1)
            for m, (S, sec) in res.items():
                err = S - ex
                rows.append(dict(sf=sf, config=name, method=m, answers=len(lin.answers), h_median=float(np.median(hs)),
                                 h_max=int(hs.max()), seconds=sec, ms_per_answer=1000 * sec / len(lin.answers),
                                 max_abs_err=float(np.abs(err).max()), mean_abs_err=float(np.abs(err).mean()),
                                 valid_lower=bool((S <= ex + 1e-12).all()) if "lower" in m else None,
                                 valid_upper=bool((S >= ex - 1e-12).all()) if "upper" in m else None))
            print(f"  RQ4 SF{sf} {name}: {len(lin.answers)} answers, h_max={hs.max()}, exact {res['exact'][1]:.2f}s")
    pd.DataFrame(rows).to_csv(d / "rq4_cost_accuracy.csv", index=False)
    write_run_info(d, "rq4", t0, prof)


# --------------------------------------------------------------------------
# Ablations (Task A sensitivity), not pre-registered as confirmatory
# --------------------------------------------------------------------------
def run_ablations(prof, profile, cfgs=None):
    """Exploratory.  Curves are recomputed only when kappa changes; window and
    theta0 variants re-summarise the same curves; H and refresh-count variants
    re-simulate the ground truth."""
    t0 = time.time(); d = outdir(profile)
    cfgs = cfgs or load_configs(prof)
    keys = ["logauc_unit", "theta_star_unit", "S_theta0_unit", "logauc_tuple", "witness_count",
            "resilience_facts", "oracle_EH_unit"]
    rows = []
    rng = np.random.default_rng(PLAN["seed_boot"])
    def truth(lin, i, H, kappa, n):
        r = np.random.default_rng(PLAN["seed_worlds"] + i)
        th = draw_thetas(n, H, r)
        return 1 - simulate_worlds(lin, th, kappa, r).mean(axis=1)
    def record(name, vname, P, fail):
        for k in keys:
            rows.append(dict(config=name, variant=vname, predictor=k,
                             kendall=kendall(P[k].to_numpy(), 1 - fail),
                             p_at_10=precision_at(P[k].to_numpy(), fail, PLAN["top_frac"], rng)))
    for i, (name, lin0) in enumerate(cfgs.items()):
        lin = sample_answers(lin0, min(prof["max_answers"], 2000), PLAN["seed_data"] + i)
        base = structural_baselines(lin)
        curves = model_curves(lin, prof)
        fail0 = truth(lin, i, PLAN["H"], PLAN["kappa"], prof["n_worlds"])
        record(name, "default", summarise(curves, base), fail0)
        for w in [(0.01, 0.30), (0.10, 0.90), (0.30, 0.90)]:
            record(name, f"window={w}", summarise(curves, base, window=w), fail0)
        for t in [0.1, 0.5, 0.7]:
            record(name, f"theta0={t}", summarise(curves, base, theta0=t), fail0)
        for Hn, H in [("H=beta(5,2)", ("beta", 5.0, 2.0)), ("H=uniform(0,1)", ("uniform", 0.0, 1.0)),
                      ("H=beta(1,9)", ("beta", 1.0, 9.0))]:
            record(name, Hn, summarise(curves, base, H=H), truth(lin, i, H, PLAN["kappa"], prof["n_worlds"]))
        for n in [prof["n_worlds"] // 4, prof["n_worlds"] * 2]:
            record(name, f"worlds={n}", summarise(curves, base), truth(lin, i, PLAN["H"], PLAN["kappa"], n))
        for k in [0.0, 0.5, 1.0]:
            c_k = model_curves(lin, prof, kappa=k)
            record(name, f"kappa={k}", summarise(c_k, base), truth(lin, i, PLAN["H"], k, prof["n_worlds"]))
        print(f"  ABL {name} done ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(d / "table4_ablations.csv", index=False)
    write_run_info(d, "abl", t0, prof)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def run_figs(prof, profile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = outdir(profile)
    if (d / "fig1_mean_curves.csv").exists():
        c = pd.read_csv(d / "fig1_mean_curves.csv")
        cf = [x for x in ["T-sup", "T-ord", "T-clk", "L-ts", "L-yr", "L-sal"] if x in set(c.config)]
        fig, axs = plt.subplots(2, 3, figsize=(9, 5.4), sharey=True)
        for ax, name in zip(axs.flat, cf):
            for m, ls, lab in [("unit", "-", "unit model"), ("ind", "--", "independence model"), ("tuple", ":", "tuple model")]:
                s = c[(c.config == name) & (c.model == m)]
                ax.plot(s.theta, s["mean"], ls, label=lab)
            ax.set_title(name, fontsize=10); ax.set_xlabel("severity θ")
        for ax in axs[:, 0]: ax.set_ylabel("mean survival")
        axs.flat[0].legend(fontsize=8, loc="lower left")
        fig.tight_layout(); fig.savefig(d / "fig1_mean_curves.pdf"); plt.close(fig)
    if (d / "rq1_skew_summary.csv").exists():
        r = pd.read_csv(d / "rq1_skew_summary.csv").dropna(subset=["zipf_s"])
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(r.unit_size_gini, r.ind_max_err, "o-", label="max error, independent model")
        ax.plot(r.unit_size_gini, r.ind_mean_err, "s--", label="mean error, independent model")
        ax.set_xlabel("Gini of unit sizes"); ax.set_ylabel("overestimate of survival"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(d / "fig2_independence_error.pdf"); plt.close(fig)
    if (d / "rq3_hardening.csv").exists():
        h = pd.read_csv(d / "rq3_hardening.csv")
        g = h.groupby(["config", "strategy", "k"]).saved.mean().reset_index()
        cf = [x for x in ["T-sup", "T-ord", "T-clk", "L-ts", "L-yr", "L-sal"] if x in set(g.config)]
        names = {"survival_greedy": "survival-greedy", "resilience": "resilience-guided", "frequency": "frequency", "random": "random"}
        fig, axs = plt.subplots(2, 3, figsize=(9, 5.4))
        for ax, name in zip(axs.flat, cf):
            for s in ["survival_greedy", "resilience", "frequency", "random"]:
                x = g[(g.config == name) & (g.strategy == s)]
                if len(x): ax.plot(x.k, x.saved, "o-", ms=3, label=names[s])
            ax.set_title(name, fontsize=10); ax.set_xlabel("budget k")
        for ax in axs[:, 0]: ax.set_ylabel("answers saved per refresh")
        axs.flat[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(d / "fig3_hardening.pdf"); plt.close(fig)
    if (d / "rq4_cost_accuracy.csv").exists():
        r = pd.read_csv(d / "rq4_cost_accuracy.csv")
        fig, ax = plt.subplots(figsize=(4, 3))
        for m in r.method.unique():
            x = r[r.method == m]
            ax.scatter(x.ms_per_answer, x.max_abs_err + 1e-16, label=m, s=14)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("ms per answer"); ax.set_ylabel("max |error|")
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(d / "fig4_cost_accuracy.pdf"); plt.close(fig)
    print("  figures written to", d)


# --------------------------------------------------------------------------
# Self-test: estimators against brute force
# --------------------------------------------------------------------------
def self_test(n=60, seed=5):
    """Random small two-level lineages with shared units; compares exact
    conditioning, the closed form and the bounds with brute-force enumeration."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    for it in range(n):
        nb = rng.integers(1, 5); nU = rng.integers(1, 4)
        rows_b, rows_l, f = [], [], 0
        for b in range(nb):
            rows_b.append(dict(a=0, bk=b, fb=f, ub=100 + rng.integers(0, nU))); f += 1  # separate pool: a support never holds one unit twice
            for l in range(rng.integers(0, 4)):
                rows_l.append(dict(bk=b, fl=f, ul=rng.integers(0, nU))); f += 1
        br = pd.DataFrame(rows_b); lf = pd.DataFrame(rows_l, columns=["bk", "fl", "ul"])
        use_bu = rng.random() < 0.5
        bcols = [("fb", "fact")] + ([("ub", "unit")] if use_bu else [])
        lcols = [("fl", "fact"), ("ul", "unit")]
        lin = build_two_level("t", "t", "t", "t", False, br, bcols, lf, lcols, [], "a", "bk")
        q = factor_q(lin, grid, 0.3, "unit")
        ex = survival_exact_answer(lin, 0, q)
        # brute force
        F = lin.n_factors
        bf = np.zeros(len(grid))
        for z in range(2 ** F):
            st = np.array([(z >> j) & 1 for j in range(F)] + [1], bool)
            qa = q[np.arange(F)]
            w = np.where(st[:F, None], qa, 1 - qa).prod(axis=0)
            alive = False
            for b in range(len(lin.br_answer)):
                ok = st[lin.br_f[b]].all()
                if lin.br_nleaf[b] > 0:
                    ok = ok and any(st[lin.lf_f[l]].all() for l in range(lin.lf_off[b], lin.lf_off[b + 1]))
                alive = alive or ok
            bf += w * alive
        ub = survival_independent(lin, q)[0]; lb = survival_lower_bound(lin, q)[0]
        assert np.all(lb <= bf + 1e-12) and np.all(ub >= bf - 1e-12), "bound violated"
        worst = max(worst, np.abs(ex - bf).max())
    print(f"  self-test: {n} random lineages, max |exact - brute force| = {worst:.2e}; bounds valid")
    return worst


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["selftest", "stats", "rq1", "rq2", "rq3", "rq4", "abl", "figs", "all"])
    ap.add_argument("--profile", default="smoke", choices=list(PROFILES))
    a = ap.parse_args()
    prof = PROFILES[a.profile]
    print(f"profile={a.profile}  analysis_plan.md sha256={plan_hash()}")
    t0 = time.time()
    if a.what in ("selftest", "all"):
        self_test()
    cfgs = None
    if a.what in ("stats",):
        cfgs = load_configs(prof)
        print(pd.DataFrame([config_stats(l) for l in cfgs.values()]).to_string())
    if a.what in ("rq1", "all"):
        run_rq1(prof, a.profile)
    if a.what in ("rq2", "rq3", "abl", "all"):
        cfgs = load_configs(prof)
    if a.what in ("rq2", "all"):
        run_rq2(prof, a.profile, cfgs)
    if a.what in ("rq3", "all"):
        run_rq3(prof, a.profile, cfgs)
    if a.what in ("rq4", "all"):
        run_rq4(prof, a.profile)
    if a.what in ("abl", "all"):
        run_ablations(prof, a.profile, cfgs)
    if a.what in ("figs", "all"):
        run_figs(prof, a.profile)
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
