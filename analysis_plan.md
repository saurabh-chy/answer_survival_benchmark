# Analysis plan — Paper 2 (frozen before confirmatory runs)

Title: Which Query Answers Break First? Calibrated Survival Analysis of Relational Answers under Realistic Data Loss
Version: 1.0, 2026-11-07. The SHA-256 of this file is written into every `run_info_*.json`.
Deposit this file (e.g. on OSF) **before** running `--profile full`, and cite the deposit in the paper.
Any later change to this file changes the hash; report it as a deviation.

## Data
- TPC-H, generated with tpchgen-cli 4.0.0 at SF 0.1 (Tasks A, B, RQ1) and SF 0.01, 0.1, 1 (RQ4). Set semantics; adapted queries are not official TPC-H queries.
- Baseball Databank 2021.2 (Lahman), from the `lahman` PyPI package; seasons 1985–2020 (full profile).
- No real outage trace is used. Loss parameters are synthetic and stated below.

## Configurations (query, grouping schema)
| id | query | grouping | tractable (Paper 1, Cor. 1) |
|---|---|---|---|
| T-sup | Q2(c) :- Orders(o,c), Lineitem(o,s) | Lineitem by supplier | no |
| T-ord | same | Lineitem by order | yes |
| T-clk | Q2(c) :- Orders(o,c,k), Lineitem(o,s) | Orders by clerk | no |
| L-ts | Q4(p) :- Batting(p,y,t,i) | Batting by team-season | yes |
| L-yr | Q4(p) :- Batting(p,y,t,i) | Batting by season | yes |
| L-sal | Q5(p) :- Batting(p,y,t,i), Salaries(y,t,p) | Batting by season, Salaries by team | no |

Q3(p) :- PartSupp(p,s), Supplier(s) was considered and dropped before freezing: every TPC-H part has exactly four suppliers, so its answers cannot be ranked.
Up to 5,000 answers per configuration are sampled uniformly (seed 20261107 + config index).

## Loss model (truth)
Hybrid loss: every outage unit fails independently with severity θ; every fact fails independently with severity κθ, κ = 0.1.
Held-out incident severity distribution H = Beta(2, 5). Each simulated refresh draws θ ~ H, then all fact and unit states; units are shared across answers.
Ground truth for Task A: realised failure frequency of each answer over 2,000 refreshes (seed 1107 + config index).

## Analyst models (predictors are computed from these, never from the refresh worlds)
- unit: correct structure (exact by conditioning on shared factors if h ≤ 16, else conditional Monte Carlo with R = 4,000).
- ind: marginal-matched independence (each occurrence independent with its true marginal).
- tuple: classical query reliability (units ignored, facts fail with θ).

## Predictors (all oriented so that higher = more robust)
Curve summaries per model: survival at θ0 = 0.3; critical severity θ* (S = ½); mean log-survival over the window [0.05, 0.60] (log-AUC); negated windowed ASEI.
Structural and attribution baselines: fact resilience; unit-aware resilience; witness count; negated total Banzhaf value of facts at ½ (high total importance = fragile); negated maximum Banzhaf value; WSMS-style score Σ_w 2^(−|w|).
Reference (not a competitor): oracle E_H[S_unit(θ)].

## Task A (RQ2) — primary analysis
Primary predictor: log-AUC under the unit model (`logauc_unit`).
Metrics: Kendall τ_b with realised survival frequency (primary); precision@10% of the most fragile answers (secondary).
Estimate: mean over configurations, overall and per dataset.
Uncertainty: hierarchical bootstrap (configurations, then answers), B = 1,000, 95% percentile intervals.
Confirmatory comparisons: primary minus each of 10 baselines (resilience_facts, resilience_units, witness_count, banzhaf_total_neg, banzhaf_max_neg, wsms, S_theta0_tuple, S_theta0_unit, logauc_tuple, logauc_ind); two-sided bootstrap p-values, Holm correction within each metric and group.
Decision rule: the primary predictor "improves ranking" over a baseline if the Holm-adjusted p < 0.05 and the 95% interval of the difference excludes 0. A null is reported with the same prominence.

## Task B (RQ3)
Budget k ∈ {1, 2, 5, 10, 20} units made fail-proof. Objective: expected number of answers lost per refresh under the true model.
Strategies: random (10 draws), frequency (most fact occurrences), resilience-guided (units touching the most answers in the lowest resilience quartile), survival-greedy (greedy on 500 independent planning refreshes, seed 2207; candidate pool = 200 units touching most answers ∪ top 100 by frequency).
Evaluation: 2,000 held-out refreshes, common random numbers across strategies. Report answers kept per refresh vs k with standard errors.
Primary comparison: survival-greedy vs frequency at k = 10.

## RQ1
T-sup with suppliers of Lineitem pairs resampled by Zipf(s), s ∈ {0, 0.5, 1, 1.5, 2}, plus the original data; 2,000 sampled customers.
Report mean and maximum overestimate of the independence and tuple models against the exact unit model, against the Gini coefficient of unit sizes.

## RQ4
200 answers with sharing per hard TPC-H configuration at SF 0.01, 0.1, 1; methods: exact, independence upper bound, dissociation lower bound, Monte Carlo (R = 1,000, 10,000), conditional Monte Carlo (R = 100, 1,000). Report time per answer and max/mean absolute error at θ ∈ {0.05, …, 0.95}.

## Exploratory (not confirmatory)
Ablations: window, θ0, H, κ, number of refreshes. Labelled exploratory in the paper.

## Changes made during smoke testing (before freezing)
The smoke profile (SF 0.01, 400 answers, 400 refreshes) was used only to debug the code. Two changes resulted:
1. The PartSupp configuration was dropped (answers structurally identical).
2. The sign of the total-Banzhaf baseline was reversed: the smoke run showed that high total importance indicates fragility (τ = −0.39 with the original sign).
Smoke-profile numbers are not reported in the paper.
