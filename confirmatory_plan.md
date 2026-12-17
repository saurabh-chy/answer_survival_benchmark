# Pre-registered confirmatory replication: survival analysis of query answers on held-out real failures

Version 1.0, 17 December 2026. Authors: Saurabh Choudhary, Sachin Malhotra, Midhunchakkaravarthy Janarthanan.

## 1. Background and purpose

Paper 2 ("Which Query Answers Break First? Calibrated Survival Analysis of Relational Answers under Realistic Data Loss") reported, as exploratory findings on the Backblaze Drive Stats trace (model fixed on 2024, evaluated on 2025), that (a) survival ranks answers better than structural measures where outage units are shared across an answer's supports, (b) using each server's failure history improves greedy hardening, and (c) a model fixed on one year predicts the next year's losses within 13-25%. This plan tests the three findings as confirmatory hypotheses on data that the authors have not accessed: Backblaze Drive Stats for 1 January - 24 June 2026, with the model fixed on 2025.

## 2. Hypotheses

- **H1 (ranking where units are shared).** In each of the two configurations with outage units shared across an answer's supports (L-sal, L-psal), Kendall tau_b between the expected survival E_H[S] under the unit model and the realised survival frequency is greater than tau_b for unit-aware resilience.
- **H2 (server history improves hardening).** With units fixed on servers, greedy hardening that uses each server's 2025 failure history (pod-aware) saves more answers per week in 2026 than greedy hardening that ignores it (homogeneous), pooled over L-ts, L-yr, L-sal and L-psal.
- **H3 (calibration across years).** In each of L-ts, L-yr, L-sal and L-psal, the model fixed on 2025 predicts the expected number of answers lost per week in 2026 within +/-30% of the observed number, and with smaller absolute relative error than the planned synthetic model of Paper 2 (Beta(2,5) severity, kappa = 0.1).

## 3. Data

- **Failure trace.** Backblaze Drive Stats daily drive records. Training: calendar year 2025 (already summarised: trace/failures.csv, trace/population.csv). Evaluation: 1 January - 24 June 2026, from the quarterly files data_Q1_2026.zip and data_Q2_2026.zip, reduced by summarise_backblaze_2026_colab.ipynb to trace/failures_2026.csv and trace/population_2026.csv. Status: the 2026 files are public but have not been downloaded or inspected by the authors at the time of registration.
- **Exclusions.** Records of vault 9999 (a placeholder) are excluded. A pod is present in a month if it has at least one drive-day in that month.
- **Windows.** Week w of a year covers days [7w, 7w + 7) from 1 January. 2025: 52 windows, the last absorbing day 365. 2026: the 25 complete weeks 0-24 (1 January - 24 June); later days are not used. A pod is failed in a window if at least one of its drives has failure = 1 on a day in the window; a pod is present in a window if it is present in the month in which the window starts.
- **Query configurations.** L-ts, L-yr and L-sal exactly as in Paper 2 (Lahman database from the lahman Python package, seasons from 1985, the same answer samples). New: L-psal, Q6(p) :- Pitching(p,y,t,i), Salaries(y,t,p), with Pitching grouped by season and Salaries by team, defined like L-sal with Pitching in place of Batting (2,693 answers, all used). L-sal and L-psal have units shared across supports; L-ts and L-yr do not.

## 4. Design

Pure unit loss: a configuration's outage units are placed on pods, a unit is lost in a window if its pod failed, and facts are never lost (kappa = 0).

- **Design A (random placement; H1, H3).** 2,000 refreshes per configuration. Each refresh draws one of the 25 evaluation weeks uniformly and places units on that week's present pods: vaults in random order with the pods of a vault adjacent, units in random order assigned round-robin. Realised failure of an answer = share of refreshes in which it has no surviving support.
- **Design B (fixed placement; H2).** 20 random placements per configuration (same placement rule, pods present in any evaluation week); each placement is held fixed for all 25 evaluation weeks.
- **Analyst's model (fixed on 2025).** Unit model with kappa = 0 and the empirical distribution H of the 52 weekly pod-failure shares of 2025; E_H[S] computed exactly by conditioning on shared factors (h <= 16 for all answers). Pod-aware model: each unit's weekly failure probability is r_u x theta, where r_u is its pod's empirical-Bayes 2025 weekly failure rate (beta prior fitted by moments to all 2025 pods; pods absent in 2025 receive the prior mean) divided by the mean 2025 severity.
- **Hardening (Design B).** k = 10 units. Greedy sample-average approximation on 2,000 planning refreshes drawn from the analyst's model, over a candidate pool of the 200 units touching the most answers, the 100 most frequent units and, for the pod-aware strategy and the homogeneous strategy alike, the 200 units on the riskiest pods. Resilience-guided and frequency strategies are reported for reference.

## 5. Measures and tests

- **H1.** For L-sal and L-psal separately: d = tau_b(E_H[S], realised survival) - tau_b(unit-aware resilience, realised survival). One-sided bootstrap over answers (B = 2,000; p = share of bootstrap differences <= 0, with +1 correction), Holm correction over the two configurations. H1 is supported if both Holm-adjusted p < 0.05 and both d > 0. Secondary (not part of the decision): the same difference against fact resilience and witness count, and tau with ties broken at random.
- **H2.** For each of the 80 configuration-placement pairs: scaled gain g = (saved_pod-aware - saved_homogeneous) / (mean of saved_homogeneous over the 20 placements of that configuration), where saved = mean over the 25 weeks of answers lost without hardening minus answers lost with the k units hardened. (The configuration mean is used as the scale because a per-placement ratio is undefined when a placement saves nothing.) One-sided Wilcoxon signed-rank test of g > 0 (scipy.stats.wilcoxon, default handling of zero differences). H2 is supported if p < 0.05 and the median g > 0.
- **H3.** For each configuration, relative error e = (sum over answers of predicted failure probability - sum of realised failure frequencies) / sum of realised failure frequencies, in Design A. H3 is supported if |e| <= 0.30 in all four configurations and |e| is smaller than for the planned model in all four.
- Each hypothesis is decided separately; no further correction across hypotheses.

## 6. Seeds, software and integrity

- Code: trace_confirm.py (command: python trace_confirm.py confirm), with survival_bench.py v1.1 and trace.py from the repository https://github.com/saurabh-chy/answer_survival_benchmark. SHA-256 of trace_confirm.py: 0e4bcfc44815a951156628b0820a38874e00d4f2065dd21507afa0ff87c385c9 (commit 0d58cb3 of the repository). Master seed 20261217.
- Before registration the identical pipeline was run once with training year 2024 and evaluation weeks 0-24 of 2025 (python trace_confirm.py dryrun), only to check that the code runs; the evaluation data of that run were already analysed in Paper 2.
- Any deviation from this plan will be reported as such, with its reason. Analyses not listed here will be labelled exploratory.
- All outcomes will be reported whether or not the hypotheses are supported.
