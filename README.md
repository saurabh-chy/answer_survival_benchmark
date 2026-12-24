# answer_survival_benchmark

Code, data and results for the benchmark, real-trace validation and pre-registered replication (Sections 7–11) of **"Which Query Answers Break First? Complexity and Calibrated Survival Analysis of Relational Answers under Correlated Data Loss"**.

Saurabh Choudhary, Sachin Malhotra, Midhunchakkaravarthy Janarthanan

The validation of the theory (Online Resource 1, Section B) is in the companion repository https://github.com/saurabh-chy/answer_survival_reproducibility_package.

Version 1.2: confirmatory runs with `survival_bench.py` v1.1, exploratory analyses, and the real-failure validation (Section 10.6).

## Contents
- `Online_Resource_2.docx`: reviewer guide submitted with the paper (Online Resource 2) — supplementary items, reproduction commands, a map from each table and figure to its source file, additional per-configuration results, and the SHA-256 fingerprints of the plans and registered code.
- `S1_paper2_notebook.ipynb`: supplementary notebook S1. Gives the commands that rerun every experiment and rebuilds every results table of the paper (it was written for an earlier draft, so its table labels differ from the manuscript; Online Resource 2 maps every table and figure to its source file) from the released files; saved with its outputs.
- `survival_bench.py` (v1.1): confirmatory pipeline (RQ1-RQ4, ablations, figures). v1.1 adds ORDER BY to the TPC-H lineage queries so that factor ids, and hence random draws, are deterministic.
- `extensions.py`: exploratory analyses of Section 10 (`ceiling`, `skew`, `calib`, `bound`, `ties`).
- `analysis_plan.md`: analysis plan v1.0 (7 Nov 2026). SHA-256 12793e34d539e1eef262f3ec3eaacffc920d0e05fb15eee6b145fd356e303c0e, recorded in every run_info file.
- `trace.py`: real-trace validation of Section 10.6 (`stats`, `replay`, `fixed`, `boot`).
- `summarise_backblaze.ipynb` (local) and `summarise_backblaze_colab.ipynb` (Google Colab): reduce the Backblaze Drive Stats 2024-2025 quarterly zips to `trace/failures.csv` and `trace/population.csv` (included).
- `results/full/`: confirmatory outputs. `results/full_ext/`: exploratory outputs. `results/trace/`: real-trace outputs.

## Running
    pip install -r requirements.txt
    python survival_bench.py selftest
    python survival_bench.py all --profile full      # about 1.5 h on 2 cores
    python extensions.py ceiling     # likewise: skew, calib, bound, ties (one run each)
    python trace.py stats            # likewise: replay, fixed, boot (about 45 min in total)

## Map from paper to files
| Paper item | File |
|---|---|
| Table 3 | results/full/table1_configs.csv |
| Table 4, Fig. 2 | results/full/rq1_skew_summary.csv, fig2_independence_error.pdf |
| Tables 5–6 | results/full/table3_ranking.csv, table3_tests.csv, rq2_per_config.csv |
| Table 7, Fig. 3 | results/full/rq3_hardening.csv, fig3_hardening.pdf |
| Table 8, Fig. 4 | results/full/rq4_cost_accuracy.csv, fig4_cost_accuracy.pdf |
| Online Resource 1, Table C1 | results/full_ext/ranking_noise_ceiling.csv, ranking_within_ties.csv, ranking_random_ties.csv, ranking_random_ties_bootstrap.txt |
| Online Resource 1, Table C2 | results/full_ext/skew_stress.csv |
| Online Resource 1, Table C3 | results/full_ext/taskC_calibration.csv |
| Table 9 | results/full_ext/protection_bound.csv |
| Online Resource 1, Table C4 | results/full/table4_ablations.csv |
| Table 10 | results/trace/trace_severity.csv, trace_clustering.csv |
| Table 11 | results/trace/replay_ranking.csv, replay_ranking_bootstrap.csv, replay_calibration.csv, replay_hardening.csv |
| Section 10.6, Design B | results/trace/fixed_placement.csv, fixed_ranking.csv |

Backblaze Drive Stats data: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data (cite Backblaze as the source).



## Pre-registered replication (Section 11)
Registered on OSF before the 2026 data were accessed: https://osf.io/nz45c (plan: `confirmatory_plan.md`, SHA-256 5ecfd245...; code: `trace_confirm.py`, SHA-256 0e4bcfc4..., commit 0d58cb3).
- `summarise_backblaze_2026_colab.ipynb` produced `trace/failures_2026.csv` and `trace/population_2026.csv` after registration.
- `python trace_confirm.py confirm` produced `results/confirm_2025_to_2026/` (decisions in `decisions.json`; H1, H2 and H3 supported).
- `python week_bootstrap.py` (exploratory, not registered; about 15 min) recreates the registered refreshes and placements, reproduces the registered point estimates, and resamples the 25 test weeks to check robustness to the shared failure history: `results/confirm_2025_to_2026/week_bootstrap.json`. It does not modify `trace_confirm.py` or the plan.
- `results/confirm_dryrun_2024_to_2025/` is the pre-registration code check on already-analysed data.

## Data sources and licence
- TPC-H data are generated locally with `tpchgen-cli`; the Baseball Databank comes from the `lahman` Python package. Neither is redistributed here.
- `trace/failures.csv` and `trace/population.csv` are summaries of the Backblaze Drive Stats data (2024-2025), used with attribution to Backblaze, Inc.
- Code is released under the MIT licence (see `LICENSE`).

## Contact
Saurabh Choudhary, saurabh.chy75@gmail.com
