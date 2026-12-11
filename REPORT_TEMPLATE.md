# Scientific Report Template — Yazdi-YCCA-APCA-Lab

- **Author:** Alireza Pourhossein Yazdi (Alireza Yazdi)
- **Project:** Yazdi-YCCA-APCA-Lab (`https://alirezasyazdi941-hash.github.io/YCCA-APCA/`)
- **Report Standards:** Strictly separates **Measured Findings** from **Interpretation & Limitations**, records SHA-256 provenance and hyperparameter snapshots, and refuses to present synthetic results as real-world validation.

---

## 1. Provenance & Experimental Conditions
- **Generated At:** `<ISO-8601>`
- **Dataset:** `<name>` · **Origin:** `<synthetic | hand-labelled | logged>`
- **Dataset SHA-256 Fingerprint:** `<64-hex>`
- **Split Sizes (Train / Validation / Test):** `<n_train> / <n_val> / <n_test>`
- **Anti-Leakage Audit:** `<CLEAN | VIOLATION>` (`splitOrigin` restricted to `train | live_session`)
- **Fixed Capacity Guarantee:** `ycc-baseline` (`102` params), `apca-full-hybrid` (`11,652` params)

## 2. Measured Findings — 4-Condition Controlled Study (A · B · C · D)

| Condition | Params | Test Acc (Mean ± SD) | 95% CI | Macro F1 | ECE | Gen Gap | Tuned α / τ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Condition A: Baseline (`ycc-baseline`) | 102 | | | | | | 0.00 / 0.34 |
| Condition B: APCA (No Exp / No Adapt) | 11,652 | | | | | | 0.00 / 0.34 |
| Condition C: APCA + Experience Memory | 11,652 | | | | | | 0.25 / 0.34 |
| Condition D: APCA + Exp + Val Adaptation | 11,652 | | | | | | |

### Pairwise Seed-Level Statistical Tests (vs Baseline)
- **Wilcoxon Signed-Rank Test:** Exact permutation p-value (`nr <= 14`) or tie-corrected normal approximation (`nr > 14`), `W+`, `W-`, `rank-biserial r`, `Rosenthal r`, small-sample warning (`nr < 15`).
- **Paired Student's t-Test:** `t(df)`, two-sided p-value via regularized incomplete beta function, Cohen's `d`, skewness normality advisory.
- **Multiple Comparisons:** Holm-Bonferroni step-down adjusted p-values (`alpha = 0.05`).

## 3. Measured Findings — 7-Mechanism Feature Ablation (Neutral Vectors)
- Verifies exact **parameter-count invariance** (`paramCountInvariant === true`) while neutralizing each mechanism independently (`experience_memory` and features `[9, 12, 13, 10, 11, 6]`).

## 4. Interpretation & Methodological Boundaries
1. Synthetic datasets verify convergence, pipeline wiring, and anti-leakage invariants — never real-world generalization.
2. Small seed counts (`n < 15`) are explicitly flagged for low statistical power.
3. Any capacity sweep (`hiddenDim = 12, 24, 48`) is strictly isolated in Phase 4 and never mixed into A–D tables.

---

## 5. YCCA NLC Hybrid-Plus (v5.5) — 10-Dimension Multi-Seed Report

- **NLC Preset:** `<tiny | small | medium | large | xl>` · **Total Parameters:** `<count>`
- **Dataset Collection:** `<name>` (`rawPretrainingSeparated: true`, `leakageCheck: CLEAN`)
- **Seeds:** `<e.g., 101, 202, 303>` · **Training Objective:** `<multitask | clm | continual>`

| Condition | Composite (95% CI) | Causal PPL | Persian Sem | Relation F1 | Reasoning | Contextual QA | ECE | OOD Acc | Continual Gain | Forgetting Δ | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Original NLC | | | | | | | | | 0.0000 | 0.0000 | |
| B. Language-Trained NLC | | | | | | | | | 0.0000 | 0.0000 | |
| C. Multi-Task NLC | | | | | | | | | 0.0000 | 0.0000 | |
| D. NLC + Experience + EWC | | | | | | | | | | | |
| E–H. Qwen / APCA Integrations | *(Reported only when live Qwen model is loaded)* | | | | | | | | | | |

