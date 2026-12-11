# Benchmark Configurations — YCCA NLC Hybrid-Plus (v5.5)

## Evaluation Dimensions (10 Independent Axes)
1. **Language Modeling**: Causal decoder perplexity (`lmPerplexity`) and next-token accuracy (`lmTokenAccuracy`) over held-out evaluation text.
2. **Persian Semantic Understanding**: Domain/semantic classification accuracy (`persianSemanticAcc`) and contrastive embedding alignment.
3. **Relation Extraction**: Macro F1 (`relationF1`) over 9 semantic relation types (`is_a`, `capable_of`, `used_for`, `part_of`, `located_at`, `causes`, `synonym_of`, `antonym_of`, `translation_of`).
4. **Reasoning**: Multi-step recurrent reasoning accuracy (`reasoningAcc` over `yes`, `no`, `unknown`).
5. **Contextual QA & Instruction Following**: Grounded QA / instruction domain accuracy (`contextualQaAcc`).
6. **Uncertainty Calibration**: Expected Calibration Error (`uncertaintyECE`), Brier score (`uncertaintyBrier`), and abstention rate on unanswerable prompts (`oodAbstentionRate`).
7. **OOD Generalization**: Accuracy on held-out out-of-distribution splits (`oodAcc`).
8. **Continual Learning**: Composite improvement (`continualGain`) after training on verified non-eval experience replay.
9. **Catastrophic Forgetting**: Maximum accuracy drop (`forgettingDelta`) across anchor baseline metrics after continual updates.
10. **Latency & Memory Consumption**: Mean inference time (`meanLatencyMs`) and JS/Python heap memory (`memoryUsedMB`).

## Experimental Conditions (A–H)
- **A. Original NLC**: Untrained baseline initialized NLC Hybrid-Plus weights.
- **B. Language-Trained NLC**: Trained with Causal LM objective (`clm`) on pretraining/language text.
- **C. Multi-Task-Trained NLC**: Trained with `multitask` objective (CLM + Semantic + Relation + Reasoning + Uncertainty).
- **D. NLC + Experience Learning + EWC**: Condition C updated via verified task-balanced experience replay, EWC Fisher regularization, and Experience Learning Adapter.
- **E–H (Qwen / APCA Integrations)**: Evaluated only when Qwen browser weights and APCA engine are actively loaded; reported honestly as `not_executed_qwen_not_loaded` when offline/unloaded.

## Statistical Rigor
- Multiple deterministic seeds (`[101, 202, 303]` or custom list)
- Paired Student's t-test + Cohen's `d`
- Wilcoxon signed-rank test + rank-biserial `r`
- 95% t-distribution confidence intervals
- Holm-Bonferroni step-down adjusted p-values
