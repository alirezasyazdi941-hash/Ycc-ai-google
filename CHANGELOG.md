# Changelog — Yazdi-YCCA-APCA-Lab

**Author:** Alireza Pourhossein Yazdi  
**Repository:** `Yazdi-YCCA-APCA-Lab` (`https://alirezasyazdi941-hash.github.io/YCCA-APCA/`)

## [2.2.3] — Logical-reasoning curriculum (v5.4)
- Added `nlc-reason-core-*` (4000/500/300) and `nlc-reason-scale-*` (20000/2000/500) JSON + TXT, `REASONING_DATA.md`, `gen_nlc_reason.py`, `verify_reason.py`.
- Four families (syllogism, conditional, order, disjunction), yes/no/unknown, EN+FA, depth 1-3 train/val and depth 4-5 OOD. Labels verified by an independent model-checking solver (1900 samples, 0 mismatches).

## [2.2.2] — Expanded logic dataset (v5.3)
- Added `nlc-logic-v2-train.json` (400 examples) and `nlc-logic-v2-val.json` (98 examples), bilingual EN/FA, schema v1.0, 9 relation types, 126 train / 32 val negatives (label=false), cross-lingual `pairText` pairs.
- Split is done by fact (no fact appears in both splits); zero exact-text overlap between train/val and with the v5.1 starter files.
- `gen_nlc_logic.py` regenerates the files deterministically: `python3 gen_nlc_logic.py . nlc-logic-train.json nlc-logic-val.json`.

## [2.2.1] — NLC telemetry clarity (v5.2)
- Relabelled losses: "Train Total" (weighted sum of all objectives) vs "Val (LM+Dom)"; the old Train/Val pair was not comparable. Epoch table now shows "Train LM" for a fairer LM-only reference.
- Forgetting monitor now reports sample size (n and correct/total) and says "inconclusive" when n < 30.
- Page bottom padding so the floating "YCCA-APCA Lab" button no longer covers content. Cache bumped to `yazdi-ycca-apca-v3-nlc-xl2`.

## [2.2.0] — XL preset + logic starter datasets (v5.1)
- Added preset `xl` (50,527,584 trainable params, ~771 MB estimated training heap) to model tables, hardware probe, preset buttons and Progressive Scale → XL.
- Added `nlc-logic-train.json` / `nlc-logic-val.json` (bilingual, schema v1.0, leakage-checked against built-in data).

## [2.1.0] — NLC integration (v5)
- Added `nlc.html`: YCCA Neural Language Core with a headless postMessage API (`?headless=1`, namespace `nononick-nlc`) that loads the newest checkpoint from IndexedDB `ycca-neural-db` and returns category, relations, uncertainty and next-token candidates.
- `bridge.js` queries NLC in parallel with each `ask` and attaches `res.nlc` (6 s timeout, never blocks the answer).
- `widget.js` shows the NLC verdict in diagnostics; `index.html` links to NLC; `sw.js` precaches `nlc.html` (cache `yazdi-ycca-apca-v3-nlc`).

## [2.0.0] — Custom Dataset Training, Controlled Research Lab & Flat Offline Release

### Phase 1 — Custom JSON Dataset Training (`ycca-apca-dataset/v2`) & Canonical 16-Feature Registry
- Added `CANONICAL_FEATURE_REGISTRY` (`src/apca/featureRegistry.ts`) defining all 16 bounded strategy features, ranges, and `getFeatureNeutralVector()`.
- Added `src/apca/customDatasetEngine.ts` with schema validation, v1 -> v2 migration, missing-value policy enforcement (`reject` vs `impute_documented`), duplicate/cross-split leakage detection, SHA-256 dataset fingerprinting, CSV/JSON export, and `CustomDatasetStore` IndexedDB persistence.
- Updated `runComparativeExperiment` to train strictly on the `train` split, audit `TrainingDataProvenance`, and fail loudly on custom dataset errors with zero silent fallback.
- Added Dataset Manager UI & class-distribution SVG charts in APCA Tab 1.

### Phase 2 — Experience Memory (`ycca-apca-experience/v1`) & 4-Condition Controlled Study
- Added `ExperienceMemoryLayer` (`src/apca/experienceMemory.ts`) with strict `splitOrigin` guards (`train | live_session` permitted for training/retrieval; `validation | test` blocked).
- Added `ControlledExperimentRunner` (`src/apca/controlledExperiments.ts`) running Conditions A, B, C, and D across 10–30 seeds while tuning Condition D hyperparameters exclusively on `validation` and reporting untouched `test` metrics.

### Phase 3 — Statistical Tests, 7-Mechanism Ablation, Scientific Reports & Flat Offline Pages Build
- Added exact/tie-corrected Wilcoxon signed-rank test, paired Student's t-test (with skewness advisory), rank-biserial `r`, Rosenthal `r`, Holm-Bonferroni correction, 6x6 confusion matrix, per-class P/R/F1, shift robustness, generalization gap, and forgetting rate (`src/apca/statistics.ts`).
- Added 7-mechanism parameter-count-invariant ablation suite (`src/apca/ablation7.ts`) and rendered Δ-accuracy SVG charts + Confusion Matrix Inspector in APCA Tabs 2 & 7.
- Added Markdown, JSON, and print-HTML scientific report exporter (`src/apca/reportGenerator.ts`) crediting Alireza Pourhossein Yazdi.
- Configured flat relative Vite output (`./`), automatic `>24 MB` chunk splitting + `window.fetch` reassembly for GitHub Pages (`<25 MB` per file, 0 subdirectories), offline Service Worker (`./sw.js`), PWA manifest/icons/install prompt, offline connectivity badge, and standalone `./tests.html`.

### Phase 4 — Isolated Capacity Study
- Added `src/apca/capacityStudy.ts` sweeping `hiddenDim = [12, 24, 48]` in isolation (`isIsolatedCapacityStudy: true`, separated in UI and reports from fixed-capacity A–D comparisons).
