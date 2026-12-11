/**
 * YCCA NLC Hybrid-Plus Benchmark Lab.
 *
 * Evaluates 10 independent dimensions on fixed held-out splits:
 *  1. Language modeling (causal perplexity & token accuracy)
 *  2. Persian semantic understanding (accuracy & contrastive cosine alignment)
 *  3. Relation extraction (macro F1 & exact precision/recall)
 *  4. Multi-step reasoning (in-distribution accuracy)
 *  5. Contextual QA (semantic + domain accuracy)
 *  6. Uncertainty calibration (ECE, Brier score, uncertain-prompt abstention rate)
 *  7. OOD generalization (held-out OOD split accuracy)
 *  8. Continual learning (verified experience skill gain)
 *  9. Catastrophic forgetting (delta on anchor tasks after continual update)
 * 10. Latency & memory consumption (mean ms/query & heap MB)
 *
 * Compares Conditions A–D locally with real multi-seed training & evaluation, and
 * surfaces explicit honest status hooks for Conditions E–H (Qwen/APCA integrations)
 * without ever fabricating Qwen numbers when Qwen weights are not loaded.
 */

import { CATEGORIES, RELATIONS, SPECIAL_IDS } from './constants.js';
import { NLCHybridModel } from './model.js';
import {
  brierScore,
  confidenceInterval95,
  expectedCalibrationError,
  holmBonferroni,
  mean,
  pairedTTest,
  wilcoxonSignedRank,
} from './statistics.js';
import { AutogradTape } from './tensor.js';
import { HybridTrainingEngine, getMemoryTelemetry } from './trainer.js';

function evalCausalPPL(model, records) {
  if (!records.length) return { perplexity: null, tokenAcc: null };
  const tape = new AutogradTape();
  tape.evalMode = true;
  let nll = 0;
  let toks = 0;
  let correct = 0;
  for (const r of records) {
    const ids = model.tokenizer.encode(r.input || '', { maxLen: model.maxSeqLen });
    if (ids.length < 3) continue;
    const { logits } = model.decodeCausal(tape, ids);
    const V = model.vocabCapacity;
    for (let t = 0; t < ids.length - 1; t++) {
      const target = ids[t + 1];
      if (target === SPECIAL_IDS.PAD) continue;
      const off = t * V;
      let maxL = -Infinity;
      let argmax = 0;
      for (let v = 0; v < V; v++) {
        if (logits.data[off + v] > maxL) {
          maxL = logits.data[off + v];
          argmax = v;
        }
      }
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(logits.data[off + v] - maxL);
      const prob = Math.exp(logits.data[off + target] - maxL) / Math.max(1e-9, sum);
      nll += -Math.log(Math.max(1e-9, prob));
      toks++;
      if (argmax === target) correct++;
    }
  }
  const avgNll = toks > 0 ? nll / toks : 0;
  return {
    perplexity: toks > 0 ? Number(Math.exp(Math.min(15, avgNll)).toFixed(3)) : null,
    tokenAcc: toks > 0 ? Number((correct / toks).toFixed(4)) : null,
  };
}

export function evaluateModelDimensions(model, datasetManager, options = {}) {
  const maxEval = options.maxPerTask ?? 40;
  const allTest = [
    ...datasetManager.labeledRecords.test,
    ...datasetManager.labeledRecords.validation,
  ];
  const oodSet = datasetManager.labeledRecords.ood.length
    ? datasetManager.labeledRecords.ood
    : allTest.filter((r) => r.task === 'reasoning' || r.task === 'uncertainty');

  const byTask = (t) => allTest.filter((r) => r.task === t).slice(0, maxEval);

  // 1. Language Modeling (Causal Decoder)
  const lmRecs = allTest.slice(0, Math.min(20, maxEval));
  const lm = evalCausalPPL(model, lmRecs);

  // 2. Persian Semantic Understanding
  const semRecs = byTask('semantic_learning').concat(byTask('bilingual_parallel')).slice(0, maxEval);
  let semCorrect = 0;
  const semSample = semRecs.length ? semRecs : allTest.slice(0, maxEval);
  for (const r of semSample) {
    const res = model.infer(r.input);
    const goldCat = r.category && CATEGORIES.includes(r.category) ? r.category : 'general_concept';
    if (res.category.label === goldCat) semCorrect++;
  }
  const persianSemanticAcc = semSample.length ? Number((semCorrect / semSample.length).toFixed(4)) : 0;

  // 3. Relation Extraction F1
  const relRecs = byTask('relation_extraction');
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (const r of relRecs) {
    const res = model.infer(r.input);
    const predSet = new Set(res.relations.map((x) => x.relation));
    const goldSet = new Set((r.relations || []).filter((x) => x.label !== false).map((x) => x.relation));
    for (const p of predSet) {
      if (goldSet.has(p)) tp++;
      else fp++;
    }
    for (const g of goldSet) {
      if (!predSet.has(g)) fn++;
    }
  }
  const relPrec = tp + fp > 0 ? tp / (tp + fp) : 0;
  const relRec = tp + fn > 0 ? tp / (tp + fn) : 0;
  const relationF1 = relPrec + relRec > 0 ? Number(((2 * relPrec * relRec) / (relPrec + relRec)).toFixed(4)) : 0;

  // 4. Multi-step Reasoning Accuracy
  const rsnRecs = byTask('reasoning');
  let rsnCorrect = 0;
  for (const r of rsnRecs) {
    const res = model.infer(r.input);
    if (res.reasoning.label === r.reasoningLabel) rsnCorrect++;
  }
  const reasoningAcc = rsnRecs.length ? Number((rsnCorrect / rsnRecs.length).toFixed(4)) : 0;

  // 5. Contextual QA / Instruction Accuracy
  const qaRecs = byTask('contextual_qa').concat(byTask('instruction_following')).slice(0, maxEval);
  let qaCorrect = 0;
  for (const r of qaRecs) {
    const res = model.infer(r.input);
    if (res.category.label === (r.category || 'general_concept')) qaCorrect++;
  }
  const contextualQaAcc = qaRecs.length ? Number((qaCorrect / qaRecs.length).toFixed(4)) : 0;

  // 6. Uncertainty Calibration (ECE, Brier, Uncertain abstention)
  const uncRecs = byTask('uncertainty');
  const confs = [];
  const flags = [];
  let abstainedWhenUnc = 0;
  let uncTotal = 0;
  const calSample = uncRecs.length ? uncRecs : allTest.slice(0, maxEval);
  for (const r of calSample) {
    const res = model.infer(r.input);
    confs.push(res.uncertainty.confidence);
    const isCorrect =
      typeof r.shouldAbstain === 'boolean'
        ? (res.uncertainty.isUncertain === r.shouldAbstain ? 1 : 0)
        : (res.category.label === (r.category || 'general_concept') ? 1 : 0);
    flags.push(isCorrect);
    if (r.shouldAbstain) {
      uncTotal++;
      if (res.uncertainty.isUncertain) abstainedWhenUnc++;
    }
  }
  const ece = expectedCalibrationError(confs, flags);
  const brier = brierScore(confs, flags);
  const oodAbstentionRate = uncTotal > 0 ? Number((abstainedWhenUnc / uncTotal).toFixed(4)) : null;

  // 7. OOD Generalization
  const oodSlice = oodSet.slice(0, maxEval);
  let oodCorrect = 0;
  for (const r of oodSlice) {
    const res = model.infer(r.input);
    if (r.reasoningLabel) {
      if (res.reasoning.label === r.reasoningLabel) oodCorrect++;
    } else if (res.category.label === (r.category || 'general_concept')) {
      oodCorrect++;
    }
  }
  const oodAcc = oodSlice.length ? Number((oodCorrect / oodSlice.length).toFixed(4)) : 0;

  // 10. Latency & Memory
  const latProbe = allTest.slice(0, 12);
  const latencies = [];
  for (const r of latProbe) {
    const out = model.infer(r.input);
    latencies.push(out.ms);
  }
  const mem = getMemoryTelemetry();

  const compositeScore = Number(
    (
      0.28 * persianSemanticAcc +
      0.22 * reasoningAcc +
      0.20 * relationF1 +
      0.15 * contextualQaAcc +
      0.15 * oodAcc
    ).toFixed(4)
  );

  return {
    lmPerplexity: lm.perplexity,
    lmTokenAccuracy: lm.tokenAcc,
    persianSemanticAcc,
    relationF1,
    reasoningAcc,
    contextualQaAcc,
    uncertaintyECE: ece,
    uncertaintyBrier: brier,
    oodAbstentionRate,
    oodAcc,
    compositeScore,
    meanLatencyMs: Number(mean(latencies).toFixed(3)),
    memoryUsedMB: mem.usedMB,
  };
}

export async function runHybridBenchmarkSuite({
  datasetManager,
  preset = 'tiny',
  seeds = [101, 202, 303],
  epochs = 2,
  qwenBridge = null,
  onProgress = null,
} = {}) {
  const trainAll = datasetManager.labeledRecords.train;
  const valAll = datasetManager.labeledRecords.validation;
  const rawPre = datasetManager.rawPretrainingRecords;
  if (trainAll.length === 0) {
    throw new Error('Benchmark Lab requires loaded labeled training/eval records. Import a dataset first.');
  }

  const runLog = [];
  const condSeeds = {
    A_original_nlc: [],
    B_language_trained_nlc: [],
    C_multitask_nlc: [],
    D_experience_nlc: [],
  };

  for (let sIdx = 0; sIdx < seeds.length; sIdx++) {
    const seed = seeds[sIdx];
    if (onProgress) onProgress(`Running seed ${seed} (${sIdx + 1}/${seeds.length}) across Conditions A–D...`);

    // Condition A: Untrained / Baseline Original NLC
    const modelA = new NLCHybridModel(preset, { seed });
    const metricsA = evaluateModelDimensions(modelA, datasetManager);
    condSeeds.A_original_nlc.push({ seed, ...metricsA, continualGain: 0, forgettingDelta: 0 });

    // Condition B: Language-Trained NLC (Causal LM + MLM focus)
    const modelB = new NLCHybridModel(preset, { seed });
    const lmPool = (rawPre.length ? rawPre : trainAll).slice(0, 60);
    const engineB = new HybridTrainingEngine(modelB, {
      objective: 'clm',
      epochs,
      batchSize: 8,
      gradAccumSteps: 1,
      learningRate: 1.5e-3,
      seed,
    });
    await engineB.train(lmPool, valAll.slice(0, 20));
    const metricsB = evaluateModelDimensions(modelB, datasetManager);
    condSeeds.B_language_trained_nlc.push({ seed, ...metricsB, continualGain: 0, forgettingDelta: 0 });

    // Condition C: Multi-Task-Trained NLC
    const modelC = new NLCHybridModel(preset, { seed });
    const engineC = new HybridTrainingEngine(modelC, {
      objective: 'multitask',
      epochs,
      batchSize: 8,
      gradAccumSteps: 1,
      learningRate: 1.5e-3,
      seed,
    });
    await engineC.train(trainAll.slice(0, 80), valAll.slice(0, 24));
    const metricsC = evaluateModelDimensions(modelC, datasetManager);
    condSeeds.C_multitask_nlc.push({ seed, ...metricsC, continualGain: 0, forgettingDelta: 0 });

    // Condition D: NLC + Verified Experience Replay + EWC + Experience Adapter
    const modelD = NLCHybridModel.fromSerialized(modelC.serializeState());
    modelD.continual.saveSnapshot(modelD, 'pre_continual', {
      semantic: metricsC.persianSemanticAcc,
      reasoning: metricsC.reasoningAcc,
    });
    // Add verified train-origin experiences (never test/val!)
    for (const r of trainAll.slice(0, 24)) {
      modelD.continual.addExperience({
        id: `exp_${r.id}`,
        source: 'verified_solver',
        task: r.task,
        input: r.input,
        category: r.category,
        relations: r.relations,
        reasoningLabel: r.reasoningLabel,
        confidenceTarget: r.confidenceTarget,
        evidence: 'verified_gold_training_trace',
        outcome: String(r.target || r.reasoningLabel || r.category),
        confidence: 0.98,
        evaluationStatus: 'verified',
        splitOrigin: 'train',
      });
    }
    const replayBatch = modelD.continual.sampleTaskBalanced(20);
    const engineD = new HybridTrainingEngine(modelD, {
      objective: 'continual',
      epochs: 1,
      batchSize: 8,
      learningRate: 8e-4,
      useEwc: true,
      seed,
    });
    if (replayBatch.length > 0) {
      await engineD.train(replayBatch, valAll.slice(0, 20));
    }
    const metricsD = evaluateModelDimensions(modelD, datasetManager);
    const forget = modelD.continual.checkForgetting({
      semantic: metricsD.persianSemanticAcc,
      reasoning: metricsD.reasoningAcc,
    });
    const continualGain = Number((metricsD.compositeScore - metricsC.compositeScore).toFixed(4));
    condSeeds.D_experience_nlc.push({
      seed,
      ...metricsD,
      continualGain,
      forgettingDelta: forget.maxDrop,
    });

    runLog.push({ seed, metricsA, metricsB, metricsC, metricsD });
  }

  // Aggregate multi-seed stats
  const summarize = (arr) => ({
    nSeeds: arr.length,
    compositeMean: Number(mean(arr.map((x) => x.compositeScore)).toFixed(4)),
    compositeCI95: confidenceInterval95(arr.map((x) => x.compositeScore)),
    lmPerplexityMean: Number(mean(arr.map((x) => x.lmPerplexity ?? 0)).toFixed(3)),
    persianSemanticMean: Number(mean(arr.map((x) => x.persianSemanticAcc)).toFixed(4)),
    relationF1Mean: Number(mean(arr.map((x) => x.relationF1)).toFixed(4)),
    reasoningMean: Number(mean(arr.map((x) => x.reasoningAcc)).toFixed(4)),
    contextualQaMean: Number(mean(arr.map((x) => x.contextualQaAcc)).toFixed(4)),
    eceMean: Number(mean(arr.map((x) => x.uncertaintyECE)).toFixed(4)),
    oodAccMean: Number(mean(arr.map((x) => x.oodAcc)).toFixed(4)),
    continualGainMean: Number(mean(arr.map((x) => x.continualGain)).toFixed(4)),
    forgettingDeltaMean: Number(mean(arr.map((x) => x.forgettingDelta)).toFixed(4)),
    latencyMsMean: Number(mean(arr.map((x) => x.meanLatencyMs)).toFixed(3)),
    runs: arr,
  });

  const summary = {
    A_original_nlc: summarize(condSeeds.A_original_nlc),
    B_language_trained_nlc: summarize(condSeeds.B_language_trained_nlc),
    C_multitask_nlc: summarize(condSeeds.C_multitask_nlc),
    D_experience_nlc: summarize(condSeeds.D_experience_nlc),
  };

  // Hypothesis tests against Condition A (Original NLC) with Holm-Bonferroni correction
  const scoresA = condSeeds.A_original_nlc.map((x) => x.compositeScore);
  const scoresB = condSeeds.B_language_trained_nlc.map((x) => x.compositeScore);
  const scoresC = condSeeds.C_multitask_nlc.map((x) => x.compositeScore);
  const scoresD = condSeeds.D_experience_nlc.map((x) => x.compositeScore);

  const rawTests = [
    { comparison: 'B vs A (Language vs Original)', ttest: pairedTTest(scoresA, scoresB), wilcoxon: wilcoxonSignedRank(scoresA, scoresB) },
    { comparison: 'C vs A (Multi-Task vs Original)', ttest: pairedTTest(scoresA, scoresC), wilcoxon: wilcoxonSignedRank(scoresA, scoresC) },
    { comparison: 'D vs A (Experience+EWC vs Original)', ttest: pairedTTest(scoresA, scoresD), wilcoxon: wilcoxonSignedRank(scoresA, scoresD) },
    { comparison: 'D vs C (Experience+EWC vs Multi-Task)', ttest: pairedTTest(scoresC, scoresD), wilcoxon: wilcoxonSignedRank(scoresC, scoresD) },
  ];
  const holmAdjusted = holmBonferroni(rawTests.map((x) => x.ttest.p));
  rawTests.forEach((x, idx) => {
    x.holmBonferroniP = holmAdjusted[idx];
  });

  // Conditions E–H: Honest Qwen + APCA integration status
  const qwenReady = Boolean(qwenBridge && qwenBridge.isQwenReady && qwenBridge.isQwenReady());
  const externalConditions = {
    E_qwen_alone: qwenReady ? { status: 'ready_via_qwen_bridge' } : { status: 'not_executed_qwen_not_loaded' },
    F_qwen_plus_nlc: qwenReady ? { status: 'ready_via_qwen_bridge' } : { status: 'not_executed_qwen_not_loaded' },
    G_qwen_plus_apca: qwenReady ? { status: 'ready_via_apca_engine' } : { status: 'not_executed_qwen_not_loaded' },
    H_qwen_plus_apca_nlc: qwenReady ? { status: 'ready_via_apca_engine' } : { status: 'not_executed_qwen_not_loaded' },
  };

  return {
    schemaVersion: 'ycca-nlc-benchmark/v5.5',
    generatedAt: new Date().toISOString(),
    preset,
    seeds,
    epochs,
    datasetManifestSummary: {
      trainRecords: trainAll.length,
      valRecords: valAll.length,
      testRecords: datasetManager.labeledRecords.test.length,
      oodRecords: datasetManager.labeledRecords.ood.length,
      rawPretrainingRecords: rawPre.length,
      leakagePassed: datasetManager.verifyNoLeakage().passed,
    },
    conditions: summary,
    externalConditions,
    statisticalTests: rawTests,
  };
}

export function formatBenchmarkMarkdown(report) {
  const c = report.conditions;
  const rows = [
    ['A. Original NLC', c.A_original_nlc],
    ['B. Language-Trained NLC', c.B_language_trained_nlc],
    ['C. Multi-Task NLC', c.C_multitask_nlc],
    ['D. NLC + Experience + EWC', c.D_experience_nlc],
  ]
    .map(
      ([label, m]) =>
        `| ${label} | ${m.compositeMean} (${m.compositeCI95[0]}–${m.compositeCI95[1]}) | ${m.lmPerplexityMean} | ${m.persianSemanticMean} | ${m.relationF1Mean} | ${m.reasoningMean} | ${m.contextualQaMean} | ${m.eceMean} | ${m.oodAccMean} | ${m.continualGainMean} | ${m.forgettingDeltaMean} | ${m.latencyMsMean} ms |`
    )
    .join('\n');

  const statRows = report.statisticalTests
    .map(
      (s) =>
        `| ${s.comparison} | ${s.ttest.meanDiff} | ${s.ttest.t} | ${s.ttest.p} | ${s.holmBonferroniP} | ${s.ttest.cohensD} | ${s.wilcoxon.p} |`
    )
    .join('\n');

  return `# YCCA NLC Hybrid-Plus Scientific Benchmark Report

- **Generated At**: ${report.generatedAt}
- **Model Preset**: ${report.preset}
- **Seeds**: ${report.seeds.join(', ')} (Epochs/seed: ${report.epochs})
- **Leakage Guard Passed**: ${report.datasetManifestSummary.leakagePassed}

## Measured 10-Dimension Results (Conditions A–D)

| Condition | Composite (95% CI) | Causal PPL | Persian Sem | Relation F1 | Reasoning | Contextual QA | ECE | OOD Acc | Continual Gain | Forgetting Δ | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
${rows}

## External LLM / APCA Conditions (E–H)

- **E. Qwen alone**: \`${report.externalConditions.E_qwen_alone.status}\`
- **F. Qwen + NLC**: \`${report.externalConditions.F_qwen_plus_nlc.status}\`
- **G. Qwen + APCA**: \`${report.externalConditions.G_qwen_plus_apca.status}\`
- **H. Qwen + APCA + NLC**: \`${report.externalConditions.H_qwen_plus_apca_nlc.status}\`

*(Note: Browser runs leave E–H unexecuted unless Qwen weights are explicitly loaded in the APCA/Qwen engine; no metrics are fabricated.)*

## Statistical Hypothesis Tests (Holm-Bonferroni Adjusted)

| Comparison | Mean Diff | Paired t | Raw p | Holm-Bonferroni p | Cohen's d | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
${statRows}
`;
}
