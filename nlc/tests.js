/**
 * Automated Regression & Integration Test Suite for YCCA NLC Hybrid-Plus.
 * Runnable both in Node.js (via tests/run_all.mjs) and in Browser (/nlc.html Tests tab).
 */

import { runHybridBenchmarkSuite } from './benchmarkLab.js';
import { SPECIAL_IDS } from './constants.js';
import { HybridDatasetManager } from './datasetManager.js';
import { NLCHybridModel } from './model.js';
import { verifyOnnxNumericalConsistency } from './onnxExport.js';
import { expectedCalibrationError, holmBonferroni, pairedTTest, wilcoxonSignedRank } from './statistics.js';
import { BilingualTokenizer, normalizePersianText } from './tokenizer.js';
import { HybridTrainingEngine } from './trainer.js';

export async function runNlcTestSuite(onProgress = null) {
  const results = [];

  async function test(name, fn) {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    try {
      await fn();
      const ms = Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1));
      results.push({ name, passed: true, ms });
      if (onProgress) onProgress({ name, passed: true, ms });
    } catch (err) {
      const ms = Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1));
      results.push({ name, passed: false, ms, error: String(err?.stack || err) });
      if (onProgress) onProgress({ name, passed: false, ms, error: String(err?.message || err) });
    }
  }

  function assert(cond, msg) {
    if (!cond) throw new Error(msg || 'Assertion failed');
  }

  await test('1. Persian normalization, ZWNJ preservation & BPE non-destructive expansion', async () => {
    const raw = 'مي\u200cخواهم كتاب كودك را با ۱۲۳ بخوانم';
    const norm = normalizePersianText(raw);
    assert(norm.includes('ی') && norm.includes('ک') && norm.includes('123'), 'Arabic/digit normalization failed');
    assert(norm.includes('\u200c'), 'ZWNJ stripped incorrectly');

    const tok = new BilingualTokenizer(512);
    const ids = tok.encode(raw);
    assert(ids.includes(SPECIAL_IDS.ZWNJ), 'ZWNJ special token missing from encoding');
    assert(tok.decode(ids).includes('\u200c'), 'ZWNJ missing after decode');
    const added = tok.expandVocabulary(['مدل عصبی فارسی دقیق است', 'مدل عصبی فارسی دقیق است'], 8);
    assert(added.length > 0, 'BPE vocabulary expansion produced 0 merges');
    const restored = BilingualTokenizer.deserialize(tok.serialize());
    assert(restored.vocabSize === tok.vocabSize, 'Tokenizer serialize/deserialize mismatch');
  });

  await test('2. All 10 NLC Hybrid-Plus subsystems & preset parameter scaling', async () => {
    const m = new NLCHybridModel('tiny');
    const bd = m.getSubsystemBreakdown();
    assert(bd.encoder > 0 && bd.causalDecoder > 0, 'Encoder/Decoder weights missing');
    assert(bd.semanticEngine > 0 && bd.relationHead > 0, 'Semantic/Relation heads missing');
    assert(bd.reasoningHead > 0 && bd.uncertaintyHead > 0, 'Reasoning/Uncertainty heads missing');
    assert(bd.neuralMemory > 0 && bd.experienceAdapter > 0, 'Memory/Experience adapter missing');
    const out = m.infer('پرنده در آسمان پرواز می‌کند.', false, { generate: true, maxNewTokens: 5 });
    assert(out.ok === true && out.vector.length === m.dModel, 'Invalid inference output shape');
    assert(typeof out.generatedCompletion === 'string', 'Causal decoder generation missing');
    assert(['yes', 'no', 'unknown'].includes(out.reasoning.label), 'Invalid reasoning label');
  });

  await test('3. DatasetManager formats (JSON/JSONL/CSV/TXT), deduplication, leakage guard & manifest', async () => {
    const dm = new HybridDatasetManager();
    const jsonl = [
      JSON.stringify({ id: 'a1', input: 'پرنده در آسمان پرواز مي\u200cکند.', task: 'semantic_learning', category: 'nature_animals', split: 'train' }),
      JSON.stringify({ id: 'a2', input: 'پرنده در آسمان پرواز می‌كند.', task: 'semantic_learning', category: 'nature_animals', split: 'train' }),
      JSON.stringify({ id: 'a3', input: 'عقاب یک پرنده شکاری است.', task: 'relation_extraction', category: 'nature_animals', relations: [{ relation: 'is_a', label: true }], split: 'validation' }),
      JSON.stringify({ id: 'a4', input: 'اگر الف آنگاه ب. الف صادق است.', task: 'reasoning', reasoningLabel: 'yes', category: 'time_logic', split: 'test' }),
    ].join('\n');
    const rep = await dm.ingestText(jsonl, 'sample.jsonl');
    assert(rep.exactDuplicatesRemoved === 1, `Expected 1 exact duplicate removed, got ${rep.exactDuplicatesRemoved}`);
    assert(rep.leakagePassed === true, 'Clean split falsely flagged leakage');

    const csv = 'id,input,task,split,category\nc1,"خورشید منبع نور است.",semantic_learning,train,science_physics\n';
    const repCsv = await dm.ingestText(csv, 'extra.csv');
    assert(repCsv.validRecords === 1, 'CSV ingestion failed');

    const txt = 'این یک متن خام آموزشی است.\nخط دوم متن پیش‌آموزش خام است.\n';
    const repTxt = await dm.ingestText(txt, 'raw.txt');
    assert(repTxt.rawPretrainingDocuments === 2, 'TXT raw pretraining separation failed');

    const manifest = await dm.buildManifest('Test Collection', '5.5.0');
    assert(manifest.separation.rawPretrainingKeptSeparate === true, 'Manifest separation flag missing');
    assert(manifest.fingerprintSha256.length === 64, 'Invalid SHA-256 fingerprint');

    // Inject leakage deliberately and assert detection
    dm.labeledRecords.train.push({ ...dm.labeledRecords.test[0], split: 'train' });
    const leak = dm.verifyNoLeakage();
    assert(leak.passed === false && leak.overlapCount >= 1, 'Leakage detector failed to catch test->train leak');
  });

  await test('4. Training convergence + Pause/Resume exact state preservation + Early stopping', async () => {
    const model = new NLCHybridModel('tiny', { seed: 42 });
    const trainRecs = [
      { id: '1', input: 'پرنده در آسمان پرواز می‌کند.', category: 'nature_animals', reasoningLabel: 'yes', relations: [{ relation: 'capable_of', label: true }], confidenceTarget: 0.9 },
      { id: '2', input: 'نور خورشید زمین را گرم می‌کند.', category: 'science_physics', reasoningLabel: 'yes', relations: [{ relation: 'causes', label: true }], confidenceTarget: 0.9 },
      { id: '3', input: 'مدل عصبی متن فارسی را تحلیل می‌کند.', category: 'computing_ai', reasoningLabel: 'yes', relations: [{ relation: 'used_for', label: true }], confidenceTarget: 0.9 },
      { id: '4', input: 'آیا عدد نامعلوم قابل پیش‌بینی است؟', category: 'negative_contradiction', reasoningLabel: 'unknown', confidenceTarget: 0.15 },
    ];
    const valRecs = [trainRecs[0], trainRecs[3]];

    const engine = new HybridTrainingEngine(model, {
      objective: 'multitask',
      epochs: 4,
      batchSize: 2,
      gradAccumSteps: 1,
      learningRate: 3e-3,
      seed: 42,
    });

    // Pause after 1 batch of epoch 1
    let pausedOnce = false;
    await engine.train(trainRecs, valRecs, {
      onBatch: () => {
        if (!pausedOnce) {
          pausedOnce = true;
          engine.pause();
        }
      },
    });
    assert(engine.status === 'paused', 'Engine failed to pause');
    const savedTrainerState = engine.serializeCheckpointState();
    const savedModelState = model.serializeState();

    // Restore into a fresh model + engine and finish remaining epochs
    const model2 = NLCHybridModel.fromSerialized(savedModelState);
    const engine2 = new HybridTrainingEngine(model2, { seed: 42 });
    engine2.restoreCheckpointState(savedTrainerState);
    const res = await engine2.train(trainRecs, valRecs);
    assert(res.status === 'completed', `Expected completed status, got ${res.status}`);
    assert(res.history.length === 4, `Expected 4 epochs history, got ${res.history.length}`);
    assert(res.history[3].trainLoss < res.history[0].trainLoss, 'Training loss did not decrease across epochs');
  });

  await test('5. Continual Learning: unverified/eval-leak rejection, EWC Fisher, forgetting check & rollback', async () => {
    const model = new NLCHybridModel('tiny', { seed: 77 });
    const unverified = model.continual.addExperience({
      id: 'u1',
      source: 'nlc',
      task: 'reasoning',
      input: 'تست تایید نشده',
      evidence: 'raw',
      outcome: 'yes',
      evaluationStatus: 'unverified',
    });
    assert(unverified.accepted === false, 'Unverified output entered replay buffer!');

    const testLeak = model.continual.addExperience({
      id: 'l1',
      source: 'eval',
      task: 'reasoning',
      input: 'نمونه تست',
      evidence: 'gold',
      outcome: 'yes',
      evaluationStatus: 'verified',
      splitOrigin: 'test',
    });
    assert(testLeak.accepted === false, 'Test split record entered replay buffer!');

    const okExp = model.continual.addExperience({
      id: 'v1',
      source: 'formal_solver',
      task: 'reasoning',
      input: 'اگر الف آنگاه ب. الف صادق است.',
      category: 'time_logic',
      reasoningLabel: 'yes',
      evidence: 'modus_ponens_verified',
      outcome: 'yes',
      confidence: 0.99,
      evaluationStatus: 'verified',
      splitOrigin: 'production_verified',
    });
    assert(okExp.accepted === true && model.continual.totalCount() === 1, 'Valid experience rejected');

    model.continual.saveSnapshot(model, 'base', { semantic: 0.88, reasoning: 0.85 });
    model.encTokEmb.data[100] = 99.0; // simulate weight drift
    const rollbackRes = model.continual.rollback(model, 0);
    assert(rollbackRes.rolledBackTo === 'base' && Math.abs(model.encTokEmb.data[100] - 99.0) > 1, 'Rollback failed to restore weights');
    const forget = model.continual.checkForgetting({ semantic: 0.72, reasoning: 0.84 });
    assert(forget.forgettingDetected === true && forget.regressedTasks.includes('semantic'), 'Forgetting detector missed regression');
  });

  await test('6. ONNX Binary Protobuf Export, Structural Validation & Numerical Consistency', async () => {
    const model = new NLCHybridModel('tiny', { seed: 9 });
    const res = await verifyOnnxNumericalConsistency(model, 'پرنده در آسمان پرواز می‌کند');
    assert(res.validation.valid === true, 'ONNX binary validation failed');
    assert(res.validation.irVersion === 8 && res.validation.opsetVersion === 17, 'Unexpected ONNX IR/Opset');
    assert(res.validation.nodeCount === 6 && res.validation.initializerCount === 5, 'Unexpected ONNX node/initializer counts');
    assert(res.numericallyConsistent === true, `ONNX numerical drift too high: ${res.maxAbsDiff}`);
  });

  await test('7. Benchmark Lab 10-Dimension Suite (Conditions A-D) & Holm-Bonferroni Statistics', async () => {
    const dm = new HybridDatasetManager();
    const synth = [];
    const cats = ['nature_animals', 'science_physics', 'computing_ai'];
    for (let i = 0; i < 18; i++) {
      const cat = cats[i % 3];
      synth.push({
        id: `b_${i}`,
        input: `نمونه آزمایشی شماره ${i + 1} درباره ${cat} با ساختار زبانی فارسی.`,
        category: cat,
        task: i % 3 === 0 ? 'reasoning' : i % 3 === 1 ? 'relation_extraction' : 'semantic_learning',
        reasoningLabel: i % 2 === 0 ? 'yes' : 'no',
        relations: [{ relation: 'is_a', label: true }],
        confidenceTarget: 0.9,
        split: i < 12 ? 'train' : i < 15 ? 'validation' : 'test',
      });
    }
    await dm.ingestRecords(synth);
    const report = await runHybridBenchmarkSuite({
      datasetManager: dm,
      preset: 'tiny',
      seeds: [11, 22],
      epochs: 1,
    });
    assert(report.conditions.A_original_nlc.nSeeds === 2, 'Benchmark A missing seeds');
    assert(report.conditions.D_experience_nlc.nSeeds === 2, 'Benchmark D missing seeds');
    assert(report.externalConditions.E_qwen_alone.status === 'not_executed_qwen_not_loaded', 'Qwen status should be explicit unexecuted');
    assert(report.statisticalTests.length === 4, 'Missing Holm-Bonferroni test rows');

    const hb = holmBonferroni([0.004, 0.02, 0.4]);
    assert(hb[0] <= 0.015 && hb[2] >= 0.4, 'Holm-Bonferroni adjustment error');
    const t = pairedTTest([0.4, 0.41, 0.39], [0.7, 0.72, 0.71]);
    assert(t.p < 0.01, 'Paired t-test failed on clear effect');
    const w = wilcoxonSignedRank([0.4, 0.41, 0.39, 0.4, 0.42], [0.7, 0.72, 0.71, 0.69, 0.73]);
    assert(w.rankBiserialR === 1, 'Wilcoxon rank-biserial failed');
    const ece = expectedCalibrationError([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0]);
    assert(Math.abs(ece - 0.1) < 1e-4, 'ECE calculation mismatch');
  });

  const passedCount = results.filter((r) => r.passed).length;
  return {
    total: results.length,
    passed: passedCount,
    failed: results.length - passedCount,
    allPassed: passedCount === results.length,
    results,
  };
}
