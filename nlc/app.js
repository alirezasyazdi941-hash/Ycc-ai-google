/**
 * YCCA NLC Hybrid-Plus Console Application Controller.
 * Boots either headless nononick-nlc iframe bridge (?headless=1) or full Dataset Training Manager UI.
 */

import { formatBenchmarkMarkdown, runHybridBenchmarkSuite } from './benchmarkLab.js';
import { PRESETS, TRAINING_OBJECTIVES } from './constants.js';
import { HybridDatasetManager } from './datasetManager.js';
import { startHeadlessBridge } from './headless.js';
import { NLCHybridModel } from './model.js';
import { exportModelToOnnxBytes, validateOnnxBinary, verifyOnnxNumericalConsistency } from './onnxExport.js';
import {
  deleteCheckpoint,
  listCheckpoints,
  loadLatestCheckpoint,
  saveCheckpoint,
  saveDatasetMetadata,
  saveReport,
} from './storage.js';
import { AutogradTape, probeExecutionCapabilities } from './tensor.js';
import { runNlcTestSuite } from './tests.js';
import { HybridTrainingEngine, getMemoryTelemetry } from './trainer.js';

const IS_HEADLESS = new URLSearchParams(window.location.search).get('headless') === '1';

if (IS_HEADLESS) {
  document.body.classList.add('headless-mode');
  startHeadlessBridge();
} else {
  document.addEventListener('DOMContentLoaded', () => void bootConsole());
}

function el(id) {
  return document.getElementById(id);
}

function downloadBlob(filename, data, mime) {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function bootConsole() {
  const caps = await probeExecutionCapabilities();
  let model = new NLCHybridModel('small');
  model.backendUsed = caps.preferredBackend;
  const datasetManager = new HybridDatasetManager(model.tokenizer);
  let trainer = new HybridTrainingEngine(model);
  let lastBenchmarkReport = null;

  // Try restoring newest checkpoint from ycca-neural-db if present
  try {
    const latest = await loadLatestCheckpoint();
    if (latest && latest.modelState) {
      model = NLCHybridModel.fromSerialized(latest.modelState);
      model.backendUsed = caps.preferredBackend;
      datasetManager.tokenizer = model.tokenizer;
      trainer = new HybridTrainingEngine(model);
      if (latest.trainerState) trainer.restoreCheckpointState(latest.trainerState);
    }
  } catch (err) {
    console.warn('Could not load saved checkpoint on boot:', err);
  }

  // Populate static selectors
  const presetSelect = el('preset-select');
  Object.entries(PRESETS).forEach(([key, cfg]) => {
    const opt = document.createElement('option');
    opt.value = key;
    opt.textContent = cfg.label;
    if (key === model.preset) opt.selected = true;
    presetSelect.appendChild(opt);
  });

  const objSelect = el('objective-select');
  TRAINING_OBJECTIVES.forEach((o) => {
    const opt = document.createElement('option');
    opt.value = o.id;
    opt.textContent = o.label;
    objSelect.appendChild(opt);
  });

  const benchPresetSelect = el('bench-preset');
  ['tiny', 'small'].forEach((k) => {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = PRESETS[k].label;
    benchPresetSelect.appendChild(opt);
  });

  // Tab switching
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${target}`));
    });
  });

  function renderHeaderPills() {
    const mem = getMemoryTelemetry();
    el('pill-backend').textContent = `Backend: ${caps.preferredBackend}`;
    el('pill-backend').className = `pill ${caps.webgpuAvailable ? 'ok' : 'warn'}`;
    el('pill-model').textContent = `NLC: ${model.preset} (${model.parameterCount().toLocaleString()} params · ep ${model.epochsTrained})`;
    el('pill-mem').textContent = mem.usedMB ? `Heap: ${mem.usedMB} MB` : 'Heap: n/a';
    const leak = datasetManager.verifyNoLeakage();
    const totalDs =
      datasetManager.rawPretrainingRecords.length +
      datasetManager.labeledRecords.train.length +
      datasetManager.labeledRecords.validation.length +
      datasetManager.labeledRecords.test.length +
      datasetManager.labeledRecords.ood.length;
    el('pill-dataset').textContent = `Dataset: ${totalDs.toLocaleString()} recs (${leak.passed ? 'leak-free' : 'LEAK!'})`;
    el('pill-dataset').className = `pill ${totalDs === 0 ? '' : leak.passed ? 'ok' : 'err'}`;
  }

  function renderArchitecture() {
    const bd = model.getSubsystemBreakdown();
    const rows = [
      ['1. Persian-first Bilingual Tokenizer', `vocab=${bd.tokenizer.vocabSize}/${bd.tokenizer.vocabCapacity}, merges=${bd.tokenizer.merges}`, 'Subword + ZWNJ + NFC'],
      ['2. Transformer Language Encoder', `${bd.encoder.toLocaleString()} params`, `${model.nLayers}L · d=${model.dModel} · h=${model.nHeads} + MLM head`],
      ['3. Independent Causal Decoder', `${bd.causalDecoder.toLocaleString()} params`, `${Math.max(1, Math.floor(model.nLayers / 2))}L causal MHA · weight-tied LM`],
      ['4. Semantic Representation Engine', `${bd.semanticEngine.toLocaleString()} params`, 'Pooled L2 emb + 12 categories'],
      ['5. Relation Extraction Heads', `${bd.relationHead.toLocaleString()} params`, '9-relation multi-label BCE'],
      ['6. Multi-Task Reasoning Heads', `${bd.reasoningHead.toLocaleString()} params`, `${model.reasoningMaxSteps}-step recurrent state + QA proj`],
      ['7. Uncertainty Estimation Head', `${bd.uncertaintyHead.toLocaleString()} params`, 'Temp scaling + entropy + epistemic score'],
      ['8. Context & Neural Memory', `${bd.neuralMemory.toLocaleString()} params`, `${model.memSlots} associative slots`],
      ['9. Experience Learning Adapter', `${bd.experienceAdapter.toLocaleString()} params`, `rank=${model.adapterRank} · active=${model.experienceAdapter.enabled}`],
      ['10. Continual Learning Controller', `${model.continual.totalCount()} verified exp`, `EWC λ=${model.continual.ewcLambda} · snapshots=${model.continual.snapshots.length}`],
    ];
    const tbody = el('arch-tbody');
    tbody.innerHTML = '';
    rows.forEach(([name, count, desc]) => {
      const tr = document.createElement('tr');
      [name, count, desc].forEach((cell) => {
        const td = document.createElement('td');
        td.textContent = cell;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    el('arch-total').textContent = `Total Parameters: ${bd.totalParameters.toLocaleString()}`;
    renderHeaderPills();
  }

  async function renderCheckpoints() {
    const list = await listCheckpoints();
    const tbody = el('ckpt-tbody');
    tbody.innerHTML = '';
    if (list.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 6;
      td.textContent = 'No checkpoints saved in IndexedDB (ycca-neural-db) yet.';
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    list.forEach((rec) => {
      const m = rec.metadata || {};
      const tr = document.createElement('tr');
      [
        m.name || m.id,
        m.preset || 'small',
        String(m.epochs ?? 0),
        m.valLoss !== null && m.valLoss !== undefined ? String(m.valLoss) : '—',
        m.savedAt ? new Date(m.savedAt).toLocaleString() : '—',
      ].forEach((val) => {
        const td = document.createElement('td');
        td.textContent = val;
        tr.appendChild(td);
      });
      const actTd = document.createElement('td');
      const loadBtn = document.createElement('button');
      loadBtn.className = 'btn';
      loadBtn.textContent = 'Load';
      loadBtn.onclick = () => {
        model = NLCHybridModel.fromSerialized(rec.modelState);
        model.backendUsed = caps.preferredBackend;
        datasetManager.tokenizer = model.tokenizer;
        trainer = new HybridTrainingEngine(model);
        if (rec.trainerState) trainer.restoreCheckpointState(rec.trainerState);
        renderAll();
      };
      const delBtn = document.createElement('button');
      delBtn.className = 'btn danger';
      delBtn.textContent = 'Delete';
      delBtn.style.marginLeft = '6px';
      delBtn.onclick = async () => {
        await deleteCheckpoint(m.id);
        await renderCheckpoints();
      };
      actTd.append(loadBtn, delBtn);
      tr.appendChild(actTd);
      tbody.appendChild(tr);
    });
  }

  function renderDatasetSummary(report = datasetManager.lastReport) {
    if (!report) {
      el('dataset-summary').textContent = 'No dataset loaded yet. Import JSON/JSONL/CSV/TXT or load a built-in pack.';
      return;
    }
    el('dataset-summary').textContent = JSON.stringify(report, null, 2);
    renderHeaderPills();
  }

  function renderLossChart() {
    const svg = el('loss-svg');
    const hist = trainer.history;
    svg.innerHTML = '';
    if (!hist.length) return;
    const w = 680;
    const h = 190;
    const pad = 26;
    const vals = hist.flatMap((x) => [x.trainLoss, x.valLoss].filter((v) => typeof v === 'number'));
    const maxV = Math.max(0.1, ...vals);
    const minV = Math.min(0, ...vals);

    const toPt = (idx, v) => {
      const x = pad + (hist.length === 1 ? (w - 2 * pad) / 2 : (idx / (hist.length - 1)) * (w - 2 * pad));
      const y = h - pad - ((v - minV) / Math.max(1e-6, maxV - minV)) * (h - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    };

    const mkLine = (pts, color) => {
      const p = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
      p.setAttribute('fill', 'none');
      p.setAttribute('stroke', color);
      p.setAttribute('stroke-width', '2.4');
      p.setAttribute('points', pts.join(' '));
      return p;
    };

    const trPts = hist.map((e, i) => toPt(i, e.trainLoss));
    svg.appendChild(mkLine(trPts, '#06b6d4'));

    const valPts = hist
      .map((e, i) => (typeof e.valLoss === 'number' ? toPt(i, e.valLoss) : null))
      .filter(Boolean);
    if (valPts.length) svg.appendChild(mkLine(valPts, '#22c55e'));
  }

  function renderTrainLog() {
    const tbody = el('train-log-tbody');
    tbody.innerHTML = '';
    trainer.history.slice(-12).forEach((entry) => {
      const tr = document.createElement('tr');
      [
        String(entry.epoch),
        String(entry.optimizerStep),
        String(entry.trainLoss),
        entry.valLoss !== null ? String(entry.valLoss) : '—',
        String(entry.lr),
        entry.usedMB !== null ? `${entry.usedMB} MB` : '—',
        `${entry.elapsedMs} ms`,
      ].forEach((c) => {
        const td = document.createElement('td');
        td.textContent = c;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    renderLossChart();
    renderHeaderPills();
  }

  function renderContinualState() {
    el('continual-summary').textContent = JSON.stringify(
      {
        acceptedReplayRecords: model.continual.totalCount(),
        byTask: model.continual.taskDistribution(),
        rejectedCount: model.continual.rejectedLog.length,
        recentRejections: model.continual.rejectedLog.slice(-5),
        snapshots: model.continual.snapshots.map((s) => ({ index: s.index, tag: s.tag, metrics: s.metrics })),
        forgettingHistory: model.continual.history.slice(-5),
      },
      null,
      2
    );
  }

  function renderAll() {
    renderArchitecture();
    renderDatasetSummary();
    renderTrainLog();
    renderContinualState();
    void renderCheckpoints();
  }

  // Architecture actions
  el('btn-init-model').addEventListener('click', () => {
    const preset = presetSelect.value;
    model = new NLCHybridModel(preset);
    model.backendUsed = caps.preferredBackend;
    datasetManager.tokenizer = model.tokenizer;
    trainer = new HybridTrainingEngine(model);
    renderAll();
  });

  el('btn-save-ckpt').addEventListener('click', async () => {
    const name = el('ckpt-name').value.trim() || `NLC-${model.preset}-ep${model.epochsTrained}`;
    model.checkpointName = name;
    const id = `ckpt_${Date.now()}`;
    await saveCheckpoint({
      metadata: {
        id,
        name,
        preset: model.preset,
        params: model.parameterCount(),
        epochs: model.epochsTrained,
        valLoss: model.lastValLoss,
        savedAt: new Date().toISOString(),
      },
      modelState: model.serializeState(),
      trainerState: trainer.serializeCheckpointState(),
    });
    await renderCheckpoints();
  });

  // Dataset Manager actions
  async function ingestAndStore(rawText, filename, replace = false) {
    const rep = await datasetManager.ingestText(rawText, filename, { replace });
    model.expandVocabulary(
      [...datasetManager.rawPretrainingRecords, ...datasetManager.labeledRecords.train].slice(0, 600).map((r) => r.input),
      128
    );
    await saveDatasetMetadata({
      id: `ds_${Date.now()}`,
      filename,
      report: rep,
      savedAt: new Date().toISOString(),
    });
    renderDatasetSummary(rep);
    renderArchitecture();
  }

  el('ds-file').addEventListener('change', async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    await ingestAndStore(text, file.name, el('ds-replace').checked);
  });

  el('btn-ingest-paste').addEventListener('click', async () => {
    const txt = el('ds-paste').value;
    const fmt = el('ds-paste-format').value;
    await ingestAndStore(txt, `pasted.${fmt}`, el('ds-replace').checked);
  });

  el('btn-load-starter').addEventListener('click', async () => {
    const resp = await fetch('./datasets/nlc-hybrid-starter.jsonl');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    await ingestAndStore(await resp.text(), 'nlc-hybrid-starter.jsonl', true);
  });

  el('btn-load-reason').addEventListener('click', async () => {
    const [tr, va] = await Promise.all([
      fetch('./nlc-reason-core-train.json').then((r) => r.text()),
      fetch('./nlc-reason-core-val.json').then((r) => r.text()),
    ]);
    await ingestAndStore(tr, 'nlc-reason-core-train.json', true);
    await ingestAndStore(va, 'nlc-reason-core-val.json', false);
  });

  el('btn-load-200k-manifest').addEventListener('click', async () => {
    const resp = await fetch('./datasets/nlc_200k/manifest.v1.json');
    if (!resp.ok) {
      el('dataset-summary').textContent = '200K manifest not reachable (HTTP ' + resp.status + ').';
      return;
    }
    el('dataset-summary').textContent = await resp.text();
  });

  el('btn-resplit').addEventListener('click', () => {
    const leak = datasetManager.resplitStratified({ trainRatio: 0.8, valRatio: 0.1, seed: 202605 });
    renderDatasetSummary({
      ...(datasetManager.lastReport || {}),
      resplittedSplits: {
        train: datasetManager.labeledRecords.train.length,
        validation: datasetManager.labeledRecords.validation.length,
        test: datasetManager.labeledRecords.test.length,
        ood: datasetManager.labeledRecords.ood.length,
      },
      leakageCheckAfterResplit: leak,
    });
  });

  el('btn-export-manifest').addEventListener('click', async () => {
    const manifest = await datasetManager.buildManifest('YCCA NLC Active Dataset', '5.5.0');
    downloadBlob('nlc-dataset-manifest.v1.json', JSON.stringify(manifest, null, 2), 'application/json');
  });

  // Training Engine actions
  function syncTrainerButtons() {
    const running = trainer.status === 'running';
    const paused = trainer.status === 'paused';
    el('btn-train-start').disabled = running;
    el('btn-train-pause').disabled = !running;
    el('btn-train-resume').disabled = !paused;
    el('btn-train-stop').disabled = !(running || paused);
    el('train-status').textContent = `Status: ${trainer.status} | Epoch ${trainer.currentEpoch}/${trainer.epochs} | Opt Steps: ${trainer.optimizerSteps}`;
  }

  async function runTrainingLoop(resume) {
    const objective = objSelect.value;
    const trainRecs = datasetManager.getTrainingRecords(objective);
    const valRecs = datasetManager.labeledRecords.validation;
    if (trainRecs.length === 0) {
      el('train-status').textContent = 'Error: Load a dataset with training records first (zero silent fallback).';
      return;
    }
    if (!resume) {
      trainer = new HybridTrainingEngine(model, {
        objective,
        epochs: Number(el('cfg-epochs').value) || 3,
        batchSize: Number(el('cfg-batch').value) || 8,
        gradAccumSteps: Number(el('cfg-accum').value) || 2,
        learningRate: Number(el('cfg-lr').value) || 0.001,
        maxGradNorm: Number(el('cfg-clip').value) || 1.0,
        earlyStoppingPatience: Number(el('cfg-patience').value) || 3,
        useEwc: el('cfg-ewc').checked,
        seed: Number(el('cfg-seed').value) || 202605,
      });
    }
    el('train-status').textContent = 'Status: running...';
    syncTrainerButtons();
    const res = await trainer.train(trainRecs, valRecs, {
      yieldMs: 4,
      onBatch: (b) => {
        el('train-status').textContent = `Running epoch ${b.epoch} (${b.batchEnd}/${b.total}) | batchLoss=${b.batchLoss?.toFixed(4) ?? '—'} | lr=${b.lr.toFixed(6)}`;
        syncTrainerButtons();
      },
      onEpoch: () => renderTrainLog(),
    });
    renderTrainLog();
    renderArchitecture();
    syncTrainerButtons();
    if (res.status === 'completed') {
      el('train-status').textContent = `Completed ${res.epochsCompleted} epochs | Best valLoss: ${res.bestValLoss ?? 'n/a'}`;
    }
  }

  el('btn-train-start').addEventListener('click', () => void runTrainingLoop(false));
  el('btn-train-resume').addEventListener('click', () => void runTrainingLoop(true));
  el('btn-train-pause').addEventListener('click', () => {
    trainer.pause();
    syncTrainerButtons();
  });
  el('btn-train-stop').addEventListener('click', () => {
    trainer.stop();
    syncTrainerButtons();
  });

  // Inference & Causal Generation
  el('btn-infer').addEventListener('click', () => {
    const text = el('infer-input').value.trim();
    if (!text) return;
    const out = model.infer(text, false, {
      generate: el('infer-gen-toggle').checked,
      maxNewTokens: Number(el('infer-gen-len').value) || 16,
    });
    el('infer-output').textContent = JSON.stringify(
      {
        language: out.language,
        category: out.category,
        relations: out.relations,
        reasoning: out.reasoning,
        uncertainty: out.uncertainty,
        nextTokensFromCausalDecoder: out.next,
        generatedCompletion: out.generatedCompletion,
        backend: out.backend,
        adapterActive: out.adapterActive,
        ms: out.ms,
      },
      null,
      2
    );
  });

  // Continual Learning actions
  el('btn-exp-add').addEventListener('click', () => {
    const res = model.continual.addExperience({
      source: el('exp-source').value.trim(),
      task: el('exp-task').value,
      input: el('exp-input').value.trim(),
      category: el('exp-category').value.trim() || 'general_concept',
      evidence: el('exp-evidence').value.trim(),
      outcome: el('exp-outcome').value.trim(),
      confidence: Number(el('exp-conf').value) || 0.9,
      evaluationStatus: el('exp-status').value,
      splitOrigin: el('exp-split').value,
    });
    el('exp-action-msg').textContent = res.accepted
      ? `Accepted verified experience (${res.record.id}).`
      : `Rejected: ${res.reason}`;
    renderContinualState();
  });

  el('btn-ewc-consolidate').addEventListener('click', () => {
    const anchors = datasetManager.labeledRecords.train.slice(0, 12);
    if (!anchors.length) {
      el('exp-action-msg').textContent = 'Load training records first to compute diagonal Fisher information.';
      return;
    }
    const eng = new HybridTrainingEngine(model, { objective: 'multitask' });
    const stat = model.continual.consolidateFisher(model, anchors, (rec) => {
      model.zeroGrad();
      const t = new AutogradTape();
      const loss = eng.computeRecordLoss(t, rec, 'multitask');
      if (loss) t.backward(loss);
    });
    el('exp-action-msg').textContent = `Consolidated EWC Fisher over ${stat.anchorRecords} anchor records (mean Fisher=${stat.meanFisher}).`;
    renderContinualState();
  });

  el('btn-save-snap').addEventListener('click', () => {
    const valMetrics = trainer.evaluateSplit(datasetManager.labeledRecords.validation, 30);
    const idx = model.continual.saveSnapshot(model, `snap_ep${model.epochsTrained}`, {
      valInvLoss: valMetrics.valLoss ? Number((1 / Math.max(0.05, valMetrics.valLoss)).toFixed(4)) : 1.0,
    });
    el('exp-action-msg').textContent = `Saved continual snapshot #${idx}.`;
    renderContinualState();
  });

  el('btn-rollback').addEventListener('click', () => {
    try {
      const r = model.continual.rollback(model, -1);
      el('exp-action-msg').textContent = `Rolled back to snapshot "${r.rolledBackTo}" (#${r.index}).`;
      renderAll();
    } catch (err) {
      el('exp-action-msg').textContent = err.message;
    }
  });

  // Benchmark Lab & Export actions
  el('btn-run-bench').addEventListener('click', async () => {
    const preset = benchPresetSelect.value;
    const seeds = el('bench-seeds')
      .value.split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n));
    const epochs = Number(el('bench-epochs').value) || 1;
    el('bench-status').textContent = 'Running multi-seed benchmark...';
    try {
      const report = await runHybridBenchmarkSuite({
        datasetManager,
        preset,
        seeds: seeds.length ? seeds : [101, 202, 303],
        epochs,
        onProgress: (msg) => (el('bench-status').textContent = msg),
      });
      lastBenchmarkReport = report;
      await saveReport({ id: `bench_${Date.now()}`, ...report });
      el('bench-output').textContent = formatBenchmarkMarkdown(report);
      el('bench-status').textContent = `Benchmark finished (${report.seeds.length} seeds).`;
    } catch (err) {
      el('bench-status').textContent = `Error: ${err.message}`;
    }
  });

  el('btn-dl-bench-md').addEventListener('click', () => {
    if (!lastBenchmarkReport) return;
    downloadBlob('nlc-hybrid-benchmark-report.md', formatBenchmarkMarkdown(lastBenchmarkReport), 'text/markdown');
  });

  el('btn-dl-bench-json').addEventListener('click', () => {
    if (!lastBenchmarkReport) return;
    downloadBlob('nlc-hybrid-benchmark-report.json', JSON.stringify(lastBenchmarkReport, null, 2), 'application/json');
  });

  el('btn-export-onnx').addEventListener('click', async () => {
    const check = await verifyOnnxNumericalConsistency(model, el('infer-input').value || 'پرنده در آسمان پرواز می‌کند');
    el('export-status').textContent = JSON.stringify(
      {
        onnxValidation: check.validation,
        backendUsed: check.backendUsed,
        maxAbsDiff: check.maxAbsDiff,
        numericallyConsistent: check.numericallyConsistent,
      },
      null,
      2
    );
    downloadBlob(`ycca-nlc-${model.preset}.onnx`, check.onnxBytes, 'application/octet-stream');
  });

  el('btn-verify-onnx').addEventListener('click', async () => {
    const check = await verifyOnnxNumericalConsistency(model, 'مدل عصبی فارسی بسیار دقیق است');
    const parsed = validateOnnxBinary(check.onnxBytes);
    el('export-status').textContent = JSON.stringify(
      {
        validation: parsed,
        backendUsed: check.backendUsed,
        maxAbsDiff: check.maxAbsDiff,
        numericallyConsistent: check.numericallyConsistent,
      },
      null,
      2
    );
  });

  el('btn-export-ckpt-file').addEventListener('click', () => {
    const payload = {
      schemaVersion: 'ycca-nlc-checkpoint/v2',
      exportedAt: new Date().toISOString(),
      modelState: model.serializeState(),
      trainerState: trainer.serializeCheckpointState(),
    };
    downloadBlob(`ycca-nlc-${model.preset}.ycca-ckpt.json`, JSON.stringify(payload), 'application/json');
  });

  el('btn-run-tests').addEventListener('click', async () => {
    el('test-output').textContent = 'Running automated browser regression suite...';
    const summary = await runNlcTestSuite((step) => {
      el('test-output').textContent += `\n${step.passed ? '[PASS]' : '[FAIL]'} ${step.name} (${step.ms} ms)`;
    });
    el('test-output').textContent =
      `Suite complete: ${summary.passed}/${summary.total} passed\n\n` +
      summary.results
        .map((r) => `${r.passed ? 'PASS' : 'FAIL'} · ${r.name} (${r.ms} ms)${r.error ? '\n  ' + r.error : ''}`)
        .join('\n');
  });

  renderAll();
  syncTrainerButtons();
}
