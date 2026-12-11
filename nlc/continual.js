/**
 * Subsystems 9 & 10: Experience Learning Adapter & Continual Learning Controller.
 *
 * Strict invariants:
 * - Unverified model outputs NEVER enter training/replay as ground-truth labels.
 * - Validation, test, and OOD split records NEVER enter experience replay.
 * - Every experience records source, task, evidence, outcome, confidence, evaluationStatus.
 */

import { SeededRNG, Tensor } from './tensor.js';

const FORBIDDEN_REPLAY_SPLITS = new Set(['validation', 'val', 'test', 'ood']);

export class ExperienceLearningAdapter {
  /** Low-rank gated residual adapter trained for verified continual skill acquisition. */
  constructor(dModel, rank = 16, rng = new SeededRNG(202605)) {
    this.dModel = dModel;
    this.rank = rank;
    this.down = Tensor.randn([dModel, rank], Math.sqrt(2 / dModel), rng, true, 'adapter.down');
    this.up = Tensor.zeros([rank, dModel], true, 'adapter.up');
    this.alpha = new Tensor([1], [0.25], true, 'adapter.alpha');
    this.enabled = true;
  }

  parameters() {
    return [this.down, this.up, this.alpha];
  }

  forward(tape, hidden) {
    if (!this.enabled) return hidden;
    const hLow = tape.gelu(tape.linear(hidden, this.down));
    const delta = tape.linear(hLow, this.up);
    const gate = Math.tanh(this.alpha.data[0]);
    return tape.add(hidden, tape.scale(delta, gate));
  }

  serialize() {
    return {
      dModel: this.dModel,
      rank: this.rank,
      enabled: this.enabled,
      down: Array.from(this.down.data),
      up: Array.from(this.up.data),
      alpha: Array.from(this.alpha.data),
    };
  }

  deserialize(data) {
    if (!data) return;
    this.enabled = data.enabled ?? true;
    if (data.down?.length === this.down.size) this.down.data.set(data.down);
    if (data.up?.length === this.up.size) this.up.data.set(data.up);
    if (data.alpha?.length === 1) this.alpha.data.set(data.alpha);
  }
}

export class ContinualLearningController {
  constructor({ maxCapacity = 20000, ewcLambda = 0.4, forgettingThreshold = 0.05, seed = 202605 } = {}) {
    this.maxCapacity = maxCapacity;
    this.ewcLambda = ewcLambda;
    this.forgettingThreshold = forgettingThreshold;
    this.rng = new SeededRNG(seed);
    this.byTask = new Map();
    this.rejectedLog = [];
    this.fisherList = null;
    this.anchorList = null;
    this.baselineMetrics = null;
    this.snapshots = [];
    this.history = [];
  }

  addExperience(exp) {
    if (!exp || typeof exp !== 'object') {
      this.rejectedLog.push({ id: 'invalid', reason: 'Non-object experience record' });
      return { accepted: false, reason: 'Invalid record' };
    }
    if (exp.evaluationStatus !== 'verified') {
      const reason = `Unverified output rejected (evaluationStatus=${exp.evaluationStatus || 'missing'})`;
      this.rejectedLog.push({ id: exp.id || 'unknown', reason });
      return { accepted: false, reason };
    }
    const splitOrigin = String(exp.splitOrigin || 'production_verified').trim().toLowerCase();
    if (FORBIDDEN_REPLAY_SPLITS.has(splitOrigin)) {
      const reason = `Eval split leakage blocked (splitOrigin=${splitOrigin})`;
      this.rejectedLog.push({ id: exp.id || 'unknown', reason });
      return { accepted: false, reason };
    }
    if (!exp.source || !exp.task || !exp.evidence || exp.outcome === undefined) {
      const reason = 'Missing required provenance (source, task, evidence, outcome)';
      this.rejectedLog.push({ id: exp.id || 'unknown', reason });
      return { accepted: false, reason };
    }

    const record = {
      id: exp.id || `exp_${Date.now()}_${this.rng.int(9999)}`,
      source: String(exp.source),
      task: String(exp.task),
      input: String(exp.input || exp.inputText || ''),
      target: exp.target ?? exp.outcome,
      category: exp.category || 'general_concept',
      relations: exp.relations || [],
      reasoningLabel: exp.reasoningLabel,
      confidenceTarget: exp.confidenceTarget,
      evidence: String(exp.evidence),
      outcome: String(exp.outcome),
      confidence: Number(exp.confidence ?? 1.0),
      evaluationStatus: 'verified',
      splitOrigin,
      createdAt: exp.createdAt || new Date().toISOString(),
    };

    const bucket = this.byTask.get(record.task) || [];
    bucket.push(record);
    this.byTask.set(record.task, bucket);

    while (this.totalCount() > this.maxCapacity) {
      let largestTask = null;
      let maxLen = 0;
      for (const [t, arr] of this.byTask.entries()) {
        if (arr.length > maxLen) {
          maxLen = arr.length;
          largestTask = t;
        }
      }
      if (!largestTask) break;
      this.byTask.get(largestTask).shift();
    }

    return { accepted: true, record };
  }

  totalCount() {
    let total = 0;
    for (const arr of this.byTask.values()) total += arr.length;
    return total;
  }

  taskDistribution() {
    const out = {};
    for (const [k, v] of this.byTask.entries()) out[k] = v.length;
    return out;
  }

  sampleTaskBalanced(batchSize) {
    const nonEmpty = Array.from(this.byTask.entries())
      .filter(([, arr]) => arr.length > 0)
      .map(([t]) => t)
      .sort();
    if (nonEmpty.length === 0 || batchSize <= 0) return [];
    const samples = [];
    const perTask = Math.max(1, Math.floor(batchSize / nonEmpty.length));
    for (const task of nonEmpty) {
      const bucket = this.byTask.get(task);
      for (let i = 0; i < perTask && samples.length < batchSize; i++) {
        samples.push(bucket[this.rng.int(bucket.length)]);
      }
    }
    while (samples.length < batchSize) {
      const task = nonEmpty[this.rng.int(nonEmpty.length)];
      const bucket = this.byTask.get(task);
      samples.push(bucket[this.rng.int(bucket.length)]);
    }
    this.rng.shuffle(samples);
    return samples.slice(0, batchSize);
  }

  consolidateFisher(model, anchorRecords, computeLossFn) {
    const params = model.parameters();
    const fisher = params.map((p) => new Float32Array(p.size));
    const count = Math.max(1, anchorRecords.length);
    for (const rec of anchorRecords) {
      computeLossFn(rec);
      for (let i = 0; i < params.length; i++) {
        const g = params[i].grad;
        if (!g) continue;
        const f = fisher[i];
        for (let j = 0; j < g.length; j++) f[j] += (g[j] * g[j]) / count;
      }
    }
    this.fisherList = fisher;
    this.anchorList = params.map((p) => new Float32Array(p.data));
    return {
      consolidatedParams: params.length,
      anchorRecords: anchorRecords.length,
      meanFisher: Number(
        (
          fisher.reduce((s, f) => s + f.reduce((a, b) => a + b, 0), 0) /
          Math.max(1, fisher.reduce((s, f) => s + f.length, 0))
        ).toExponential(3)
      ),
    };
  }

  saveSnapshot(model, tag, metrics) {
    if (!this.baselineMetrics && metrics && Object.keys(metrics).length > 0) {
      this.baselineMetrics = { ...metrics };
    }
    const snap = {
      index: this.snapshots.length,
      tag,
      metrics: { ...metrics },
      state: model.serializeState({ compactWeights: false }),
      timestamp: new Date().toISOString(),
    };
    this.snapshots.push(snap);
    return snap.index;
  }

  compareSnapshots(idxA, idxB) {
    const a = this.snapshots[idxA];
    const b = this.snapshots[idxB];
    if (!a || !b) throw new Error('Invalid snapshot indices for comparison.');
    const diffs = {};
    const keys = new Set([...Object.keys(a.metrics), ...Object.keys(b.metrics)]);
    for (const k of keys) {
      if (typeof a.metrics[k] === 'number' && typeof b.metrics[k] === 'number') {
        diffs[k] = Number((b.metrics[k] - a.metrics[k]).toFixed(6));
      }
    }
    return { a: { tag: a.tag, metrics: a.metrics }, b: { tag: b.tag, metrics: b.metrics }, deltas: diffs };
  }

  rollback(model, snapshotIndex = -1) {
    if (this.snapshots.length === 0) throw new Error('No snapshots saved for rollback.');
    const idx = snapshotIndex < 0 ? this.snapshots.length + snapshotIndex : snapshotIndex;
    const snap = this.snapshots[idx];
    if (!snap) throw new Error(`Snapshot ${snapshotIndex} not found.`);
    const savedBaseline = this.baselineMetrics ? { ...this.baselineMetrics } : { ...snap.metrics };
    model.deserializeState(snap.state);
    this.baselineMetrics = savedBaseline;
    return { rolledBackTo: snap.tag, index: snap.index, metrics: snap.metrics };
  }

  checkForgetting(currentMetrics) {
    if (!this.baselineMetrics) {
      this.baselineMetrics = { ...currentMetrics };
      return { forgettingDetected: false, regressedTasks: [], maxDrop: 0, deltas: {} };
    }
    const deltas = {};
    const regressedTasks = [];
    let maxDrop = 0;
    for (const [task, base] of Object.entries(this.baselineMetrics)) {
      if (typeof currentMetrics[task] !== 'number') continue;
      const d = currentMetrics[task] - base;
      deltas[task] = Number(d.toFixed(6));
      if (d < maxDrop) maxDrop = d;
      if (d < -this.forgettingThreshold) regressedTasks.push(task);
    }
    const report = {
      forgettingDetected: regressedTasks.length > 0,
      regressedTasks,
      maxDrop: Number(maxDrop.toFixed(6)),
      deltas,
    };
    this.history.push({ timestamp: new Date().toISOString(), ...report });
    return report;
  }

  serialize() {
    return {
      ewcLambda: this.ewcLambda,
      forgettingThreshold: this.forgettingThreshold,
      baselineMetrics: this.baselineMetrics,
      rejectedCount: this.rejectedLog.length,
      experiencesByTask: Object.fromEntries(this.byTask.entries()),
      hasFisher: Boolean(this.fisherList),
      history: this.history.slice(-30),
    };
  }

  deserialize(data) {
    if (!data) return;
    this.ewcLambda = data.ewcLambda ?? this.ewcLambda;
    this.forgettingThreshold = data.forgettingThreshold ?? this.forgettingThreshold;
    this.baselineMetrics = data.baselineMetrics ?? null;
    this.history = Array.isArray(data.history) ? data.history.slice() : [];
    this.byTask = new Map();
    if (data.experiencesByTask) {
      for (const [k, arr] of Object.entries(data.experiencesByTask)) {
        for (const rec of arr) this.addExperience(rec);
      }
    }
  }
}
