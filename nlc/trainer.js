/**
 * YCCA NLC Hybrid-Plus Browser & Node Training Engine.
 *
 * Supports:
 * - Objectives: multitask, clm, mlm, contrastive, relation, reasoning, qa, uncertainty, continual
 * - Mini-batching & gradient accumulation
 * - Cosine LR scheduling with linear warmup
 * - Gradient clipping
 * - Validation-based early stopping
 * - Pause / Resume / Stop with full AdamW optimizer, scheduler, RNG, and epoch cursor state
 * - Memory usage telemetry
 */

import { CATEGORIES, REASONING_CLASSES, RELATIONS, SPECIAL_IDS } from './constants.js';
import { AdamWOptimizer, AutogradTape, SeededRNG, Tensor } from './tensor.js';

const CAT_INDEX = Object.fromEntries(CATEGORIES.map((c, i) => [c, i]));
const REL_INDEX = Object.fromEntries(RELATIONS.map((r, i) => [r, i]));
const RSN_INDEX = Object.fromEntries(REASONING_CLASSES.map((r, i) => [r, i]));

export function getMemoryTelemetry() {
  if (typeof performance !== 'undefined' && performance.memory) {
    return {
      usedMB: Number((performance.memory.usedJSHeapSize / (1024 * 1024)).toFixed(2)),
      totalMB: Number((performance.memory.totalJSHeapSize / (1024 * 1024)).toFixed(2)),
      limitMB: Number((performance.memory.jsHeapSizeLimit / (1024 * 1024)).toFixed(2)),
    };
  }
  if (typeof process !== 'undefined' && process.memoryUsage) {
    const m = process.memoryUsage();
    return {
      usedMB: Number((m.heapUsed / (1024 * 1024)).toFixed(2)),
      totalMB: Number((m.heapTotal / (1024 * 1024)).toFixed(2)),
      rssMB: Number((m.rss / (1024 * 1024)).toFixed(2)),
    };
  }
  return { usedMB: null, totalMB: null };
}

export class HybridTrainingEngine {
  constructor(model, options = {}) {
    this.model = model;
    this.objective = options.objective || 'multitask';
    this.epochs = options.epochs ?? 5;
    this.batchSize = options.batchSize ?? 8;
    this.gradAccumSteps = options.gradAccumSteps ?? 2;
    this.learningRate = options.learningRate ?? 8e-4;
    this.weightDecay = options.weightDecay ?? 0.01;
    this.warmupSteps = options.warmupSteps ?? 12;
    this.maxGradNorm = options.maxGradNorm ?? 1.0;
    this.earlyStoppingPatience = options.earlyStoppingPatience ?? 3;
    this.useEwc = options.useEwc ?? true;
    this.seed = options.seed ?? 202605;

    this.optimizer = new AdamWOptimizer(this.model.parameters(), {
      lr: this.learningRate,
      weightDecay: this.weightDecay,
    });
    this.rng = new SeededRNG(this.seed);
    this.status = 'idle'; // idle | running | paused | completed | stopped
    this.currentEpoch = 0;
    this.currentBatchOffset = 0;
    this.optimizerSteps = 0;
    this.bestValLoss = Infinity;
    this.bestModelState = null;
    this.noImproveEpochs = 0;
    this.history = [];
    this.logs = [];
    this._shuffledOrder = [];
  }

  _computeScheduledLR(totalOptSteps) {
    const step = this.optimizerSteps;
    const warmup = Math.min(this.warmupSteps, Math.max(1, Math.floor(totalOptSteps * 0.2)));
    if (step < warmup) {
      return this.learningRate * ((step + 1) / warmup);
    }
    const progress = Math.min(1, (step - warmup) / Math.max(1, totalOptSteps - warmup));
    return this.learningRate * Math.max(0.05, 0.5 * (1 + Math.cos(Math.PI * progress)));
  }

  computeRecordLoss(tape, record, objective, peerRecord = null) {
    const ids = this.model.tokenizer.encode(record.input || '', {
      addBos: true,
      addEos: true,
      addLangTag: true,
      maxLen: this.model.maxSeqLen,
    });
    if (ids.length < 3) return null;

    const losses = [];
    const needDecoder = objective === 'clm' || objective === 'multitask';
    const out = this.model.forwardSingle(tape, ids, { useAdapter: true, runDecoder: needDecoder });

    if (objective === 'clm' || objective === 'multitask') {
      const seqLen = out.clmLogits.shape[0];
      const targets = new Array(seqLen);
      for (let t = 0; t < seqLen - 1; t++) targets[t] = ids[t + 1];
      targets[seqLen - 1] = SPECIAL_IDS.PAD;
      const clmLoss = tape.sequenceCrossEntropy(out.clmLogits, targets, SPECIAL_IDS.PAD);
      losses.push(objective === 'clm' ? clmLoss : tape.scale(clmLoss, 0.7));
    }

    if (objective === 'mlm') {
      const maskedIds = ids.slice();
      const mlmTargets = new Array(ids.length).fill(-100);
      for (let t = 2; t < ids.length - 1; t++) {
        if (this.rng.next() < 0.2) {
          mlmTargets[t] = ids[t];
          maskedIds[t] = SPECIAL_IDS.MASK;
        }
      }
      const encH = this.model.encodeSequence(tape, maskedIds, { useAdapter: true });
      const mlmLogits = tape.linear(encH, this.model.mlmHead.W, this.model.mlmHead.b);
      losses.push(tape.sequenceCrossEntropy(mlmLogits, mlmTargets, -100));
    }

    if (objective === 'multitask' || objective === 'contrastive' || objective === 'qa') {
      const catId = CAT_INDEX[record.category] ?? CAT_INDEX.general_concept;
      const { loss: catLoss } = tape.crossEntropyLogits(out.categoryLogits, catId);
      losses.push(tape.scale(catLoss, objective === 'contrastive' ? 0.5 : 0.65));

      if (record.pairText) {
        const pairIds = this.model.tokenizer.encode(record.pairText, {
          addBos: true,
          addEos: true,
          addLangTag: true,
          maxLen: this.model.maxSeqLen,
        });
        const pairOut = this.model.forwardSingle(tape, pairIds, { useAdapter: true, runDecoder: false });
        const targetSim = Number(record.pairSimilarity ?? 0.85);
        losses.push(tape.scale(tape.cosineContrastiveLoss(out.semanticEmbedding, pairOut.semanticEmbedding, targetSim), 0.75));
      } else if (peerRecord) {
        const peerIds = this.model.tokenizer.encode(peerRecord.input || '', {
          addBos: true,
          addEos: true,
          addLangTag: true,
          maxLen: this.model.maxSeqLen,
        });
        const peerOut = this.model.forwardSingle(tape, peerIds, { useAdapter: true, runDecoder: false });
        const same = (peerRecord.category || 'a') === (record.category || 'b') ? 0.85 : -0.4;
        losses.push(tape.scale(tape.cosineContrastiveLoss(out.semanticEmbedding, peerOut.semanticEmbedding, same), 0.35));
      }
    }

    if ((objective === 'multitask' || objective === 'relation') && Array.isArray(record.relations) && record.relations.length > 0) {
      const relTargets = new Float32Array(RELATIONS.length);
      for (const rel of record.relations) {
        const idx = REL_INDEX[rel.relation];
        if (idx !== undefined && rel.label !== false) relTargets[idx] = 1;
      }
      losses.push(tape.scale(tape.bceWithLogits(out.relationLogits, relTargets), 0.6));
    }

    if ((objective === 'multitask' || objective === 'reasoning') && record.reasoningLabel in RSN_INDEX) {
      const rsnId = RSN_INDEX[record.reasoningLabel];
      const { loss: rsnLoss } = tape.crossEntropyLogits(out.reasoningLogits, rsnId);
      losses.push(tape.scale(rsnLoss, 0.85));
    }

    if ((objective === 'multitask' || objective === 'uncertainty') && typeof record.confidenceTarget === 'number') {
      const { loss: uncLoss } = tape.mseScalar(out.confidenceLogit, record.confidenceTarget);
      losses.push(tape.scale(uncLoss, 0.5));
    }

    if (objective === 'continual') {
      const catId = CAT_INDEX[record.category] ?? CAT_INDEX.general_concept;
      const { loss: catLoss } = tape.crossEntropyLogits(out.categoryLogits, catId);
      losses.push(catLoss);
      if (record.reasoningLabel in RSN_INDEX) {
        const { loss: rsnLoss } = tape.crossEntropyLogits(out.reasoningLogits, RSN_INDEX[record.reasoningLabel]);
        losses.push(rsnLoss);
      }
    }

    if (losses.length === 0) return null;
    return tape.addLosses(losses);
  }

  evaluateSplit(records, maxSamples = 64) {
    if (!records || records.length === 0) return { valLoss: null, count: 0 };
    const subset = records.slice(0, maxSamples);
    const tape = new AutogradTape();
    tape.evalMode = true;
    let total = 0;
    let count = 0;
    for (const rec of subset) {
      const loss = this.computeRecordLoss(tape, rec, this.objective);
      if (loss) {
        total += loss.data[0];
        count++;
      }
    }
    return { valLoss: count > 0 ? total / count : null, count };
  }

  pause() {
    if (this.status === 'running') {
      this.status = 'paused';
      this.logs.push(`Paused at epoch ${this.currentEpoch + 1}, offset ${this.currentBatchOffset}`);
    }
  }

  stop() {
    if (this.status === 'running' || this.status === 'paused') {
      this.status = 'stopped';
      this.logs.push(`Stopped at epoch ${this.currentEpoch + 1}`);
    }
  }

  serializeCheckpointState() {
    return {
      objective: this.objective,
      epochs: this.epochs,
      batchSize: this.batchSize,
      gradAccumSteps: this.gradAccumSteps,
      learningRate: this.learningRate,
      currentEpoch: this.currentEpoch,
      currentBatchOffset: this.currentBatchOffset,
      optimizerSteps: this.optimizerSteps,
      bestValLoss: this.bestValLoss,
      noImproveEpochs: this.noImproveEpochs,
      history: this.history.slice(),
      optimizer: this.optimizer.serialize(),
      rng: this.rng.serialize(),
      shuffledOrder: this._shuffledOrder.slice(),
    };
  }

  restoreCheckpointState(state) {
    if (!state) return;
    this.objective = state.objective ?? this.objective;
    this.epochs = state.epochs ?? this.epochs;
    this.batchSize = state.batchSize ?? this.batchSize;
    this.gradAccumSteps = state.gradAccumSteps ?? this.gradAccumSteps;
    this.learningRate = state.learningRate ?? this.learningRate;
    this.currentEpoch = state.currentEpoch ?? 0;
    this.currentBatchOffset = state.currentBatchOffset ?? 0;
    this.optimizerSteps = state.optimizerSteps ?? 0;
    this.bestValLoss = state.bestValLoss ?? Infinity;
    this.noImproveEpochs = state.noImproveEpochs ?? 0;
    this.history = Array.isArray(state.history) ? state.history.slice() : [];
    this._shuffledOrder = Array.isArray(state.shuffledOrder) ? state.shuffledOrder.slice() : [];
    if (state.optimizer) this.optimizer.deserialize(state.optimizer);
    if (state.rng) this.rng = SeededRNG.deserialize(state.rng);
    this.status = 'paused';
  }

  async train(trainRecords, valRecords = [], { onEpoch, onBatch, yieldMs = 0 } = {}) {
    if (!trainRecords || trainRecords.length === 0) {
      throw new Error('Cannot train on 0 training records.');
    }
    this.status = 'running';
    const stepsPerEpoch = Math.max(1, Math.ceil(trainRecords.length / this.batchSize / this.gradAccumSteps));
    const totalOptSteps = stepsPerEpoch * this.epochs;

    for (let ep = this.currentEpoch; ep < this.epochs; ep++) {
      if (this.status !== 'running') break;
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

      if (this.currentBatchOffset === 0 || this._shuffledOrder.length !== trainRecords.length) {
        this._shuffledOrder = trainRecords.map((_, idx) => idx);
        this.rng.shuffle(this._shuffledOrder);
      }

      let epLossSum = 0;
      let epLossCount = 0;
      let accumCount = 0;
      this.model.zeroGrad();

      for (let off = this.currentBatchOffset; off < this._shuffledOrder.length; off += this.batchSize) {
        if (this.status !== 'running') {
          this.currentEpoch = ep;
          this.currentBatchOffset = off;
          return { status: this.status, history: this.history, bestValLoss: this.bestValLoss };
        }

        const end = Math.min(off + this.batchSize, this._shuffledOrder.length);
        const tape = new AutogradTape();
        let batchLossSum = 0;
        let validInBatch = 0;

        for (let b = off; b < end; b++) {
          const rec = trainRecords[this._shuffledOrder[b]];
          const peer = trainRecords[this._shuffledOrder[(b + 1) % this._shuffledOrder.length]];
          const loss = this.computeRecordLoss(tape, rec, this.objective, peer);
          if (!loss) continue;
          const scaled = tape.scale(loss, 1 / Math.max(1, (end - off) * this.gradAccumSteps));
          tape.backward(scaled);
          batchLossSum += loss.data[0];
          validInBatch++;
        }

        if (validInBatch > 0) {
          epLossSum += batchLossSum;
          epLossCount += validInBatch;
        }
        accumCount++;

        const isEpochEnd = end >= this._shuffledOrder.length;
        if (accumCount >= this.gradAccumSteps || isEpochEnd) {
          this.model.clipGrad(this.maxGradNorm);
          const lr = this._computeScheduledLR(totalOptSteps);
          const fisher = this.useEwc ? this.model.continual.fisherList : null;
          const anchor = this.useEwc ? this.model.continual.anchorList : null;
          this.optimizer.step(lr, fisher, anchor, this.model.continual.ewcLambda);
          this.model.zeroGrad();
          this.optimizerSteps++;
          accumCount = 0;
        }

        this.currentBatchOffset = end;
        if (onBatch) {
          onBatch({
            epoch: ep + 1,
            batchEnd: end,
            total: this._shuffledOrder.length,
            batchLoss: validInBatch > 0 ? batchLossSum / validInBatch : null,
            lr: this._computeScheduledLR(totalOptSteps),
          });
        }
        if (yieldMs > 0) {
          await new Promise((r) => setTimeout(r, yieldMs));
        }
      }

      // Epoch finished cleanly
      this.currentBatchOffset = 0;
      this.currentEpoch = ep + 1;
      this.model.epochsTrained++;
      this.model.totalSteps = this.optimizerSteps;

      const trainLoss = epLossCount > 0 ? epLossSum / epLossCount : 0;
      const valEval = this.evaluateSplit(valRecords);
      const valLoss = valEval.valLoss;
      if (valLoss !== null) this.model.lastValLoss = Number(valLoss.toFixed(4));

      const mem = getMemoryTelemetry();
      const entry = {
        epoch: this.model.epochsTrained,
        optimizerStep: this.optimizerSteps,
        trainLoss: Number(trainLoss.toFixed(6)),
        valLoss: valLoss !== null ? Number(valLoss.toFixed(6)) : null,
        lr: Number(this._computeScheduledLR(totalOptSteps).toFixed(8)),
        usedMB: mem.usedMB,
        elapsedMs: Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1)),
      };
      this.history.push(entry);
      if (onEpoch) onEpoch(entry);

      if (valLoss !== null) {
        if (valLoss < this.bestValLoss) {
          this.bestValLoss = valLoss;
          this.bestModelState = this.model.serializeState();
          this.noImproveEpochs = 0;
        } else {
          this.noImproveEpochs++;
          if (this.noImproveEpochs >= this.earlyStoppingPatience) {
            this.logs.push(`Early stopping triggered at epoch ${this.model.epochsTrained}.`);
            break;
          }
        }
      }
    }

    if (this.status === 'running') this.status = 'completed';
    return {
      status: this.status,
      history: this.history,
      bestValLoss: Number.isFinite(this.bestValLoss) ? this.bestValLoss : null,
      epochsCompleted: this.model.epochsTrained,
    };
  }
}
