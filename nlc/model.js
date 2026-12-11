/**
 * YCCA NLC Hybrid-Plus Modular 10-Subsystem Neural Architecture.
 *
 * Subsystems:
 * 1. Persian-first Bilingual Tokenizer (BilingualTokenizer)
 * 2. Transformer-based Language Encoder (bidirectional self-attention + MLM head)
 * 3. Independent Causal Language Decoder (causal attention + tied LM head + autoregressive generate)
 * 4. Semantic Representation Engine (pooled L2-normalized embedding + category logits)
 * 5. Relation Extraction Heads (9-relation multi-label logits)
 * 6. Multi-Task Reasoning Heads (iterative recurrent state refinement + 3-way reasoning + QA projection)
 * 7. Uncertainty Estimation Head (temperature-scaled entropy + epistemic confidence/uncertainty)
 * 8. Context & Neural Memory (associative key-value slots + gated residual fusion)
 * 9. Experience Learning Adapter (low-rank gated adapter for verified continual learning)
 * 10. Continual Learning Controller (replay buffer, EWC, forgetting monitor, snapshots/rollback)
 */

import {
  CATEGORIES,
  NLC_VERSION,
  PRESETS,
  REASONING_CLASSES,
  RELATIONS,
  SPECIAL_IDS,
} from './constants.js';
import { ContinualLearningController, ExperienceLearningAdapter } from './continual.js';
import {
  AutogradTape,
  SeededRNG,
  Tensor,
  clipGradNorm,
  zeroGradParams,
} from './tensor.js';
import { BilingualTokenizer } from './tokenizer.js';

function initLinear(inD, outD, rng, name) {
  const std = Math.sqrt(2 / (inD + outD));
  return {
    W: Tensor.randn([inD, outD], std, rng, true, `${name}.W`),
    b: Tensor.zeros([outD], true, `${name}.b`),
  };
}

function initLayerNorm(D, name) {
  const gamma = new Tensor([D], null, true, `${name}.gamma`);
  gamma.data.fill(1);
  const beta = Tensor.zeros([D], true, `${name}.beta`);
  return { gamma, beta };
}

function makeTransformerBlock(dModel, dFF, rng, prefix) {
  return {
    ln1: initLayerNorm(dModel, `${prefix}.ln1`),
    Wq: initLinear(dModel, dModel, rng, `${prefix}.Wq`),
    Wk: initLinear(dModel, dModel, rng, `${prefix}.Wk`),
    Wv: initLinear(dModel, dModel, rng, `${prefix}.Wv`),
    Wo: initLinear(dModel, dModel, rng, `${prefix}.Wo`),
    ln2: initLayerNorm(dModel, `${prefix}.ln2`),
    ff1: initLinear(dModel, dFF, rng, `${prefix}.ff1`),
    ff2: initLinear(dFF, dModel, rng, `${prefix}.ff2`),
  };
}

function blockParams(b) {
  return [
    b.ln1.gamma, b.ln1.beta,
    b.Wq.W, b.Wq.b, b.Wk.W, b.Wk.b, b.Wv.W, b.Wv.b, b.Wo.W, b.Wo.b,
    b.ln2.gamma, b.ln2.beta,
    b.ff1.W, b.ff1.b, b.ff2.W, b.ff2.b,
  ];
}

function forwardBlock(tape, x, b, nHeads, causal) {
  const n1 = tape.layerNorm(x, b.ln1.gamma, b.ln1.beta);
  const attn = tape.multiHeadAttention(
    n1,
    b.Wq.W, b.Wq.b,
    b.Wk.W, b.Wk.b,
    b.Wv.W, b.Wv.b,
    b.Wo.W, b.Wo.b,
    nHeads,
    causal
  );
  const h1 = tape.add(x, attn);
  const n2 = tape.layerNorm(h1, b.ln2.gamma, b.ln2.beta);
  const ff = tape.linear(tape.gelu(tape.linear(n2, b.ff1.W, b.ff1.b)), b.ff2.W, b.ff2.b);
  return tape.add(h1, ff);
}

export class NLCHybridModel {
  constructor(presetName = 'small', options = {}) {
    const cfg = PRESETS[presetName] || PRESETS.small;
    this.preset = presetName in PRESETS ? presetName : 'small';
    this.dModel = options.dModel ?? cfg.dModel;
    this.nHeads = options.nHeads ?? cfg.nHeads;
    this.nLayers = options.nLayers ?? cfg.nLayers;
    this.dFF = options.dFF ?? cfg.dFF;
    this.vocabCapacity = options.vocabCapacity ?? cfg.vocabCapacity;
    this.maxSeqLen = options.maxSeqLen ?? cfg.maxSeqLen;
    this.memSlots = options.memSlots ?? cfg.memSlots;
    this.reasoningMaxSteps = options.reasoningMaxSteps ?? cfg.reasoningMaxSteps;
    this.adapterRank = options.adapterRank ?? cfg.adapterRank;
    this.seed = options.seed ?? 202605;
    this.rng = new SeededRNG(this.seed);

    // Subsystem 1: Persian-first Bilingual Tokenizer
    this.tokenizer = options.tokenizer || new BilingualTokenizer(this.vocabCapacity);

    // Subsystem 2: Transformer-based Language Encoder
    const embStd = 0.02;
    this.encTokEmb = Tensor.randn([this.vocabCapacity, this.dModel], embStd, this.rng, true, 'enc.tokEmb');
    this.encPosEmb = Tensor.randn([this.maxSeqLen, this.dModel], embStd, this.rng, true, 'enc.posEmb');
    this.encoderBlocks = Array.from({ length: this.nLayers }, (_, i) =>
      makeTransformerBlock(this.dModel, this.dFF, this.rng, `enc.b${i}`)
    );
    this.encoderNorm = initLayerNorm(this.dModel, 'enc.norm');
    this.mlmHead = initLinear(this.dModel, this.vocabCapacity, this.rng, 'enc.mlm');

    // Subsystem 3: Independent Causal Language Decoder (autoregressive generation)
    const decLayers = Math.max(1, Math.floor(this.nLayers / 2));
    this.decTokEmb = Tensor.randn([this.vocabCapacity, this.dModel], embStd, this.rng, true, 'dec.tokEmb');
    this.decPosEmb = Tensor.randn([this.maxSeqLen, this.dModel], embStd, this.rng, true, 'dec.posEmb');
    this.decoderBlocks = Array.from({ length: decLayers }, (_, i) =>
      makeTransformerBlock(this.dModel, this.dFF, this.rng, `dec.b${i}`)
    );
    this.decoderNorm = initLayerNorm(this.dModel, 'dec.norm');
    this.decLmBias = Tensor.zeros([this.vocabCapacity], true, 'dec.lmBias');

    // Subsystem 4: Semantic Representation Engine
    this.semProj = initLinear(this.dModel, this.dModel, this.rng, 'sem.proj');
    this.catHead = initLinear(this.dModel, CATEGORIES.length, this.rng, 'sem.cat');

    // Subsystem 5: Relation Extraction Heads
    this.relHidden = initLinear(this.dModel, Math.max(16, Math.floor(this.dModel / 2)), this.rng, 'rel.h');
    this.relOut = initLinear(Math.max(16, Math.floor(this.dModel / 2)), RELATIONS.length, this.rng, 'rel.out');

    // Subsystem 6: Multi-Task Reasoning Heads
    this.rsnStepProj = initLinear(this.dModel * 2, this.dModel, this.rng, 'rsn.step');
    this.rsnGate = initLinear(this.dModel * 2, this.dModel, this.rng, 'rsn.gate');
    this.rsnOut = initLinear(this.dModel, REASONING_CLASSES.length, this.rng, 'rsn.out');
    this.qaProj = initLinear(this.dModel, this.dModel, this.rng, 'rsn.qa');

    // Subsystem 7: Uncertainty Estimation Head
    this.uncHidden = initLinear(this.dModel + CATEGORIES.length, 32, this.rng, 'unc.h');
    this.uncConf = initLinear(32, 1, this.rng, 'unc.conf');
    this.uncTemp = new Tensor([1], [1.0], true, 'unc.temp');

    // Subsystem 8: Context & Neural Memory
    this.memKeys = Tensor.randn([this.memSlots, this.dModel], 0.02, this.rng, true, 'mem.keys');
    this.memVals = Tensor.randn([this.memSlots, this.dModel], 0.02, this.rng, true, 'mem.vals');
    this.memGate = initLinear(this.dModel * 2, this.dModel, this.rng, 'mem.gate');
    this.memoryEntries = []; // associative human-inspectable working memory

    // Subsystem 9: Experience Learning Adapter
    this.experienceAdapter = new ExperienceLearningAdapter(this.dModel, this.adapterRank, this.rng);

    // Subsystem 10: Continual Learning Controller
    this.continual = new ContinualLearningController({ seed: this.seed });

    // Metadata
    this.checkpointName = `NLC Hybrid-Plus (${this.preset})`;
    this.epochsTrained = 0;
    this.totalSteps = 0;
    this.lastValLoss = null;
    this.backendUsed = 'wasm-typedarray';

    this._params = this._collectParameters();
  }

  _collectParameters() {
    const list = [
      this.encTokEmb,
      this.encPosEmb,
      ...this.encoderBlocks.flatMap(blockParams),
      this.encoderNorm.gamma,
      this.encoderNorm.beta,
      this.mlmHead.W,
      this.mlmHead.b,

      this.decTokEmb,
      this.decPosEmb,
      ...this.decoderBlocks.flatMap(blockParams),
      this.decoderNorm.gamma,
      this.decoderNorm.beta,
      this.decLmBias,

      this.semProj.W,
      this.semProj.b,
      this.catHead.W,
      this.catHead.b,

      this.relHidden.W,
      this.relHidden.b,
      this.relOut.W,
      this.relOut.b,

      this.rsnStepProj.W,
      this.rsnStepProj.b,
      this.rsnGate.W,
      this.rsnGate.b,
      this.rsnOut.W,
      this.rsnOut.b,
      this.qaProj.W,
      this.qaProj.b,

      this.uncHidden.W,
      this.uncHidden.b,
      this.uncConf.W,
      this.uncConf.b,
      this.uncTemp,

      this.memKeys,
      this.memVals,
      this.memGate.W,
      this.memGate.b,

      ...this.experienceAdapter.parameters(),
    ];
    return list;
  }

  parameters() {
    return this._params;
  }

  parameterCount() {
    let n = 0;
    for (const p of this._params) n += p.size;
    return n;
  }

  getSubsystemBreakdown() {
    const sumSizes = (arr) => arr.reduce((s, t) => s + t.size, 0);
    return {
      tokenizer: { vocabSize: this.tokenizer.vocabSize, vocabCapacity: this.vocabCapacity, merges: this.tokenizer.merges.length },
      encoder: sumSizes([this.encTokEmb, this.encPosEmb, ...this.encoderBlocks.flatMap(blockParams), this.encoderNorm.gamma, this.encoderNorm.beta, this.mlmHead.W, this.mlmHead.b]),
      causalDecoder: sumSizes([this.decTokEmb, this.decPosEmb, ...this.decoderBlocks.flatMap(blockParams), this.decoderNorm.gamma, this.decoderNorm.beta, this.decLmBias]),
      semanticEngine: sumSizes([this.semProj.W, this.semProj.b, this.catHead.W, this.catHead.b]),
      relationHead: sumSizes([this.relHidden.W, this.relHidden.b, this.relOut.W, this.relOut.b]),
      reasoningHead: sumSizes([this.rsnStepProj.W, this.rsnStepProj.b, this.rsnGate.W, this.rsnGate.b, this.rsnOut.W, this.rsnOut.b, this.qaProj.W, this.qaProj.b]),
      uncertaintyHead: sumSizes([this.uncHidden.W, this.uncHidden.b, this.uncConf.W, this.uncConf.b, this.uncTemp]),
      neuralMemory: sumSizes([this.memKeys, this.memVals, this.memGate.W, this.memGate.b]),
      experienceAdapter: sumSizes(this.experienceAdapter.parameters()),
      totalParameters: this.parameterCount(),
    };
  }

  _posIds(len) {
    const arr = new Array(len);
    for (let i = 0; i < len; i++) arr[i] = Math.min(i, this.maxSeqLen - 1);
    return arr;
  }

  encodeSequence(tape, ids, { useAdapter = true } = {}) {
    const T = Math.min(ids.length, this.maxSeqLen);
    const sliced = ids.slice(0, T);
    let h = tape.add(
      tape.embedding(this.encTokEmb, sliced),
      tape.embedding(this.encPosEmb, this._posIds(T))
    );
    for (const blk of this.encoderBlocks) {
      h = forwardBlock(tape, h, blk, this.nHeads, false);
    }
    h = tape.layerNorm(h, this.encoderNorm.gamma, this.encoderNorm.beta);
    if (useAdapter) {
      h = this.experienceAdapter.forward(tape, h);
    }
    return h;
  }

  decodeCausal(tape, ids) {
    const T = Math.min(ids.length, this.maxSeqLen);
    const sliced = ids.slice(0, T);
    let h = tape.add(
      tape.embedding(this.decTokEmb, sliced),
      tape.embedding(this.decPosEmb, this._posIds(T))
    );
    for (const blk of this.decoderBlocks) {
      h = forwardBlock(tape, h, blk, this.nHeads, true);
    }
    h = tape.layerNorm(h, this.decoderNorm.gamma, this.decoderNorm.beta);
    // Weight-tied LM projection: logits = h @ decTokEmb^T + decLmBias
    const V = this.vocabCapacity;
    const D = this.dModel;
    const logits = new Tensor([T, V], null, h.requiresGrad || this.decTokEmb.requiresGrad);
    for (let t = 0; t < T; t++) {
      const ho = t * D;
      const lo = t * V;
      for (let v = 0; v < V; v++) {
        let acc = this.decLmBias.data[v];
        const eo = v * D;
        for (let d = 0; d < D; d++) acc += h.data[ho + d] * this.decTokEmb.data[eo + d];
        logits.data[lo + v] = acc;
      }
    }
    if (logits.requiresGrad) {
      tape.record(() => {
        if (!logits.grad) return;
        for (let t = 0; t < T; t++) {
          const ho = t * D;
          const lo = t * V;
          for (let v = 0; v < V; v++) {
            const g = logits.grad[lo + v];
            if (g === 0) continue;
            if (this.decLmBias.requiresGrad && this.decLmBias.grad) this.decLmBias.grad[v] += g;
            if (h.requiresGrad && h.grad) {
              const eo = v * D;
              for (let d = 0; d < D; d++) h.grad[ho + d] += g * this.decTokEmb.data[eo + d];
            }
            if (this.decTokEmb.requiresGrad && this.decTokEmb.grad) {
              const eo = v * D;
              for (let d = 0; d < D; d++) this.decTokEmb.grad[eo + d] += g * h.data[ho + d];
            }
          }
        }
      });
    }
    return { logits, hidden: h };
  }

  retrieveMemory(tape, queryVec) {
    // queryVec: [1, D], memKeys/memVals: [S, D]
    const D = this.dModel;
    const S = Math.min(this.memSlots, 64); // bounded attention over active slots for crisp speed
    const scores = new Float32Array(S);
    let maxS = -Infinity;
    for (let s = 0; s < S; s++) {
      let dot = 0;
      const off = s * D;
      for (let d = 0; d < D; d++) dot += queryVec.data[d] * this.memKeys.data[off + d];
      dot *= 4.0 / Math.sqrt(D);
      scores[s] = dot;
      if (dot > maxS) maxS = dot;
    }
    let sum = 0;
    for (let s = 0; s < S; s++) {
      scores[s] = Math.exp(scores[s] - maxS);
      sum += scores[s];
    }
    const inv = 1 / Math.max(1e-9, sum);
    const retrieved = new Tensor([1, D], null, queryVec.requiresGrad || this.memVals.requiresGrad);
    for (let s = 0; s < S; s++) {
      const w = scores[s] * inv;
      const off = s * D;
      for (let d = 0; d < D; d++) retrieved.data[d] += w * this.memVals.data[off + d];
    }
    if (retrieved.requiresGrad) {
      tape.record(() => {
        if (!retrieved.grad) return;
        for (let s = 0; s < S; s++) {
          const w = scores[s] * inv;
          const off = s * D;
          if (this.memVals.requiresGrad && this.memVals.grad) {
            for (let d = 0; d < D; d++) this.memVals.grad[off + d] += w * retrieved.grad[d];
          }
        }
      });
    }
    const joined = tape.concat([queryVec, retrieved]);
    const gateRaw = tape.linear(joined, this.memGate.W, this.memGate.b);
    const gated = new Tensor([1, D], null, retrieved.requiresGrad || gateRaw.requiresGrad);
    for (let d = 0; d < D; d++) {
      const sig = 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, gateRaw.data[d]))));
      gated.data[d] = queryVec.data[d] + sig * retrieved.data[d];
    }
    if (gated.requiresGrad) {
      tape.record(() => {
        if (!gated.grad) return;
        for (let d = 0; d < D; d++) {
          const sig = 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, gateRaw.data[d]))));
          if (queryVec.requiresGrad && queryVec.grad) queryVec.grad[d] += gated.grad[d];
          if (retrieved.requiresGrad && retrieved.grad) retrieved.grad[d] += gated.grad[d] * sig;
          if (gateRaw.requiresGrad && gateRaw.grad) {
            gateRaw.grad[d] += gated.grad[d] * retrieved.data[d] * sig * (1 - sig);
          }
        }
      });
    }
    return gated;
  }

  forwardReasoning(tape, semVec, memCtx) {
    let state = semVec;
    const D = this.dModel;
    for (let step = 0; step < this.reasoningMaxSteps; step++) {
      const joined = tape.concat([state, memCtx]);
      const cand = tape.gelu(tape.linear(joined, this.rsnStepProj.W, this.rsnStepProj.b));
      const gateRaw = tape.linear(joined, this.rsnGate.W, this.rsnGate.b);
      const nextState = new Tensor([1, D], null, state.requiresGrad || cand.requiresGrad || gateRaw.requiresGrad);
      for (let d = 0; d < D; d++) {
        const g = 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, gateRaw.data[d]))));
        nextState.data[d] = (1 - g) * state.data[d] + g * cand.data[d];
      }
      if (nextState.requiresGrad) {
        const prevState = state;
        tape.record(() => {
          if (!nextState.grad) return;
          for (let d = 0; d < D; d++) {
            const g = 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, gateRaw.data[d]))));
            if (prevState.requiresGrad && prevState.grad) prevState.grad[d] += nextState.grad[d] * (1 - g);
            if (cand.requiresGrad && cand.grad) cand.grad[d] += nextState.grad[d] * g;
            if (gateRaw.requiresGrad && gateRaw.grad) {
              gateRaw.grad[d] += nextState.grad[d] * (cand.data[d] - prevState.data[d]) * g * (1 - g);
            }
          }
        });
      }
      state = nextState;
    }
    const reasoningLogits = tape.linear(state, this.rsnOut.W, this.rsnOut.b);
    const qaEmbedding = tape.l2Normalize(tape.linear(state, this.qaProj.W, this.qaProj.b));
    return { reasoningLogits, qaEmbedding, reasoningState: state };
  }

  forwardSingle(tape, ids, { useAdapter = true, runDecoder = true } = {}) {
    const encHidden = this.encodeSequence(tape, ids, { useAdapter });
    const pooled = tape.meanPool(encHidden);
    const semanticEmbedding = tape.l2Normalize(tape.linear(pooled, this.semProj.W, this.semProj.b));
    const categoryLogits = tape.linear(semanticEmbedding, this.catHead.W, this.catHead.b);

    const memCtx = this.retrieveMemory(tape, semanticEmbedding);
    const relHiddenAct = tape.gelu(tape.linear(memCtx, this.relHidden.W, this.relHidden.b));
    const relationLogits = tape.linear(relHiddenAct, this.relOut.W, this.relOut.b);

    const { reasoningLogits, qaEmbedding } = this.forwardReasoning(tape, semanticEmbedding, memCtx);

    // Uncertainty head
    const temp = Math.max(0.25, Math.min(5.0, this.uncTemp.data[0]));
    const catProbs = new Tensor([1, CATEGORIES.length], null, false);
    let maxL = -Infinity;
    for (let i = 0; i < CATEGORIES.length; i++) {
      const v = categoryLogits.data[i] / temp;
      if (v > maxL) maxL = v;
    }
    let sumP = 0;
    for (let i = 0; i < CATEGORIES.length; i++) {
      const e = Math.exp(categoryLogits.data[i] / temp - maxL);
      catProbs.data[i] = e;
      sumP += e;
    }
    let entropy = 0;
    for (let i = 0; i < CATEGORIES.length; i++) {
      catProbs.data[i] /= Math.max(1e-9, sumP);
      if (catProbs.data[i] > 1e-9) entropy -= catProbs.data[i] * Math.log(catProbs.data[i]);
    }
    const normalizedEntropy = entropy / Math.log(CATEGORIES.length);
    const uncFeats = tape.concat([semanticEmbedding, catProbs]);
    const uncH = tape.gelu(tape.linear(uncFeats, this.uncHidden.W, this.uncHidden.b));
    const confidenceLogit = tape.linear(uncH, this.uncConf.W, this.uncConf.b);

    let clmLogits = null;
    if (runDecoder) {
      clmLogits = this.decodeCausal(tape, ids).logits;
    }

    return {
      encHidden,
      semanticEmbedding,
      categoryLogits,
      catProbs,
      relationLogits,
      reasoningLogits,
      qaEmbedding,
      confidenceLogit,
      normalizedEntropy,
      clmLogits,
    };
  }

  /** Autoregressive causal language generation via Subsystem 3 (CausalLanguageDecoder). */
  generate(promptText, { maxNewTokens = 16, temperature = 0.0, topK = 6 } = {}) {
    const tape = new AutogradTape();
    tape.evalMode = true;
    const ids = this.tokenizer.encode(promptText, {
      addBos: true,
      addEos: false,
      addLangTag: true,
      maxLen: Math.max(8, this.maxSeqLen - maxNewTokens),
    });
    const generatedIds = [];
    const V = this.vocabCapacity;

    for (let step = 0; step < maxNewTokens; step++) {
      const ctx = ids.slice(-this.maxSeqLen);
      const { logits } = this.decodeCausal(tape, ctx);
      const lastOff = (ctx.length - 1) * V;
      let chosen = SPECIAL_IDS.EOS;

      if (temperature <= 0) {
        let bestId = 0;
        let bestScore = -Infinity;
        for (let v = 0; v < V; v++) {
          if (v === SPECIAL_IDS.PAD || v === SPECIAL_IDS.BOS) continue;
          if (logits.data[lastOff + v] > bestScore) {
            bestScore = logits.data[lastOff + v];
            bestId = v;
          }
        }
        chosen = bestId;
      } else {
        const candidates = [];
        for (let v = 0; v < V; v++) {
          if (v === SPECIAL_IDS.PAD || v === SPECIAL_IDS.BOS) continue;
          candidates.push({ id: v, val: logits.data[lastOff + v] / Math.max(1e-4, temperature) });
        }
        candidates.sort((a, b) => b.val - a.val);
        const top = candidates.slice(0, Math.max(1, topK));
        const maxV = top[0].val;
        let sum = 0;
        for (const c of top) {
          c.p = Math.exp(c.val - maxV);
          sum += c.p;
        }
        let r = this.rng.next() * sum;
        chosen = top[top.length - 1].id;
        for (const c of top) {
          r -= c.p;
          if (r <= 0) {
            chosen = c.id;
            break;
          }
        }
      }

      if (chosen === SPECIAL_IDS.EOS) break;
      ids.push(chosen);
      generatedIds.push(chosen);
    }

    return {
      promptTokens: ids.length - generatedIds.length,
      generatedTokenIds: generatedIds,
      generatedText: this.tokenizer.decode(generatedIds, true),
    };
  }

  /** Backward-compatible inference output preserving bridge.js & widget.js contracts + Hybrid-Plus fields. */
  infer(text, reload = false, opts = {}) {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const tape = new AutogradTape();
    tape.evalMode = true;
    const language = this.tokenizer.detectLanguage(text);
    const ids = this.tokenizer.encode(text, {
      addBos: true,
      addEos: true,
      addLangTag: true,
      maxLen: this.maxSeqLen,
    });

    const out = this.forwardSingle(tape, ids, { useAdapter: true, runDecoder: true });

    // Top category
    let bestCatIdx = 0;
    let bestCatProb = -1;
    for (let i = 0; i < CATEGORIES.length; i++) {
      if (out.catProbs.data[i] > bestCatProb) {
        bestCatProb = out.catProbs.data[i];
        bestCatIdx = i;
      }
    }

    // Relations
    const relations = [];
    for (let i = 0; i < RELATIONS.length; i++) {
      const prob = 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, out.relationLogits.data[i]))));
      if (prob >= 0.45) {
        relations.push({ relation: RELATIONS[i], probability: Number(prob.toFixed(4)) });
      }
    }
    relations.sort((a, b) => b.probability - a.probability);

    // Reasoning 3-way probabilities
    const rsnProbs = [0, 0, 0];
    let rMax = -Infinity;
    for (let i = 0; i < 3; i++) if (out.reasoningLogits.data[i] > rMax) rMax = out.reasoningLogits.data[i];
    let rSum = 0;
    for (let i = 0; i < 3; i++) {
      rsnProbs[i] = Math.exp(out.reasoningLogits.data[i] - rMax);
      rSum += rsnProbs[i];
    }
    let bestRsn = 0;
    for (let i = 0; i < 3; i++) {
      rsnProbs[i] /= Math.max(1e-9, rSum);
      if (rsnProbs[i] > rsnProbs[bestRsn]) bestRsn = i;
    }

    // Calibrated confidence & uncertainty
    const confProb = 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, out.confidenceLogit.data[0]))));
    const combinedConfidence = 0.55 * confProb + 0.45 * (1 - out.normalizedEntropy);
    const isUncertain = out.normalizedEntropy > 0.72 || combinedConfidence < 0.45;

    // Next-token predictions from independent CausalLanguageDecoder
    const lastOff = (Math.min(ids.length, this.maxSeqLen) - 1) * this.vocabCapacity;
    let nMax = -Infinity;
    for (let v = 0; v < this.vocabCapacity; v++) {
      if (out.clmLogits.data[lastOff + v] > nMax) nMax = out.clmLogits.data[lastOff + v];
    }
    const nextScored = [];
    let nSum = 0;
    for (let v = 0; v < this.vocabCapacity; v++) {
      const e = Math.exp(out.clmLogits.data[lastOff + v] - nMax);
      nSum += e;
      nextScored.push({ id: v, e });
    }
    nextScored.sort((a, b) => b.e - a.e);
    const next = nextScored.slice(0, 5).map((item) => ({
      token: this.tokenizer.idToToken[item.id] ?? '<unk>',
      tokenId: item.id,
      probability: Number((item.e / Math.max(1e-9, nSum)).toFixed(4)),
    }));

    const gen = opts.generate ? this.generate(text, { maxNewTokens: opts.maxNewTokens ?? 14 }) : null;
    const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

    return {
      ok: true,
      reloaded: Boolean(reload),
      checkpoint: {
        name: this.checkpointName,
        preset: this.preset,
        params: this.parameterCount(),
        epochs: this.epochsTrained,
        valLoss: this.lastValLoss,
      },
      language,
      category: {
        label: CATEGORIES[bestCatIdx],
        probability: Number(bestCatProb.toFixed(4)),
      },
      relations,
      reasoning: {
        label: REASONING_CLASSES[bestRsn],
        probability: Number(rsnProbs[bestRsn].toFixed(4)),
        probabilities: {
          yes: Number(rsnProbs[0].toFixed(4)),
          no: Number(rsnProbs[1].toFixed(4)),
          unknown: Number(rsnProbs[2].toFixed(4)),
        },
      },
      uncertainty: {
        isUncertain,
        normalizedEntropy: Number(out.normalizedEntropy.toFixed(4)),
        confidence: Number(combinedConfidence.toFixed(4)),
        calibratedHeadConfidence: Number(confProb.toFixed(4)),
        epistemicScore: Number((1 - combinedConfidence).toFixed(4)),
      },
      next,
      generatedCompletion: gen ? gen.generatedText : '',
      steps: this.reasoningMaxSteps,
      ms: Number(elapsed.toFixed(2)),
      vector: Array.from(out.semanticEmbedding.data),
      backend: this.backendUsed,
      adapterActive: this.experienceAdapter.enabled,
    };
  }

  /** Expand vocabulary safely and reinitialize only newly added embedding rows. */
  expandVocabulary(texts, maxNewTokens = 128) {
    const added = this.tokenizer.expandVocabulary(texts, maxNewTokens);
    for (const item of added) {
      const tid = item.tokenId;
      if (tid >= this.vocabCapacity) continue;
      const off = tid * this.dModel;
      const constituents = item.constituentIds.filter((id) => id >= 0 && id < this.vocabCapacity);
      if (constituents.length > 0) {
        for (let d = 0; d < this.dModel; d++) {
          let sumE = 0;
          let sumD = 0;
          for (const cid of constituents) {
            sumE += this.encTokEmb.data[cid * this.dModel + d];
            sumD += this.decTokEmb.data[cid * this.dModel + d];
          }
          this.encTokEmb.data[off + d] = sumE / constituents.length;
          this.decTokEmb.data[off + d] = sumD / constituents.length;
        }
      }
    }
    return added;
  }

  zeroGrad() {
    zeroGradParams(this._params);
  }

  clipGrad(maxNorm = 1.0) {
    return clipGradNorm(this._params, maxNorm);
  }

  serializeState() {
    return {
      formatVersion: '2.0-hybrid-plus',
      nlcVersion: NLC_VERSION,
      preset: this.preset,
      config: {
        dModel: this.dModel,
        nHeads: this.nHeads,
        nLayers: this.nLayers,
        dFF: this.dFF,
        vocabCapacity: this.vocabCapacity,
        maxSeqLen: this.maxSeqLen,
        memSlots: this.memSlots,
        reasoningMaxSteps: this.reasoningMaxSteps,
        adapterRank: this.adapterRank,
        seed: this.seed,
      },
      checkpointName: this.checkpointName,
      epochsTrained: this.epochsTrained,
      totalSteps: this.totalSteps,
      lastValLoss: this.lastValLoss,
      tokenizer: this.tokenizer.serialize(),
      rng: this.rng.serialize(),
      weights: this._params.map((p) => ({ name: p.name, shape: p.shape, data: Array.from(p.data) })),
      experienceAdapter: this.experienceAdapter.serialize(),
      continual: this.continual.serialize(),
    };
  }

  deserializeState(state) {
    if (!state) return;
    if (state.tokenizer) {
      this.tokenizer = BilingualTokenizer.deserialize(state.tokenizer);
    }
    if (state.rng) {
      this.rng = SeededRNG.deserialize(state.rng);
    }
    this.checkpointName = state.checkpointName ?? this.checkpointName;
    this.epochsTrained = state.epochsTrained ?? 0;
    this.totalSteps = state.totalSteps ?? 0;
    this.lastValLoss = state.lastValLoss ?? null;

    if (Array.isArray(state.weights)) {
      const byName = new Map(this._params.map((p) => [p.name, p]));
      state.weights.forEach((w, idx) => {
        const target = (w.name && byName.get(w.name)) || this._params[idx];
        if (target && Array.isArray(w.data) && w.data.length === target.size) {
          target.data.set(w.data);
        }
      });
    }
    if (state.experienceAdapter) this.experienceAdapter.deserialize(state.experienceAdapter);
    if (state.continual) this.continual.deserialize(state.continual);
  }

  static fromSerialized(state) {
    const preset = state.preset || 'small';
    const cfg = state.config || {};
    const model = new NLCHybridModel(preset, cfg);
    model.deserializeState(state);
    return model;
  }
}
