/**
 * Seeded RNG, Tensor primitives, Reverse-Mode Autograd Tape, AdamW, Diagonal EWC Fisher,
 * and WebGPU detection for YCCA NLC Hybrid-Plus.
 */

export class SeededRNG {
  constructor(seed = 202605) {
    this.initialSeed = seed >>> 0;
    this.state = (seed >>> 0) || 1;
  }

  next() {
    let x = this.state;
    x ^= x << 13;
    x >>>= 0;
    x ^= x >>> 17;
    x >>>= 0;
    x ^= x << 5;
    x >>>= 0;
    this.state = x || 1;
    return this.state / 4294967296;
  }

  normal(mean = 0, std = 1) {
    const u1 = Math.max(1e-7, this.next());
    const u2 = this.next();
    return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  int(maxExclusive) {
    return Math.floor(this.next() * maxExclusive);
  }

  shuffle(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  serialize() {
    return { initialSeed: this.initialSeed, state: this.state };
  }

  static deserialize(data) {
    const rng = new SeededRNG(data?.initialSeed ?? 202605);
    if (typeof data?.state === 'number') rng.state = data.state >>> 0;
    return rng;
  }
}

export class Tensor {
  constructor(shape, data = null, requiresGrad = false, name = '') {
    this.shape = shape.slice();
    this.size = shape.reduce((a, b) => a * b, 1);
    this.data = data instanceof Float32Array ? data : new Float32Array(this.size);
    if (Array.isArray(data)) this.data.set(data);
    this.requiresGrad = requiresGrad;
    this.grad = requiresGrad ? new Float32Array(this.size) : null;
    this.name = name;
  }

  static zeros(shape, requiresGrad = false, name = '') {
    return new Tensor(shape, null, requiresGrad, name);
  }

  static randn(shape, std, rng, requiresGrad = true, name = '') {
    const t = new Tensor(shape, null, requiresGrad, name);
    for (let i = 0; i < t.size; i++) t.data[i] = rng.normal(0, std);
    return t;
  }

  static cloneFrom(other, requiresGrad = false) {
    return new Tensor(other.shape, new Float32Array(other.data), requiresGrad, other.name);
  }
}

export class AutogradTape {
  constructor() {
    this.ops = [];
    this.evalMode = false;
  }

  record(backwardFn) {
    if (!this.evalMode) this.ops.push(backwardFn);
  }

  backward(lossTensor) {
    if (lossTensor.grad) {
      lossTensor.grad.fill(1);
    } else {
      lossTensor.grad = new Float32Array([1]);
    }
    for (let i = this.ops.length - 1; i >= 0; i--) {
      this.ops[i]();
    }
    this.ops.length = 0;
  }

  clear() {
    this.ops.length = 0;
  }

  embedding(table, ids) {
    const T = ids.length;
    const D = table.shape[1];
    const out = new Tensor([T, D], null, table.requiresGrad);
    for (let t = 0; t < T; t++) {
      const id = ids[t];
      if (id < 0 || id >= table.shape[0]) continue;
      const off = id * D;
      const o = t * D;
      for (let d = 0; d < D; d++) out.data[o + d] = table.data[off + d];
    }
    if (table.requiresGrad) {
      this.record(() => {
        if (!out.grad || !table.grad) return;
        for (let t = 0; t < T; t++) {
          const id = ids[t];
          if (id <= 0 || id >= table.shape[0]) continue;
          const off = id * D;
          const o = t * D;
          for (let d = 0; d < D; d++) table.grad[off + d] += out.grad[o + d];
        }
      });
    }
    return out;
  }

  add(a, b) {
    const out = new Tensor(a.shape, null, a.requiresGrad || b.requiresGrad);
    const n = a.size;
    if (b.size === n) {
      for (let i = 0; i < n; i++) out.data[i] = a.data[i] + b.data[i];
    } else if (a.shape.length === 2 && b.size === a.shape[1]) {
      const R = a.shape[0];
      const C = a.shape[1];
      for (let r = 0; r < R; r++) {
        const off = r * C;
        for (let c = 0; c < C; c++) out.data[off + c] = a.data[off + c] + b.data[c];
      }
    } else {
      throw new Error(`Incompatible add shapes [${a.shape}] + [${b.shape}]`);
    }
    if (out.requiresGrad) {
      this.record(() => {
        if (!out.grad) return;
        if (b.size === n) {
          if (a.requiresGrad && a.grad) for (let i = 0; i < n; i++) a.grad[i] += out.grad[i];
          if (b.requiresGrad && b.grad) for (let i = 0; i < n; i++) b.grad[i] += out.grad[i];
        } else {
          const R = a.shape[0];
          const C = a.shape[1];
          for (let r = 0; r < R; r++) {
            const off = r * C;
            for (let c = 0; c < C; c++) {
              const g = out.grad[off + c];
              if (a.requiresGrad && a.grad) a.grad[off + c] += g;
              if (b.requiresGrad && b.grad) b.grad[c] += g;
            }
          }
        }
      });
    }
    return out;
  }

  scale(a, s) {
    const out = new Tensor(a.shape, null, a.requiresGrad);
    for (let i = 0; i < a.size; i++) out.data[i] = a.data[i] * s;
    if (a.requiresGrad) {
      this.record(() => {
        if (!out.grad || !a.grad) return;
        for (let i = 0; i < a.size; i++) a.grad[i] += out.grad[i] * s;
      });
    }
    return out;
  }

  concat(tensors) {
    const total = tensors.reduce((s, t) => s + t.size, 0);
    const req = tensors.some((t) => t.requiresGrad);
    const out = new Tensor([1, total], null, req);
    let pos = 0;
    for (const t of tensors) {
      out.data.set(t.data, pos);
      pos += t.size;
    }
    if (req) {
      this.record(() => {
        if (!out.grad) return;
        let p = 0;
        for (const t of tensors) {
          if (t.requiresGrad && t.grad) {
            for (let i = 0; i < t.size; i++) t.grad[i] += out.grad[p + i];
          }
          p += t.size;
        }
      });
    }
    return out;
  }

  linear(x, W, b = null) {
    const M = x.shape.length === 1 ? 1 : x.shape[0];
    const K = x.shape.length === 1 ? x.shape[0] : x.shape[1];
    const N = W.shape[1];
    const out = new Tensor(x.shape.length === 1 ? [N] : [M, N], null, x.requiresGrad || W.requiresGrad || Boolean(b?.requiresGrad));
    for (let m = 0; m < M; m++) {
      const xo = m * K;
      const oo = m * N;
      for (let n = 0; n < N; n++) {
        let acc = b ? b.data[n] : 0;
        for (let k = 0; k < K; k++) acc += x.data[xo + k] * W.data[k * N + n];
        out.data[oo + n] = acc;
      }
    }
    if (out.requiresGrad) {
      this.record(() => {
        if (!out.grad) return;
        for (let m = 0; m < M; m++) {
          const xo = m * K;
          const oo = m * N;
          for (let n = 0; n < N; n++) {
            const g = out.grad[oo + n];
            if (b && b.requiresGrad && b.grad) b.grad[n] += g;
            if (W.requiresGrad && W.grad) {
              for (let k = 0; k < K; k++) W.grad[k * N + n] += x.data[xo + k] * g;
            }
            if (x.requiresGrad && x.grad) {
              for (let k = 0; k < K; k++) x.grad[xo + k] += W.data[k * N + n] * g;
            }
          }
        }
      });
    }
    return out;
  }

  gelu(x) {
    const out = new Tensor(x.shape, null, x.requiresGrad);
    const C = 0.7978845608;
    const K = 0.044715;
    const tanhArr = new Float32Array(x.size);
    const innerArr = new Float32Array(x.size);
    for (let i = 0; i < x.size; i++) {
      const v = x.data[i];
      const inner = C * (v + K * v * v * v);
      const th = Math.tanh(inner);
      innerArr[i] = inner;
      tanhArr[i] = th;
      out.data[i] = 0.5 * v * (1 + th);
    }
    if (x.requiresGrad) {
      this.record(() => {
        if (!out.grad || !x.grad) return;
        for (let i = 0; i < x.size; i++) {
          const v = x.data[i];
          const th = tanhArr[i];
          const sech2 = 1 - th * th;
          const dInner = C * (1 + 3 * K * v * v);
          x.grad[i] += out.grad[i] * (0.5 * (1 + th) + 0.5 * v * sech2 * dInner);
        }
      });
    }
    return out;
  }

  layerNorm(x, gamma, beta, eps = 1e-5) {
    const R = x.shape.length === 1 ? 1 : x.shape[0];
    const C = x.shape.length === 1 ? x.shape[0] : x.shape[1];
    const out = new Tensor(x.shape, null, x.requiresGrad || gamma.requiresGrad || beta.requiresGrad);
    const means = new Float32Array(R);
    const invStds = new Float32Array(R);
    const xhat = new Float32Array(x.size);
    for (let r = 0; r < R; r++) {
      const off = r * C;
      let m = 0;
      for (let c = 0; c < C; c++) m += x.data[off + c];
      m /= C;
      means[r] = m;
      let v = 0;
      for (let c = 0; c < C; c++) {
        const d = x.data[off + c] - m;
        v += d * d;
      }
      const inv = 1 / Math.sqrt(v / C + eps);
      invStds[r] = inv;
      for (let c = 0; c < C; c++) {
        const n = (x.data[off + c] - m) * inv;
        xhat[off + c] = n;
        out.data[off + c] = n * gamma.data[c] + beta.data[c];
      }
    }
    if (out.requiresGrad) {
      this.record(() => {
        if (!out.grad) return;
        for (let r = 0; r < R; r++) {
          const off = r * C;
          let sumDy = 0;
          let sumDyXh = 0;
          for (let c = 0; c < C; c++) {
            const g = out.grad[off + c];
            if (beta.requiresGrad && beta.grad) beta.grad[c] += g;
            if (gamma.requiresGrad && gamma.grad) gamma.grad[c] += g * xhat[off + c];
            const dy = g * gamma.data[c];
            sumDy += dy;
            sumDyXh += dy * xhat[off + c];
          }
          if (x.requiresGrad && x.grad) {
            const inv = invStds[r];
            for (let c = 0; c < C; c++) {
              const dy = out.grad[off + c] * gamma.data[c];
              x.grad[off + c] += (inv / C) * (C * dy - sumDy - xhat[off + c] * sumDyXh);
            }
          }
        }
      });
    }
    return out;
  }

  meanPool(x) {
    const T = x.shape[0];
    const D = x.shape[1];
    const out = new Tensor([1, D], null, x.requiresGrad);
    const inv = 1 / Math.max(1, T);
    for (let t = 0; t < T; t++) {
      const off = t * D;
      for (let d = 0; d < D; d++) out.data[d] += x.data[off + d] * inv;
    }
    if (x.requiresGrad) {
      this.record(() => {
        if (!out.grad || !x.grad) return;
        for (let t = 0; t < T; t++) {
          const off = t * D;
          for (let d = 0; d < D; d++) x.grad[off + d] += out.grad[d] * inv;
        }
      });
    }
    return out;
  }

  l2Normalize(x, eps = 1e-8) {
    const out = new Tensor(x.shape, null, x.requiresGrad);
    let ss = 0;
    for (let i = 0; i < x.size; i++) ss += x.data[i] * x.data[i];
    const norm = Math.sqrt(ss + eps);
    const inv = 1 / norm;
    for (let i = 0; i < x.size; i++) out.data[i] = x.data[i] * inv;
    if (x.requiresGrad) {
      this.record(() => {
        if (!out.grad || !x.grad) return;
        let dot = 0;
        for (let i = 0; i < x.size; i++) dot += out.grad[i] * out.data[i];
        for (let i = 0; i < x.size; i++) x.grad[i] += inv * (out.grad[i] - out.data[i] * dot);
      });
    }
    return out;
  }

  multiHeadAttention(x, Wq, bq, Wk, bk, Wv, bv, Wo, bo, nHeads, causal = false) {
    const T = x.shape[0];
    const D = x.shape[1];
    const Hd = D / nHeads;
    const scale = 1 / Math.sqrt(Hd);
    const Q = this.linear(x, Wq, bq);
    const K = this.linear(x, Wk, bk);
    const V = this.linear(x, Wv, bv);

    const ctx = new Tensor([T, D], null, x.requiresGrad);
    const attnWeights = new Float32Array(nHeads * T * T);

    for (let h = 0; h < nHeads; h++) {
      const hOff = h * Hd;
      for (let i = 0; i < T; i++) {
        const wOff = (h * T + i) * T;
        let maxS = -Infinity;
        const limitJ = causal ? i + 1 : T;
        for (let j = 0; j < limitJ; j++) {
          let s = 0;
          for (let d = 0; d < Hd; d++) s += Q.data[i * D + hOff + d] * K.data[j * D + hOff + d];
          s *= scale;
          attnWeights[wOff + j] = s;
          if (s > maxS) maxS = s;
        }
        let sum = 0;
        for (let j = 0; j < limitJ; j++) {
          const e = Math.exp(attnWeights[wOff + j] - maxS);
          attnWeights[wOff + j] = e;
          sum += e;
        }
        const inv = 1 / Math.max(1e-9, sum);
        for (let j = 0; j < limitJ; j++) attnWeights[wOff + j] *= inv;
        for (let j = limitJ; j < T; j++) attnWeights[wOff + j] = 0;
        for (let d = 0; d < Hd; d++) {
          let acc = 0;
          for (let j = 0; j < limitJ; j++) acc += attnWeights[wOff + j] * V.data[j * D + hOff + d];
          ctx.data[i * D + hOff + d] = acc;
        }
      }
    }

    if (ctx.requiresGrad) {
      this.record(() => {
        if (!ctx.grad) return;
        for (let h = 0; h < nHeads; h++) {
          const hOff = h * Hd;
          for (let i = 0; i < T; i++) {
            const wOff = (h * T + i) * T;
            const limitJ = causal ? i + 1 : T;
            let dotWdW = 0;
            const dW = new Float32Array(limitJ);
            for (let j = 0; j < limitJ; j++) {
              const w = attnWeights[wOff + j];
              let dw = 0;
              for (let d = 0; d < Hd; d++) {
                const gOut = ctx.grad[i * D + hOff + d];
                if (V.grad) V.grad[j * D + hOff + d] += w * gOut;
                dw += gOut * V.data[j * D + hOff + d];
              }
              dW[j] = dw;
              dotWdW += w * dw;
            }
            for (let j = 0; j < limitJ; j++) {
              const dScore = attnWeights[wOff + j] * (dW[j] - dotWdW) * scale;
              for (let d = 0; d < Hd; d++) {
                if (Q.grad) Q.grad[i * D + hOff + d] += dScore * K.data[j * D + hOff + d];
                if (K.grad) K.grad[j * D + hOff + d] += dScore * Q.data[i * D + hOff + d];
              }
            }
          }
        }
      });
    }

    return this.linear(ctx, Wo, bo);
  }

  crossEntropyLogits(logits, targetIdx) {
    const V = logits.size;
    let maxL = -Infinity;
    for (let i = 0; i < V; i++) if (logits.data[i] > maxL) maxL = logits.data[i];
    let sum = 0;
    const probs = new Float32Array(V);
    for (let i = 0; i < V; i++) {
      const e = Math.exp(logits.data[i] - maxL);
      probs[i] = e;
      sum += e;
    }
    const inv = 1 / Math.max(1e-9, sum);
    for (let i = 0; i < V; i++) probs[i] *= inv;
    const lossVal = -Math.log(Math.max(1e-9, probs[targetIdx]));
    const loss = new Tensor([1], [lossVal], logits.requiresGrad);
    if (logits.requiresGrad) {
      this.record(() => {
        if (!loss.grad || !logits.grad) return;
        const g = loss.grad[0];
        for (let i = 0; i < V; i++) logits.grad[i] += g * (probs[i] - (i === targetIdx ? 1 : 0));
      });
    }
    return { loss, probs };
  }

  sequenceCrossEntropy(logitsSeq, targetIds, ignoreId = 0) {
    const T = logitsSeq.shape[0];
    const V = logitsSeq.shape[1];
    let total = 0;
    let count = 0;
    const probsAll = new Float32Array(T * V);
    for (let t = 0; t < T; t++) {
      const tgt = targetIds[t];
      if (tgt === undefined || tgt === ignoreId) continue;
      const off = t * V;
      let maxL = -Infinity;
      for (let v = 0; v < V; v++) if (logitsSeq.data[off + v] > maxL) maxL = logitsSeq.data[off + v];
      let sum = 0;
      for (let v = 0; v < V; v++) {
        const e = Math.exp(logitsSeq.data[off + v] - maxL);
        probsAll[off + v] = e;
        sum += e;
      }
      const inv = 1 / Math.max(1e-9, sum);
      for (let v = 0; v < V; v++) probsAll[off + v] *= inv;
      total += -Math.log(Math.max(1e-9, probsAll[off + tgt]));
      count++;
    }
    const denom = Math.max(1, count);
    const loss = new Tensor([1], [total / denom], logitsSeq.requiresGrad);
    if (logitsSeq.requiresGrad && count > 0) {
      this.record(() => {
        if (!loss.grad || !logitsSeq.grad) return;
        const g = loss.grad[0] / denom;
        for (let t = 0; t < T; t++) {
          const tgt = targetIds[t];
          if (tgt === undefined || tgt === ignoreId) continue;
          const off = t * V;
          for (let v = 0; v < V; v++) {
            logitsSeq.grad[off + v] += g * (probsAll[off + v] - (v === tgt ? 1 : 0));
          }
        }
      });
    }
    return loss;
  }

  bceWithLogits(logits, targets) {
    const N = logits.size;
    let total = 0;
    const sig = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const z = logits.data[i];
      const s = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      sig[i] = s;
      const y = targets[i];
      total += -(y * Math.log(Math.max(1e-7, s)) + (1 - y) * Math.log(Math.max(1e-7, 1 - s)));
    }
    const loss = new Tensor([1], [total / N], logits.requiresGrad);
    if (logits.requiresGrad) {
      this.record(() => {
        if (!loss.grad || !logits.grad) return;
        const g = loss.grad[0] / N;
        for (let i = 0; i < N; i++) logits.grad[i] += g * (sig[i] - targets[i]);
      });
    }
    return loss;
  }

  cosineContrastiveLoss(a, b, targetSim) {
    const D = a.size;
    let dot = 0;
    for (let i = 0; i < D; i++) dot += a.data[i] * b.data[i];
    const diff = dot - targetSim;
    const loss = new Tensor([1], [0.5 * diff * diff], a.requiresGrad || b.requiresGrad);
    if (loss.requiresGrad) {
      this.record(() => {
        if (!loss.grad) return;
        const g = loss.grad[0] * diff;
        if (a.requiresGrad && a.grad) for (let i = 0; i < D; i++) a.grad[i] += g * b.data[i];
        if (b.requiresGrad && b.grad) for (let i = 0; i < D; i++) b.grad[i] += g * a.data[i];
      });
    }
    return loss;
  }

  mseScalar(predLogit, targetProb) {
    const z = predLogit.data[0];
    const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
    const diff = p - targetProb;
    const loss = new Tensor([1], [diff * diff], predLogit.requiresGrad);
    if (predLogit.requiresGrad) {
      this.record(() => {
        if (!loss.grad || !predLogit.grad) return;
        predLogit.grad[0] += loss.grad[0] * 2 * diff * p * (1 - p);
      });
    }
    return { loss, prob: p };
  }

  addLosses(losses) {
    const valid = losses.filter(Boolean);
    let total = 0;
    for (const l of valid) total += l.data[0];
    const out = new Tensor([1], [total], valid.some((l) => l.requiresGrad));
    if (out.requiresGrad) {
      this.record(() => {
        if (!out.grad) return;
        const g = out.grad[0];
        for (const l of valid) if (l.requiresGrad && l.grad) l.grad[0] += g;
      });
    }
    return out;
  }
}

export function zeroGradParams(params) {
  for (const p of params) if (p.grad) p.grad.fill(0);
}

export function clipGradNorm(params, maxNorm = 1.0) {
  let sq = 0;
  for (const p of params) {
    if (!p.grad) continue;
    for (let i = 0; i < p.grad.length; i++) sq += p.grad[i] * p.grad[i];
  }
  const norm = Math.sqrt(sq);
  if (norm > maxNorm && norm > 1e-8) {
    const scale = maxNorm / norm;
    for (const p of params) {
      if (!p.grad) continue;
      for (let i = 0; i < p.grad.length; i++) p.grad[i] *= scale;
    }
  }
  return norm;
}

export class AdamWOptimizer {
  constructor(params, { lr = 5e-4, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weightDecay = 0.01 } = {}) {
    this.params = params;
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.weightDecay = weightDecay;
    this.stepCount = 0;
    this.m = params.map((p) => new Float32Array(p.size));
    this.v = params.map((p) => new Float32Array(p.size));
  }

  step(lrOverride = null, fisherList = null, anchorList = null, ewcLambda = 0) {
    const lr = lrOverride ?? this.lr;
    this.stepCount++;
    const b1c = 1 - Math.pow(this.beta1, this.stepCount);
    const b2c = 1 - Math.pow(this.beta2, this.stepCount);
    for (let idx = 0; idx < this.params.length; idx++) {
      const p = this.params[idx];
      if (!p.grad) continue;
      const m = this.m[idx];
      const v = this.v[idx];
      const fisher = fisherList?.[idx] ?? null;
      const anchor = anchorList?.[idx] ?? null;
      for (let i = 0; i < p.size; i++) {
        let g = p.grad[i];
        if (fisher && anchor && ewcLambda > 0) {
          g += ewcLambda * fisher[i] * (p.data[i] - anchor[i]);
        }
        if (this.weightDecay > 0 && p.shape.length > 1) {
          p.data[i] *= 1 - lr * this.weightDecay;
        }
        m[i] = this.beta1 * m[i] + (1 - this.beta1) * g;
        v[i] = this.beta2 * v[i] + (1 - this.beta2) * g * g;
        const mHat = m[i] / b1c;
        const vHat = v[i] / b2c;
        p.data[i] -= lr * (mHat / (Math.sqrt(vHat) + this.eps));
      }
    }
  }

  serialize() {
    return {
      stepCount: this.stepCount,
      lr: this.lr,
      weightDecay: this.weightDecay,
      m: this.m.map((a) => Array.from(a)),
      v: this.v.map((a) => Array.from(a)),
    };
  }

  deserialize(state) {
    if (!state) return;
    this.stepCount = state.stepCount ?? 0;
    this.lr = state.lr ?? this.lr;
    this.weightDecay = state.weightDecay ?? this.weightDecay;
    if (Array.isArray(state.m) && state.m.length === this.m.length) {
      for (let i = 0; i < state.m.length; i++) this.m[i].set(state.m[i]);
    }
    if (Array.isArray(state.v) && state.v.length === this.v.length) {
      for (let i = 0; i < state.v.length; i++) this.v[i].set(state.v[i]);
    }
  }
}

export async function probeExecutionCapabilities() {
  const hasWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator;
  let webgpuAdapter = false;
  if (hasWebGPU) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      webgpuAdapter = Boolean(adapter);
    } catch {
      webgpuAdapter = false;
    }
  }
  const hasWasm = typeof WebAssembly === 'object';
  const hasWorkers = typeof Worker !== 'undefined';
  return {
    webgpuAvailable: webgpuAdapter,
    wasmAvailable: hasWasm,
    workerAvailable: hasWorkers,
    preferredBackend: webgpuAdapter ? 'webgpu' : hasWasm ? 'wasm-typedarray' : 'cpu-typedarray',
  };
}
