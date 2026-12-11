/**
 * Statistical Evaluation Helpers for YCCA NLC Hybrid-Plus Benchmark Lab.
 * Paired Student's t-test, Wilcoxon signed-rank, 95% CIs, Cohen's d, rank-biserial r,
 * Holm-Bonferroni correction, Expected Calibration Error (ECE), and Brier score.
 */

export function mean(xs) {
  if (!xs || xs.length === 0) return 0;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

export function stdSample(xs) {
  if (!xs || xs.length < 2) return 0;
  const m = mean(xs);
  const ss = xs.reduce((s, x) => s + (x - m) * (x - m), 0);
  return Math.sqrt(ss / (xs.length - 1));
}

function erfc(x) {
  // Abramowitz & Stegun approximation for complementary error function
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const ans =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? ans : 2 - ans;
}

const T_CRIT_95 = { 1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262 };

export function confidenceInterval95(xs) {
  if (!xs || xs.length === 0) return [0, 0];
  const m = mean(xs);
  if (xs.length === 1) return [Number(m.toFixed(6)), Number(m.toFixed(6))];
  const df = xs.length - 1;
  const tCrit = T_CRIT_95[df] ?? 1.96;
  const se = stdSample(xs) / Math.sqrt(xs.length);
  return [Number((m - tCrit * se).toFixed(6)), Number((m + tCrit * se).toFixed(6))];
}

export function pairedTTest(baseline, candidate) {
  const n = Math.min(baseline.length, candidate.length);
  if (n < 2) {
    return { n, meanDiff: 0, t: 0, p: 1, cohensD: 0, ci95: [0, 0] };
  }
  const diffs = [];
  for (let i = 0; i < n; i++) diffs.push(candidate[i] - baseline[i]);
  const md = mean(diffs);
  const sd = stdSample(diffs);
  const ci95 = confidenceInterval95(diffs);
  if (sd < 1e-12) {
    return {
      n,
      meanDiff: Number(md.toFixed(6)),
      t: md === 0 ? 0 : md > 0 ? 999 : -999,
      p: md === 0 ? 1 : 0.0001,
      cohensD: md === 0 ? 0 : md > 0 ? 10 : -10,
      ci95,
    };
  }
  const t = md / (sd / Math.sqrt(n));
  const p = Math.min(1, Math.max(1e-12, erfc(Math.abs(t) / Math.SQRT2)));
  return {
    n,
    meanDiff: Number(md.toFixed(6)),
    t: Number(t.toFixed(4)),
    p: Number(p.toFixed(8)),
    cohensD: Number((md / sd).toFixed(4)),
    ci95,
  };
}

export function wilcoxonSignedRank(baseline, candidate) {
  const n = Math.min(baseline.length, candidate.length);
  const pairs = [];
  for (let i = 0; i < n; i++) {
    const d = candidate[i] - baseline[i];
    if (Math.abs(d) > 1e-12) pairs.push({ d, abs: Math.abs(d) });
  }
  const m = pairs.length;
  if (m === 0) return { n: 0, wPlus: 0, wMinus: 0, p: 1, rankBiserialR: 0 };
  pairs.sort((a, b) => a.abs - b.abs);
  let wPlus = 0;
  let wMinus = 0;
  for (let i = 0; i < m; i++) {
    const rank = i + 1;
    if (pairs[i].d > 0) wPlus += rank;
    else wMinus += rank;
  }
  const totalRank = (m * (m + 1)) / 2;
  const wStat = Math.min(wPlus, wMinus);
  const mu = totalRank / 2;
  const sigma = Math.sqrt((m * (m + 1) * (2 * m + 1)) / 24);
  const z = sigma > 0 ? Math.abs(wStat - mu) / sigma : 0;
  const p = m < 5 ? Number(Math.max(0.03125, Math.pow(0.5, m - 1)).toFixed(6)) : Number(erfc(z / Math.SQRT2).toFixed(8));
  const r = Number(((wPlus - wMinus) / Math.max(1, totalRank)).toFixed(4));
  return { n: m, wPlus, wMinus, p, rankBiserialR: r };
}

export function holmBonferroni(pValues) {
  const m = pValues.length;
  const indexed = pValues.map((p, i) => ({ p, i })).sort((a, b) => a.p - b.p);
  const adjusted = new Array(m).fill(1);
  let runningMax = 0;
  for (let r = 0; r < m; r++) {
    const val = Math.min(1, indexed[r].p * (m - r));
    runningMax = Math.max(runningMax, val);
    adjusted[indexed[r].i] = Number(runningMax.toFixed(8));
  }
  return adjusted;
}

export function expectedCalibrationError(confidences, correctFlags, bins = 10) {
  if (!confidences.length) return 0;
  let ece = 0;
  const n = confidences.length;
  for (let b = 0; b < bins; b++) {
    const lo = b / bins;
    const hi = (b + 1) / bins;
    const idxs = [];
    for (let i = 0; i < n; i++) {
      const c = confidences[i];
      if ((c >= lo && c < hi) || (b === bins - 1 && c === 1)) idxs.push(i);
    }
    if (!idxs.length) continue;
    const acc = idxs.reduce((s, i) => s + correctFlags[i], 0) / idxs.length;
    const avgC = idxs.reduce((s, i) => s + confidences[i], 0) / idxs.length;
    ece += (idxs.length / n) * Math.abs(acc - avgC);
  }
  return Number(ece.toFixed(6));
}

export function brierScore(confidences, correctFlags) {
  if (!confidences.length) return 0;
  let sum = 0;
  for (let i = 0; i < confidences.length; i++) {
    const d = confidences[i] - correctFlags[i];
    sum += d * d;
  }
  return Number((sum / confidences.length).toFixed(6));
}
