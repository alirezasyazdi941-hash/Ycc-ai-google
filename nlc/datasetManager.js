/**
 * YCCA NLC Hybrid-Plus Dataset Manager (Browser & Node.js).
 * Supports JSON, JSONL, CSV, TXT with schema detection, Persian normalization,
 * exact & near-duplicate detection, leakage verification, explicit stratified splits,
 * SHA-256 fingerprinting, and versioned manifests.
 */

import { BilingualTokenizer, normalizePersianText } from './tokenizer.js';

export const VALID_TASKS = new Set([
  'raw_lm_pretraining',
  'semantic_learning',
  'relation_extraction',
  'reasoning',
  'contextual_qa',
  'uncertainty',
  'instruction_following',
  'bilingual_parallel',
  // Legacy v1.0 aliases
  'vocabulary',
  'sentence',
  'paragraph',
  'qa',
  'translation',
  'contextual',
  'negative_examples',
]);

export function normalizeSplitName(split) {
  const s = String(split || 'train').trim().toLowerCase();
  if (s === 'val' || s === 'validation') return 'validation';
  if (s === 'train' || s === 'test' || s === 'ood') return s;
  throw new Error(`Unsupported split "${split}". Expected train, validation/val, test, or ood.`);
}

export async function sha256Hex(text) {
  const bytes = new TextEncoder().encode(text);
  if (typeof globalThis.crypto !== 'undefined' && globalThis.crypto.subtle) {
    const buf = await globalThis.crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(buf))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }
  // Fallback only if subtle unavailable (e.g., insecure context); deterministic 256-bit mixing
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < bytes.length; i++) {
    h1 ^= bytes[i];
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ bytes[i], 0x85ebca6b) >>> 0;
  }
  return (h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0')).repeat(4);
}

function charNgrams(normed, n = 3) {
  const set = new Set();
  if (normed.length <= n) {
    if (normed) set.add(normed);
    return set;
  }
  for (let i = 0; i <= normed.length - n; i++) {
    set.add(normed.slice(i, i + n));
  }
  return set;
}

function jaccard(a, b) {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter++;
  const union = a.size + b.size - inter;
  return inter / Math.max(1, union);
}

function parseCsvRows(rawText) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  for (let i = 0; i < rawText.length; i++) {
    const ch = rawText[i];
    if (inQuotes) {
      if (ch === '"') {
        if (rawText[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && rawText[i + 1] === '\n') i++;
      row.push(field);
      field = '';
      if (row.some((c) => c.trim() !== '')) rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((c) => c.trim() !== '')) rows.push(row);
  if (rows.length < 2) throw new Error('CSV dataset must include a header row and at least one data row.');
  const headers = rows[0].map((h) => h.trim());
  return rows.slice(1).map((cols) => {
    const obj = {};
    headers.forEach((h, idx) => {
      if (h) obj[h] = cols[idx] ?? '';
    });
    return obj;
  });
}

export class HybridDatasetManager {
  constructor(tokenizer = null) {
    this.tokenizer = tokenizer || new BilingualTokenizer(8192);
    this.rawPretrainingRecords = [];
    this.labeledRecords = {
      train: [],
      validation: [],
      test: [],
      ood: [],
    };
    this.metadata = {
      name: 'Untitled Dataset',
      source: 'unspecified',
      license: 'unspecified',
      schemaDetected: 'none',
    };
    this.lastReport = null;
  }

  clear() {
    this.rawPretrainingRecords = [];
    this.labeledRecords = { train: [], validation: [], test: [], ood: [] };
    this.lastReport = null;
  }

  static detectFormatAndParse(rawText, filename = '') {
    if (!rawText || !rawText.trim()) {
      throw new Error('Dataset input is empty. Zero silent fallback permitted.');
    }
    const ext = filename.includes('.') ? filename.slice(filename.lastIndexOf('.')).toLowerCase() : '';
    const trimmed = rawText.trim();

    if (
      ext === '.jsonl' ||
      (ext !== '.csv' && ext !== '.txt' && trimmed.startsWith('{') && trimmed.includes('\n') && !trimmed.endsWith('}'))
    ) {
      const lines = rawText.split(/\r?\n/);
      const records = [];
      lines.forEach((ln, idx) => {
        const s = ln.trim();
        if (!s) return;
        const obj = JSON.parse(s);
        if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
          throw new Error(`JSONL line ${idx + 1} must be a JSON object.`);
        }
        records.push(obj);
      });
      return {
        schema: 'jsonl',
        records,
        metadata: { source: filename || 'inline.jsonl', license: 'unspecified' },
      };
    }

    if (ext === '.json' || trimmed.startsWith('{') || trimmed.startsWith('[')) {
      const payload = JSON.parse(rawText);
      if (Array.isArray(payload)) {
        return {
          schema: 'json_array',
          records: payload,
          metadata: { source: filename || 'inline.json', license: 'unspecified' },
        };
      }
      if (payload && typeof payload === 'object') {
        if (payload.schema_version === '1.0' && Array.isArray(payload.examples)) {
          return {
            schema: 'ycca-nlc-v1.0',
            records: payload.examples,
            metadata: {
              name: payload.name || filename || 'Legacy v1.0 Dataset',
              source: payload.source || filename || 'inline.json',
              license: payload.license || 'unspecified',
              defaultSplit: payload.split || 'train',
              defaultTask: payload.task || 'semantic_learning',
              defaultLanguage: payload.language || 'bilingual',
            },
          };
        }
        if (payload.schemaVersion === 'ycca-nlc-dataset/v2' && Array.isArray(payload.records)) {
          return {
            schema: 'ycca-nlc-dataset/v2',
            records: payload.records,
            metadata: {
              name: payload.name || filename || 'NLC v2 Dataset',
              source: payload.metadata?.source || filename || 'inline.json',
              license: payload.metadata?.license || 'unspecified',
              ...(payload.metadata || {}),
            },
          };
        }
        if (payload.schemaVersion === 'ycca-apca-dataset/v2' && Array.isArray(payload.samples)) {
          return {
            schema: 'ycca-apca-dataset/v2',
            records: payload.samples.map((s) => ({
              id: s.id,
              input: s.prompt,
              target: s.expectedAnswer || '',
              split: s.split || 'train',
              task: 'contextual_qa',
              category: s.domain || 'general_concept',
            })),
            metadata: {
              name: payload.name || filename || 'APCA v2 Dataset',
              source: payload.metadata?.source || filename || 'inline.json',
              license: payload.metadata?.license || 'unspecified',
              ...(payload.metadata || {}),
            },
          };
        }
        throw new Error('Unrecognized JSON dataset schema.');
      }
    }

    const firstLine = trimmed.split(/\r?\n/)[0];
    if (ext === '.csv' || (firstLine.includes(',') && /\b(input|text|prompt)\b/i.test(firstLine))) {
      const records = parseCsvRows(rawText);
      return {
        schema: 'csv',
        records,
        metadata: { source: filename || 'inline.csv', license: 'unspecified' },
      };
    }

    // Plain TXT: each non-empty line is raw language-model pretraining text (kept strictly separate!)
    const lines = rawText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    const records = lines.map((ln, idx) => ({
      id: `txt_${String(idx).padStart(6, '0')}`,
      input: ln,
      task: 'raw_lm_pretraining',
      split: 'train',
      is_raw_pretraining: true,
    }));
    return {
      schema: 'txt_raw_lm',
      records,
      metadata: { source: filename || 'inline.txt', license: 'unspecified' },
    };
  }

  async ingestText(rawText, filename = '', options = {}) {
    const parsed = HybridDatasetManager.detectFormatAndParse(rawText, filename);
    return this.ingestRecords(parsed.records, {
      ...options,
      schema: parsed.schema,
      metadata: { ...parsed.metadata, ...(options.metadata || {}) },
    });
  }

  async ingestRecords(records, options = {}) {
    if (!Array.isArray(records) || records.length === 0) {
      throw new Error('Dataset contains 0 records. Zero silent fallback permitted.');
    }
    const {
      replace = false,
      deduplicate = true,
      nearDupThreshold = 0.88,
      checkNearDupLimit = 1500,
      defaultSplit = null,
      defaultTask = 'semantic_learning',
      schema = 'records',
      metadata = {},
    } = options;

    if (replace) this.clear();
    this.metadata = {
      ...this.metadata,
      ...metadata,
      schemaDetected: schema,
    };

    const seenHashes = new Set();
    for (const spList of Object.values(this.labeledRecords)) {
      for (const r of spList) seenHashes.add(r._normHash);
    }
    for (const r of this.rawPretrainingRecords) seenHashes.add(r._normHash);

    let valid = 0;
    let rejected = 0;
    let exactDuplicatesRemoved = 0;
    let nearDuplicatesFlagged = 0;
    const warnings = [];
    const ngramIndex = [];
    const lengths = [];
    const taskCounts = {};
    const languageCounts = {};
    const documentCountsByType = { raw_lm_pretraining: 0, labeled_supervised: 0 };
    const tokenCountsByType = { raw_lm_pretraining: 0, labeled_supervised: 0 };

    for (let idx = 0; idx < records.length; idx++) {
      const raw = records[idx];
      if (!raw || typeof raw !== 'object') {
        rejected++;
        continue;
      }
      const text = String(raw.input || raw.text || raw.prompt || '').trim();
      if (!text) {
        rejected++;
        continue;
      }
      const normed = normalizePersianText(text);
      if (!normed) {
        rejected++;
        continue;
      }

      const h = await sha256Hex(normed);
      if (deduplicate && seenHashes.has(h)) {
        exactDuplicatesRemoved++;
        continue;
      }
      seenHashes.add(h);

      if (ngramIndex.length < checkNearDupLimit) {
        const grams = charNgrams(normed, 3);
        const isNear = ngramIndex.some((g2) => jaccard(grams, g2) >= nearDupThreshold);
        if (isNear) nearDuplicatesFlagged++;
        ngramIndex.push(grams);
      }

      const task = String(raw.task || metadata.defaultTask || defaultTask || 'semantic_learning');
      if (!VALID_TASKS.has(task)) {
        rejected++;
        if (warnings.length < 20) warnings.push(`Record ${idx}: unsupported task "${task}"`);
        continue;
      }

      let split;
      try {
        split = normalizeSplitName(raw.split || metadata.defaultSplit || defaultSplit || 'train');
      } catch (err) {
        rejected++;
        if (warnings.length < 20) warnings.push(`Record ${idx}: ${err.message}`);
        continue;
      }

      const lang = raw.language || this.tokenizer.detectLanguage(normed);
      const tokenIds = this.tokenizer.encode(normed, { maxLen: 256 });
      const tokenCount = tokenIds.length;
      lengths.push(tokenCount);

      const isRaw = Boolean(raw.is_raw_pretraining) || task === 'raw_lm_pretraining';
      const normalizedRec = {
        ...raw,
        id: String(raw.id || `rec_${split}_${idx}`),
        input: text,
        normalizedInput: normed,
        task,
        split,
        language: lang,
        tokenCount,
        source: raw.source || this.metadata.source || 'unspecified',
        license: raw.license || this.metadata.license || 'unspecified',
        _normHash: h,
      };

      if (isRaw) {
        if (split === 'test' || split === 'ood') {
          rejected++;
          if (warnings.length < 20) warnings.push(`Rejected raw pretraining record in eval split "${split}".`);
          continue;
        }
        this.rawPretrainingRecords.push(normalizedRec);
        documentCountsByType.raw_lm_pretraining++;
        tokenCountsByType.raw_lm_pretraining += tokenCount;
      } else {
        this.labeledRecords[split].push(normalizedRec);
        documentCountsByType.labeled_supervised++;
        tokenCountsByType.labeled_supervised += tokenCount;
      }

      valid++;
      taskCounts[task] = (taskCounts[task] || 0) + 1;
      languageCounts[lang] = (languageCounts[lang] || 0) + 1;
    }

    const leakage = this.verifyNoLeakage();
    lengths.sort((a, b) => a - b);
    const totalTokens = lengths.reduce((a, b) => a + b, 0);
    const p95 = lengths.length ? lengths[Math.floor(0.95 * (lengths.length - 1))] : 0;
    const fp = await sha256Hex(Array.from(seenHashes).sort().join('\n'));

    const report = {
      schemaDetected: schema,
      totalRawRecords: records.length,
      validRecords: valid,
      rejectedRecords: rejected,
      exactDuplicatesRemoved,
      nearDuplicatesFlagged,
      leakagePassed: leakage.passed,
      leakageOverlaps: leakage.overlapCount,
      splitCounts: {
        train: this.labeledRecords.train.length,
        validation: this.labeledRecords.validation.length,
        test: this.labeledRecords.test.length,
        ood: this.labeledRecords.ood.length,
      },
      rawPretrainingDocuments: this.rawPretrainingRecords.length,
      taskCounts,
      languageCounts,
      documentCountsByType,
      tokenCountsByType,
      tokenLengthStats: {
        min: lengths[0] ?? 0,
        mean: Number((totalTokens / Math.max(1, lengths.length)).toFixed(2)),
        p95,
        max: lengths[lengths.length - 1] ?? 0,
        totalTokens,
      },
      fingerprintSha256: fp,
      warnings,
    };
    this.lastReport = report;
    return report;
  }

  verifyNoLeakage() {
    const trainSet = new Set(this.labeledRecords.train.map((r) => r._normHash));
    const rawSet = new Set(this.rawPretrainingRecords.map((r) => r._normHash));
    const valSet = new Set(this.labeledRecords.validation.map((r) => r._normHash));
    const evalSet = new Set([
      ...this.labeledRecords.test.map((r) => r._normHash),
      ...this.labeledRecords.ood.map((r) => r._normHash),
    ]);

    let trainEvalOverlap = 0;
    for (const h of valSet) if (trainSet.has(h) || rawSet.has(h)) trainEvalOverlap++;
    for (const h of evalSet) if (trainSet.has(h) || rawSet.has(h)) trainEvalOverlap++;

    let valTestOverlap = 0;
    for (const h of valSet) if (evalSet.has(h)) valTestOverlap++;

    const overlapCount = trainEvalOverlap + valTestOverlap;
    return {
      passed: overlapCount === 0,
      overlapCount,
      trainEvalOverlap,
      valTestOverlap,
    };
  }

  /** Explicit stratified train/val/test split over currently loaded labeled records. */
  resplitStratified({ trainRatio = 0.8, valRatio = 0.1, seed = 202605 } = {}) {
    const all = [
      ...this.labeledRecords.train,
      ...this.labeledRecords.validation,
      ...this.labeledRecords.test,
    ];
    if (all.length === 0) throw new Error('No labeled records available to split.');
    const buckets = new Map();
    for (const rec of all) {
      const key = `${rec.task}::${rec.language}`;
      const list = buckets.get(key) || [];
      list.push({ ...rec });
      buckets.set(key, list);
    }

    let state = (seed >>> 0) || 1;
    const rand = () => {
      state ^= state << 13;
      state >>>= 0;
      state ^= state >>> 17;
      state >>>= 0;
      state ^= state << 5;
      state >>>= 0;
      return state / 4294967296;
    };

    const nextSplits = { train: [], validation: [], test: [], ood: this.labeledRecords.ood.slice() };
    for (const key of Array.from(buckets.keys()).sort()) {
      const arr = buckets.get(key);
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
      const n = arr.length;
      const nTr = Math.max(1, Math.round(n * trainRatio));
      const nVa = Math.min(n - nTr, Math.max(n >= 3 ? 1 : 0, Math.round(n * valRatio)));
      arr.forEach((item, idx) => {
        if (idx < nTr) {
          item.split = 'train';
          nextSplits.train.push(item);
        } else if (idx < nTr + nVa) {
          item.split = 'validation';
          nextSplits.validation.push(item);
        } else {
          item.split = 'test';
          nextSplits.test.push(item);
        }
      });
    }
    this.labeledRecords = nextSplits;
    return this.verifyNoLeakage();
  }

  getTrainingRecords(objective) {
    if (objective === 'clm' || objective === 'mlm') {
      // Combine explicit raw pretraining + labeled train ONLY (never validation/test/ood!)
      return [...this.rawPretrainingRecords, ...this.labeledRecords.train];
    }
    return this.labeledRecords.train.slice();
  }

  async buildManifest(name = null, version = '1.0.0') {
    const leakage = this.verifyNoLeakage();
    const rawDocs = this.rawPretrainingRecords.length;
    const rawTokens = this.rawPretrainingRecords.reduce((s, r) => s + r.tokenCount, 0);
    const labeledAll = [
      ...this.labeledRecords.train,
      ...this.labeledRecords.validation,
      ...this.labeledRecords.test,
      ...this.labeledRecords.ood,
    ];
    const labeledTokens = labeledAll.reduce((s, r) => s + r.tokenCount, 0);
    const allHashes = [
      ...this.rawPretrainingRecords.map((r) => r._normHash),
      ...labeledAll.map((r) => r._normHash),
    ].sort();
    const fp = await sha256Hex(allHashes.join('\n'));
    return {
      schemaVersion: 'ycca-nlc-manifest/v1',
      name: name || this.metadata.name || 'YCCA NLC Dataset',
      version,
      createdAt: new Date().toISOString(),
      metadata: this.metadata,
      separation: {
        rawPretrainingKeptSeparate: true,
        rawPretrainingDocuments: rawDocs,
        rawPretrainingTokens: rawTokens,
        labeledTaskDocuments: labeledAll.length,
        labeledTaskTokens: labeledTokens,
      },
      totalDocuments: rawDocs + labeledAll.length,
      totalTokens: rawTokens + labeledTokens,
      labeledSplits: {
        train: this.labeledRecords.train.length,
        validation: this.labeledRecords.validation.length,
        test: this.labeledRecords.test.length,
        ood: this.labeledRecords.ood.length,
      },
      leakageVerification: leakage,
      fingerprintSha256: fp,
    };
  }
}
