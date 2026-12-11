/**
 * Subsystem 1: Persian-first Bilingual Subword Tokenizer
 * Exact feature & JSON-format parity with python/nlc_hybrid/tokenizer.py.
 */

import { SPECIAL, SPECIAL_IDS } from './constants.js';

const PERSIAN_DIGITS = '۰۱۲۳۴۵۶۷۸۹';
const ARABIC_DIGITS = '٠١٢٣٤٥٦٧٨٩';
const ASCII_BASE = "abcdefghijklmnopqrstuvwxyz0123456789.,!?;:'\"()-_/+*=@#%&$ ";
const PERSIAN_BASE =
  'ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآأإؤئةًٌٍَُِّْ،؛؟«»۰۱۲۳۴۵۶۷۸۹';

export function normalizePersianText(text) {
  let t = (text || '').normalize('NFC');
  t = t
    .replace(/\u064a/g, '\u06cc') // ي -> ی
    .replace(/\u0649/g, '\u06cc') // ى -> ی
    .replace(/\u0643/g, '\u06a9') // ك -> ک
    .replace(/\u0629/g, '\u0647') // ة -> ه
    .replace(/\u06c0/g, '\u0647') // ۀ -> ه
    .replace(/\u0623/g, '\u0627') // أ -> ا
    .replace(/\u0625/g, '\u0627') // إ -> ا
    .replace(/\u0624/g, '\u0648') // ؤ -> و
    .replace(/،/g, ' , ')
    .replace(/؛/g, ' ; ')
    .replace(/؟/g, ' ? ');
  // Strip tatweel & invisible zero-width chars EXCEPT ZWNJ (\u200c)
  t = t.replace(/[\u0640\u200b\ufeff]/g, '');
  for (let i = 0; i < 10; i++) {
    t = t.replaceAll(PERSIAN_DIGITS[i], String(i)).replaceAll(ARABIC_DIGITS[i], String(i));
  }
  t = t.replace(/[A-Z]+/g, (m) => m.toLowerCase());
  t = t.replace(/([.,!?;:()"'])/g, ' $1 ');
  t = t.replace(/\s+/g, ' ').trim();
  return t;
}

export class BilingualTokenizer {
  constructor(vocabCapacity = 2048) {
    this.vocabCapacity = vocabCapacity;
    this.idToToken = [];
    this.tokenToId = new Map();
    this.merges = [];
    this.mergeRanks = new Map();
    this._initBaseInventory();
  }

  _initBaseInventory() {
    for (const tok of Object.values(SPECIAL)) this._addTokenInternal(tok);
    for (const ch of ASCII_BASE) {
      this._addTokenInternal(ch);
      this._addTokenInternal(`\u2581${ch}`);
    }
    for (const ch of PERSIAN_BASE) {
      this._addTokenInternal(ch);
      this._addTokenInternal(`\u2581${ch}`);
    }
  }

  _addTokenInternal(tok) {
    if (this.tokenToId.has(tok)) return this.tokenToId.get(tok);
    if (this.idToToken.length >= this.vocabCapacity) return SPECIAL_IDS.UNK;
    const id = this.idToToken.length;
    this.idToToken.push(tok);
    this.tokenToId.set(tok, id);
    return id;
  }

  get vocabSize() {
    return this.idToToken.length;
  }

  detectLanguage(text) {
    const fa = (text.match(/[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/g) || []).length;
    const en = (text.match(/[a-zA-Z]/g) || []).length;
    if (fa > 0 && en > 0) return 'mixed';
    if (fa > 0) return 'fa';
    return 'en';
  }

  preTokenize(text) {
    const normed = normalizePersianText(text);
    if (!normed) return [];
    const pieces = [];
    for (const word of normed.split(' ')) {
      if (!word) continue;
      if (word.includes('\u200c')) {
        const parts = word.split('\u200c').filter(Boolean);
        for (let i = 0; i < parts.length; i++) {
          pieces.push(i === 0 ? `\u2581${parts[i]}` : parts[i]);
          if (i < parts.length - 1) pieces.push(SPECIAL.ZWNJ);
        }
      } else {
        pieces.push(`\u2581${word}`);
      }
    }
    return pieces;
  }

  _wordToSymbols(word) {
    if (word === SPECIAL.ZWNJ) return [SPECIAL.ZWNJ];
    if (word.startsWith('\u2581') && word.length > 1) {
      const chars = Array.from(word.slice(1));
      return [`\u2581${chars[0]}`, ...chars.slice(1)];
    }
    return Array.from(word);
  }

  _applyBPE(word) {
    if (word === SPECIAL.ZWNJ) return [SPECIAL.ZWNJ];
    if (this.tokenToId.has(word)) return [word];
    let syms = this._wordToSymbols(word);
    while (syms.length > 1) {
      let bestPos = -1;
      let bestRank = Infinity;
      for (let i = 0; i < syms.length - 1; i++) {
        const key = `${syms[i]}\u0000${syms[i + 1]}`;
        const rank = this.mergeRanks.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPos = i;
        }
      }
      if (bestPos === -1) break;
      syms = [
        ...syms.slice(0, bestPos),
        syms[bestPos] + syms[bestPos + 1],
        ...syms.slice(bestPos + 2),
      ];
    }
    return syms;
  }

  expandVocabulary(texts, maxNewTokens = 256) {
    const wordCounts = new Map();
    for (const t of texts) {
      for (const w of this.preTokenize(t)) {
        wordCounts.set(w, (wordCounts.get(w) || 0) + 1);
      }
    }

    const added = [];
    for (const w of wordCounts.keys()) {
      for (const sym of this._wordToSymbols(w)) {
        if (!this.tokenToId.has(sym) && this.idToToken.length < this.vocabCapacity) {
          const tid = this._addTokenInternal(sym);
          if (tid !== SPECIAL_IDS.UNK) {
            added.push({ tokenId: tid, token: sym, constituentIds: [SPECIAL_IDS.UNK] });
          }
        }
      }
    }

    const wordSyms = new Map();
    for (const w of wordCounts.keys()) wordSyms.set(w, this._applyBPE(w));

    let created = 0;
    while (created < maxNewTokens && this.idToToken.length < this.vocabCapacity) {
      const pairCounts = new Map();
      for (const [w, freq] of wordCounts.entries()) {
        const syms = wordSyms.get(w);
        for (let i = 0; i < syms.length - 1; i++) {
          if (syms[i] === SPECIAL.ZWNJ || syms[i + 1] === SPECIAL.ZWNJ) continue;
          const key = `${syms[i]}\u0000${syms[i + 1]}`;
          pairCounts.set(key, (pairCounts.get(key) || 0) + freq);
        }
      }
      if (pairCounts.size === 0) break;
      let bestKey = null;
      let bestFreq = 0;
      for (const [k, f] of pairCounts.entries()) {
        if (f > bestFreq) {
          bestFreq = f;
          bestKey = k;
        }
      }
      if (!bestKey || bestFreq < 2) break;
      const [a, b] = bestKey.split('\u0000');
      const merged = a + b;
      const cidA = this.tokenToId.get(a) ?? SPECIAL_IDS.UNK;
      const cidB = this.tokenToId.get(b) ?? SPECIAL_IDS.UNK;
      this.mergeRanks.set(bestKey, this.merges.length);
      this.merges.push([a, b]);
      if (!this.tokenToId.has(merged)) {
        const tid = this._addTokenInternal(merged);
        if (tid === SPECIAL_IDS.UNK) break;
        added.push({ tokenId: tid, token: merged, constituentIds: [cidA, cidB] });
        created++;
      }
      for (const [w, syms] of wordSyms.entries()) {
        if (syms.length < 2) continue;
        const next = [];
        for (let i = 0; i < syms.length; ) {
          if (i < syms.length - 1 && syms[i] === a && syms[i + 1] === b) {
            next.push(merged);
            i += 2;
          } else {
            next.push(syms[i]);
            i += 1;
          }
        }
        wordSyms.set(w, next);
      }
    }
    return added;
  }

  encode(text, { addBos = true, addEos = true, addLangTag = true, maxLen = 128 } = {}) {
    const ids = [];
    if (addBos) ids.push(SPECIAL_IDS.BOS);
    if (addLangTag) {
      const lang = this.detectLanguage(text);
      ids.push(lang === 'fa' ? SPECIAL_IDS.FA : SPECIAL_IDS.EN);
    }
    const limit = addEos ? maxLen - 1 : maxLen;
    for (const w of this.preTokenize(text)) {
      for (const tok of this._applyBPE(w)) {
        const tid = this.tokenToId.get(tok);
        if (tid !== undefined) {
          ids.push(tid);
        } else {
          for (const ch of tok) ids.push(this.tokenToId.get(ch) ?? SPECIAL_IDS.UNK);
        }
        if (ids.length >= limit) break;
      }
      if (ids.length >= limit) break;
    }
    if (addEos && ids.length < maxLen) ids.push(SPECIAL_IDS.EOS);
    return ids;
  }

  decode(ids, skipSpecial = true) {
    const skip = new Set([SPECIAL_IDS.PAD, SPECIAL_IDS.BOS, SPECIAL_IDS.EOS, SPECIAL_IDS.EN, SPECIAL_IDS.FA]);
    const out = [];
    for (const idx of ids) {
      if (skipSpecial && skip.has(idx)) continue;
      const tok = idx >= 0 && idx < this.idToToken.length ? this.idToToken[idx] : SPECIAL.UNK;
      out.push(tok === SPECIAL.ZWNJ ? '\u200c' : tok);
    }
    return out.join('').replaceAll('\u2581', ' ').trim();
  }

  serialize() {
    return {
      version: '1.1',
      vocab: this.idToToken.slice(),
      merges: this.merges.map(([a, b]) => [a, b]),
      vocabCapacity: this.vocabCapacity,
    };
  }

  static deserialize(payload) {
    const tok = new BilingualTokenizer(payload.vocabCapacity || 2048);
    tok.idToToken = (payload.vocab || []).slice();
    tok.tokenToId = new Map();
    tok.idToToken.forEach((t, i) => tok.tokenToId.set(t, i));
    tok.merges = (payload.merges || []).map(([a, b]) => [a, b]);
    tok.mergeRanks = new Map();
    tok.merges.forEach(([a, b], i) => tok.mergeRanks.set(`${a}\u0000${b}`, i));
    return tok;
  }
}
