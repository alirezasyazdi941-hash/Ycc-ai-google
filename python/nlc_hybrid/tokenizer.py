"""Persian-first Bilingual Subword Tokenizer (compatible with browser NLC JSON format)."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

SPECIAL_TOKENS = {
    "PAD": "<pad>",
    "UNK": "<unk>",
    "BOS": "<bos>",
    "EOS": "<eos>",
    "MASK": "<mask>",
    "SEP": "<sep>",
    "EN": "<en>",
    "FA": "<fa>",
    "ZWNJ": "<zwnj>",
    "ANS": "<ans>",
}

SPECIAL_IDS = {
    "PAD": 0,
    "UNK": 1,
    "BOS": 2,
    "EOS": 3,
    "MASK": 4,
    "SEP": 5,
    "EN": 6,
    "FA": 7,
    "ZWNJ": 8,
    "ANS": 9,
}

_PERSIAN_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_RE = re.compile(r"[a-zA-Z]")

_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"

_ASCII_BASE = "abcdefghijklmnopqrstuvwxyz0123456789.,!?;:'\"()-_/+*=@#%&$ "
_PERSIAN_BASE = (
    "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
    "آأإؤئةًٌٍَُِّْ،؛؟«»۰۱۲۳۴۵۶۷۸۹"
)


def normalize_persian_text(text: str) -> str:
    """Normalize Persian & English text deterministically while preserving ZWNJ."""
    t = unicodedata.normalize("NFC", text or "")
    # Unify Arabic variants into standard Persian characters
    t = (
        t.replace("\u064a", "\u06cc")  # ي -> ی
        .replace("\u0649", "\u06cc")  # ى -> ی
        .replace("\u0643", "\u06a9")  # ك -> ک
        .replace("\u0629", "\u0647")  # ة -> ه
        .replace("\u06c0", "\u0647")  # ۀ -> ه
        .replace("\u0623", "\u0627")  # أ -> ا
        .replace("\u0625", "\u0627")  # إ -> ا
        .replace("\u0624", "\u0648")  # ؤ -> و
        .replace("،", " , ")
        .replace("؛", " ; ")
        .replace("؟", " ? ")
    )
    # Remove tatweel/kashida & invisible formatting chars except ZWNJ (\u200c)
    t = t.replace("\u0640", "").replace("\u200b", "").replace("\ufeff", "")
    for idx in range(10):
        t = t.replace(_PERSIAN_DIGITS[idx], str(idx)).replace(_ARABIC_DIGITS[idx], str(idx))
    t = re.sub(r"[A-Z]+", lambda m: m.group(0).lower(), t)
    t = re.sub(r"([.,!?;:()\"'])", r" \1 ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class BilingualTokenizer:
    """Persian-first bilingual BPE tokenizer matching the browser NLC format."""

    def __init__(self, vocab_capacity: int = 2048) -> None:
        self.vocab_capacity = vocab_capacity
        self.id_to_token: List[str] = []
        self.token_to_id: Dict[str, int] = {}
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self._init_base_inventory()

    def _init_base_inventory(self) -> None:
        for tok in SPECIAL_TOKENS.values():
            self._add_token_internal(tok)
        for ch in _ASCII_BASE:
            self._add_token_internal(ch)
            self._add_token_internal(f"\u2581{ch}")
        for ch in _PERSIAN_BASE:
            self._add_token_internal(ch)
            self._add_token_internal(f"\u2581{ch}")

    def _add_token_internal(self, tok: str) -> int:
        if tok in self.token_to_id:
            return self.token_to_id[tok]
        if len(self.id_to_token) >= self.vocab_capacity:
            return SPECIAL_IDS["UNK"]
        idx = len(self.id_to_token)
        self.id_to_token.append(tok)
        self.token_to_id[tok] = idx
        return idx

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def detect_language(self, text: str) -> str:
        fa = len(_PERSIAN_RE.findall(text))
        en = len(_LATIN_RE.findall(text))
        if fa > 0 and en > 0:
            return "mixed"
        if fa > 0:
            return "fa"
        return "en"

    def pre_tokenize(self, text: str) -> List[str]:
        normed = normalize_persian_text(text)
        if not normed:
            return []
        pieces: List[str] = []
        for word in normed.split(" "):
            if not word:
                continue
            if "\u200c" in word:
                parts = [p for p in word.split("\u200c") if p]
                for idx, part in enumerate(parts):
                    pieces.append(f"\u2581{part}" if idx == 0 else part)
                    if idx < len(parts) - 1:
                        pieces.append(SPECIAL_TOKENS["ZWNJ"])
            else:
                pieces.append(f"\u2581{word}")
        return pieces

    def _word_to_symbols(self, word: str) -> List[str]:
        if word == SPECIAL_TOKENS["ZWNJ"]:
            return [SPECIAL_TOKENS["ZWNJ"]]
        if word.startswith("\u2581") and len(word) > 1:
            chars = list(word[1:])
            return [f"\u2581{chars[0]}", *chars[1:]]
        return list(word)

    def _apply_bpe(self, word: str) -> List[str]:
        if word == SPECIAL_TOKENS["ZWNJ"]:
            return [SPECIAL_TOKENS["ZWNJ"]]
        if word in self.token_to_id:
            return [word]
        syms = self._word_to_symbols(word)
        while len(syms) > 1:
            best_pos = -1
            best_rank = 10**12
            for i in range(len(syms) - 1):
                rank = self.merge_ranks.get((syms[i], syms[i + 1]))
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pos = i
            if best_pos == -1:
                break
            merged = syms[best_pos] + syms[best_pos + 1]
            syms = syms[:best_pos] + [merged] + syms[best_pos + 2 :]
        return syms

    def expand_vocabulary(self, texts: Sequence[str], max_new_tokens: int = 256) -> List[Dict]:
        word_counts: Dict[str, int] = {}
        for text in texts:
            for w in self.pre_tokenize(text):
                word_counts[w] = word_counts.get(w, 0) + 1

        added: List[Dict] = []
        for w in word_counts:
            for sym in self._word_to_symbols(w):
                if sym not in self.token_to_id and len(self.id_to_token) < self.vocab_capacity:
                    tid = self._add_token_internal(sym)
                    if tid != SPECIAL_IDS["UNK"]:
                        added.append({"tokenId": tid, "token": sym, "constituentIds": [SPECIAL_IDS["UNK"]]})

        word_syms: Dict[str, List[str]] = {w: self._apply_bpe(w) for w in word_counts}
        created = 0
        while created < max_new_tokens and len(self.id_to_token) < self.vocab_capacity:
            pair_counts: Dict[Tuple[str, str], int] = {}
            for w, freq in word_counts.items():
                syms = word_syms[w]
                for i in range(len(syms) - 1):
                    a, b = syms[i], syms[i + 1]
                    if a == SPECIAL_TOKENS["ZWNJ"] or b == SPECIAL_TOKENS["ZWNJ"]:
                        continue
                    pair = (a, b)
                    pair_counts[pair] = pair_counts.get(pair, 0) + freq
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: kv[1])
            if best_freq < 2:
                break
            merged = best_pair[0] + best_pair[1]
            cid_a = self.token_to_id.get(best_pair[0], SPECIAL_IDS["UNK"])
            cid_b = self.token_to_id.get(best_pair[1], SPECIAL_IDS["UNK"])
            self.merge_ranks[best_pair] = len(self.merges)
            self.merges.append(best_pair)
            if merged not in self.token_to_id:
                tid = self._add_token_internal(merged)
                if tid == SPECIAL_IDS["UNK"]:
                    break
                added.append({"tokenId": tid, "token": merged, "constituentIds": [cid_a, cid_b]})
                created += 1
            for w, syms in word_syms.items():
                if len(syms) < 2:
                    continue
                new_syms: List[str] = []
                i = 0
                while i < len(syms):
                    if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best_pair:
                        new_syms.append(merged)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                word_syms[w] = new_syms
        return added

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        add_lang_tag: bool = True,
        max_len: int = 128,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(SPECIAL_IDS["BOS"])
        if add_lang_tag:
            lang = self.detect_language(text)
            ids.append(SPECIAL_IDS["FA"] if lang == "fa" else SPECIAL_IDS["EN"])
        limit = max_len - 1 if add_eos else max_len
        for w in self.pre_tokenize(text):
            for tok in self._apply_bpe(w):
                tid = self.token_to_id.get(tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in tok:
                        ids.append(self.token_to_id.get(ch, SPECIAL_IDS["UNK"]))
                if len(ids) >= limit:
                    break
            if len(ids) >= limit:
                break
        if add_eos and len(ids) < max_len:
            ids.append(SPECIAL_IDS["EOS"])
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        skip = {SPECIAL_IDS["PAD"], SPECIAL_IDS["BOS"], SPECIAL_IDS["EOS"], SPECIAL_IDS["EN"], SPECIAL_IDS["FA"]}
        out: List[str] = []
        for idx in ids:
            if skip_special and idx in skip:
                continue
            tok = self.id_to_token[idx] if 0 <= idx < len(self.id_to_token) else SPECIAL_TOKENS["UNK"]
            out.append("\u200c" if tok == SPECIAL_TOKENS["ZWNJ"] else tok)
        return "".join(out).replace("\u2581", " ").strip()

    def serialize(self) -> Dict:
        return {
            "version": "1.1",
            "vocab": list(self.id_to_token),
            "merges": [[a, b] for a, b in self.merges],
            "vocabCapacity": self.vocab_capacity,
        }

    @classmethod
    def deserialize(cls, payload: Dict) -> "BilingualTokenizer":
        tok = cls(int(payload["vocabCapacity"]))
        tok.id_to_token = list(payload["vocab"])
        tok.token_to_id = {t: i for i, t in enumerate(tok.id_to_token)}
        tok.merges = [(a, b) for a, b in payload.get("merges", [])]
        tok.merge_ranks = {pair: idx for idx, pair in enumerate(tok.merges)}
        return tok
