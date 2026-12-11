"""YCCA NLC Hybrid-Plus Dataset Manager (JSON, JSONL, CSV, TXT).

Handles schema detection, Persian normalization, exact & near-duplicate detection,
leakage verification, explicit deterministic splits, SHA-256 fingerprinting,
and versioned dataset manifests. Never silently falls back across splits/datasets.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .tokenizer import BilingualTokenizer, normalize_persian_text

VALID_TASKS = {
    "raw_lm_pretraining",
    "semantic_learning",
    "relation_extraction",
    "reasoning",
    "contextual_qa",
    "uncertainty",
    "instruction_following",
    "bilingual_parallel",
    # Legacy v1.0 task aliases
    "vocabulary",
    "sentence",
    "paragraph",
    "qa",
    "translation",
    "contextual",
    "negative_examples",
}

EVAL_SPLITS = {"validation", "val", "test", "ood"}


def normalize_split_name(split: Optional[str]) -> str:
    s = (split or "train").strip().lower()
    if s in {"val", "validation"}:
        return "validation"
    if s in {"test", "ood"}:
        return s
    if s == "train":
        return "train"
    raise ValueError(f"Unsupported split '{split}'. Expected train, validation/val, test, or ood.")


def char_ngrams(text: str, n: int = 3) -> Set[str]:
    normed = normalize_persian_text(text)
    if len(normed) <= n:
        return {normed} if normed else set()
    return {normed[i : i + n] for i in range(len(normed) - n + 1)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / max(1, union)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class DatasetReport:
    schema_detected: str
    total_raw_records: int
    valid_records: int
    rejected_records: int
    exact_duplicates_removed: int
    near_duplicates_flagged: int
    leakage_passed: bool
    leakage_overlaps: int
    split_counts: Dict[str, int]
    task_counts: Dict[str, int]
    language_counts: Dict[str, int]
    document_counts_by_type: Dict[str, int]
    token_counts_by_type: Dict[str, int]
    token_length_stats: Dict[str, float]
    fingerprint_sha256: str
    warnings: List[str] = field(default_factory=list)


class HybridDatasetManager:
    """Dataset ingestion, validation, deduplication, splitting, and manifest builder."""

    def __init__(self, tokenizer: Optional[BilingualTokenizer] = None) -> None:
        self.tokenizer = tokenizer or BilingualTokenizer(vocab_capacity=8192)
        self.raw_pretraining_records: List[Dict[str, Any]] = []
        self.labeled_records: Dict[str, List[Dict[str, Any]]] = {
            "train": [],
            "validation": [],
            "test": [],
            "ood": [],
        }
        self.metadata: Dict[str, Any] = {}

    @staticmethod
    def detect_format_and_parse(raw_text: str, filename: str = "") -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        ext = Path(filename).suffix.lower() if filename else ""
        stripped = raw_text.lstrip()
        if ext == ".jsonl" or (ext not in {".csv", ".txt"} and "\n" in stripped and stripped.startswith("{") and not stripped.rstrip().endswith("}")):
            rows = []
            for line_no, line in enumerate(raw_text.splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"JSONL line {line_no} must be a JSON object")
                rows.append(obj)
            return "jsonl", rows, {"source": filename or "inline.jsonl", "license": "unspecified"}

        if ext == ".json" or stripped.startswith("{") or stripped.startswith("["):
            payload = json.loads(raw_text)
            if isinstance(payload, list):
                return "json_array", payload, {"source": filename or "inline.json", "license": "unspecified"}
            if isinstance(payload, dict):
                if payload.get("schema_version") == "1.0" and isinstance(payload.get("examples"), list):
                    meta = {
                        "name": payload.get("name", "Legacy v1.0 Dataset"),
                        "source": payload.get("source", filename or "inline.json"),
                        "license": payload.get("license", "unspecified"),
                        "default_split": payload.get("split", "train"),
                        "default_task": payload.get("task", "semantic_learning"),
                        "default_language": payload.get("language", "bilingual"),
                    }
                    return "ycca-nlc-v1.0", payload["examples"], meta
                if payload.get("schemaVersion") == "ycca-nlc-dataset/v2" and isinstance(payload.get("records"), list):
                    meta = dict(payload.get("metadata", {}))
                    return "ycca-nlc-dataset/v2", payload["records"], meta
                if payload.get("schemaVersion") == "ycca-apca-dataset/v2" and isinstance(payload.get("samples"), list):
                    meta = dict(payload.get("metadata", {}))
                    converted = [
                        {
                            "id": s["id"],
                            "input": s["prompt"],
                            "target": s.get("expectedAnswer", ""),
                            "split": s.get("split", "train"),
                            "task": "contextual_qa",
                            "category": s.get("domain", "general_concept"),
                        }
                        for s in payload["samples"]
                    ]
                    return "ycca-apca-dataset/v2", converted, meta
                raise ValueError("Unrecognized JSON dataset schema.")

        if ext == ".csv" or ("," in raw_text.splitlines()[0] and "input" in raw_text.splitlines()[0].lower()):
            reader = csv.DictReader(io.StringIO(raw_text))
            rows = [dict(r) for r in reader]
            return "csv", rows, {"source": filename or "inline.csv", "license": "unspecified"}

        # Plain TXT: one document per non-empty line, strictly assigned to raw_lm_pretraining
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        rows = [
            {
                "id": f"txt_{i:06d}",
                "input": ln,
                "task": "raw_lm_pretraining",
                "split": "train",
                "is_raw_pretraining": True,
            }
            for i, ln in enumerate(lines)
        ]
        return "txt_raw_lm", rows, {"source": filename or "inline.txt", "license": "unspecified"}

    def ingest_records(
        self,
        records: Sequence[Dict[str, Any]],
        default_split: Optional[str] = None,
        default_task: str = "semantic_learning",
        metadata: Optional[Dict[str, Any]] = None,
        deduplicate: bool = True,
        near_dup_threshold: float = 0.88,
        check_near_dups_limit: int = 2000,
    ) -> DatasetReport:
        if not records:
            raise ValueError("Dataset contains 0 records. Zero silent fallback permitted.")

        self.metadata = {
            "source": (metadata or {}).get("source", "unspecified"),
            "license": (metadata or {}).get("license", "unspecified"),
            "author": (metadata or {}).get("author", "unknown"),
            **(metadata or {}),
        }

        seen_hashes: Set[str] = set()
        for sp_list in self.labeled_records.values():
            for rec in sp_list:
                seen_hashes.add(rec["_norm_hash"])
        for rec in self.raw_pretraining_records:
            seen_hashes.add(rec["_norm_hash"])

        valid = 0
        rejected = 0
        exact_dups = 0
        near_dups = 0
        warnings: List[str] = []

        ngram_index: List[Tuple[str, Set[str]]] = []
        lengths: List[int] = []
        task_counts: Counter = Counter()
        lang_counts: Counter = Counter()
        doc_counts_type: Counter = Counter()
        tok_counts_type: Counter = Counter()

        for idx, raw in enumerate(records):
            if not isinstance(raw, dict):
                rejected += 1
                continue
            text = str(raw.get("input") or raw.get("text") or raw.get("prompt") or "").strip()
            if not text:
                rejected += 1
                continue
            normed = normalize_persian_text(text)
            if not normed:
                rejected += 1
                continue

            h = sha256_text(normed)
            if deduplicate and h in seen_hashes:
                exact_dups += 1
                continue
            seen_hashes.add(h)

            if len(ngram_index) < check_near_dups_limit:
                grams = char_ngrams(normed, 3)
                is_near = any(jaccard(grams, g2) >= near_dup_threshold for _, g2 in ngram_index)
                if is_near:
                    near_dups += 1
                ngram_index.append((h, grams))

            task = str(raw.get("task") or default_task or "semantic_learning")
            if task not in VALID_TASKS:
                rejected += 1
                warnings.append(f"Record {idx}: invalid task '{task}'")
                continue

            split = normalize_split_name(raw.get("split") or default_split or "train")
            lang = raw.get("language") or self.tokenizer.detect_language(normed)
            tok_ids = self.tokenizer.encode(normed, add_bos=True, add_eos=True, max_len=256)
            tok_len = len(tok_ids)
            lengths.append(tok_len)

            is_raw = bool(raw.get("is_raw_pretraining")) or task == "raw_lm_pretraining"
            normalized_rec = {
                **raw,
                "id": str(raw.get("id") or f"rec_{split}_{idx:06d}"),
                "input": text,
                "normalizedInput": normed,
                "task": task,
                "split": split,
                "language": lang,
                "tokenCount": tok_len,
                "source": raw.get("source", self.metadata.get("source", "unspecified")),
                "license": raw.get("license", self.metadata.get("license", "unspecified")),
                "_norm_hash": h,
            }

            if is_raw:
                if split in {"test", "ood"}:
                    rejected += 1
                    warnings.append(f"Rejected raw pretraining record in eval split '{split}'.")
                    continue
                self.raw_pretraining_records.append(normalized_rec)
                doc_counts_type["raw_lm_pretraining"] += 1
                tok_counts_type["raw_lm_pretraining"] += tok_len
            else:
                self.labeled_records[split].append(normalized_rec)
                doc_counts_type["labeled_supervised"] += 1
                tok_counts_type["labeled_supervised"] += tok_len

            valid += 1
            task_counts[task] += 1
            lang_counts[lang] += 1

        leak = self.verify_no_leakage()
        lengths_sorted = sorted(lengths)
        p95 = lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))] if lengths_sorted else 0

        all_hashes = sorted(seen_hashes)
        fp = hashlib.sha256("\n".join(all_hashes).encode("utf-8")).hexdigest()

        return DatasetReport(
            schema_detected=self.metadata.get("schema", "detected"),
            total_raw_records=len(records),
            valid_records=valid,
            rejected_records=rejected,
            exact_duplicates_removed=exact_dups,
            near_duplicates_flagged=near_dups,
            leakage_passed=leak["passed"],
            leakage_overlaps=leak["overlap_count"],
            split_counts={k: len(v) for k, v in self.labeled_records.items()},
            task_counts=dict(task_counts),
            language_counts=dict(lang_counts),
            document_counts_by_type=dict(doc_counts_type),
            token_counts_by_type=dict(tok_counts_type),
            token_length_stats={
                "min": float(lengths_sorted[0]) if lengths_sorted else 0.0,
                "mean": float(sum(lengths_sorted) / max(1, len(lengths_sorted))),
                "p95": float(p95),
                "max": float(lengths_sorted[-1]) if lengths_sorted else 0.0,
                "totalTokens": float(sum(lengths_sorted)),
            },
            fingerprint_sha256=fp,
            warnings=warnings[:20],
        )

    def verify_no_leakage(self) -> Dict[str, Any]:
        train_hashes = {r["_norm_hash"] for r in self.labeled_records["train"]}
        raw_hashes = {r["_norm_hash"] for r in self.raw_pretraining_records}
        val_hashes = {r["_norm_hash"] for r in self.labeled_records["validation"]}
        eval_hashes = {
            r["_norm_hash"]
            for sp in ("test", "ood")
            for r in self.labeled_records[sp]
        }

        train_eval_overlap = (train_hashes | raw_hashes) & (val_hashes | eval_hashes)
        val_test_overlap = val_hashes & eval_hashes
        overlaps = train_eval_overlap | val_test_overlap
        return {
            "passed": len(overlaps) == 0,
            "overlap_count": len(overlaps),
            "train_eval_overlap": len(train_eval_overlap),
            "val_test_overlap": len(val_test_overlap),
        }

    def split_records_stratified(
        self,
        records: Sequence[Dict[str, Any]],
        train_ratio: float = 0.85,
        val_ratio: float = 0.075,
        seed: int = 202605,
    ) -> Dict[str, List[Dict[str, Any]]]:
        rng = random.Random(seed)
        buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for rec in records:
            key = (str(rec.get("task", "general")), str(rec.get("language", "fa")))
            buckets.setdefault(key, []).append(dict(rec))

        splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
        for key in sorted(buckets.keys()):
            items = buckets[key]
            rng.shuffle(items)
            n = len(items)
            n_tr = max(1, int(round(n * train_ratio)))
            n_va = max(0, int(round(n * val_ratio)))
            if n_tr + n_va > n:
                n_va = max(0, n - n_tr)
            for i, item in enumerate(items):
                if i < n_tr:
                    item["split"] = "train"
                    splits["train"].append(item)
                elif i < n_tr + n_va:
                    item["split"] = "validation"
                    splits["validation"].append(item)
                else:
                    item["split"] = "test"
                    splits["test"].append(item)
        return splits

    def build_manifest(self, name: str, version: str = "1.0.0") -> Dict[str, Any]:
        leak = self.verify_no_leakage()
        raw_docs = len(self.raw_pretraining_records)
        raw_tokens = sum(r["tokenCount"] for r in self.raw_pretraining_records)
        labeled_docs = sum(len(v) for v in self.labeled_records.values())
        labeled_tokens = sum(r["tokenCount"] for v in self.labeled_records.values() for r in v)

        by_task: Counter = Counter()
        tokens_by_task: Counter = Counter()
        for r in self.raw_pretraining_records:
            by_task[r["task"]] += 1
            tokens_by_task[r["task"]] += r["tokenCount"]
        for sp_rows in self.labeled_records.values():
            for r in sp_rows:
                by_task[r["task"]] += 1
                tokens_by_task[r["task"]] += r["tokenCount"]

        all_hashes = sorted(
            [r["_norm_hash"] for r in self.raw_pretraining_records]
            + [r["_norm_hash"] for v in self.labeled_records.values() for r in v]
        )
        fp = hashlib.sha256("\n".join(all_hashes).encode("utf-8")).hexdigest()

        return {
            "schemaVersion": "ycca-nlc-manifest/v1",
            "name": name,
            "version": version,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "metadata": self.metadata,
            "separation": {
                "rawPretrainingKeptSeparate": True,
                "rawPretrainingDocuments": raw_docs,
                "rawPretrainingTokens": raw_tokens,
                "labeledTaskDocuments": labeled_docs,
                "labeledTaskTokens": labeled_tokens,
            },
            "totalDocuments": raw_docs + labeled_docs,
            "totalTokens": raw_tokens + labeled_tokens,
            "documentsByTask": dict(by_task),
            "tokensByTask": dict(tokens_by_task),
            "labeledSplits": {k: len(v) for k, v in self.labeled_records.items()},
            "leakageVerification": leak,
            "fingerprintSha256": fp,
        }
