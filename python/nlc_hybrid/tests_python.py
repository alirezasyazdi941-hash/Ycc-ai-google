#!/usr/bin/env python3
"""Automated Python unit & integration tests for python/nlc_hybrid."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.nlc_hybrid.continual import ContinualLearningController, ExperienceReplayBuffer, VerifiedExperienceRecord
from python.nlc_hybrid.dataset_manager import HybridDatasetManager
from python.nlc_hybrid.evaluate import expected_calibration_error, holm_bonferroni, paired_t_test
from python.nlc_hybrid.export_onnx import build_nlc_head_onnx_bytes, validate_onnx_binary
from python.nlc_hybrid.tokenizer import SPECIAL_IDS, BilingualTokenizer, normalize_persian_text


class TestNLCHybridPython(unittest.TestCase):
    def test_persian_normalization_and_zwnj(self) -> None:
        raw = "مي\u200cخواهم كتاب كودك را با ۱۲۳ بخوانم"
        norm = normalize_persian_text(raw)
        self.assertIn("ی", norm)
        self.assertIn("ک", norm)
        self.assertIn("123", norm)
        self.assertIn("\u200c", norm)
        tok = BilingualTokenizer(vocab_capacity=2048)
        ids = tok.encode(raw)
        self.assertIn(SPECIAL_IDS["ZWNJ"], ids)
        dec = tok.decode(ids)
        self.assertIn("\u200c", dec)

    def test_vocab_expansion_non_destructive(self) -> None:
        tok = BilingualTokenizer(vocab_capacity=2048)
        sample = "مدل عصبی فارسی بسیار دقیق است"
        before = tok.encode(sample)
        self.assertGreater(len(before), 4)
        added = tok.expand_vocabulary([sample] * 8, max_new_tokens=16)
        self.assertGreater(len(added), 0)
        restored = BilingualTokenizer.deserialize(tok.serialize())
        self.assertEqual(restored.vocab_size, tok.vocab_size)
        self.assertEqual(restored.encode(sample), tok.encode(sample))

    def test_dataset_formats_and_leakage_guard(self) -> None:
        dm = HybridDatasetManager()
        jsonl_text = "\n".join([
            json.dumps({"id": "1", "input": "پرنده در آسمان پرواز مي\u200cکند.", "task": "semantic_learning", "split": "train"}),
            json.dumps({"id": "2", "input": "پرنده در آسمان پرواز می‌كند.", "task": "semantic_learning", "split": "train"}),  # exact dup after Arabic ي/ك normalization
            json.dumps({"id": "3", "input": "عقاب یک پرنده شکاری است.", "task": "relation_extraction", "split": "validation"}),
            json.dumps({"id": "4", "input": "آیا آب در صفر درجه منجمد می‌شود؟", "task": "reasoning", "split": "test"}),
        ])
        fmt, rows, meta = HybridDatasetManager.detect_format_and_parse(jsonl_text, "test.jsonl")
        self.assertEqual(fmt, "jsonl")
        rep = dm.ingest_records(rows, metadata=meta)
        self.assertEqual(rep.exact_duplicates_removed, 1)
        self.assertTrue(rep.leakage_passed)

        # Explicitly inject leakage and verify detection
        dm.labeled_records["train"].append(dict(dm.labeled_records["test"][0], split="train"))
        leak = dm.verify_no_leakage()
        self.assertFalse(leak["passed"])
        self.assertGreaterEqual(leak["overlap_count"], 1)

    def test_200k_manifest_integrity(self) -> None:
        manifest_path = ROOT / "datasets" / "nlc_200k" / "manifest.v1.json"
        self.assertTrue(manifest_path.exists(), "Run build_200k_corpus.py first")
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(m["totalDocuments"], 200000)
        self.assertEqual(m["rawPretrainingDocuments"], 80000)
        self.assertEqual(m["labeledTaskDocuments"], 120000)
        self.assertTrue(m["rawPretrainingSeparated"])
        self.assertTrue(m["leakageCheck"]["passed"])
        self.assertEqual(m["leakageCheck"]["crossSplitOverlaps"], 0)
        self.assertGreater(m["totalTokens"], 1_000_000)

    def test_continual_learning_safety_and_forgetting(self) -> None:
        buf = ExperienceReplayBuffer(max_capacity=100)
        unverified = VerifiedExperienceRecord(
            experience_id="e1",
            source="nlc_pred",
            task="reasoning",
            input_text="اگر الف آنگاه ب",
            evidence="raw output",
            outcome="بله",
            confidence=0.9,
            evaluation_status="unverified",
        )
        self.assertFalse(buf.add(unverified))
        leak_rec = VerifiedExperienceRecord(
            experience_id="e2",
            source="test_set",
            task="reasoning",
            input_text="اگر الف آنگاه ب",
            evidence="gold",
            outcome="بله",
            confidence=1.0,
            evaluation_status="verified",
            split_origin="test",
        )
        self.assertFalse(buf.add(leak_rec))
        good_rec = VerifiedExperienceRecord(
            experience_id="e3",
            source="formal_solver",
            task="reasoning",
            input_text="اگر الف آنگاه ب",
            evidence="modus_ponens_verified",
            outcome="بله",
            confidence=0.98,
            evaluation_status="verified",
            split_origin="production_verified",
        )
        self.assertTrue(buf.add(good_rec))
        self.assertEqual(buf.total_count(), 1)

        ctrl = ContinualLearningController(forgetting_threshold=0.05)
        ctrl.save_snapshot({"w": 1.0}, "init", {"semantic": 0.90, "reasoning": 0.85})
        f_report = ctrl.check_forgetting({"semantic": 0.80, "reasoning": 0.84})
        self.assertTrue(f_report["forgettingDetected"])
        self.assertIn("semantic", f_report["regressedTasks"])

    def test_pure_python_onnx_export_and_validation(self) -> None:
        vocab, d_model, cats = 16, 8, 4
        blob = build_nlc_head_onnx_bytes(
            vocab_size=vocab,
            d_model=d_model,
            num_categories=cats,
            emb_weights=[0.01] * (vocab * d_model),
            proj_weights=[0.02] * (d_model * d_model),
            cat_weights=[0.03] * (d_model * cats),
            cat_bias=[0.0] * cats,
            seq_len=16,
        )
        info = validate_onnx_binary(blob)
        self.assertTrue(info["valid"])
        self.assertEqual(info["irVersion"], 8)
        self.assertEqual(info["opsetVersion"], 17)
        self.assertEqual(info["nodeCount"], 5)
        self.assertEqual(info["initializerCount"], 4)

    def test_statistics_helpers(self) -> None:
        t = paired_t_test([0.5, 0.52, 0.49, 0.51, 0.50], [0.75, 0.78, 0.74, 0.77, 0.76])
        self.assertLess(t["p"], 0.01)
        hb = holm_bonferroni([0.005, 0.02, 0.25])
        self.assertEqual(len(hb), 3)
        self.assertLess(hb[0], 0.02)
        ece = expected_calibration_error([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0])
        self.assertAlmostEqual(ece, 0.1, places=4)


if __name__ == "__main__":
    unittest.main()
