# Data Schemas — Yazdi-YCCA-APCA-Lab

**Author:** Alireza Pourhossein Yazdi (Alireza Yazdi)  
**Published Lab:** https://alirezasyazdi941-hash.github.io/YCCA-APCA/

---

## 1. Custom Dataset Schema (`ycca-apca-dataset/v2`)

Every custom dataset loaded into the Lab MUST conform to `ycca-apca-dataset/v2` (legacy `v1` files without `schemaVersion` or split fields are automatically migrated with deterministic provenance logging and SHA-256 fingerprinting).

### Top-Level Structure

```json
{
  "schemaVersion": "ycca-apca-dataset/v2",
  "metadata": {
    "name": "string",
    "version": "1.0.0",
    "origin": "synthetic | hand-labelled | logged",
    "description": "string",
    "author": "Alireza Pourhossein Yazdi",
    "createdAt": "ISO-8601 timestamp"
  },
  "labelMap": {
    "0": "direct_answer",
    "1": "knowledge_retrieval",
    "2": "tool_calculation",
    "3": "independent_verification",
    "4": "clarification",
    "5": "abstention"
  },
  "samples": [ ... ]
}
```

### Sample Record Fields (`DatasetV2Sample`)

| Field | Type | Constraints |
|---|---|---|
| `id` | `string` | Unique non-empty identifier across all splits |
| `split` | `'train' \| 'validation' \| 'test'` | Required explicit split assignment |
| `domain` | `CognitiveTaskDomain` | One of the 16 canonical cognitive domains |
| `prompt` | `string` | Non-empty task/query prompt |
| `features` | `number[16]` | Canonical 16-d numeric vector bounded in `[0, 1]` |
| `targetClass` | `0..5` | Integer canonical strategy label matching `labelMap` |
| `expectedAnswer` | `string` | Ground-truth answer text |
| `targetValue` | `number?` | Optional scalar ground-truth value |
| `shouldAbstain` | `boolean?` | Optional abstention flag (`targetClass === 5`) |

---

## 2. Canonical 16-Feature Registry (`CANONICAL_FEATURE_REGISTRY`)

Every index `0..15` has a fixed semantic meaning, bounded normalization `[0, 1]`, and documented neutral value (`getFeatureNeutralVector()`):

| Idx | ID | Name | Range | Neutral Value | Description |
|---|---|---|---|---|---|
| 0 | `ambiguity` | Ambiguity | `[0, 1]` | `0.5` | Underspecification or multi-interpretation score |
| 1 | `evidence_strength` | Evidence Strength | `[0, 1]` | `0.5` | Support strength across retrieved facts |
| 2 | `retrieval_relevance` | Retrieval Relevance | `[0, 1]` | `0.0` | Normalized hybrid BM25 + semantic RRF relevance |
| 3 | `arithmetic_need` | Arithmetic Need | `[0, 1]` | `0.0` | Symbolic / deterministic calculation likelihood |
| 4 | `tool_requirement` | Tool Requirement | `[0, 1]` | `0.0` | Necessity of deterministic tool / verifier invocation |
| 5 | `contradiction_signal` | Contradiction Signal | `[0, 1]` | `0.0` | Conflict rate across traces, KB passages, or branches |
| 6 | `distribution_shift` | Distribution Shift | `[0, 1]` | `0.0` | Covariate drift relative to training centroid |
| 7 | `input_noise` | Input Noise | `[0, 1]` | `0.0` | Perturbation or typographical corruption level |
| 8 | `task_complexity` | Task Complexity | `[0, 1]` | `0.5` | Compositional / multi-step depth |
| 9 | `memory_relevance` | Memory Relevance | `[0, 1]` | `0.0` | Similarity- and recency-weighted nested memory match |
| 10 | `previous_success` | Previous Success | `[0, 1]` | `0.5` | Historical accuracy on similar prior traces |
| 11 | `recent_error_rate` | Recent Error Rate | `[0, 1]` | `0.0` | Sliding-window failure rate on related queries |
| 12 | `confidence_margin` | Confidence Margin | `[0, 1]` | `0.5` | Top-1 minus top-2 posterior probability margin |
| 13 | `verification_availability` | Verification Availability | `[0, 1]` | `0.0` | Applicability of deterministic / cross-source check |
| 14 | `remaining_budget` | Remaining Budget | `[0, 1]` | `1.0` | Fraction of dynamic thinking budget remaining |
| 15 | `risk_level` | Risk Level | `[0, 1]` | `0.5` | Severity of returning an ungrounded response |

---

## 3. Anti-Leakage & Validation Rules

1. **Zero Silent Fallback**: Selecting `datasetSource === 'custom'` fails loudly if no valid custom dataset is loaded or if `train` is empty.
2. **Exact & Feature-Near Duplicate Detection**:
   - Normalized prompt hash checks duplicate prompts across splits.
   - Euclidean feature distance `<= 1e-4` flags cross-split near-duplicate feature leakage.
3. **SHA-256 Fingerprinting**: Canonical JSON serialization hashes metadata, label map, and sorted samples via Web Crypto (`crypto.subtle.digest('SHA-256', ...)`).

---

## 4. Experience Memory Schema (`ycca-apca-experience/v1`)

```json
{
  "schemaVersion": "ycca-apca-experience/v1",
  "exportedAt": "ISO-8601 timestamp",
  "records": [
    {
      "id": "string",
      "splitOrigin": "train | validation | test | live_session",
      "sourceSampleId": "string?",
      "domain": "CognitiveTaskDomain",
      "features": [16 numbers],
      "chosenStrategy": 0..5,
      "actualStrategy": 0..5,
      "confidence": 0..1,
      "success": true,
      "reward": -1..1,
      "createdAt": "ISO-8601 timestamp"
    }
  ]
}
```

### Split-Origin Anti-Leakage Rule
- Training and Conditions C & D retrieval (`retrieveTopK(..., { allowedOrigins: ['train', 'live_session'] })`) **strictly exclude** records with `splitOrigin === 'validation'` or `splitOrigin === 'test'`.
- `ExperienceMemoryLayer.checkLeakageAgainstEvalSplits()` audits both explicit `splitOrigin` and `sourceSampleId` against validation and test IDs before any controlled study executes.
