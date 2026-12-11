# Dataset Schema — YCCA NLC Hybrid-Plus (v5.5)

## Supported Ingestion Formats
1. **JSONL (`*.jsonl`)** — Recommended for large corpora (e.g., `datasets/nlc_200k/*.jsonl` and `datasets/nlc-hybrid-starter.jsonl`). One JSON object per line.
2. **JSON (`*.json`)**:
   - `ycca-nlc-dataset/v2` (`{ schemaVersion, metadata, records: [...] }`)
   - Legacy NLC `schema_version: "1.0"` (`{ schema_version, examples: [...] }`)
   - APCA `ycca-apca-dataset/v2` (`{ schemaVersion, samples: [...] }`)
   - Plain JSON array of record objects
3. **CSV (`*.csv`)** — RFC-4180 CSV with header row containing `input` (or `text`/`prompt`), `task`, `split`, `category`, etc.
4. **TXT (`*.txt`)** — One document per non-empty line, **strictly assigned to `raw_lm_pretraining`**.

## Core Record Fields
| Field | Required | Description |
|---|---|---|
| `id` | Yes (auto-filled if omitted) | Unique string identifier |
| `input` | Yes | Input text (Persian, English, or mixed) |
| `task` | Yes | `raw_lm_pretraining`, `semantic_learning`, `relation_extraction`, `reasoning`, `contextual_qa`, `uncertainty`, `instruction_following`, `bilingual_parallel` |
| `split` | Yes | `train`, `validation` (`val`), `test`, or `ood` |
| `language` | Optional | `fa`, `en`, or `mixed` (auto-detected if omitted) |
| `category` | Optional | One of 12 semantic domains |
| `pairText` / `pairSimilarity` | Optional | Contrastive semantic / bilingual parallel partner |
| `relations` | Optional | Array of `{ source, relation, target, label }` |
| `reasoningLabel` | Optional | `yes`, `no`, or `unknown` |
| `confidenceTarget` / `shouldAbstain` | Optional | Uncertainty calibration supervision |
| `source` / `license` | Recommended | Provenance metadata |

## Strict Anti-Leakage & Separation Rules
- **Raw Language-Model Pretraining Separation**: `raw_lm_pretraining` records are stored in a dedicated container (`rawPretrainingRecords`) separate from labeled task records and never placed in `test` or `ood`.
- **Zero Silent Fallback**: Empty datasets, unrecognized schemas, or invalid splits raise explicit errors.
- **No Test/Val Replay**: Experience replay (`ContinualLearningController`) blocks any record with `evaluationStatus !== "verified"` or `splitOrigin` in `validation`, `val`, `test`, `ood`.
- **Fingerprinting & Normalization**: Persian characters (`ي/ى` -> `ی`, `ك` -> `ک`, `ة/ۀ` -> `ه`), Persian/Arabic digits (`۰-۹` -> `0-9`), and NFC normalization are applied before SHA-256 hashing while preserving ZWNJ (`\u200c`).
