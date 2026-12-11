/**
 * Shared constants, presets, label spaces, and special tokens for YCCA NLC Hybrid-Plus.
 * Author: Alireza Pourhossein Yazdi
 */

export const NLC_VERSION = '5.5.0';

export const PRESETS = Object.freeze({
  small: {
    label: 'Small (~2.4M params · Fast Browser)',
    dModel: 256,
    nHeads: 4,
    nLayers: 2,
    dFF: 768,
    vocabCapacity: 2048,
    maxSeqLen: 128,
    memSlots: 512,
    reasoningMaxSteps: 3,
    adapterRank: 16,
  },
  medium: {
    label: 'Medium (~13M params · Balanced)',
    dModel: 512,
    nHeads: 8,
    nLayers: 4,
    dFF: 1536,
    vocabCapacity: 4096,
    maxSeqLen: 128,
    memSlots: 1024,
    reasoningMaxSteps: 4,
    adapterRank: 32,
  },
  large: {
    label: 'Large (~31M params · Deep Bilingual)',
    dModel: 640,
    nHeads: 8,
    nLayers: 6,
    dFF: 2048,
    vocabCapacity: 8192,
    maxSeqLen: 128,
    memSlots: 2048,
    reasoningMaxSteps: 4,
    adapterRank: 32,
  },
  xl: {
    label: 'XL (~50M params · High-Capacity)',
    dModel: 640,
    nHeads: 8,
    nLayers: 8,
    dFF: 2304,
    vocabCapacity: 8192,
    maxSeqLen: 128,
    memSlots: 2048,
    reasoningMaxSteps: 4,
    adapterRank: 32,
  },
  // Compact test preset for fast deterministic unit verification
  tiny: {
    label: 'Tiny (Test Only · Fast CPU)',
    dModel: 32,
    nHeads: 2,
    nLayers: 1,
    dFF: 64,
    vocabCapacity: 512,
    maxSeqLen: 48,
    memSlots: 16,
    reasoningMaxSteps: 2,
    adapterRank: 8,
  },
});

export const CATEGORIES = Object.freeze([
  'nature_animals',
  'science_physics',
  'computing_ai',
  'daily_life',
  'spatial_motion',
  'finance_institution',
  'food_material',
  'emotion_cognition',
  'general_concept',
  'time_logic',
  'translation_pair',
  'negative_contradiction',
]);

export const RELATIONS = Object.freeze([
  'is_a',
  'capable_of',
  'used_for',
  'part_of',
  'located_at',
  'causes',
  'synonym_of',
  'antonym_of',
  'translation_of',
]);

export const REASONING_CLASSES = Object.freeze(['yes', 'no', 'unknown']);

export const SPECIAL = Object.freeze({
  PAD: '<pad>',
  UNK: '<unk>',
  BOS: '<bos>',
  EOS: '<eos>',
  MASK: '<mask>',
  SEP: '<sep>',
  EN: '<en>',
  FA: '<fa>',
  ZWNJ: '<zwnj>',
  ANS: '<ans>',
});

export const SPECIAL_IDS = Object.freeze({
  PAD: 0,
  UNK: 1,
  BOS: 2,
  EOS: 3,
  MASK: 4,
  SEP: 5,
  EN: 6,
  FA: 7,
  ZWNJ: 8,
  ANS: 9,
});

export const TRAINING_OBJECTIVES = Object.freeze([
  { id: 'multitask', label: 'Multi-Task Hybrid-Plus (CLM + Semantic + Relation + Reasoning + Uncertainty)' },
  { id: 'clm', label: 'Causal Language Modeling (CLM Decoder)' },
  { id: 'mlm', label: 'Masked Language Modeling (MLM Encoder)' },
  { id: 'contrastive', label: 'Contrastive Semantic Representation' },
  { id: 'relation', label: 'Relation Extraction Supervision' },
  { id: 'reasoning', label: 'Multi-Step Reasoning Supervision' },
  { id: 'qa', label: 'Contextual QA & Instruction Supervision' },
  { id: 'uncertainty', label: 'Uncertainty & Confidence Calibration' },
  { id: 'continual', label: 'Continual Verified Experience Replay + EWC' },
]);

export const INDEXED_DB_CONFIG = Object.freeze({
  name: 'ycca-neural-db',
  version: 2,
  stores: {
    checkpoints: 'checkpoints',
    datasets: 'datasets',
    experiences: 'experiences',
    reports: 'reports',
  },
});
