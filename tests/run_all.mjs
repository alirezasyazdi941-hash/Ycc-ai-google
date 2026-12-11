#!/usr/bin/env node
import { readFile } from 'node:fs/promises';
import { HybridDatasetManager } from '../nlc/datasetManager.js';
import { runNlcTestSuite } from '../nlc/tests.js';

async function main() {
  console.log('=== YCCA NLC Hybrid-Plus Automated Verification ===');
  const suite = await runNlcTestSuite((step) => {
    const tag = step.passed ? 'PASS' : 'FAIL';
    console.log(`[${tag}] ${step.name} (${step.ms} ms)`);
    if (!step.passed) console.error('  ', step.error);
  });

  // Also verify starter dataset file + 200k manifest JSON from disk
  const starterRaw = await readFile(new URL('../datasets/nlc-hybrid-starter.jsonl', import.meta.url), 'utf8');
  const dm = new HybridDatasetManager();
  const starterReport = await dm.ingestText(starterRaw, 'nlc-hybrid-starter.jsonl');
  if (!starterReport.leakagePassed || starterReport.validRecords < 600) {
    throw new Error(`Starter dataset check failed: valid=${starterReport.validRecords}, leakagePassed=${starterReport.leakagePassed}`);
  }
  console.log(`[PASS] Starter JSONL verified (${starterReport.validRecords} records, rawLM=${starterReport.rawPretrainingDocuments}, leakagePassed=${starterReport.leakagePassed})`);

  const manifestRaw = await readFile(new URL('../datasets/nlc_200k/manifest.v1.json', import.meta.url), 'utf8');
  const manifest = JSON.parse(manifestRaw);
  if (manifest.totalDocuments !== 200000 || !manifest.leakageCheck?.passed) {
    throw new Error('200K corpus manifest verification failed');
  }
  console.log(`[PASS] 200K Corpus Manifest verified (docs=${manifest.totalDocuments}, tokens=${manifest.totalTokens}, rawPretraining=${manifest.rawPretrainingDocuments}, overlaps=${manifest.leakageCheck.crossSplitOverlaps})`);

  if (!suite.allPassed) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
