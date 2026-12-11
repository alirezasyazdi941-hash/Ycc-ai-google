# Training Guide — YCCA NLC Hybrid-Plus (v5.5)

## 1. Local Python / PyTorch Training & ONNX Export
Install Python dependencies in your local environment:
```bash
pip install -r python/nlc_hybrid/requirements.txt
```

Build or inspect the 200,000-record Persian-first collection (`80K` raw LM + `120K` labeled multi-task):
```bash
python3 python/nlc_hybrid/build_200k_corpus.py --out-dir datasets/nlc_200k
```

Train locally on CPU or CUDA GPU with gradient accumulation, AMP (when CUDA is available), cosine LR warmup, gradient clipping, early stopping, and resume:
```bash
python3 -m python.nlc_hybrid.trainer \
  --dataset datasets/nlc-hybrid-starter.jsonl \
  --preset small \
  --objective multitask \
  --epochs 5 \
  --batch-size 16 \
  --out-dir checkpoints/nlc_hybrid
```

Resume from a saved checkpoint:
```bash
python3 -m python.nlc_hybrid.trainer \
  --dataset datasets/nlc-hybrid-starter.jsonl \
  --resume checkpoints/nlc_hybrid/latest.pt
```

## 2. Browser Training & Hybrid Inference (`nlc.html`)
1. Open `nlc.html` in the browser (or launch via the `🧠 NLC · Neural Language Core` link in `index.html`).
2. In **2. Dataset Manager**, load the 630-record Persian-First Starter (`datasets/nlc-hybrid-starter.jsonl`) or upload your own `.json`, `.jsonl`, `.csv`, or `.txt` file.
3. Verify schema, exact/near-duplicate counts, raw LM separation, and `leakagePassed: true`.
4. In **3. Training Engine**, select an objective (e.g., `multitask`, `clm`, `mlm`, `reasoning`, `uncertainty`), configure batch size & gradient accumulation, and click **Start Training**. Use **Pause / Resume** to save/restore optimizer, scheduler, RNG, and epoch state cleanly.
5. In **1. Architecture**, save checkpoints to IndexedDB (`ycca-neural-db`) so `widget.js` / `bridge.js` (`nlc.html?headless=1`) automatically pick up the trained NLC model.
6. In **6. Benchmark Lab & Export**, download `.onnx` (IR v8, opset 17) or `.ycca-ckpt.json`, and run numerical consistency verification.

## 3. GitHub Pages / PWA Compatibility
All datasets and scripts use relative `./` paths and sharded JSONL files (`<= 7.7 MB` per shard) compatible with GitHub Pages and offline caching via `sw.js`.
