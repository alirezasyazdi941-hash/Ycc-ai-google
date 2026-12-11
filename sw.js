/* Yazdi-YCCA-APCA-Lab Offline Service Worker (6db00be0a9bf) */
const CACHE_NAME = "yazdi-ycca-apca-v5-5-hybrid-plus";
const PRECACHE_URLS = [
  "./",
  "./CHANGELOG.md",
  "./MOBILE_GITHUB_PAGES_GUIDE.md",
  "./README.md",
  "./REPORT_TEMPLATE.md",
  "./SCHEMA.md",
  "./DATASET_SCHEMA.md",
  "./TRAINING_GUIDE.md",
  "./BENCHMARK_CONFIGS.md",
  "./apcaWorker-C7_i6GfV.js",
  "./apple-touch-icon.png",
  "./benchmarkSuite-BiYSu74e.css",
  "./benchmarkSuite-DVqSX4Ys.js",
  "./bridge.js",
  "./demo.html",
  "./engine.html",
  "./experience-memory.v1.json",
  "./icon-512.png",
  "./icon.png",
  "./icon.svg",
  "./index.html",
  "./nlc.html",
  "./nlc/app.js",
  "./nlc/benchmarkLab.js",
  "./nlc/constants.js",
  "./nlc/continual.js",
  "./nlc/datasetManager.js",
  "./nlc/headless.js",
  "./nlc/model.js",
  "./nlc/onnxExport.js",
  "./nlc/statistics.js",
  "./nlc/storage.js",
  "./nlc/styles.css",
  "./nlc/tensor.js",
  "./nlc/tests.js",
  "./nlc/tokenizer.js",
  "./nlc/trainer.js",
  "./datasets/nlc-hybrid-starter.jsonl",
  "./nlc-logic-train.json",
  "./nlc-logic-val.json",
  "./manifest.webmanifest",
  "./ort-wasm-simd-threaded.asyncify-CxOG5pUO.wasm.part00",
  "./ort-wasm-simd-threaded.asyncify-CxOG5pUO.wasm.part01",
  "./pwa-192x192.png",
  "./pwa-512x512.png",
  "./pwa-maskable-512x512.png",
  "./src-Bu3iPJYJ.js",
  "./strategy-selection-dataset.v2.json",
  "./tests-BLPnlJs6.js",
  "./tests.html",
  "./transformers.web-D4xeUEgW.js",
  "./widget.js",
  "./ycca-scientist-enriched_3176c654.json"
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k.startsWith('yazdi-ycca-apca-') && k !== CACHE_NAME)
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
          return resp;
        })
        .catch(() => caches.match(req).then((hit) => hit || caches.match('./index.html')))
    );
    return;
  }

  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((resp) => {
        if (resp && resp.ok) {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
        }
        return resp;
      });
    })
  );
});
