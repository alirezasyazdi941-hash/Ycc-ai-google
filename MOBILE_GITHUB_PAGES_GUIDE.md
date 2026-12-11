# Mobile GitHub Pages Upload & Offline Deployment Guide

**Author:** Alireza Pourhossein Yazdi  
**Target Site:** `https://alirezasyazdi941-hash.github.io/YCCA-APCA/`

---

## Why This Build Works Directly From a Phone

1. **100% Flat Output (`0` Subdirectories)**: GitHub's mobile web "Upload files" interface struggles with nested folder trees. `npm run build` flattens every HTML, JS, CSS, worker, icon, manifest, knowledge JSON, and WebAssembly file directly into `dist/`.
2. **Automatic `< 25 MB` File Splitting**: GitHub web upload rejects individual files `>= 25 MB` (e.g., ONNX Runtime's `ort-wasm-simd-threaded.asyncify.wasm` at ~26.8 MB). During `vite build`, any file larger than 24 MB is automatically split into `.part00`, `.part01`, ... (`<= 18 MB` each), recorded in `window.__YAZDI_SPLIT_ASSETS__`, and transparently reassembled inside `window.fetch` at runtime.
3. **Subpath-Safe Relative Paths (`./`)**: Every script, stylesheet, worker, manifest, service worker (`./sw.js`), and example/knowledge fetch resolves relative to `document.baseURI`, so `https://alirezasyazdi941-hash.github.io/YCCA-APCA/` and root `/` both work identically.
4. **Offline After First Visit (PWA)**: `./sw.js` precaches every file in `dist/` (including `.part00`/`.part01` WASM chunks) on first visit, and IndexedDB preserves your custom datasets, experiments, experience logs, and fast weights offline.

---

## Step-by-Step Upload From a Phone

1. Run `npm run build` (locally or in CI/AI Studio) to populate `dist/`.
2. Verify `dist/` has zero subfolders and every file is `< 25 MB` (`ls -lh dist/`).
3. Open `https://github.com/alirezasyazdi941-hash/YCCA-APCA` in your mobile browser.
4. Tap **Add file -> Upload files**.
5. Select **all files** inside `dist/` (do NOT skip `.part00`, `.part01`, `sw.js`, `manifest.webmanifest`, `tests.html`, or `ycca-scientist-enriched_3176c654.json`).
6. Commit to `main` (or your configured GitHub Pages branch/root).
7. Open `https://alirezasyazdi941-hash.github.io/YCCA-APCA/` and optionally `https://alirezasyazdi941-hash.github.io/YCCA-APCA/tests.html` to run the live browser self-test suite.
8. Tap **Install App** (Android Chrome / Desktop) or **Share -> Add to Home Screen** (iOS Safari) for offline PWA launch.
