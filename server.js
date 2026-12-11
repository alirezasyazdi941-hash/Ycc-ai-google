import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';

const MISSING_WASM_PART = 'ort-wasm-simd-threaded.asyncify-CxOG5pUO.wasm.part00';
const REMOTE_WASM_PART_URL =
  'https://raw.githubusercontent.com/alirezasyazdi941-hash/Ycca-Big/main/ort-wasm-simd-threaded.asyncify-CxOG5pUO.wasm.part00';
let cachedWasmPart00 = null;

app.get('/api/capabilities', (_req, res) => {
  res.json({
    selfHostedConfigured: false,
    modelName: null,
    browserOnly: true,
  });
});

app.get(`/${MISSING_WASM_PART}`, async (req, res, next) => {
  const localPath = path.join(__dirname, MISSING_WASM_PART);
  if (fs.existsSync(localPath)) {
    return next();
  }
  try {
    if (!cachedWasmPart00) {
      const upstream = await fetch(REMOTE_WASM_PART_URL);
      if (!upstream.ok) {
        return res.status(404).send('Split WASM chunk part00 not found');
      }
      cachedWasmPart00 = Buffer.from(await upstream.arrayBuffer());
    }
    res.setHeader('Content-Type', 'application/octet-stream');
    res.setHeader('Cache-Control', 'public, max-age=86400');
    return res.send(cachedWasmPart00);
  } catch {
    return res.status(404).send('Split WASM chunk part00 unavailable');
  }
});

app.use(
  express.static(__dirname, {
    extensions: ['html'],
    setHeaders(res, filePath) {
      if (filePath.endsWith('.webmanifest')) {
        res.setHeader('Content-Type', 'application/manifest+json; charset=utf-8');
      } else if (filePath.endsWith('.wasm')) {
        res.setHeader('Content-Type', 'application/wasm');
      }
    },
  })
);

app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

app.listen(PORT, HOST, () => {
  console.log(`Yazdi-YCCA-APCA-Lab static server listening on http://${HOST}:${PORT}`);
});
