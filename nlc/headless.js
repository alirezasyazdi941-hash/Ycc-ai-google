/**
 * Headless Bridge Listener for nlc.html?headless=1 (nononick-nlc protocol).
 * Preserves 100% compatibility with bridge.js & widget.js while also exposing Hybrid-Plus fields.
 */

import { NLCHybridModel } from './model.js';
import { loadLatestCheckpoint } from './storage.js';

export function startHeadlessBridge() {
  const parentWin = window.parent;
  let cachedModel = null;
  let cachedId = null;

  function post(msg) {
    if (!parentWin || parentWin === window) return;
    msg.ns = 'nononick-nlc';
    try {
      parentWin.postMessage(msg, '*');
    } catch {
      // ignore cross-origin closed frame
    }
  }

  async function ensureModel(forceReload = false) {
    const rec = await loadLatestCheckpoint();
    if (!rec || !rec.modelState) return null;
    if (!forceReload && cachedModel && cachedId === rec.metadata?.id) {
      return cachedModel;
    }
    cachedModel = NLCHybridModel.fromSerialized(rec.modelState);
    cachedId = rec.metadata?.id || null;
    return cachedModel;
  }

  window.addEventListener('message', async (ev) => {
    const d = ev.data;
    if (!d || d.ns !== 'nononick-nlc') return;

    if (d.type === 'hello') {
      post({ type: 'ready' });
      return;
    }

    if (d.type === 'infer') {
      try {
        const model = await ensureModel(Boolean(d.reload));
        if (!model) {
          post({
            type: 'result',
            id: d.id,
            res: { ok: false, reason: 'no_checkpoint' },
          });
          return;
        }
        const res = model.infer(String(d.text || ''), Boolean(d.reload));
        post({ type: 'result', id: d.id, res });
      } catch (err) {
        post({
          type: 'result',
          id: d.id,
          res: { ok: false, reason: String(err?.message || err) },
        });
      }
    }
  });

  post({ type: 'ready' });
}
