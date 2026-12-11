/* Nononick YCCA — postMessage bridge between widget.js (host page) and the engine (this iframe). */
(function () {
  'use strict';
  var NS = 'nononick-ycca';
  var parentWin = window.parent;
  if (!parentWin || parentWin === window) return;
  var targetOrigin = '*';

  function post(msg) {
    msg.ns = NS;
    try { parentWin.postMessage(msg, targetOrigin); } catch (_e) {}
  }

  function whenHost(cb) {
    var tries = 0;
    (function poll() {
      var h = window.__NONONICK_YCCA_HOST__;
      if (h && h.engine && h.engine.llm) return cb(h);
      if (++tries > 600) return post({ type: 'fatal', message: 'engine host not found' });
      setTimeout(poll, 100);
    })();
  }

  function slim(res) {
    var v = res.verification || {}, th = res.thinking || {}, b = th.budget || {};
    return {
      answer: String(res.answer || ''),
      abstained: !!res.abstained,
      experienceId: res.experienceId || null,
      strategyUsed: res.strategyUsed || '',
      backendUsed: res.backendUsed || '',
      modelName: res.modelName || '',
      confidence: typeof v.calibratedConfidence === 'number' ? v.calibratedConfidence : 0,
      citations: (v.citations || []).slice(0, 3).map(function (c) {
        return { title: String((c && c.title) || ''), source: String((c && c.source) || '') };
      }),
      effort: b.effort || '',
      category: b.category || '',
      steps: th.refinementStepsRun || 0,
      elapsedMs: th.elapsedMs || 0,
      stop: th.stopReason || '',
    };
  }


  /* ---- NLC (self-trained neural language core) side-channel ---- */
  var NLC_NS = 'nononick-nlc', nlcFrame = null, nlcReady = false, nlcWaiters = {}, nlcSeq = 0, nlcQueue = [];
  function nlcEnsure() {
    if (nlcFrame) return;
    try {
      nlcFrame = document.createElement('iframe');
      nlcFrame.src = './nlc.html?headless=1';
      nlcFrame.setAttribute('aria-hidden', 'true');
      nlcFrame.style.cssText = 'position:absolute;width:0;height:0;border:0;visibility:hidden';
      document.body.appendChild(nlcFrame);
    } catch (_e) { nlcFrame = null; }
  }
  window.addEventListener('message', function (ev) {
    var d = ev.data;
    if (!d || d.ns !== NLC_NS || !nlcFrame || ev.source !== nlcFrame.contentWindow) return;
    if (d.type === 'ready') {
      nlcReady = true;
      var q = nlcQueue; nlcQueue = [];
      q.forEach(function (m) { try { nlcFrame.contentWindow.postMessage(m, '*'); } catch (_e) {} });
    } else if (d.type === 'result' && nlcWaiters[d.id]) {
      var w = nlcWaiters[d.id]; delete nlcWaiters[d.id]; clearTimeout(w.t); w.resolve(d.res || null);
    }
  });
  function nlcInfer(text, timeoutMs) {
    return new Promise(function (resolve) {
      nlcEnsure();
      if (!nlcFrame) return resolve(null);
      var id = 'n' + (++nlcSeq);
      var msg = { ns: NLC_NS, type: 'infer', id: id, text: text };
      nlcWaiters[id] = { resolve: resolve, t: setTimeout(function () { delete nlcWaiters[id]; resolve(null); }, timeoutMs || 6000) };
      if (nlcReady) { try { nlcFrame.contentWindow.postMessage(msg, '*'); } catch (_e) { resolve(null); } }
      else nlcQueue.push(msg);
    });
  }

  whenHost(function (host) {
    var llm = host.engine.llm;

    window.addEventListener('message', async function (ev) {
      var d = ev.data;
      if (!d || d.ns !== NS || ev.source !== parentWin) return;
      targetOrigin = ev.origin && ev.origin !== 'null' ? ev.origin : '*';

      if (d.type === 'hello') {
        post({ type: 'ready' });
      } else if (d.type === 'load') {
        try {
          if (d.host) window.__NN_MODEL_HOST__ = /\/$/.test(d.host) ? d.host : d.host + '/';
          llm.selectModel(d.model);
          var r = await llm.loadBrowserOpenWeightModel(d.model, function (p) {
            post({ type: 'progress', id: d.id, stage: String(p.stage || ''), progress: typeof p.progress === 'number' ? p.progress : null, file: p.file || '' });
          });
          post({ type: 'loaded', id: d.id, ok: !!r.ok, device: r.device || '', message: r.message || '' });
        } catch (e) {
          post({ type: 'loaded', id: d.id, ok: false, device: '', message: String((e && e.message) || e) });
        }
      } else if (d.type === 'ask') {
        try {
          var nlcP = nlcInfer(String(d.q || ''), 6000);
          var res = await host.ask(String(d.q || ''), function (tok) { post({ type: 'token', id: d.id, t: String(tok) }); });
          var out = slim(res);
          try { out.nlc = await nlcP; } catch (_e) { out.nlc = null; }
          post({ type: 'answer', id: d.id, res: out });
        } catch (e) {
          post({ type: 'error', id: d.id, message: String((e && e.message) || e) });
        }
      } else if (d.type === 'feedback') {
        try { host.submitFeedback(d.experienceId, d.kind); } catch (_e) {}
      }
    });

    nlcEnsure();
    post({ type: 'ready' });
  });
})();
