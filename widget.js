/**
 * Nononick YCCA Floating Chat Widget (v2) — one script tag, runs a local Qwen model in the visitor's browser.
 *
 *   <script src="https://USER.github.io/Ycc-AI/widget.js" data-lang="fa" data-title="Nononick AI"></script>
 *
 * Optional attributes:
 *   data-lang="fa|en"        data-title="..."          data-position="right|left"
 *   data-mode="local|server|lite"   (local = hidden engine iframe + local model; server = SSE endpoint; lite = built-in KB only)
 *   data-engine="URL"        engine.html location (default: next to widget.js)
 *   data-model="onnx-community/Qwen2.5-0.5B-Instruct"   (or ...Qwen2.5-1.5B-Instruct)
 *   data-model-host="https://mirror.example/"   Hugging Face-compatible mirror
 *   data-size-hint="~500 MB" data-icon="URL"  data-autoload="true"  data-endpoint="/api/infer"
 */
(function () {
  'use strict';
  if (window.__NONONICK_WIDGET_MOUNTED__) return;
  window.__NONONICK_WIDGET_MOUNTED__ = true;

  var scriptEl = document.currentScript;
  function attr(n, d) { var v = scriptEl && scriptEl.getAttribute(n); return v == null || v === '' ? d : v; }
  var cfgMode = attr('data-mode', 'local');
  var cfgLang = attr('data-lang', 'fa') === 'en' ? 'en' : 'fa';
  var cfgTitle = attr('data-title', 'Nononick AI');
  var cfgEndpoint = attr('data-endpoint', '/api/infer');
  var cfgSide = attr('data-position', 'right') === 'left' ? 'left' : 'right';
  var cfgModel = attr('data-model', 'onnx-community/Qwen2.5-0.5B-Instruct');
  var cfgModelHost = attr('data-model-host', '');
  var cfgSize = attr('data-size-hint', '');
  var cfgIcon = attr('data-icon', '');
  if (!cfgIcon) { try { cfgIcon = new URL('icon.png', scriptEl && scriptEl.src ? scriptEl.src : location.href).href; } catch (_e) {} }
  var cfgAutoload = attr('data-autoload', 'false') === 'true';
  var cfgEngine = attr('data-engine', '');
  if (!cfgEngine) {
    try { cfgEngine = new URL('engine.html', scriptEl && scriptEl.src ? scriptEl.src : location.href).href; } catch (_e) { cfgEngine = 'engine.html'; }
  }
  var STORAGE_KEY = 'nononick_widget_history_v1';
  var MODEL_FLAG = 'nononick_widget_model_v1:' + cfgModel;
  var NS = 'nononick-ycca';

  var BUILTIN_KB = [
    {
      title: 'Nononick YCCA Overview',
      text: 'Nononick YCCA AI is an independent cognitive assistant operating without OpenAI, Anthropic, or Gemini APIs. It supports browser-local WebGPU/WASM inference and an optional self-hosted server.',
      source: 'nononick-docs/overview.md',
    },
    {
      title: 'معرفی دستیار نونونیک',
      text: 'دستیار Nononick YCCA یک هوش مصنوعی شناختی مستقل است که بدون نیاز به OpenAI یا Gemini کار می‌کند و از حالت مرورگر محلی (WebGPU/WASM و IndexedDB) و سرور خودمیزبان پشتیبانی می‌کند.',
      source: 'nononick-docs/overview-fa.md',
    },
    {
      title: '8 Cognitive Modules',
      text: 'YCCA integrates 8 modules: Nested Cognitive Memory (6 tiers), Fast-Weight Adaptation (Adam + rollback), Dynamic Thinking Budget, Independent Verification Core, Experience-to-Strategy Learning, Iterative Refinement, Continual Skill Consolidation, and Modular Evolution.',
      source: 'nononick-docs/architecture.md',
    },
    {
      title: 'Widget Integration',
      text: 'Embed this assistant on any page with a single script tag pointing to widget.js with data-mode, data-lang, and data-title attributes.',
      source: 'nononick-docs/widget.md',
    },
  ];

  function escapeHtml(s) {
    return String(s || '').replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function norm(s) {
    return String(s || '')
      .replace(/[ي]/g, 'ی')
      .replace(/[ك]/g, 'ک')
      .replace(/[۰-۹]/g, function (d) {
        return String('۰۱۲۳۴۵۶۷۸۹'.indexOf(d));
      })
      .toLowerCase()
      .trim();
  }

  function safeMath(expr) {
    var s = norm(expr).replace(/[=؟?]/g, '').replace(/×/g, '*').replace(/÷/g, '/').replace(/\s+/g, '');
    if (!/\d/.test(s) || !/[+\-*/^]/.test(s) || !/^[\d.+\-*/^()]+$/.test(s)) return null;
    var tokens = s.match(/\d+(?:\.\d+)?|[()+\-*/^]/g) || [];
    if (tokens.join('') !== s) return null;
    var idx = 0;
    function primary() {
      var t = tokens[idx++];
      if (t === '(') {
        var v = additive();
        if (tokens[idx++] !== ')') throw new Error('paren');
        return v;
      }
      if (t === '-') return -unary();
      if (t === '+') return unary();
      if (t === undefined || !isFinite(Number(t))) throw new Error('num');
      return Number(t);
    }
    function power() {
      var b = primary();
      if (tokens[idx] === '^') {
        idx++;
        return Math.pow(b, power());
      }
      return b;
    }
    function unary() {
      if (tokens[idx] === '-') { idx++; return -unary(); }
      if (tokens[idx] === '+') { idx++; return unary(); }
      return power();
    }
    function mult() {
      var v = unary();
      while (tokens[idx] === '*' || tokens[idx] === '/') {
        var op = tokens[idx++];
        var r = unary();
        if (op === '/' && r === 0) throw new Error('zero');
        v = op === '*' ? v * r : v / r;
      }
      return v;
    }
    function additive() {
      var v = mult();
      while (tokens[idx] === '+' || tokens[idx] === '-') {
        var op = tokens[idx++];
        var r = mult();
        v = op === '+' ? v + r : v - r;
      }
      return v;
    }
    try {
      var res = additive();
      if (idx !== tokens.length || !isFinite(res)) return null;
      return Number.isInteger(res) ? String(res) : String(Number(res.toFixed(6)));
    } catch (_e) {
      return null;
    }
  }

  function standaloneLocalAnswer(question) {
    var start = performance.now();
    var mathAns = safeMath(question);
    if (mathAns !== null) {
      return {
        answer: mathAns,
        abstained: false,
        confidence: 0.99,
        budgetLabel: 'Fast · AST Deterministic',
        sources: [{ title: 'Recursive-Descent Arithmetic AST', source: 'verifier-core' }],
        diagnostics: 'Complexity: simple | Strategy: ast_deterministic | Elapsed: ' + Math.round(performance.now() - start) + 'ms',
      };
    }
    var qWords = norm(question).split(/[^\p{L}\p{N}]+/u).filter(function (w) { return w.length > 1; });
    var scored = BUILTIN_KB.map(function (doc) {
      var dNorm = norm(doc.title + ' ' + doc.text);
      var hits = qWords.filter(function (w) { return dNorm.indexOf(w) >= 0; }).length;
      return { doc: doc, score: hits / Math.max(1, qWords.length) };
    }).filter(function (x) { return x.score > 0.15; }).sort(function (a, b) { return b.score - a.score; });

    if (scored.length > 0) {
      return {
        answer: scored[0].doc.text,
        abstained: false,
        confidence: Math.min(0.92, 0.45 + scored[0].score * 0.45),
        budgetLabel: 'Standard · Local KB',
        sources: scored.slice(0, 2).map(function (s) { return { title: s.doc.title, source: s.doc.source }; }),
        diagnostics: 'Mode: standalone-widget | Strategy: kb_grounded | Elapsed: ' + Math.round(performance.now() - start) + 'ms',
      };
    }

    var isFa = /[\u0600-\u06FF]{2,}/.test(question);
    return {
      answer: isFa
        ? 'شواهد کافی در حافظه ویجت برای پاسخ قطعی یافت نشد. برای پرسش‌های گسترده از کنسول کامل Nononick YCCA یا حالت سرور خودمیزبان استفاده کنید.'
        : 'Insufficient local evidence in standalone widget cache. Open the full Nononick YCCA workspace or connect self-hosted mode for broader queries.',
      abstained: true,
      confidence: 0.22,
      budgetLabel: 'Abstain · Low Evidence',
      sources: [],
      diagnostics: 'Mode: standalone-widget | Action: explicit_abstention',
    };
  }


  var ORB_SVG =
    '<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">' +
    '<defs>' +
    '<radialGradient id="nnCore" cx="38%" cy="34%" r="75%"><stop offset="0" stop-color="#9be3ff"/><stop offset=".38" stop-color="#2b6cf0"/><stop offset=".78" stop-color="#0b1a52"/><stop offset="1" stop-color="#050816"/></radialGradient>' +
    '<radialGradient id="nnGlow" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#3b82f6" stop-opacity=".55"/><stop offset="1" stop-color="#3b82f6" stop-opacity="0"/></radialGradient>' +
    '<linearGradient id="nnRing" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#c4f0ff"/><stop offset="1" stop-color="#3b82f6" stop-opacity=".2"/></linearGradient>' +
    '</defs>' +
    '<rect width="512" height="512" rx="112" fill="#000"/>' +
    '<circle cx="256" cy="256" r="210" fill="url(#nnGlow)"/>' +
    '<circle cx="256" cy="256" r="118" fill="url(#nnCore)"/>' +
    '<path d="M150 292 A112 112 0 0 1 330 160" fill="none" stroke="url(#nnRing)" stroke-width="12" stroke-linecap="round"/>' +
    '<path d="M362 220 A112 112 0 0 1 200 366" fill="none" stroke="#7dd3fc" stroke-opacity=".55" stroke-width="7" stroke-linecap="round"/>' +
    '<ellipse cx="222" cy="214" rx="34" ry="20" fill="#fff" fill-opacity=".22" transform="rotate(-30 222 214)"/>' +
    '</svg>';

  var host = document.createElement('div');
  host.id = 'nononick-ycca-widget-host';
  document.body.appendChild(host);
  var shadow = host.attachShadow({ mode: 'open' });

  var S = cfgSide;
  var style = document.createElement('style');
  style.textContent =
    ':host{all:initial;font-family:Outfit,Vazirmatn,Tahoma,system-ui,-apple-system,sans-serif;color:#e6edf5;}' +
    '*{box-sizing:border-box;}' +
    '.launcher{position:fixed;bottom:20px;' + S + ':20px;z-index:2147483000;width:66px;height:66px;padding:0;border:0;border-radius:22px;background:#000;cursor:pointer;overflow:hidden;box-shadow:0 12px 34px rgba(0,0,0,.5),0 0 0 1px rgba(125,211,252,.25);transition:transform .15s,box-shadow .15s;}' +
    '.launcher:hover{transform:scale(1.06);box-shadow:0 14px 40px rgba(37,99,235,.45),0 0 0 1px rgba(125,211,252,.6);}' +
    '.launcher svg,.launcher img{width:100%;height:100%;display:block;object-fit:cover;}' +
    '.launcher.busy{animation:pulse 1.2s ease-in-out infinite;}' +
    '@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(56,189,248,.55),0 12px 34px rgba(0,0,0,.5);}50%{box-shadow:0 0 0 10px rgba(56,189,248,0),0 12px 34px rgba(0,0,0,.5);}}' +
    '.panel{position:fixed;bottom:96px;' + S + ':20px;z-index:2147483000;width:min(410px,calc(100vw - 24px));height:min(590px,calc(100vh - 116px));background:#0b1018;border:1px solid rgba(148,163,184,.25);border-radius:16px;display:none;flex-direction:column;overflow:hidden;box-shadow:0 24px 60px rgba(0,0,0,.65);}' +
    '.panel.open{display:flex;}' +
    '.hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:12px 14px;background:#101826;border-bottom:1px solid rgba(148,163,184,.16);}' +
    '.hdr-title{font-size:14px;font-weight:700;color:#f8fafc;}' +
    '.hdr-sub{font-size:11px;color:#94a3b8;}' +
    '.hdr-actions{display:flex;gap:6px;}' +
    '.btn-sm{background:#182334;color:#cbd5e1;border:1px solid rgba(148,163,184,.22);border-radius:8px;padding:5px 9px;font-size:11px;cursor:pointer;white-space:nowrap;font-family:inherit;}' +
    '.btn-sm:hover{border-color:#38bdf8;color:#fff;}' +
    '.banner{display:none;padding:9px 12px;background:#0d1522;border-bottom:1px solid rgba(148,163,184,.14);font-size:12px;line-height:1.6;color:#cbd5e1;}' +
    '.banner.show{display:block;}' +
    '.banner .btn-sm{margin-top:6px;background:#0369a1;border-color:#38bdf8;color:#fff;font-size:12px;padding:6px 12px;}' +
    '.bar{height:6px;background:#1b2636;border-radius:4px;margin-top:6px;overflow:hidden;}' +
    '.bar>i{display:block;height:100%;width:0;background:#38bdf8;transition:width .2s;}' +
    '.msgs{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:10px;}' +
    '.msg{padding:10px 12px;border-radius:12px;font-size:13px;line-height:1.6;max-width:92%;word-break:break-word;}' +
    '.msg.user{align-self:flex-end;background:#16304b;border:1px solid rgba(56,189,248,.3);color:#f1f5f9;}' +
    '.msg.bot{align-self:flex-start;background:#121a27;border:1px solid rgba(148,163,184,.18);color:#e2e8f0;width:94%;}' +
    '.msg.abstain{border-color:rgba(245,158,11,.45);background:#1b1710;}' +
    '.meta{margin-top:7px;padding-top:6px;border-top:1px dashed rgba(148,163,184,.18);font-size:11px;color:#94a3b8;display:flex;flex-wrap:wrap;gap:8px;align-items:center;}' +
    '.diag{margin-top:6px;background:#080c12;border:1px solid rgba(148,163,184,.16);border-radius:8px;padding:7px;font-family:monospace;font-size:11px;color:#cbd5e1;white-space:pre-wrap;}' +
    '.composer{padding:10px;border-top:1px solid rgba(148,163,184,.16);background:#0f1622;display:flex;gap:8px;align-items:center;}' +
    '.composer input{flex:1;min-width:0;background:#080c12;color:#f8fafc;border:1px solid rgba(148,163,184,.25);border-radius:10px;padding:9px 11px;font-size:16px;outline:none;font-family:inherit;}' +
    '.composer input:focus{border-color:#38bdf8;}' +
    '.send{background:#0284c7;color:#fff;border:none;border-radius:10px;padding:9px 14px;font-size:13px;font-weight:600;cursor:pointer;font-family:inherit;}' +
    '.send:disabled{opacity:.5;cursor:not-allowed;}' +
    '@media(max-width:520px){.panel{' + S + ':12px;bottom:90px;width:calc(100vw - 24px);height:72vh;}}';
  shadow.appendChild(style);

  var state = { open: false, lang: cfgLang, mode: cfgMode, busy: false, history: [] };
  try { var saved = localStorage.getItem(STORAGE_KEY); if (saved) state.history = JSON.parse(saved) || []; } catch (_e) {}

  var launcher = document.createElement('button');
  launcher.className = 'launcher';
  launcher.type = 'button';
  launcher.setAttribute('aria-label', cfgTitle);
  if (cfgIcon) {
    var im = document.createElement('img'); im.alt = ''; im.draggable = false;
    im.addEventListener('error', function () { launcher.innerHTML = ORB_SVG; });
    im.src = cfgIcon; launcher.appendChild(im);
  } else launcher.innerHTML = ORB_SVG;

  var panel = document.createElement('section');
  panel.className = 'panel';
  panel.setAttribute('role', 'dialog');
  panel.setAttribute('aria-label', cfgTitle);
  panel.innerHTML =
    '<div class="hdr">' +
    '  <div><div class="hdr-title">' + escapeHtml(cfgTitle) + '</div><div class="hdr-sub" id="wSub"></div></div>' +
    '  <div class="hdr-actions">' +
    '    <button type="button" class="btn-sm" id="wLang"></button>' +
    '    <button type="button" class="btn-sm" id="wClear"></button>' +
    '    <button type="button" class="btn-sm" id="wClose">✕</button>' +
    '  </div>' +
    '</div>' +
    '<div class="banner" id="wBanner"></div>' +
    '<div class="msgs" id="wMsgs" aria-live="polite"></div>' +
    '<form class="composer" id="wForm">' +
    '  <input id="wInput" type="text" autocomplete="off" />' +
    '  <button type="submit" class="send" id="wSend"></button>' +
    '</form>';
  shadow.appendChild(launcher);
  shadow.appendChild(panel);

  var wSub = shadow.getElementById('wSub');
  var wLang = shadow.getElementById('wLang');
  var wClear = shadow.getElementById('wClear');
  var wClose = shadow.getElementById('wClose');
  var wBanner = shadow.getElementById('wBanner');
  var wMsgs = shadow.getElementById('wMsgs');
  var wForm = shadow.getElementById('wForm');
  var wInput = shadow.getElementById('wInput');
  var wSend = shadow.getElementById('wSend');

  /* ---------- engine client (hidden iframe + postMessage) ---------- */
  var engine = { frame: null, status: 'idle', model: 'none', pct: 0, stage: '', device: '', err: '', seq: 0, pending: {}, waiters: [] };
  var engineOrigin = '*';
  try { engineOrigin = new URL(cfgEngine, location.href).origin; } catch (_e) {}

  function engineSend(msg) {
    if (!engine.frame || !engine.frame.contentWindow) return;
    msg.ns = NS;
    engine.frame.contentWindow.postMessage(msg, engineOrigin);
  }

  function setEngine(st) {
    engine.status = st;
    if (st === 'ready' || st === 'error') {
      var w = engine.waiters; engine.waiters = [];
      w.forEach(function (fn) { fn(st === 'ready'); });
    }
    syncLabels();
  }

  function startEngine() {
    if (engine.frame || state.mode !== 'local') return;
    setEngine('starting');
    var f = document.createElement('iframe');
    f.src = cfgEngine;
    f.title = 'Nononick YCCA engine';
    f.setAttribute('aria-hidden', 'true');
    f.tabIndex = -1;
    f.style.cssText = 'position:fixed;left:-9999px;bottom:0;width:1px;height:1px;border:0;opacity:0;pointer-events:none;';
    f.addEventListener('load', function () { setTimeout(function () { engineSend({ type: 'hello' }); }, 50); });
    document.body.appendChild(f);
    engine.frame = f;
    var tries = 0;
    var iv = setInterval(function () {
      if (engine.status === 'ready' || ++tries > 60) { clearInterval(iv); if (engine.status !== 'ready') setEngine('error'); return; }
      engineSend({ type: 'hello' });
    }, 1000);
  }

  function waitEngine(ms) {
    return new Promise(function (res) {
      if (engine.status === 'ready') return res(true);
      if (engine.status === 'error' || engine.status === 'idle') return res(false);
      var done = false;
      var t = setTimeout(function () { if (!done) { done = true; res(false); } }, ms);
      engine.waiters.push(function (ok) { if (!done) { done = true; clearTimeout(t); res(ok); } });
    });
  }

  function loadModel() {
    if (engine.status !== 'ready' || engine.model === 'loading' || engine.model === 'ready') return;
    engine.model = 'loading'; engine.pct = 0; engine.stage = ''; engine.err = '';
    var id = ++engine.seq;
    engine.pending[id] = { kind: 'load' };
    engineSend({ type: 'load', id: id, model: cfgModel, host: cfgModelHost });
    syncLabels();
  }

  function askEngine(q, onToken) {
    return new Promise(function (resolve, reject) {
      var id = ++engine.seq;
      var timer = setTimeout(function () { delete engine.pending[id]; reject(new Error('timeout')); }, 240000);
      engine.pending[id] = {
        kind: 'ask',
        onToken: onToken,
        resolve: function (r) { clearTimeout(timer); resolve(r); },
        reject: function (e) { clearTimeout(timer); reject(e); },
      };
      engineSend({ type: 'ask', id: id, q: q });
    });
  }

  window.addEventListener('message', function (ev) {
    var d = ev.data;
    if (!d || d.ns !== NS || !engine.frame || ev.source !== engine.frame.contentWindow) return;
    if (engineOrigin !== '*' && ev.origin !== engineOrigin) return;
    var p = d.id ? engine.pending[d.id] : null;
    if (d.type === 'ready') {
      if (engine.status !== 'ready') {
        setEngine('ready');
        var was = false; try { was = localStorage.getItem(MODEL_FLAG) === '1'; } catch (_e) {}
        if (cfgAutoload || was) loadModel();
      }
    } else if (d.type === 'fatal') {
      engine.err = d.message || ''; setEngine('error');
    } else if (d.type === 'progress' && p && p.kind === 'load') {
      if (typeof d.progress === 'number') engine.pct = Math.max(engine.pct, Math.round(d.progress));
      engine.stage = d.stage || ''; syncLabels();
    } else if (d.type === 'loaded' && p) {
      delete engine.pending[d.id];
      if (d.ok) { engine.model = 'ready'; engine.device = d.device || ''; try { localStorage.setItem(MODEL_FLAG, '1'); } catch (_e) {} }
      else { engine.model = 'failed'; engine.err = d.message || ''; try { localStorage.removeItem(MODEL_FLAG); } catch (_e) {} }
      syncLabels();
    } else if (d.type === 'token' && p && p.onToken) {
      p.onToken(d.t);
    } else if (d.type === 'answer' && p) {
      delete engine.pending[d.id]; p.resolve(d.res);
    } else if (d.type === 'error' && p) {
      delete engine.pending[d.id]; p.reject(new Error(d.message || 'engine error'));
    }
  });

  /* ---------- UI ---------- */
  function T(fa, en) { return state.lang === 'fa' ? fa : en; }

  function syncLabels() {
    var fa = state.lang === 'fa';
    panel.setAttribute('dir', fa ? 'rtl' : 'ltr');
    var sub;
    if (state.mode === 'server') sub = 'Self-Hosted';
    else if (state.mode === 'lite') sub = 'Lite · KB';
    else if (engine.model === 'ready') sub = 'Qwen · ' + (engine.device || 'local').toUpperCase();
    else sub = 'Browser-Local';
    wSub.textContent = sub + ' · YCCA';
    wLang.textContent = fa ? 'EN' : 'FA';
    wClear.textContent = fa ? 'پاک‌کردن' : 'Clear';
    wInput.placeholder = fa ? 'سؤال خود را بنویسید…' : 'Ask Nononick AI…';
    wSend.textContent = fa ? 'ارسال' : 'Send';
    launcher.classList.toggle('busy', engine.model === 'loading' || state.busy);
    renderBanner();
  }

  function renderBanner() {
    var html = '', show = true;
    if (state.mode !== 'local') show = false;
    else if (engine.status === 'starting') html = T('در حال راه‌اندازی موتور…', 'Starting engine…');
    else if (engine.status === 'error') html = T('موتور محلی در دسترس نیست؛ با دانش داخلی ویجت پاسخ می‌دهم.', 'Local engine unavailable; answering from the built-in knowledge base.');
    else if (engine.status === 'ready' && engine.model === 'none')
      html = T('مدل هوش مصنوعی روی همین دستگاه اجرا می‌شود. بار اول حدود ' + (cfgSize || '۵۰۰ مگابایت یا بیشتر') + ' دانلود می‌شود و بعد ذخیره می‌ماند.',
               'The AI model runs on this device. First use downloads about ' + (cfgSize || '500 MB+') + ', then it is cached.') +
        '<br><button type="button" class="btn-sm" id="wLoad">' + T('دانلود و فعال‌سازی مدل', 'Download & enable model') + '</button>';
    else if (engine.model === 'loading')
      html = T('در حال بارگذاری مدل… ', 'Loading model… ') + (engine.pct ? engine.pct + '%' : '') +
        '<div class="bar"><i style="width:' + (engine.pct || 3) + '%"></i></div>';
    else if (engine.model === 'failed')
      html = T('بارگذاری مدل ناموفق بود؛ با هستهٔ محلی پاسخ می‌دهم. ', 'Model failed to load; answering with the local core. ') +
        '<br><button type="button" class="btn-sm" id="wLoad">' + T('تلاش دوباره', 'Retry') + '</button>';
    else show = false;
    wBanner.innerHTML = html;
    wBanner.classList.toggle('show', show && !!html);
  }

  function saveHistory() { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history.slice(-24))); } catch (_e) {} }

  function renderMessages() {
    wMsgs.innerHTML = '';
    if (state.history.length === 0) {
      var empty = document.createElement('div');
      empty.className = 'msg bot';
      empty.textContent = T('سلام! من دستیار هوشمند Nononick هستم. به فارسی یا انگلیسی بپرسید.', 'Hello! I am the Nononick AI assistant. Ask in English or Persian.');
      wMsgs.appendChild(empty);
      return;
    }
    state.history.forEach(function (entry, idx) {
      var el = document.createElement('div');
      el.className = 'msg ' + (entry.role === 'user' ? 'user' : 'bot' + (entry.abstained ? ' abstain' : ''));
      var body = document.createElement('div');
      body.style.whiteSpace = 'pre-wrap';
      body.textContent = entry.text;
      el.appendChild(body);
      if (entry.role === 'assistant') {
        var meta = document.createElement('div');
        meta.className = 'meta';
        var confPct = Math.round((entry.confidence || 0) * 100);
        meta.innerHTML =
          '<span>' + escapeHtml(entry.budgetLabel || 'YCCA') + ' · ' + confPct + '%</span>' +
          '<button type="button" class="btn-sm" data-copy="' + idx + '">' + T('کپی', 'Copy') + '</button>' +
          '<button type="button" class="btn-sm" data-fb="positive:' + idx + '">✓</button>' +
          '<button type="button" class="btn-sm" data-fb="negative:' + idx + '">✕</button>';
        el.appendChild(meta);
        if (entry.sources && entry.sources.length) {
          var srcDiv = document.createElement('div');
          srcDiv.style.cssText = 'font-size:11px;color:#7dd3fc;margin-top:4px';
          srcDiv.textContent = T('منابع: ', 'Sources: ') + entry.sources.map(function (s) { return s.title; }).join(' · ');
          el.appendChild(srcDiv);
        }
        if (entry.diagnostics) {
          var det = document.createElement('details');
          det.style.marginTop = '5px';
          var sum = document.createElement('summary');
          sum.style.cssText = 'font-size:11px;color:#94a3b8;cursor:pointer';
          sum.textContent = T('جزئیات', 'Diagnostics');
          var diag = document.createElement('div');
          diag.className = 'diag';
          diag.textContent = entry.diagnostics;
          det.appendChild(sum); det.appendChild(diag);
          el.appendChild(det);
        }
      }
      wMsgs.appendChild(el);
    });
    wMsgs.scrollTop = wMsgs.scrollHeight;
  }

  wBanner.addEventListener('click', function (ev) {
    var t = ev.target;
    if (t && t.id === 'wLoad') { engine.model = 'none'; loadModel(); }
  });

  wMsgs.addEventListener('click', function (ev) {
    var target = ev.target;
    if (!(target instanceof HTMLElement)) return;
    var copyIdx = target.getAttribute('data-copy');
    if (copyIdx !== null) {
      var item = state.history[Number(copyIdx)];
      if (item && navigator.clipboard) { navigator.clipboard.writeText(item.text); target.textContent = '✓'; }
      return;
    }
    var fbAttr = target.getAttribute('data-fb');
    if (fbAttr) {
      var parts = fbAttr.split(':');
      var item2 = state.history[Number(parts[1])];
      if (item2 && item2.experienceId) engineSend({ type: 'feedback', experienceId: item2.experienceId, kind: parts[0] });
      target.style.borderColor = '#38bdf8';
    }
  });

  function toggleOpen(force) {
    state.open = typeof force === 'boolean' ? force : !state.open;
    panel.classList.toggle('open', state.open);
    if (state.open) { startEngine(); wInput.focus(); }
  }

  launcher.addEventListener('click', function () { toggleOpen(); });
  wClose.addEventListener('click', function () { toggleOpen(false); });
  wLang.addEventListener('click', function () { state.lang = state.lang === 'fa' ? 'en' : 'fa'; syncLabels(); renderMessages(); });
  wClear.addEventListener('click', function () { state.history = []; saveHistory(); renderMessages(); });
  document.addEventListener('keydown', function (e) {
    if (e.altKey && (e.key === 'y' || e.key === 'Y')) { e.preventDefault(); toggleOpen(); }
    else if (e.key === 'Escape' && state.open) toggleOpen(false);
  });

  function applyLocal(botEntry, r) {
    botEntry.text = r.answer; botEntry.confidence = r.confidence; botEntry.abstained = r.abstained;
    botEntry.budgetLabel = r.budgetLabel; botEntry.sources = r.sources; botEntry.diagnostics = r.diagnostics;
  }

  wForm.addEventListener('submit', async function (e) {
    e.preventDefault();
    var q = wInput.value.trim();
    if (!q || state.busy) return;
    wInput.value = '';
    state.busy = true; wSend.disabled = true; syncLabels();

    state.history.push({ role: 'user', text: q });
    var botEntry = { role: 'assistant', text: T('در حال پردازش…', 'Thinking…'), confidence: 0, budgetLabel: 'Evaluating', sources: [], diagnostics: '', abstained: false };
    state.history.push(botEntry);
    renderMessages();

    try {
      var useEngine = state.mode === 'local' && (engine.status === 'ready' || (engine.status === 'starting' && (await waitEngine(20000))));
      if (useEngine) {
        var streamed = '';
        var res = await askEngine(q, function (tok) { streamed += tok; botEntry.text = streamed; renderMessages(); });
        botEntry.text = res.answer;
        botEntry.confidence = res.confidence;
        botEntry.abstained = res.abstained;
        botEntry.experienceId = res.experienceId;
        botEntry.budgetLabel = (res.effort || 'YCCA') + (res.strategyUsed ? ' · ' + res.strategyUsed : '');
        botEntry.sources = res.citations || [];
        botEntry.diagnostics = 'Backend: ' + res.backendUsed + ' (' + res.modelName + ')\nCategory: ' + res.category + ' | Steps: ' + res.steps + ' | Elapsed: ' + res.elapsedMs + 'ms | Stop: ' + res.stop;
        if (res.nlc && res.nlc.ok) {
          var nc = res.nlc, cat = nc.category || {}, un = nc.uncertainty || {};
          botEntry.diagnostics += '\nNLC: ' + (cat.label || '?') + ' ' + Math.round((cat.probability || 0) * 100) + '%'
            + ' | uncertain: ' + (un.isUncertain ? 'yes' : 'no')
            + (typeof un.normalizedEntropy === 'number' ? ' (H=' + Math.round(un.normalizedEntropy * 100) + '%)' : '')
            + ' | ' + ((nc.checkpoint && nc.checkpoint.preset) || '') + ' ' + ((nc.checkpoint && nc.checkpoint.params) || 0) + ' params';
        } else if (res.nlc && res.nlc.reason === 'no-checkpoint') {
          botEntry.diagnostics += '\nNLC: no trained checkpoint yet (train one in nlc.html)';
        }
      } else if (state.mode === 'server') {
        var resp = await fetch(cfgEndpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ messages: [{ role: 'user', content: q }], maxTokens: 256, stream: true }) });
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        var reader = resp.body.getReader(), decoder = new TextDecoder(), acc = '', buf = '';
        while (true) {
          var chunk = await reader.read();
          if (chunk.done) break;
          buf += decoder.decode(chunk.value, { stream: true });
          var lines = buf.split('\n'); buf = lines.pop() || '';
          for (var i = 0; i < lines.length; i++) {
            if (lines[i].indexOf('data: ') !== 0) continue;
            var payload = lines[i].slice(6).trim();
            if (payload === '[DONE]') continue;
            try { var obj = JSON.parse(payload); if (obj.token) { acc += obj.token; botEntry.text = acc; renderMessages(); } } catch (_err) {}
          }
        }
        botEntry.confidence = 0.72; botEntry.budgetLabel = 'Self-Hosted Stream';
        botEntry.diagnostics = 'Mode: server proxy (' + cfgEndpoint + ')';
      } else {
        applyLocal(botEntry, standaloneLocalAnswer(q));
      }
    } catch (err) {
      applyLocal(botEntry, standaloneLocalAnswer(q));
      botEntry.diagnostics = 'Fallback reason: ' + (err && err.message ? err.message : String(err));
    } finally {
      state.busy = false; wSend.disabled = false;
      saveHistory(); syncLabels(); renderMessages();
    }
  });

  window.NononickWidget = {
    open: function () { toggleOpen(true); },
    close: function () { toggleOpen(false); },
    toggle: function () { toggleOpen(); },
    setLang: function (l) { state.lang = l === 'fa' ? 'fa' : 'en'; syncLabels(); renderMessages(); },
    loadModel: function () { startEngine(); waitEngine(30000).then(function (ok) { if (ok) loadModel(); }); },
  };

  syncLabels();
  renderMessages();
})();
