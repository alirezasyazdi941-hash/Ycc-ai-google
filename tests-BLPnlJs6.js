import{T as e,c as t,i as n,l as r,n as i,r as a,t as o}from"./benchmarkSuite-DVqSX4Ys.js";async function s(){let s=document.getElementById(`tests-root`);if(!s)return;let c=(t,r,o,c)=>{let u=r.filter(e=>e.passed).length,d=r.length,f=typeof navigator<`u`?navigator.onLine:!0;s.innerHTML=`
      <div class="space-y-5">
        <header class="surface-panel rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4">
          <div class="space-y-1">
            <h1 class="text-xl font-semibold text-slate-100">${e(a)} · Browser Self-Test Runner</h1>
            <p class="text-xs text-slate-400">
              Author: <strong class="text-slate-200">${e(i)}</strong> ·
              <a class="text-cyan-400 underline" href="./index.html">Back to Main Lab</a> ·
              <a class="text-cyan-400 underline" href="${e(n)}" target="_blank" rel="noopener">GitHub Pages</a> ·
              <span class="${f?`text-emerald-400`:`text-amber-300`}">${f?`Online`:`Offline Mode (Cached)`}</span>
            </p>
          </div>
          <div class="flex items-center gap-2">
            <button type="button" id="btnRerunStandaloneTests" class="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium">
              Re-Run Verification Suite
            </button>
          </div>
        </header>

        <section class="surface-panel rounded-2xl p-5 space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-3">
            <div class="text-sm font-mono">
              Status: <strong class="${c?`text-rose-400`:d>0&&u===d?`text-emerald-400`:`text-cyan-300`}">${e(t)}</strong>
              ${o===null?``:` · <span class="text-slate-400">${o.toFixed(1)} ms</span>`}
            </div>
            ${d>0?`<div class="text-sm font-mono font-semibold ${u===d?`text-emerald-400`:`text-rose-400`}">${u}/${d} PASSED</div>`:``}
          </div>
          ${c?`<div class="surface-inset rounded-xl p-3 text-xs font-mono text-rose-300">${e(c)}</div>`:``}
          <div class="space-y-2">
            ${r.map(t=>`
              <div class="surface-inset rounded-xl p-3 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                <div class="space-y-0.5">
                  <div class="text-slate-100 font-semibold">${e(t.name)}</div>
                  <div class="text-slate-400">${e(t.detail)}</div>
                </div>
                <span class="px-2.5 py-1 rounded-lg font-semibold ${t.passed?`bg-emerald-950/70 text-emerald-300 border border-emerald-500/40`:`bg-rose-950/70 text-rose-300 border border-rose-500/40`}">
                  ${t.passed?`PASS`:`FAIL`}
                </span>
              </div>`).join(``)}
          </div>
        </section>
      </div>
    `,s.querySelector(`#btnRerunStandaloneTests`)?.addEventListener(`click`,()=>{l()})},l=async()=>{c(`Running YCCA Core + APCA Phase 1–4 Verification Suite…`,[],null,null);let e=performance.now();try{let n=new r;await n.init();let i=new o().runUnitAndGradientTests(),a=await t(n),s=[...i,...a],l=s.filter(e=>e.passed).length;c(l===s.length?`ALL TESTS PASSED`:`SOME TESTS FAILED`,s,performance.now()-e,null)}catch(t){c(`EXECUTION ERROR`,[],performance.now()-e,t instanceof Error?t.message:String(t))}};await l()}document.addEventListener(`DOMContentLoaded`,()=>{s()});