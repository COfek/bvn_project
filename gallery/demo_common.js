// Shared by the Radix, Euler-tree, every-method and schedule demonstrations (2026-12-10).
// The numbers come from the app (/api/demo/...), which runs the campaigns' own code, untimed.
const CSS = `
:root { --t1:#e6e8ef; --t2:#b9c0d4; --t3:#8a90a6; --bd:#2a2f40; --s1:#171a23; --s2:#1e2230;
        --acc:#f5b041; --ok:#3ecf8e; --bad:#ef6b6b; --sel:#6c8cff; }
* { box-sizing:border-box; }
body { margin:0; padding:18px 22px; background:#0f1117; color:var(--t1); font-family:Inter,"Segoe UI",system-ui,sans-serif; font-size:13.5px; }
h1 { font-size:18px; margin:0 0 4px; font-weight:600; } .sub { color:var(--t3); font-size:12.5px; margin-bottom:12px; max-width:1100px; }
button, select, textarea, input { background:var(--s2); color:var(--t1); border:1px solid var(--bd); border-radius:8px; padding:5px 11px; font:inherit; }
button { cursor:pointer; } button:hover { border-color:#4a5270; } button.on { background:#2b3352; border-color:var(--sel); }
textarea { font-family:Consolas,monospace; font-size:12.5px; width:190px; height:92px; resize:vertical; }
.bar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
.card { background:var(--s1); border:1px solid var(--bd); border-radius:12px; padding:12px 14px; }
.say { font-size:14.5px; line-height:1.5; min-height:44px; padding:10px 14px; border-left:3px solid var(--acc); background:rgba(245,176,65,.07); border-radius:6px; margin-bottom:12px; }
.lbl { color:var(--t3); font-size:11.5px; text-transform:uppercase; letter-spacing:.05em; margin:10px 0 5px; }
.err { color:var(--bad); min-height:18px; }
.grid { display:grid; gap:3px; }
.c { width:44px; height:40px; border-radius:7px; border:1px solid #2a2f40; display:flex; flex-direction:column; align-items:center; justify-content:center; font-size:15px; background:#141720; }
.c small { font-size:9.5px; color:var(--t3); line-height:1; }
.c.zero { color:#3d4256; } .c.match { border:1.5px solid var(--ok); background:rgba(62,207,142,.18); color:#9ff0c9; font-weight:600; }
.h { font-size:11px; color:var(--t3); text-align:center; align-self:center; }
table.t { border-collapse:collapse; font-size:12.5px; } .t th, .t td { padding:3px 9px; border-bottom:1px solid var(--bd); text-align:right; }
.t th { color:var(--t3); font-weight:500; cursor:pointer; } .t td:first-child, .t th:first-child { text-align:left; }
.t tr.cur td { background:rgba(108,140,255,.14); } .t tr.best td { color:var(--ok); }
.back { display:inline-block; margin-bottom:10px; color:#9fb3ff; text-decoration:none; font-size:13px; border:1px solid var(--bd); border-radius:8px; padding:4px 10px; }
`;
document.head.insertAdjacentHTML('beforeend', `<style>${CSS}</style>`);

const D = {
  $: s => document.querySelector(s),
  async api(path, body) {
    const r = await fetch('/api/demo/' + path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    return j;
  },
  parse(text) { return text.trim().split(/\n+/).map(r => r.trim().split(/[\s,]+/).map(Number)); },
  fmt(x) { return Number.isInteger(x) ? String(x) : (+x.toFixed(3)).toString(); },
  // the examples select and the textarea: picking an example fills the textarea
  async examples(sel, ta, list) {
    const ex = await (await fetch('/api/demo/examples')).json();
    sel.innerHTML = list.map(([k, t]) => `<option value="${k}">${t}</option>`).join('') + '<option value="own">Your own matrix</option>';
    const fill = () => { if (sel.value !== 'own') ta.value = ex[sel.value].map(r => r.join(' ')).join('\n'); };
    sel.onchange = fill; ta.oninput = () => { sel.value = 'own'; }; fill();
  },
  // a matrix as a grid of cells; cell(i, j, v) returns {cls, sub} for extra class and small text
  grid(M, cell = () => ({}), opt = {}) {
    const n = M.length, w = opt.w || 44, h = opt.h || 40;
    let s = `<div class="grid" style="grid-template-columns:${opt.heads === false ? '' : '22px '}repeat(${n},${w}px)">`;
    if (opt.heads !== false) { s += '<div></div>'; for (let j = 0; j < n; j++) s += `<div class="h">${j}</div>`; }
    for (let i = 0; i < n; i++) {
      if (opt.heads !== false) s += `<div class="h">${i}</div>`;
      for (let j = 0; j < n; j++) {
        const v = M[i][j], c = cell(i, j, v) || {};
        s += `<div class="c ${v ? '' : 'zero'} ${c.cls || ''}" style="width:${w}px;height:${h}px">${D.fmt(v)}${c.sub ? `<small>${c.sub}</small>` : ''}</div>`;
      }
    }
    return s + '</div>';
  },
  // a small heat map for big trees: one coloured square per entry
  mini(M, px, max) {
    const n = M.length;
    let s = `<div style="display:grid;grid-template-columns:repeat(${n},${px}px);gap:1px">`;
    for (const row of M) for (const v of row) {
      const a = max ? v / max : 0;
      s += `<div title="${v}" style="width:${px}px;height:${px}px;border-radius:1px;background:${v ? `rgba(108,140,255,${0.25 + 0.75 * a})` : '#141720'}"></div>`;
    }
    return s + '</div>';
  },
  // step controls: steps is an array, show(i) draws step i
  stepper(root, steps, show) {
    root.innerHTML = `<button data-a="first" title="first step">⏮</button><button data-a="prev" title="previous step">◀</button>
      <button data-a="play">▶ Play</button><button data-a="next" title="next step">▶|</button><button data-a="last" title="last step">⏭</button>
      <span style="color:var(--t3);font-size:12px">speed</span><input type="range" min="1" max="8" value="4" style="width:90px;padding:0">
      <span class="pos" style="color:var(--t3);font-size:12px"></span>`;
    const st = {i: 0, timer: null};
    const go = i => { st.i = Math.max(0, Math.min(steps.length - 1, i)); root.querySelector('.pos').textContent = `step ${st.i + 1} of ${steps.length}`; show(st.i); };
    const stop = () => { clearInterval(st.timer); st.timer = null; root.querySelector('[data-a=play]').textContent = '▶ Play'; };
    root.onclick = e => {
      const a = e.target.dataset.a; if (!a) return;
      if (a === 'play') {
        if (st.timer) return stop();
        if (st.i >= steps.length - 1) go(0);
        e.target.textContent = '❚❚ Pause';
        st.timer = setInterval(() => { if (st.i >= steps.length - 1) return stop(); go(st.i + 1); }, 2400 / +root.querySelector('input').value);
        return;
      }
      stop(); go({first: 0, prev: st.i - 1, next: st.i + 1, last: steps.length - 1}[a]);
    };
    document.onkeydown = e => {
      if (/TEXTAREA|INPUT|SELECT/.test(e.target.tagName)) return;
      if (e.key === 'ArrowRight') { stop(); go(st.i + 1); } else if (e.key === 'ArrowLeft') { stop(); go(st.i - 1); }
      else if (e.key === ' ') { e.preventDefault(); root.querySelector('[data-a=play]').click(); }
    };
    go(0);
    return st;
  },
  // N against cycle length, one labelled point per setup
  scatter(points, opt = {}) {
    const W = opt.w || 420, H = opt.h || 260, P = 42;
    const xs = points.map(p => p.x), ys = points.map(p => p.y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const sx = x => P + (x1 > x0 ? (x - x0) / (x1 - x0) : 0.5) * (W - 2 * P), sy = y => H - P + 10 - (y1 > y0 ? (y - y0) / (y1 - y0) : 0.5) * (H - 2 * P);
    let s = `<svg width="${W}" height="${H}" style="background:#141720;border-radius:8px">`;
    s += `<text x="${W / 2}" y="${H - 6}" fill="#8a90a6" font-size="11" text-anchor="middle">${opt.xl || 'N (permutations)'}</text>`;
    s += `<text x="12" y="${H / 2}" fill="#8a90a6" font-size="11" text-anchor="middle" transform="rotate(-90 12 ${H / 2})">${opt.yl || 'cycle length'}</text>`;
    const seen = {};                       // points at the same place share one label
    for (const p of points) { const key = p.x + ',' + p.y; if (p.label) seen[key] = seen[key] ? seen[key] + ', ' + p.label : p.label; }
    const done = new Set();
    for (const p of points) {
      const key = p.x + ',' + p.y, lab = done.has(key) ? '' : (seen[key] || ''); done.add(key);
      s += `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="${p.hi ? 6 : 4.5}" fill="${p.col || '#6c8cff'}" stroke="${p.hi ? '#fff' : 'none'}"><title>${p.label}: N = ${p.x}, cycle = ${D.fmt(p.y)}</title></circle>`;
      if (lab) s += `<text x="${sx(p.x) + 7}" y="${sy(p.y) - 6}" fill="#b9c0d4" font-size="10.5">${lab}</text>`;
    }
    return s + '</svg>';
  },
};
document.body.insertAdjacentHTML('afterbegin', '<a class="back" href="/" target="_top">← Back to BvN Lab</a>');
