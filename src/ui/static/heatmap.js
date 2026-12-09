// Residual viewer: plays a decomposition back in the browser, permutation by permutation.
// Data written by src/residual.py (write_viewer_data): meta.json, then per part a .bin with the
// part's matrix (float32 n*n), its weights (float32 N) and its columns (int16 N*n, -1 = none).
window.bvnHeat = (() => {
  const STOPS = [[15, 17, 40], [90, 70, 200], [200, 90, 180], [250, 190, 70]];
  function colour(x) {
    if (x <= 1e-9) return [11, 13, 18];
    const f = Math.min(1, x) * (STOPS.length - 1), i = Math.min(STOPS.length - 2, Math.floor(f)), u = f - i;
    return STOPS[i].map((c, k) => Math.round(c + (STOPS[i + 1][k] - c) * u));
  }
  const views = {};

  async function mount(id, base) {
    const root = document.getElementById(id);
    if (!root) return;
    const meta = await (await fetch(base + '/meta.json', {cache: 'no-store'})).json();
    root.innerHTML = `
      <div style="display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap">
        <canvas width="512" height="512" style="border-radius:6px;image-rendering:pixelated;background:#000"></canvas>
        <div style="min-width:180px;font-size:13px">
          <div class="bh-l">Part</div><select class="bh-part"></select>
          <div class="bh-l">Step</div><div class="bh-v bh-step"></div>
          <div class="bh-l">Remaining weight</div><div class="bh-v bh-rem"></div>
          <div class="bh-l">Non-zero cells</div><div class="bh-v bh-nnz"></div>
          <div class="bh-l">Last weight removed</div><div class="bh-v bh-w"></div>
          <div class="bh-l">Hover</div><div class="bh-hov" style="min-height:18px">–</div>
          <label style="display:block;margin-top:10px"><input type="checkbox" class="bh-rescale"> rescale each step</label>
          <canvas class="bh-scale" width="24" height="160" style="margin-top:10px;border-radius:4px"></canvas>
          <div class="bh-l bh-max"></div>
        </div>
      </div>
      <div style="display:flex;gap:10px;align-items:center;margin-top:12px;max-width:760px">
        <button class="bh-play">▶ Play</button><button class="bh-back">◀</button><button class="bh-fwd">▶|</button>
        <input type="range" class="bh-slider" min="0" value="0" style="flex:1">
        <span style="color:#8a90a6;font-size:12px">speed</span>
        <select class="bh-speed" title="1× = 16 steps a second; faster speeds draw several steps per frame">${
          [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64].map(x => `<option value="${x}">${x}×</option>`).join('')}</select>
        <span class="bh-rate" style="color:#8a90a6;font-size:12px;min-width:120px"></span>
      </div>
      <style>.bh-l{color:#8a90a6;font-size:11px;margin-top:10px}.bh-v{font-size:20px;font-weight:600}
      #${id} button,#${id} select{background:#1e2230;color:#e6e8ef;border:1px solid #2a2f40;border-radius:8px;padding:5px 10px}</style>`;
    const q = s => root.querySelector(s);
    const v = {root, base, meta, n: meta.n, part: null, t: 0, timer: null, acc: 0, last: 0};
    const BASE = 16;                         // steps a second at 1x (the old "normal", one step per 60 ms)
    views[id] = v;
    meta.parts.forEach((p, i) => { const o = document.createElement('option'); o.value = i; o.textContent = `${p.name} (N = ${p.N})`; q('.bh-part').appendChild(o); });
    const cv = root.querySelector('canvas'), ctx = cv.getContext('2d');
    const off = document.createElement('canvas'); off.width = v.n; off.height = v.n;
    const octx = off.getContext('2d'), img = octx.createImageData(v.n, v.n);
    const px = 512 / v.n;

    async function load(i) {
      const p = meta.parts[i], buf = await (await fetch(base + '/' + p.file, {cache: 'no-store'})).arrayBuffer();
      const nn = v.n * v.n;
      v.part = {p, D: new Float32Array(buf, 0, nn), w: new Float32Array(buf, nn * 4, p.N),
                cols: new Int16Array(buf, (nn + p.N) * 4, p.N * v.n)};
      v.R = Float32Array.from(v.part.D); v.t = 0;
      v.max0 = v.part.D.reduce((a, b) => Math.max(a, b), 0); v.total = v.part.D.reduce((a, b) => a + b, 0);
      q('.bh-slider').max = p.N; q('.bh-slider').value = 0;
      q('.bh-max').textContent = `scale: 0 to ${v.max0.toFixed(0)}`;
      draw(); rate();
    }
    function seek(t) {                       // residual at step t, forward from where we are or from 0
      if (t < v.t) { v.R = Float32Array.from(v.part.D); v.t = 0; }
      const {w, cols} = v.part, n = v.n;
      for (; v.t < t; v.t++) { const off2 = v.t * n; for (let i = 0; i < n; i++) { const j = cols[off2 + i]; if (j >= 0) v.R[i * n + j] -= w[v.t]; } }
      draw();
    }
    function draw() {
      const n = v.n, R = v.R; let rem = 0, nnz = 0, mx = 0;
      for (let i = 0; i < n * n; i++) { const x = R[i]; if (x > 1e-6) { rem += x; nnz++; if (x > mx) mx = x; } }
      const scale = q('.bh-rescale').checked ? (mx || 1) : (v.max0 || 1);
      for (let i = 0; i < n * n; i++) { const c = colour(R[i] / scale); img.data[i * 4] = c[0]; img.data[i * 4 + 1] = c[1]; img.data[i * 4 + 2] = c[2]; img.data[i * 4 + 3] = 255; }
      octx.putImageData(img, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(off, 0, 0, 512, 512);
      if (v.t > 0) {
        ctx.fillStyle = 'rgba(255,255,255,.95)'; const o = (v.t - 1) * n, d = Math.max(1.5, px * 0.6);
        for (let i = 0; i < n; i++) { const j = v.part.cols[o + i]; if (j >= 0) ctx.fillRect(j * px + (px - d) / 2, i * px + (px - d) / 2, d, d); }
      }
      q('.bh-step').textContent = `${v.t} / ${v.part.p.N}`;
      q('.bh-rem').textContent = v.total ? (100 * rem / v.total).toFixed(1) + '%' : '–';
      q('.bh-nnz').textContent = nnz.toLocaleString();
      q('.bh-w').textContent = v.t > 0 ? (+v.part.w[v.t - 1].toFixed(3)).toString() : '–';
      q('.bh-slider').value = v.t;
    }
    cv.addEventListener('mousemove', e => {
      const b = cv.getBoundingClientRect(), j = Math.floor((e.clientX - b.left) / px), i = Math.floor((e.clientY - b.top) / px);
      if (v.R && i >= 0 && i < v.n && j >= 0 && j < v.n) q('.bh-hov').textContent = `row ${i}, col ${j}: ${+v.R[i * v.n + j].toFixed(3)}`;
    });
    q('.bh-part').onchange = e => { stop(); load(+e.target.value); };
    q('.bh-slider').oninput = e => { stop(); seek(+e.target.value); };
    q('.bh-rescale').onchange = draw;
    q('.bh-back').onclick = () => { stop(); seek(Math.max(0, v.t - 1)); };
    q('.bh-fwd').onclick = () => { stop(); seek(Math.min(v.part.p.N, v.t + 1)); };
    function stop() { if (v.timer) { cancelAnimationFrame(v.timer); v.timer = null; q('.bh-play').textContent = '▶ Play'; } }
    function rate() {
      const x = +q('.bh-speed').value, sps = BASE * x;
      q('.bh-rate').textContent = `${sps >= 10 ? Math.round(sps) : sps} steps/s` +
        (v.part ? `, whole run ${Math.max(0.1, v.part.p.N / sps).toFixed(1)} s` : '');
      try { localStorage.setItem('bvnHeatSpeed', String(x)); } catch (e) {}
    }
    function frame(now) {                    // as many steps as the speed asks for since the last frame, drawn once
      const dt = Math.min(0.25, (now - v.last) / 1000);
      v.last = now;
      v.acc += dt * BASE * +q('.bh-speed').value;
      const k = Math.floor(v.acc);
      if (k > 0) { v.acc -= k; seek(Math.min(v.part.p.N, v.t + k)); }
      if (v.t >= v.part.p.N) return stop();
      v.timer = requestAnimationFrame(frame);
    }
    q('.bh-play').onclick = () => {
      if (v.timer) return stop();
      if (v.t >= v.part.p.N) seek(0);
      q('.bh-play').textContent = '❚❚ Pause';
      v.acc = 1; v.last = performance.now();
      v.timer = requestAnimationFrame(frame);
    };
    try { const s0 = localStorage.getItem('bvnHeatSpeed'); q('.bh-speed').value = s0 && q(`.bh-speed option[value="${s0}"]`) ? s0 : '1'; }
    catch (e) { q('.bh-speed').value = '1'; }
    q('.bh-speed').onchange = rate;
    const sc = q('.bh-scale').getContext('2d');
    for (let y = 0; y < 160; y++) { const c = colour(1 - y / 160); sc.fillStyle = `rgb(${c})`; sc.fillRect(0, y, 24, 1); }
    await load(0);
  }
  return {mount};
})();
