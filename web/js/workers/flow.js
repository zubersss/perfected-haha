// Water and sliding ground in their own thread, at fixed 30 steps a second. The picture never waits for this.
const HZ = 30, X = 60 / HZ; // X: how many sixtieths of a second one step covers
let e, G, LO = -32, RG = 128, N = 512, timer = 0, cost = [], sent = [], late = 0, storm = false, pool = [];
const T34 = Math.tan(34 * Math.PI / 180), cell = m => (m + 128) * 2;
async function load() { const b = await (await fetch(new URL('../../lib/flow.wasm', import.meta.url))).arrayBuffer(); e = (await WebAssembly.instantiate(b, {})).instance.exports; }
let springs = [], drains = []; // [x, z, radius in cells, amount a sixtieth of a second]
function ground(q, g) { LO = g.min; RG = g.range; e.init(N, .5); const o = e.origin(), P = e.stride(), s = new Float32Array(e.memory.buffer, e.solid(), P * P), l = new Float32Array(e.memory.buffer, e.loose(), P * P);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const h = q[y * N + x] / 65535 * g.range + g.min; l[o + y * P + x] = .8; s[o + y * P + x] = h - .8; } for (let i = 0; i < 60; i++) e.slide(T34 * 4, .2); }
function step(n) {
  const k = n * X, t = k / 60; for (const [x, z, r, a] of springs) e.add(0, cell(x), cell(z), r, a * (storm ? 1.6 : 1) * X); // the river's source and the feet of the waterfalls
  if (storm) { if (k % 480 < 50) for (let i = -1; i < 2; i++) e.add(0, cell(2 + i * 8), cell(-34), 20, .13 * X); // a great wave every eight seconds
    if (k % 40 === 0) { const a = k * 1.7, x = -4 + Math.sin(a) * 26, z = 34 + Math.cos(a * 1.3) * 26; e.add(1, cell(x), cell(z), 9, -3); e.add(1, cell(x + 9), cell(z), 8, 2.5); } } // craters and heaps of loose earth
  for (const [x, z, r, a] of drains) e.add(0, cell(x), cell(z), r, -a * X); e.flow(1 / HZ); e.slide(T34, .24); return t;
}
function run() { let k = 0, t0 = performance.now(); const loop = () => { const now = performance.now(); let n = 0;
    while (t0 + k * 1000 / HZ <= now && n < 3) { const a = performance.now(); step(k++); { const s = performance.now(); e.pack(LO, RG); const b = pool.pop() || new ArrayBuffer(N * N * 4); new Uint32Array(b).set(new Uint32Array(e.memory.buffer, e.packed(), N * N)); postMessage({ type: 'heights', buf: b, step: k }, [b]); sent.push(performance.now() - s); } cost.push(performance.now() - a); n++; }
    if (t0 + k * 1000 / HZ < now - 50) { late += Math.round((now - t0) * HZ / 1000 - k); t0 = now - k * 1000 / HZ; } timer = setTimeout(loop, Math.max(0, t0 + k * 1000 / HZ - performance.now())); }; loop(); }
onmessage = async ({ data: m }) => { try {
  if (m.type === 'init') { G = m; springs = m.springs; drains = m.drains; await load(); ground(m.ground, m.g); for (let i = 0; i < (m.warm ?? 1500) / X; i++) step(i); e.pack(LO, RG); const b = new Uint32Array(e.memory.buffer, e.packed(), N * N).slice().buffer; postMessage({ type: 'heights', buf: b, step: 0 }, [b]); postMessage({ type: 'ready', shared: typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated }); }
  if (m.type === 'bench') { const out = {}; const was = N; for (const n of [256, 512]) { e.init(n, .5); e.add(0, n / 2, n / 2, n / 3, 4); e.add(1, n / 2, n / 2, n / 4, 9); const t = []; for (let i = 0; i < m.steps; i++) { const a = performance.now(); for (let j = 0; j < 4; j++) { e.flow(1 / 60); e.slide(T34, .2); e.pack(LO, RG); } t.push((performance.now() - a) / 4); } out[n] = t; } N = was; ground(G.ground, G.g); for (let i = 0; i < 300; i++) step(i); postMessage({ type: 'bench', out }); }
  if (m.type === 'start') { storm = m.storm; cost = []; late = 0; clearTimeout(timer); run(); }
  if (m.type === 'stop') clearTimeout(timer);
  if (m.type === 'give') pool.push(m.buf);
  if (m.type === 'cost') { postMessage({ type: 'cost', cost, late, sent }); cost = []; sent = []; late = 0; }
} catch (err) { postMessage({ type: 'error', error: String(err && err.stack || err) }); } };
