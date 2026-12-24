// Water and sliding ground: nothing is lost, nothing appears, and loose ground rests at 34 degrees or less.
import { readFileSync } from 'node:fs'; import test from 'node:test'; import assert from 'node:assert/strict';
const bytes = readFileSync(new URL('../web/lib/flow.wasm', import.meta.url)); const T34 = Math.tan(34 * Math.PI / 180);
const make = async (n = 512) => { const { instance: { exports: e } } = await WebAssembly.instantiate(bytes, {}); e.init(n, .5); const f = p => new Float32Array(e.memory.buffer, p, e.stride() ** 2); return { e, n, at: (x, y) => e.origin() + y * e.stride() + x, solid: f(e.solid()), loose: f(e.loose()), water: f(e.water()) }; };
const near = (a, b, r, m) => assert.ok(Math.abs(a - b) <= r * Math.abs(b), `${m}: ${a} vs ${b}`);
test('water keeps its volume and levels out in a basin', async () => { const g = await make(128);
  for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) g.solid[g.at(x, y)] = Math.hypot(x - 64, y - 64) * .05;
  g.e.add(0, 30, 64, 14, 3); const v = g.e.total(0); for (let i = 0; i < 6000; i++) g.e.flow(1 / 60); near(g.e.total(0), v, 1e-3, 'volume');
  const lv = []; for (let x = 50; x < 78; x++) { const i = g.at(x, 64); if (g.water[i] > .1) lv.push(g.solid[i] + g.water[i]); } assert.ok(lv.length > 10, 'water collected in the middle'); assert.ok(Math.max(...lv) - Math.min(...lv) < .05, `surface is level (${Math.max(...lv) - Math.min(...lv)})`); });
test('loose ground slides to 34 degrees and keeps its volume', async () => { const g = await make(128); g.e.add(1, 64, 64, 12, 14); const v = g.e.total(1);
  const steep = () => { let m = 0; for (let y = 1; y < 126; y++) for (let x = 1; x < 126; x++) { const i = g.at(x, y); if (g.loose[i] > .01 || g.loose[i + 1] > .01) m = Math.max(m, Math.abs(g.loose[i] - g.loose[i + 1]) / .5); } return m; };
  assert.ok(steep() > 2); for (let i = 0; i < 4000; i++) g.e.slide(T34, .2); near(g.e.total(1), v, 1e-3, 'volume'); assert.ok(steep() < T34 * 1.03, `slope ${steep()} > ${T34}`); });
test('a hole in loose ground is filled by its edges', async () => { const g = await make(128); for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) g.loose[g.at(x, y)] = 6; g.e.add(1, 64, 64, 6, -30); const d = g.loose[g.at(64, 64)]; for (let i = 0; i < 1500; i++) g.e.slide(T34, .2); assert.ok(d === 0 && g.loose[g.at(64, 64)] > 1, `filled to ${g.loose[g.at(64, 64)]}`); });
test('packing keeps heights to 2 mm', async () => { const g = await make(64); g.solid[g.at(10, 9)] = 23.456; g.water[g.at(10, 9)] = 1.5; g.e.pack(-16, 128); const p = new Uint16Array(g.e.memory.buffer, g.e.packed(), 64 * 64 * 2), h = v => v / 65535 * 128 - 16; const i = (9 * 64 + 10) * 2; assert.ok(Math.abs(h(p[i]) - 23.456) < .003 && Math.abs(h(p[i + 1]) - 24.956) < .003); });
