// Where things stand in the 256 x 256 m test tile. Pure functions, so tests can run them without a browser.
import { rng } from './math.js';
export const TILE = 256, CELL = .5, N = 512, KINDS = ['trunk', 'branch', 'fern', 'boulder', 'block', 'sword', 'chunk', 'water'], K = Object.fromEntries(KINDS.map((k, i) => [k, i])), FLOATS = 12;
/** How far the full model and the simplified model reach, in metres. */
export const reach = k => k === 'chunk' || k === 'water' ? [34, 100] : [60, 200];
export const BLOCKS = 1200, SWORDS = 1000;
export function heightAt(q, g, x, z) { const u = Math.min(N - 1.001, Math.max(0, (x + TILE / 2) / CELL)), v = Math.min(N - 1.001, Math.max(0, (z + TILE / 2) / CELL)), i = u | 0, j = v | 0, a = u - i, b = v - j, h = k => q[k] / 65535 * g.range + g.min, o = j * N + i; return (h(o) * (1 - a) + h(o + 1) * a) * (1 - b) + (h(o + N) * (1 - a) + h(o + N + 1) * a) * b; }
export const riverX = z => 11 * Math.sin(z * .028) + 4 * Math.sin(z * .07 + 1);
/** Static things, 12 numbers each: position, kind + texture layer, rotation, scale, seed. Sorted by kind. */
export function layout(q, g, layers, density = 1) {
  const r = rng(11), out = KINDS.map(() => []), H = (x, z) => heightAt(q, g, x, z), quat = (yaw, pitch = 0, roll = 0) => { const [cy, sy, cp, sp, cr, sr] = [yaw, pitch, roll].flatMap(a => [Math.cos(a / 2), Math.sin(a / 2)]); return [cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr, cy * cp * sr - sy * sp * cr, cy * cp * cr + sy * sp * sr]; };
  const put = (k, x, y, z, rot, s, layer) => out[K[k]].push([x, y, z, K[k] | layer << 8, ...rot, ...(Array.isArray(s) ? s : [s, s, s]), r()]), slope = (x, z) => Math.hypot(H(x + 1, z) - H(x - 1, z), H(x, z + 1) - H(x, z - 1)) / 2;
  const trees = [], clear = (x, z) => Math.abs(x - riverX(z)) > 13 && !(z < -58 && Math.abs(x - riverX(z)) < 24) && trees.every(t => Math.hypot(t[0] - x, t[1] - z) > 13);
  for (let i = 0; i < 4000 && trees.length < 110; i++) { const x = (r() - .5) * 246, z = (r() - .5) * 246; if (clear(x, z) && slope(x, z) < .8) trees.push([x, z, .62 + r() * .45]); }
  for (const [x, z, s] of trees) { const y = H(x, z); put('trunk', x, y, z, quat(r() * 6.28), s, layers.indexOf('bark')); const n = Math.round(52 * density);
    for (let i = 0; i < n; i++) { const t = .2 + .78 * (i + r()) / n, a = i * 2.4 + r(), h = 80 * t * s, rad = 4 * s * (1 - .72 * t) * .9; put('branch', x + Math.cos(a) * rad, y + h, z + Math.sin(a) * rad, quat(-a, 0, (r() - .5) * .5), (1.25 - .7 * t) * (.75 + r() * .5) * 1.25, layers.indexOf('fir')); } }
  for (let i = 0; i < 2900 * density; i++) { const x = (r() - .5) * 250, z = (r() - .5) * 250, d = Math.abs(x - riverX(z)); if (d < 8 || slope(x, z) > 1) continue; put('fern', x, H(x, z) - .03, z, quat(r() * 6.28, (r() - .5) * .3, (r() - .5) * .3), .8 + r() * .9, layers.indexOf('fern')); }
  for (let i = 0; i < 330 * density; i++) { const z = (r() - .5) * 250, near = r() < .7, x = near ? riverX(z) + (r() < .5 ? -1 : 1) * (4 + r() * 9) : (r() - .5) * 250, s = .35 + r() ** 3 * 2.6; put('boulder', x, H(x, z) - .1 * s, z, quat(r() * 6.28, r() - .5, r() - .5), s, layers.indexOf(r() < .5 ? 'boulder' : 'boulder')); }
  for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) { const x = i * 16 - 128, z = j * 16 - 128, y = H(x + 8, z + 8); put('chunk', x, y, z, [0, 0, 0, 1], [16, 1.5, 16], 1); if (Math.abs(x + 8 - riverX(z + 8)) < 44) put('water', x, y, z, [0, 0, 0, 1], [16, 0, 16], 1); }
  const counts = out.map(a => a.length), flat = new Float32Array(counts.reduce((a, b) => a + b) * FLOATS), u = new Uint32Array(flat.buffer); let o = 0; for (const a of out) for (const e of a) { flat.set(e, o); u[o + 3] = e[3]; o += FLOATS; }
  counts[K.block] = BLOCKS; counts[K.sword] = SWORDS; return { data: flat, count: flat.length / FLOATS, counts, trees };
}
/** Three camera moves used by every test, so results can be compared between runs. t in seconds. */
export function view(name, t, ground) {
  const z = name === 'walk' ? -92 + (t * 3.2) % 95 : -86 + Math.sin(t * .1) * 1.5, side = name === 'walk' ? 11 : 10.5, x = riverX(z) + side + Math.sin(t * .3) * .4, yaw = -.16 + Math.sin(t * (name === 'walk' ? .35 : .12)) * (name === 'walk' ? .5 : .12), bob = name === 'walk' ? Math.abs(Math.sin(t * 5)) * .06 : 0;
  return { pos: [x, ground(x, z) + 2.3 + bob, z], yaw, pitch: name === 'disaster' ? .13 + Math.sin(t * .2) * .06 : .1 };
}
/** Same choice as the cull pass on the graphics chip, in JavaScript. Used only to check that pass, and to give the WebGL2 comparison the same things to draw. */
export function cullJS(world, kinds, views, cam) {
  const { data, count } = world, u = new Uint32Array(data.buffer), out = views.map(() => KINDS.map(() => [[], [], []]));
  for (let i = 0; i < count; i++) { const o = i * FLOATS, k = u[o + 3] & 255, c = kinds[k], [px, py, pz] = [data[o], data[o + 1], data[o + 2]], [qx, qy, qz, qw] = data.subarray(o + 4, o + 8), sx = data[o + 8], sy = data[o + 9], sz = data[o + 10], vx = c.c[0] * sx, vy = c.c[1] * sy, vz = c.c[2] * sz, tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
    const X = px + vx + qw * tx + qy * tz - qz * ty, Y = py + vy + qw * ty + qz * tx - qx * tz, Z = pz + vz + qw * tz + qx * ty - qy * tx, r = c.r * Math.max(sx, sy, sz), far = Math.hypot(px - cam[0], pz - cam[2]) - (k >= 6 ? 11 : 0), lod = far < c.d[0] ? 0 : far < c.d[1] ? 1 : 2;
    views.forEach((pl, v) => { if (v && k === 7) return; for (const p of pl) if (p[0] * X + p[1] * Y + p[2] * Z + p[3] < -r) return; out[v][k][Math.min(2, lod + [0, 1, 1, 2][v])].push(i); }); }
  return out;
}
