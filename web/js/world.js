// Where things stand in the 256 x 256 m canyon. Pure functions, so tests can run them without a browser. The places themselves come from tools/world.py.
export const TILE = 256, CELL = .5, N = 512, FLOATS = 12, BLOCKS = 1200, SWORDS = 1000;
export function heightAt(q, g, x, z) { const u = Math.min(N - 1.001, Math.max(0, (x + TILE / 2) / CELL)), v = Math.min(N - 1.001, Math.max(0, (z + TILE / 2) / CELL)), i = u | 0, j = v | 0, a = u - i, b = v - j, h = k => q[k] / 65535 * g.range + g.min, o = j * N + i; return (h(o) * (1 - a) + h(o + 1) * a) * (1 - b) + (h(o + N) * (1 - a) + h(o + N + 1) * a) * b; }
/** Static things, 12 numbers each: position, kind | layer | moss | tint, rotation, scale, seed. Sorted by kind; blocks and swords move and are added behind them. */
export function openWorld(pack) { const kinds = pack.meshes.kinds, counts = kinds.map(k => k.count), data = new Float32Array(pack.world); return { data, count: data.length / FLOATS, counts, kinds }; }
export const kindOf = (pack, name) => pack.meshes.kinds.findIndex(k => k.name === name);
/** The middle of the valley floor at height z of the map: where the disaster happens. */
export const midX = z => { const p = [[-60, 6], [5, 4], [26, 2], [44, -2], [60, -14], [128, -14]]; for (let i = 1; i < p.length; i++) if (z < p[i][0]) { const k = Math.max(0, (z - p[i - 1][0]) / (p[i][0] - p[i - 1][0])); return p[i - 1][1] + (p[i][1] - p[i - 1][1]) * k; } return -14; };
const WALK = [[-9, 98], [-5.2, 94], [-3.1, 90.4], [-1.5, 87.6], [-.5, 85.1], [1.4, 83.5], [3.4, 82.4], [5.6, 81], [8.2, 78], [12, 73.2], [15.4, 68.4], [20, 62], [23, 50]];
/** Camera moves used by the page and by every test, so results can be compared between runs. t in seconds. */
export function view(name, t, ground, eye = { pos: [0, 4.04, 100], yaw: Math.PI, pitch: .052 }) {
  if (name === 'walk') { const L = WALK.map((p, i) => i ? Math.hypot(p[0] - WALK[i - 1][0], p[1] - WALK[i - 1][1]) : 0), all = L.reduce((a, b) => a + b), at = s => { s = Math.min(all - .01, Math.max(0, s)); let i = 1; while (s > L[i]) s -= L[i++]; const k = s / L[i]; return [WALK[i - 1][0] + (WALK[i][0] - WALK[i - 1][0]) * k, WALK[i - 1][1] + (WALK[i][1] - WALK[i - 1][1]) * k]; }, s = (t * 1.8) % (all - 8), a = at(s), b = at(s + 7);
    return { pos: [a[0], Math.max(ground(...a), ground(...b) - 3, -3) + 2.4 + Math.abs(Math.sin(t * 5)) * .05, a[1]], yaw: Math.atan2(b[0] - a[0], b[1] - a[1]) + Math.sin(t * .35) * .3, pitch: .06 }; }
  const k = name === 'still' ? 0 : 1; return { pos: [eye.pos[0] + k * Math.sin(t * .3) * .4, eye.pos[1] + k * Math.sin(t * .23) * .1, eye.pos[2]], yaw: eye.yaw + k * Math.sin(t * .12) * .05, pitch: eye.pitch + k * Math.sin(t * .2) * .02 };
}
/** Same choice as the cull pass on the graphics chip, in JavaScript. Used only to check that pass, and to give the WebGL2 comparison the same things to draw. */
/** What the cull pass knows about each kind. */
export const cullKinds = pack => pack.meshes.kinds.map(k => ({ c: k.center, r: k.radius, d: k.reach, near: k.group === 'Ground' || k.name === 'river' ? 11 : 0, views: k.group === 'Glass' ? 1 : /grass|flower|ivy|lichen/.test(k.name) ? 3 : k.name === 'fern' ? 7 : 15 }));
export function cullJS(world, kinds, views, cam) {
  const { data, count, kinds: KL } = world, u = new Uint32Array(data.buffer), out = views.map(() => KL.map(() => [[], [], []]));
  for (let i = 0; i < count; i++) { const o = i * FLOATS, k = u[o + 3] & 255, c = kinds[k], [px, py, pz] = [data[o], data[o + 1], data[o + 2]], [qx, qy, qz, qw] = data.subarray(o + 4, o + 8), sx = data[o + 8], sy = data[o + 9], sz = data[o + 10], vx = c.c[0] * sx, vy = c.c[1] * sy, vz = c.c[2] * sz, tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
    const X = px + vx + qw * tx + qy * tz - qz * ty, Y = py + vy + qw * ty + qz * tx - qx * tz, Z = pz + vz + qw * tz + qx * ty - qy * tx, r = c.r * Math.max(sx, sy, sz), far = Math.hypot(px - cam[0], pz - cam[2]) - c.near, lod = far < c.d[0] ? 0 : far < c.d[1] ? 1 : 2;
    views.forEach((pl, v) => { if (!(c.views & 1 << v)) return; for (const p of pl) if (p[0] * X + p[1] * Y + p[2] * Z + p[3] < -r) return; out[v][k][Math.min(2, lod + [0, 1, 2, 2][v])].push(i); }); }
  return out;
}
