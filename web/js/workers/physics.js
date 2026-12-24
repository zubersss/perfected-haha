// Rigid bodies in their own thread, fixed 30 steps a second. Sends positions; the picture blends between the last two.
const HZ = 30, X = 60 / HZ; // X: how many sixtieths of a second one step covers
let R, w, bodies = [], timer = 0, cost = [], late = 0, pool = [], hf, blocks = 1200, swords = 1000, sizes, storm = false;
const river = z => 11 * Math.sin(z * .028) + 4 * Math.sin(z * .07 + 1);
async function load() { globalThis.RAPIER_WASM = await (await fetch(new URL('../../lib/rapier.wasm', import.meta.url))).arrayBuffer(); R = await import('../../lib/rapier.js'); R = R.default || R; await R.init(); }
const G = { q: null, g: null }, hAt = (x, z) => { const i = Math.min(511, Math.max(0, Math.round((x + 128) * 2))), j = Math.min(511, Math.max(0, Math.round((z + 128) * 2))); return G.q[j * 512 + i] / 65535 * G.g.range + G.g.min; };
function world(n) {
  if (w) w.free(); w = new R.World({ x: 0, y: -9.81, z: 0 }); w.timestep = 1 / HZ; bodies = []; const m = 128, h = new Float32Array((m + 1) ** 2); for (let i = 0; i <= m; i++) for (let j = 0; j <= m; j++) h[i * (m + 1) + j] = hAt(i * 2 - 128, j * 2 - 128);
  w.createCollider(R.ColliderDesc.heightfield(m, m, h, { x: 256, y: 1, z: 256 }).setFriction(.8)); sizes = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { const wall = Math.floor(i / 150), c = i % 150, col = c % 15, row = Math.floor(c / 15), z = -52 + wall * 9, x = river(z) + (wall % 2 ? 14 : -22) + col * .92, s = [.45, .24, .3]; s.forEach((v, k) => sizes[i * 3 + k] = v * 2);
    const b = w.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(x + (row % 2) * .46, hAt(river(z) + (wall % 2 ? 20 : -16), z) + .4 + row * .5, z)); w.createCollider(R.ColliderDesc.cuboid(...s).setDensity(2400).setFriction(.7), b); bodies.push(b); }
}
function step(n) {
  const k = n * X;
  if (storm) { const p = k % 540, zc = -34 + Math.sin(k * .003) * 14, c = { x: river(zc) + Math.sin(k * .004) * 9, z: zc }; c.y = hAt(c.x, c.z) + 9; // a black hole for four seconds, then it bursts
    if (p < 240) for (const b of bodies) { const t = b.translation(), dx = c.x - t.x, dy = c.y - t.y, dz = c.z - t.z, d2 = dx * dx + dy * dy + dz * dz + 6, f = Math.min(60, 2600 / d2) / Math.sqrt(d2) / HZ, v = b.linvel(); b.setLinvel({ x: v.x + (dx - dz * .5) * f, y: v.y + dy * f + 9.81 / HZ, z: v.z + (dz + dx * .5) * f }, true); }
    else if (p === 240) for (const b of bodies) { const t = b.translation(), dx = t.x - c.x, dy = t.y - c.y, dz = t.z - c.z, d = Math.hypot(dx, dy, dz) + 1, f = 45 / d / (1 + d * .1); b.setLinvel({ x: dx * f, y: dy * f + 5, z: dz * f }, true); }
    const ray = new R.Ray({ x: 0, y: 0, z: 0 }, { x: 0, y: -1, z: 0 }); for (let i = n % 4; i < swords; i += 4) { ray.origin.x = river(i % 90 - 70) + (i % 37) - 18; ray.origin.y = 40; ray.origin.z = i % 90 - 70; w.castRay(ray, 60, true); } }
  w.step();
}
function pack(at) { const k = at * X, n = bodies.length, b = pool.pop() || new ArrayBuffer((blocks + swords) * 28), f = new Float32Array(b); let o = 0;
  for (let i = 0; i < n; i++, o += 7) { let p = bodies[i].translation(); const q = bodies[i].rotation(), floor = hAt(p.x, p.z); if (p.y < floor - 1.2 && Math.max(Math.abs(p.x), Math.abs(p.z)) < 128) { p = { x: p.x, y: floor + .5, z: p.z }; bodies[i].setTranslation(p, true); bodies[i].setLinvel({ x: 0, y: 0, z: 0 }, true); } // a very fast block can pass through the ground in one step: put it back on top
    f[o] = p.x; f[o + 1] = p.y; f[o + 2] = p.z; f[o + 3] = q.x; f[o + 4] = q.y; f[o + 5] = q.z; f[o + 6] = q.w; }
  const s2 = Math.SQRT1_2; for (let i = 0; i < swords; i++, o += 7) { // a rain of swords: fall, stand in the ground, rise again
    const a = i * 2.39996, r = Math.sqrt(i / swords) * 46, x = river(-20) + Math.cos(a) * r, z = -22 + Math.sin(a) * r, t = ((k / 60 + i * .0061) % 6.1), y0 = hAt(x, z) + .35; let y = storm ? (t < .55 ? y0 + (.55 - t) * 95 : t < 4.6 ? y0 : y0 + (t - 4.6) ** 2 * 26) : -400;
    const yaw = a, tilt = Math.PI + .12 * Math.sin(i); f[o] = x + (storm && t < .55 ? (.55 - t) * 14 : 0); f[o + 1] = y; f[o + 2] = z; f[o + 3] = Math.cos(yaw / 2) * Math.sin(tilt / 2); f[o + 4] = Math.sin(yaw / 2) * Math.cos(tilt / 2); f[o + 5] = -Math.sin(yaw / 2) * Math.sin(tilt / 2); f[o + 6] = Math.cos(yaw / 2) * Math.cos(tilt / 2); }
  return b; }
function run() { let k = 0, t0 = performance.now(); const loop = () => { const now = performance.now(); let n = 0;
    while (t0 + k * 1000 / HZ <= now && n < 3) { const a = performance.now(); step(k++); const b = pack(k); cost.push(performance.now() - a); postMessage({ type: 'bodies', buf: b, step: k }, [b]); n++; }
    if (t0 + k * 1000 / HZ < now - 50) { late += Math.round((now - t0) * HZ / 1000 - k); t0 = now - k * 1000 / HZ; } timer = setTimeout(loop, Math.max(0, t0 + k * 1000 / HZ - performance.now())); }; loop(); }
onmessage = async ({ data: m }) => { try {
  if (m.type === 'init') { G.q = m.ground; G.g = m.g; blocks = m.blocks; swords = m.swords; await load(); world(blocks); postMessage({ type: 'ready', sizes, version: R.version() }); const b = pack(0); postMessage({ type: 'bodies', buf: b, step: 0 }, [b]); }
  if (m.type === 'bench') { const out = {}; const s = storm; storm = false; for (const n of m.sizes) { world(n); bodies.forEach((b, i) => { b.setTranslation({ x: river(-40) + (i % 10) - 5, y: hAt(river(-40), -40) + 2 + Math.floor(i / 50) * .55, z: -40 + (Math.floor(i / 10) % 5) * .7 }, true); }); const t = []; for (let i = 0; i < m.steps; i++) { const a = performance.now(); w.step(); t.push(performance.now() - a); } out[n] = t; } storm = s; world(blocks); postMessage({ type: 'bench', out }); }
  if (m.type === 'start') { storm = m.storm; cost = []; late = 0; clearTimeout(timer); world(blocks); run(); }
  if (m.type === 'stop') clearTimeout(timer);
  if (m.type === 'give') pool.push(m.buf);
  if (m.type === 'ping') postMessage({ type: 'pong', t: m.t });
  if (m.type === 'cost') { postMessage({ type: 'cost', cost, late }); cost = []; late = 0; }
} catch (err) { postMessage({ type: 'error', error: String(err && err.stack || err) }); } };
