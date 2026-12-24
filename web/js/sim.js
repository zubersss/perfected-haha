// The picture's side of the worker threads: receives fixed steps, blends them smoothly, and remembers where everything was last frame.
import { Steps } from './control.js';
import { K, BLOCKS, SWORDS, FLOATS, riverX, heightAt } from './world.js';
export class Sim {
  constructor(pack) { this.pack = pack; this.steps = new Steps(1000 / 30); this.flow = new Steps(1000 / 30); this.n = BLOCKS + SWORDS; this.now = new Float32Array(this.n * FLOATS); this.before = new Float32Array(this.n * FLOATS); this.errors = []; this.storm = 0; this.wait = {}; }
  worker(name) { const w = new Worker(new URL(`./workers/${name}.js`, import.meta.url), { type: 'module' }); w.onmessage = e => this.on(name, e.data, w); w.onerror = e => { this.errors.push(`${name}: ${e.message || 'worker did not start'}`); this.giveUp(name); }; return w; }
  /** Ask a worker and wait for its answer. Answers come back in order, so overlapping questions queue up. */
  ask(name, msg, type) { return new Promise(r => { (this.wait[name + type] ||= []).push(r); this[name + 'W'].postMessage(msg); }); }
  giveUp(name) { for (const k in this.wait) if (k.startsWith(name)) this.wait[k].splice(0).forEach(r => r(null)); }
  on(name, m, w) {
    if (m.type === 'heights') { this.newest = m.buf; const old = this.flow.push(m.buf, performance.now()); if (old) w.postMessage({ type: 'give', buf: old }, [old]); }
    else if (m.type === 'bodies') { const s = { f: new Float32Array(m.buf), buf: m.buf }, old = this.steps.push(s, performance.now()); if (old) w.postMessage({ type: 'give', buf: old.buf }, [old.buf]); }
    else { if (m.type === 'error') { this.errors.push(`${name}: ${m.error.slice(0, 400)}`); this.giveUp(name); } this.wait[name + m.type]?.shift()?.(m); }
  }
  async start({ warm = 1500 } = {}) {
    const g = this.pack.meshes.ground, ground = this.pack.ground; this.physicsW = this.worker('physics'); this.flowW = this.worker('flow'); const [p, f] = await Promise.all([this.ask('physics', { type: 'init', ground, g, blocks: BLOCKS, swords: SWORDS }, 'ready'), this.ask('flow', { type: 'init', ground, g, warm }, 'ready')]);
    this.info = { rapier: p?.version, shared: f?.shared }; const u = new Uint32Array(this.now.buffer); for (let i = 0; i < this.n; i++) { const o = i * FLOATS, b = i < BLOCKS; u[o + 3] = b ? K.block | this.pack.textures.layers.indexOf('moss') << 8 : K.sword | 255 << 8; this.now.set(b ? p?.sizes?.subarray(i * 3, i * 3 + 3) || [1, 1, 1] : [1.25, 1.25, 1.25], o + 8); this.now[o + 11] = 0; } this.before.set(this.now); return !!(p && f);
  }
  run(storm) { this.storm = storm ? 1 : 0; this.physicsW.postMessage({ type: 'start', storm }); this.flowW.postMessage({ type: 'start', storm }); } stop() { this.physicsW.postMessage({ type: 'stop' }); this.flowW.postMessage({ type: 'stop' }); }
  async cost() { const [p, f] = await Promise.all([this.ask('physics', { type: 'cost' }, 'cost'), this.ask('flow', { type: 'cost' }, 'cost')]); return { physics: p, flow: f }; }
  async ping() { const t = performance.now(); await this.ask('physics', { type: 'ping', t }, 'pong'); return performance.now() - t; }
  /** Everything the picture needs for this moment. */
  state(t, now = performance.now()) {
    if (this.newest) { this.onHeights?.(this.newest); this.newest = null; } // once a frame and only the newest: an upload waits for a busy graphics chip, so sending each one as it arrives would pile up
    const { a, b } = this.steps, N = this.now; this.before.set(N); if (a && b) { const k = this.steps.alpha(now), j = 1 - k, A = a.f, B = b.f; for (let i = 0, o = 0, s = 0; i < this.n; i++, o += FLOATS, s += 7) { const far = Math.abs(A[s + 1] - B[s + 1]) > 20, m = far ? 1 : k, n = far ? 0 : j; N[o] = A[s] * n + B[s] * m; N[o + 1] = A[s + 1] * n + B[s + 1] * m; N[o + 2] = A[s + 2] * n + B[s + 2] * m;
        const sg = A[s + 3] * B[s + 3] + A[s + 4] * B[s + 4] + A[s + 5] * B[s + 5] + A[s + 6] * B[s + 6] < 0 ? -m : m, x = A[s + 3] * n + B[s + 3] * sg, y = A[s + 4] * n + B[s + 4] * sg, z = A[s + 5] * n + B[s + 5] * sg, w = A[s + 6] * n + B[s + 6] * sg, l = 1 / Math.sqrt(x * x + y * y + z * z + w * w); N[o + 4] = x * l; N[o + 5] = y * l; N[o + 6] = z * l; N[o + 7] = w * l; } }
    const H = (x, z) => heightAt(this.pack.ground, this.pack.meshes.ground, x, z), S = this.storm, lights = []; if (S) { for (let k = 0; k < 2; k++) { const p = t * 1.25 + k * .5, b = Math.floor(p), x = riverX(-30) + 26 * Math.sin(b * 2.1 + k * 3), z = -34 + 30 * Math.cos(b * 1.3 + k), f = Math.exp(-(p - b) * 5); lights.push({ pos: [x, H(x, z) + .6, z], r: 48, c: [420 * f, 520 * f, 800 * f] }); }
      for (let k = 0; k < 6; k++) { const x = riverX(-62 + k * 12) + (k & 1 ? 15 : -15), z = -62 + k * 12, f = .75 + .25 * Math.sin(t * 13 + k * 2) * Math.sin(t * 7.3 + k); lights.push({ pos: [x, H(x, z) + 1.2, z], r: 15, c: [46 * f, 17 * f, 4 * f] }); } }
    return { time: t, storm: S, alpha: this.flow.alpha(now), moving: N, movingBefore: this.before, lights, stormAt: [riverX(-15) + Math.sin(t * .13) * 13, -14 + Math.cos(t * .1) * 20] };
  }
}
