// One automatic control. It changes resolution only, and only when frames really come late AND graphics is the slow part.
// Graphics time alone is not enough: a phone lowers the chip's clock whenever there is slack, so graphics time looks high while all is well.
export class Resolution {
  constructor({ want = 1000 / 30, budget = 24, min = .45, max = 1, start = 1 } = {}) { Object.assign(this, { want, budget, min, max, scale: start, gpu: 0, cpu: 0, late: 0, calm: 0, wait: 0, ceiling: max, hold: 0, raised: 1e9, patience: 20000, changes: 0 }); }
  /** Feed one frame: time since the last one, graphics ms, main-thread ms. Returns true when the scale changed. */
  feed(interval, gpuMs, cpuMs) {
    const k = this.gpu ? .15 : 1, isLate = interval > this.want * 1.35; this.gpu += (gpuMs - this.gpu) * k; this.cpu += (cpuMs - this.cpu) * k; this.late += ((isLate ? 1 : 0) - this.late) * .1; this.calm = isLate ? 0 : this.calm + interval; this.raised += interval;
    if ((this.hold -= interval) <= 0) this.ceiling = this.max; if (this.wait-- > 0) return false; let s = this.scale;
    if (this.late > .3 && this.gpu > this.cpu && this.gpu > this.want * .7) { if (this.raised < 4000) { s = this.ceiling = Math.max(this.min, s - .05); this.hold = this.patience = Math.min(240000, this.patience * 2); } // the last step up was one too many: undo it, and wait longer before trying again
      else s = Math.min(s - .025, s * Math.max(.8, Math.sqrt(this.budget / this.gpu))); }
    else if (this.calm > (this.gpu < this.budget ? 2500 : 8000) && s < this.ceiling) { s += .05; this.raised = 0; this.calm = 0; } else return false;
    s = Math.round(Math.min(this.ceiling, Math.max(this.min, s)) * 40) / 40; if (s === this.scale) return false; this.scale = s; this.wait = 15; this.late = 0; this.changes++; return true;
  }
}
/** Picks which display refreshes to draw on, so that frames are evenly spaced at the wanted rate. */
export class Pacer {
  constructor(fps) { this.want = 1000 / fps; this.last = -1e9; this.period = 16.7; this.prev = 0; }
  tick(t) { const d = t - this.prev; this.prev = t; if (d > 3 && d < 40) this.period += (Math.min(d, this.period * 1.5) - this.period) * .05; if (t - this.last < this.want - this.period * .5) return false; this.last = t; return true; }
}
/** Two fixed physics steps in, one smooth moment out. */
export class Steps {
  constructor(period) { this.period = period; this.a = this.b = null; this.at = 0; }
  push(state, now) { const old = this.a; this.a = this.b || state; this.b = state; this.at = this.at && Math.abs(now - this.at - this.period) < this.period * 1.5 ? this.at + this.period + (now - this.at - this.period) * .1 : now; return old && old !== this.a ? old : null; }
  alpha(now) { return Math.min(1.2, Math.max(0, (now - this.at) / this.period)); }
}
export const stats = a => { if (!a.length) return { avg: 0, med: 0, p95: 0, max: 0, n: 0 }; const s = Float64Array.from(a).sort(); return { avg: s.reduce((x, y) => x + y) / s.length, med: s[s.length >> 1], p95: s[Math.min(s.length - 1, Math.floor(s.length * .95))], max: s[s.length - 1], n: s.length }; };
