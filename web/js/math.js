// Small vector and matrix helpers. Matrices are column-major Float32Arrays, as the GPU expects.
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = a => mul(a, 1 / Math.hypot(...a)), clamp = (x, a, b) => Math.min(b, Math.max(a, x)), lerp = (a, b, t) => a + (b - a) * t;
export const rng = s => () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
/** Camera basis from position, yaw and pitch. Yaw 0 looks along +z. */
export function camera(pos, yaw, pitch, fovY, aspect, near = 0.15) {
  const f = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)], r = norm(cross(f, [0, 1, 0])), u = cross(r, f), ty = Math.tan(fovY / 2), tx = ty * aspect;
  return { pos, f, r, u, tx, ty, near };
}
/** World to clip, reversed depth with no far limit: 1 at the near plane, 0 at infinity. jx, jy shift the picture by a fraction of a pixel (in clip units). */
export function viewProj({ pos, f, r, u, tx, ty, near }, jx = 0, jy = 0) {
  const row = (a, k, j) => [a[0] * k + f[0] * j, a[1] * k + f[1] * j, a[2] * k + f[2] * j, -dot(a, pos) * k - dot(f, pos) * j], X = row(r, 1 / tx, jx), Y = row(u, 1 / ty, jy), W = [f[0], f[1], f[2], -dot(f, pos)];
  return new Float32Array([X[0], Y[0], 0, W[0], X[1], Y[1], 0, W[1], X[2], Y[2], 0, W[2], X[3], Y[3], near, W[3]]);
}
/** Planes (left, right, bottom, top, far) with inward normals. */
export function frustum(c, far) {
  const out = [], p = (n) => { n = norm(n); out.push([...n, -dot(n, c.pos)]); };
  p(add(mul(c.f, c.tx), c.r)); p(sub(mul(c.f, c.tx), c.r)); p(add(mul(c.f, c.ty), c.u)); p(sub(mul(c.f, c.ty), c.u)); out.push([-c.f[0], -c.f[1], -c.f[2], dot(c.f, c.pos) + far]); return out;
}
/** One shadow cascade: a square around a slice of the view, moved only in whole shadow pixels so edges do not crawl. */
export function cascade(c, sun, z0, z1, size) {
  const k = 1 + c.tx * c.tx + c.ty * c.ty, mid = Math.min(z1, (z0 + z1) * k / 2), rad = Math.ceil(Math.max(Math.hypot(z1 - mid, z1 * Math.sqrt(k - 1)), Math.hypot(mid - z0, z0 * Math.sqrt(k - 1)))), R = norm(cross([0, 1, 0], sun)), U = cross(sun, R), t = 2 * rad / size, depth = rad + 120; // 120 m of room for tall trees between the sun and the view
  let o = add(c.pos, mul(c.f, mid)); const a = Math.round(dot(o, R) / t) * t, b = Math.round(dot(o, U) / t) * t, d = dot(o, sun);
  const m = new Float32Array([R[0] / rad, U[0] / rad, -sun[0] / (2 * depth), 0, R[1] / rad, U[1] / rad, -sun[1] / (2 * depth), 0, R[2] / rad, U[2] / rad, -sun[2] / (2 * depth), 0, -a / rad, -b / rad, .5 + d / (2 * depth), 1]);
  const pl = (n, w) => [...n, w]; return { m, rad, texel: t, planes: [pl(R, rad - a), pl(mul(R, -1), rad + a), pl(U, rad - b), pl(mul(U, -1), rad + b), pl(sun, depth - d)] };
}
export const apply = (m, p) => [0, 1, 2, 3].map(i => m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2] + m[12 + i]);
