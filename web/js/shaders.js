// All WGSL. Everything that moves writes its own motion (where was this point last frame?) next to its colour.
export const FRAME = /* wgsl */`
struct Frame { vp: mat4x4f, vpc: mat4x4f, vpp: mat4x4f, sunVp: array<mat4x4f, 3>,
  cam: vec4f, fwd: vec4f, right: vec4f, up: vec4f,        // cam.w time, fwd.w previous time, right/up already scaled by the view angle
  sun: vec4f, sunCol: vec4f, res: vec4f, out: vec4f,      // sun.w storm, sunCol.w lightning flash
  jit: vec4f, splits: vec4f, heights: vec4f, storm: vec4f, // jit.z frame number, jit.w step; heights: min, range, now, before; storm: x, z, strength, radius
  texel: vec4f, lights: array<vec4f, 16>, camPrev: vec4f, fwdPrev: vec4f, rightPrev: vec4f, upPrev: vec4f }
struct Inst { pos: vec3f, kind: u32, rot: vec4f, scale: vec3f, seed: f32 }
const PI = 3.14159265;
fn hash1(p: vec3f) -> f32 { var q = fract(p * .1031); q += dot(q, q.zyx + 31.32); return fract((q.x + q.y) * q.z); }
fn vnoise(p: vec3f) -> f32 { let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f); let a = vec2f(0., 1.);
  return mix(mix(mix(hash1(i), hash1(i + a.yxx), f.x), mix(hash1(i + a.xyx), hash1(i + a.yyx), f.x), f.y), mix(mix(hash1(i + a.xxy), hash1(i + a.yxy), f.x), mix(hash1(i + a.xyy), hash1(i + a.yyy), f.x), f.y), f.z); }
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(.06711056, .00583715)))); }
const NEARF = .6; const FARF = 230.;
fn sliceOf(vz: f32) -> f32 { return log2(max(vz, NEARF) / NEARF) / log2(FARF / NEARF); }
fn depthOf(s: f32) -> f32 { return NEARF * exp2(s * log2(FARF / NEARF)); }
`;
const SKY = /* wgsl */`
fn sky(d: vec3f) -> vec3f { let t = clamp(d.y, 0., 1.); let calm = mix(vec3f(.86, .92, .86), vec3f(.30, .47, .66), pow(t, .55)); let dark = mix(vec3f(.17, .19, .21), vec3f(.05, .06, .08), pow(t, .5));
  let s = max(dot(d, F.sun.xyz), 0.); return mix(calm * 1.5, dark, F.sun.w) + F.sunCol.rgb * (pow(s, 24.) * .10 + pow(s, 900.) * 2.) * (1. - F.sun.w * .95) + vec3f(.5, .6, .9) * F.sunCol.w * .35 * (1. - t * .5); }
`;
export const CULL = /* wgsl */`
struct Inst { pos: vec3f, kind: u32, rot: vec4f, scale: vec3f, seed: f32 }
struct Kind { center: vec3f, radius: f32, off: u32, cap: u32, d0: f32, d1: f32 }
struct View { planes: array<vec4f, 5>, bias: u32, base: u32, args: u32, on: u32 }
struct Cull { views: array<View, 4>, cam: vec4f, count: u32, kinds: u32, p0: u32, p1: u32 }
struct Arg { n: u32, inst: atomic<u32>, first: u32, base: u32, fi: u32 }
@group(0) @binding(0) var<uniform> C: Cull;
@group(0) @binding(1) var<storage, read> inst: array<Inst>;
@group(0) @binding(2) var<storage, read> kinds: array<Kind>;
@group(0) @binding(3) var<storage, read_write> args: array<Arg>;
@group(0) @binding(4) var<storage, read_write> visible: array<u32>;
fn rot(q: vec4f, v: vec3f) -> vec3f { let t = 2. * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= C.count) { return; } let o = inst[i]; let k = o.kind & 255u; let K = kinds[k];
  let c = o.pos + rot(o.rot, K.center * o.scale); let r = K.radius * max(o.scale.x, max(o.scale.y, o.scale.z)); let far = distance(o.pos.xz, C.cam.xz) - select(0., 11., k >= 6u);
  let lod = select(select(2u, 1u, far < K.d1), 0u, far < K.d0);
  for (var v = 0u; v < 4u; v++) { let V = C.views[v]; if (V.on == 0u || (v > 0u && k == 7u)) { continue; } var ok = true;
    for (var p = 0u; p < 5u; p++) { if (dot(V.planes[p].xyz, c) + V.planes[p].w < -r) { ok = false; break; } } if (!ok) { continue; }
    let l = min(lod + V.bias, 2u); let a = V.args + k * 3u + l; let s = atomicAdd(&args[a].inst, 1u); visible[V.base + K.off + l * K.cap + s] = i; }
}`;
const GEOM = /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> inst: array<Inst>;
@group(0) @binding(2) var<storage, read> before: array<Inst>;
@group(0) @binding(3) var h0: texture_2d<u32>;
@group(0) @binding(4) var h1: texture_2d<u32>;
@group(0) @binding(5) var samp: sampler;
@group(0) @binding(6) var colorT: texture_2d_array<f32>;
@group(0) @binding(7) var surfT: texture_2d_array<f32>;
@group(0) @binding(8) var clampS: sampler;
struct VIn { @location(0) p: vec3f, @location(1) n: vec4f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) id: u32 }
struct VOut { @builtin(position) clip: vec4f, @location(0) wp: vec3f, @location(1) n: vec3f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) @interpolate(flat) layer: u32, @location(5) now: vec3f, @location(6) was: vec3f }
fn rot(q: vec4f, v: vec3f) -> vec3f { let t = 2. * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn sway(p: vec3f, w: f32, seed: f32, t: f32) -> vec3f { let g = .35 + F.storm.z * 2.6; let a = t * (1.1 + F.storm.z * 1.5) + seed * 6.28 + p.x * .05;
  return vec3f(sin(a) + .5 * sin(a * 2.3 + p.z * .4), .35 * sin(a * 1.7 + 1.), cos(a * .8) + .4 * sin(a * 3.1 + p.x)) * w * w * .16 * g; }
const FIRSTMOVING: u32 = @@MOVING@@;
fn place(i: u32, p: vec3f, w: f32) -> vec3f { let o = inst[i]; let q = o.pos + rot(o.rot, p * o.scale); return q + sway(o.pos, w, o.seed, F.cam.w); }
fn placeBefore(i: u32, p: vec3f, w: f32) -> vec3f { if (i >= FIRSTMOVING) { let o = before[i - FIRSTMOVING]; return o.pos + rot(o.rot, p * o.scale); } let o = inst[i]; return o.pos + rot(o.rot, p * o.scale) + sway(o.pos, w, o.seed, F.fwd.w); }
fn hcell(xz: vec2f) -> vec2i { return clamp(vec2i(round((xz + 128.) * 2.)), vec2i(0), vec2i(511)); }
fn hNow(c: vec2i) -> vec2f { return mix(vec2f(textureLoad(h0, c, 0).xy), vec2f(textureLoad(h1, c, 0).xy), F.heights.z) / 65535. * F.heights.y + F.heights.x; }
fn hWas(c: vec2i) -> vec2f { return mix(vec2f(textureLoad(h0, c, 0).xy), vec2f(textureLoad(h1, c, 0).xy), F.heights.w) / 65535. * F.heights.y + F.heights.x; }
fn h(c: vec2i) -> vec2f { return vec2f(textureLoad(h1, clamp(c, vec2i(0), vec2i(511)), 0).xy) / 65535. * F.heights.y + F.heights.x; }
fn emitV(now: vec3f, was: vec3f, n: vec3f, t: vec4f, uv: vec2f, layer: u32) -> VOut { var o: VOut; o.clip = F.vp * vec4f(now, 1.); o.wp = now; o.n = n; o.t = t; o.uv = uv; o.layer = layer; o.now = (F.vpc * vec4f(now, 1.)).xyw; o.was = (F.vpp * vec4f(was, 1.)).xyw; return o; }
@vertex fn vsMesh(v: VIn) -> VOut { let o = inst[v.id]; return emitV(place(v.id, v.p, v.n.w), placeBefore(v.id, v.p, v.n.w), rot(o.rot, v.n.xyz), vec4f(rot(o.rot, v.t.xyz), v.t.w), v.uv, (o.kind >> 8u) & 255u); }
fn chunk(v: VIn, water: bool) -> VOut { let o = inst[v.id]; let xz = o.pos.xz + v.p.xz * o.scale.xz; let c = hcell(xz); let a = hNow(c); let b = hWas(c); let y = select(a.x + v.p.y * o.scale.y, a.y, water); let yb = select(b.x + v.p.y * o.scale.y, b.y, water);
  let e = h(c + vec2i(1, 0)) - h(c - vec2i(1, 0)); let f = h(c + vec2i(0, 1)) - h(c - vec2i(0, 1)); let n = normalize(select(vec3f(-e.x, 1., -f.x), vec3f(-e.y, 1., -f.y), water));
  return emitV(vec3f(xz.x, y, xz.y), vec3f(xz.x, yb, xz.y), n, vec4f(1., 0., 0., a.y - a.x), xz * .22, 1u); }
@vertex fn vsChunk(v: VIn) -> VOut { return chunk(v, false); }
@vertex fn vsWater(v: VIn) -> VOut { return chunk(v, true); }
fn motion(now: vec3f, was: vec3f) -> vec2f { return (now.xy / now.z - was.xy / was.z) * vec2f(.5, -.5); }
`;
export const SHADOW = m => FRAME + GEOM.replace('@@MOVING@@', m) + /* wgsl */`
@group(1) @binding(0) var<uniform> which: vec4u;
struct SOut { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) layer: u32 }
@vertex fn vsS(v: VIn) -> SOut { var o: SOut; o.clip = F.sunVp[which.x] * vec4f(place(v.id, v.p, v.n.w), 1.); o.uv = v.uv; o.layer = (inst[v.id].kind >> 8u) & 255u; return o; }
@vertex fn vsSC(v: VIn) -> SOut { let o = inst[v.id]; let xz = o.pos.xz + v.p.xz * o.scale.xz; var r: SOut; r.clip = F.sunVp[which.x] * vec4f(xz.x, hNow(hcell(xz)).x + v.p.y * o.scale.y, xz.y, 1.); return r; }
@fragment fn fsCut(i: SOut) { if (textureSample(colorT, samp, i.uv, i.layer).a < .5) { discard; } }
`;
const LIGHT = /* wgsl */`
@group(1) @binding(0) var shadowT: texture_depth_2d_array;
@group(1) @binding(1) var cmp: sampler_comparison;
@group(1) @binding(2) var fogT: texture_3d<f32>;
override FULL: bool = true;
const TAPS = array<vec2f, 8>(vec2f(-.326, -.406), vec2f(-.840, -.074), vec2f(-.696, .457), vec2f(-.203, .621), vec2f(.962, -.195), vec2f(.473, -.480), vec2f(.519, .767), vec2f(.185, -.893));
fn sunlit(p: vec3f, n: vec3f, vz: f32, px: vec2f) -> f32 { var c = 2; if (vz < F.splits.x) { c = 0; } else if (vz < F.splits.y) { c = 1; } let tx = F.texel[c];
  let q = F.sunVp[c] * vec4f(p + n * tx * 1.6 + F.sun.xyz * tx * .8, 1.); let uv = q.xy * vec2f(.5, -.5) + .5; let a = ign(px + 5.588 * (F.jit.z % 64.)) * 6.2832; let r = mat2x2f(cos(a), sin(a), -sin(a), cos(a)) * (1.8 * F.texel.w); var s = 0.;
  for (var i = 0; i < 8; i++) { s += textureSampleCompareLevel(shadowT, cmp, uv + r * TAPS[i], c, q.z); } return s * .125; }
fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f { let a = max(rough * rough, .02); let h = normalize(v + l); let nh = max(dot(n, h), 0.); let nl = max(dot(n, l), 0.); let nv = abs(dot(n, v)) + 1e-3; let d = nh * nh * (a * a - 1.) + 1.;
  return a * a / (PI * d * d) * .5 / mix(2. * nl * nv, nl + nv, a) * (f0 + (1. - f0) * pow(1. - max(dot(v, h), 0.), 5.)) * nl; }
fn lit(alb: vec3f, n: vec3f, p: vec3f, rough: f32, ao: f32, metal: f32, thin: f32, px: vec2f) -> vec3f {
  let toC = F.cam.xyz - p; let vz = -dot(toC, F.fwd.xyz); let v = normalize(toC); let l = F.sun.xyz; let f0 = mix(vec3f(.04), alb, metal); let dif = alb * (1. - metal); let sh = sunlit(p, n, vz, px);
  var c = F.sunCol.rgb * sh * (dif / PI * max(dot(n, l), 0.) + ggx(n, v, l, rough, f0));
  c += F.sunCol.rgb * sh * thin * alb * (pow(max(dot(-v, l), 0.), 5.) * .55 + .16 * max(dot(-n, l), 0.));
  let up = sky(vec3f(0., .6, 0.)) * .62; let side = mix(vec3f(.085, .10, .06), vec3f(.03), F.sun.w); let amb = mix(side, up, n.y * .5 + .5) * ao; let r = reflect(-v, n); let fr = f0 + (1. - f0) * pow(1. - max(dot(n, v), 0.), 5.) * (1. - rough);
  c += dif * amb + fr * mix(side, sky(normalize(vec3f(r.x, abs(r.y), r.z))), smoothstep(-.2, .5, r.y)) * ao * .7;
  if (FULL) { for (var i = 0; i < 8; i++) { let L = F.lights[i * 2]; let col = F.lights[i * 2 + 1].rgb; let d = L.xyz - p; let d2 = dot(d, d); if (d2 < L.w * L.w && L.w > 0.) { let ld = d / sqrt(d2); let w = 1. - d2 / (L.w * L.w); c += col * w * w / (d2 + 1.) * (dif / PI * max(dot(n, ld), 0.) + ggx(n, v, ld, rough, f0)); } } }
  return c; }
fn foggy(c: vec3f, px: vec2f, vz: f32) -> vec3f { if (!FULL) { return c; } let f = textureSampleLevel(fogT, clampS, vec3f(px * F.res.zw, sliceOf(vz)), 0.); return c * f.a + f.rgb; }
struct Out { @location(0) c: vec4f, @location(1) m: vec2f }
fn done(c: vec3f, i: VOut) -> Out { let vz = dot(i.wp - F.cam.xyz, F.fwd.xyz); return Out(vec4f(foggy(c, i.clip.xy, vz), 1.), motion(i.now, i.was)); }
fn bump(s: vec2f, n: vec3f, t: vec4f) -> vec3f { let q = s * 2. - 1.; let T = normalize(t.xyz - n * dot(n, t.xyz)); return normalize(T * q.x + cross(n, T) * t.w * q.y + n * sqrt(max(.05, 1. - dot(q, q)))); }
`;
export const MAIN = m => FRAME + SKY + GEOM.replace('@@MOVING@@', m) + LIGHT + /* wgsl */`
@fragment fn fsMesh(i: VOut) -> Out { let n0 = normalize(i.n); let L = min(i.layer, 7u);
  let a = textureSample(colorT, samp, i.uv, L); let s = textureSample(surfT, samp, i.uv, L); if (i.layer == 255u) { return done(lit(vec3f(.62, .60, .55), n0, i.wp, .26, 1., 1., 0., i.clip.xy), i); } return done(lit(a.rgb, bump(s.xy, n0, i.t), i.wp, s.z, s.w, 0., 0., i.clip.xy), i); }
@fragment fn fsLeaf(i: VOut, @builtin(front_facing) ff: bool) -> Out { let a = textureSample(colorT, samp, i.uv, i.layer); let s = textureSample(surfT, samp, i.uv, i.layer); if (a.a < .5) { discard; } let n0 = normalize(i.n); let n = bump(mix(vec2f(.5), s.xy, .7), n0, i.t);
  return done(lit(a.rgb * 1.25, n, i.wp, s.z, s.w, 0., 1., i.clip.xy), i); }
@fragment fn fsGround(i: VOut) -> Out { let n = normalize(i.n); let steep = smoothstep(.80, .62, n.y); let wet = smoothstep(-.6, .25, i.t.w + .3); let low = smoothstep(2.6, .4, i.wp.y - .012 * (i.wp.z + 128.) - select(0., 13., i.wp.z > 44.));
  let g = textureSample(colorT, samp, i.uv, 1); let gs = textureSample(surfT, samp, i.uv, 1); let b = textureSample(colorT, samp, i.uv * 1.7, 7); let bs = textureSample(surfT, samp, i.uv * 1.7, 7);
  let side = abs(n.x) > abs(n.z); let cuv = select(i.wp.xy, i.wp.zy, side) * vec2f(.13, -.13); let c = textureSample(colorT, samp, cuv, 2); let cs = textureSample(surfT, samp, cuv, 2);
  var alb = mix(mix(g.rgb * vec3f(.62, .72, .45), b.rgb * .7, low), c.rgb * vec3f(.62, .66, .60), steep); var s = mix(mix(gs, bs, low), cs, steep); alb *= mix(1., .45, wet); s.z = mix(s.z, .25, wet * .8);
  return done(lit(alb, bump(s.xy, n, vec4f(select(vec3f(1., 0., 0.), vec3f(0., 0., 1.), side && steep > .5), 1.)), i.wp, s.z, s.w, 0., 0., i.clip.xy), i); }
struct FS { @builtin(position) p: vec4f, @location(0) uv: vec2f }
@vertex fn vsFull(@builtin(vertex_index) i: u32) -> FS { let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return FS(vec4f(u * vec2f(2., -2.) + vec2f(-1., 1.), 0., 1.), u); }
@fragment fn fsSky(i: FS) -> Out { let q = i.uv * vec2f(2., -2.) + vec2f(-1., 1.); let d = F.fwd.xyz + F.right.xyz * q.x + F.up.xyz * q.y; let was = F.vpp * vec4f(d, 0.); return Out(vec4f(foggy(sky(normalize(d)), i.p.xy, FARF), 1.), (q - was.xy / was.w) * vec2f(.5, -.5)); }
struct P { pos: vec3f, life: f32, vel: vec3f, size: f32 }
@group(2) @binding(0) var<storage, read> parts: array<P>;
@vertex fn vsPart(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> VOut { let p = parts[k]; let a = f32(v) * 2.0944 + p.life * 9. + f32(k); let e = p.size * select(0., 1., p.life > 0.); let off = (F.right.xyz / length(F.right.xyz) * cos(a) + F.up.xyz / length(F.up.xyz) * sin(a)) * e; let n = normalize(vec3f(sin(p.life * 7. + f32(k)), .7, cos(p.life * 5.)));
  return emitV(p.pos + off, p.pos + off - p.vel * F.jit.w, n, vec4f(1., 0., 0., 1.), vec2f(fract(f32(k) * .618), 0.), 0u); }
@fragment fn fsPart(i: VOut) -> Out { let alb = mix(vec3f(.16, .10, .05), vec3f(.10, .16, .05), i.uv.x); return done(lit(alb, normalize(i.n), i.wp, .8, 1., 0., .3, i.clip.xy), i); }
`;
export const GLASS = m => FRAME + SKY + GEOM.replace('@@MOVING@@', m) + LIGHT + /* wgsl */`
@group(2) @binding(0) var behind: texture_2d<f32>;
@group(2) @binding(1) var depthT: texture_depth_2d;
@fragment fn fsWater(i: VOut) -> Out { let vz = dot(i.wp - F.cam.xyz, F.fwd.xyz); if (i.t.w < .004) { discard; } let t = F.cam.w; let fast = clamp(1. - i.n.y, 0., 1.);
  let a = textureSample(surfT, samp, i.wp.xz * .35 + vec2f(0., t * .22), 7).xy + textureSample(surfT, samp, i.wp.xz * .9 + vec2f(t * .05, t * .5), 3).xy - 1.; let n = normalize(normalize(i.n) + vec3f(a.x, 0., a.y) * (.35 + fast));
  let v = normalize(F.cam.xyz - i.wp); let uv0 = i.clip.xy * F.res.zw; let vzB0 = .15 / max(textureLoad(depthT, vec2i(i.clip.xy), 0), 1e-5); let uv = clamp(uv0 + n.xz * .04 * clamp(vzB0 - vz, 0., 1.), vec2f(.002), vec2f(.998)); let vzB = .15 / max(textureLoad(depthT, vec2i(uv * F.res.xy), 0), 1e-5);
  let thick = max(min(vzB, 80.) - vz, 0.); let under = textureSampleLevel(behind, clampS, uv, 0.).rgb * exp(-thick * vec3f(.55, .24, .28)) + vec3f(.012, .035, .032) * (1. - exp(-thick * .5));
  let fr = .02 + .98 * pow(1. - max(dot(n, v), 0.), 5.); let r = reflect(-v, n); let sh = sunlit(i.wp, vec3f(0., 1., 0.), vz, i.clip.xy); let foam = smoothstep(.10, .5, fast + vnoise(vec3f(i.wp.xz * 3., t * 2.) + vec3f(0., i.wp.y, 0.)) * .28 - .08) * smoothstep(.0, .06, i.t.w);
  let amb = sky(vec3f(0., .7, 0.)) * .6; var c = mix(under, sky(normalize(vec3f(r.x, abs(r.y) + .05, r.z))), fr) + F.sunCol.rgb * sh * ggx(n, v, F.sun.xyz, .12, vec3f(.02)); c = mix(c, amb * .75 + F.sunCol.rgb * sh * .22, foam);
  return done(c, i); }
struct SV { @builtin(position) p: vec4f, @location(0) q: vec2f, @location(1) c: vec4f, @location(2) wp: vec3f, @location(3) s: f32 }
// Soft clouds: spray at the falls, dust in the storm, smoke and fire.
@vertex fn vsSoft(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> SV { let q = vec2f(f32(v & 1u), f32((v >> 1u) & 1u)) * 2. - 1.; let f = f32(k); let h1_ = hash1(vec3f(f, 1., 2.)); let h2 = hash1(vec3f(f, 5., 9.)); let h3 = hash1(vec3f(f, 8., 3.)); let storm = k >= 160u; let t = fract(F.cam.w * mix(.12, .35, h1_) + h2); var p: vec3f; var s: f32; var c: vec4f;
  if (!storm) { p = vec3f(1.5 + (h1_ - .5) * 26., 3.5 + t * 6. + h3 * 3., 37. - t * 14. * h3); s = 2.5 + t * 5.; c = vec4f(vec3f(1.), .20 * (1. - t) * smoothstep(0., .15, t)); }
  else if (k % 3u == 0u) { let l = F.lights[(k % 6u + 2u) * 2u].xyz; p = l + vec3f((h1_ - .5) * 5. + t * 3., t * 7. - 1., (h3 - .5) * 5.); s = 1.6 * (1. - t * .6); c = vec4f(vec3f(5., 1.6, .25) * (1. - t), .5 * (1. - t)); }
  else { let a = h1_ * 6.28 + F.cam.w * (2.5 - 1.5 * h3) + t * 5.; let r = 2.5 + h3 * 3. + t * t * 13.; p = vec3f(F.storm.x + cos(a) * r, 1. + t * 34., F.storm.y + sin(a) * r); s = 2.5 + t * 6.; c = vec4f(.36, .30, .23, .28 * (1. - t) * smoothstep(0., .1, t)); }
  let w = p + (F.right.xyz / length(F.right.xyz) * q.x + F.up.xyz / length(F.up.xyz) * q.y) * s; return SV(F.vp * vec4f(w, 1.), q, c, w, f); }
@fragment fn fsSoft(i: SV) -> @location(0) vec4f { let r = 1. - dot(i.q, i.q); if (r <= 0.) { discard; } let vz = dot(i.wp - F.cam.xyz, F.fwd.xyz); let b = .15 / max(textureLoad(depthT, vec2i(i.p.xy), 0), 1e-5); let n = vnoise(vec3f(i.q * 2.2 + i.s, F.cam.w * .7)); let a = i.c.a * r * smoothstep(.15, .75, n + r * .35) * clamp((b - vz) * .6, 0., 1.) * smoothstep(.4, 2.5, vz);
  let amb = sky(vec3f(0., .7, 0.)) * .55 + F.sunCol.rgb * .05; let c = select(i.c.rgb * amb, i.c.rgb, i.c.r > 1.01); return vec4f(foggy(c, i.p.xy, vz) , a); }
// Lightning: jagged ribbons that split
@vertex fn vsBolt(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> SV { let s = f32(v / 2u) / 47.; let L = F.lights[(k % 2u) * 2u]; let born = floor(F.cam.w * 1.25 + f32(k % 2u) * .5); let fork = f32(k / 2u); let e = L.xyz; let top = e + vec3f(20. * sin(born + fork), 90., 18. * cos(born * 2.)); let st = select(0., .25 + .1 * fork, fork > 0.); let g = mix(st, 1., s); var p = mix(top, e, g);
  let j = floor(s * 47.); let sd = born * 7.3 + fork * 3.1; let big = vec3f(vnoise(vec3f(s * 6., sd, 1.)), .5, vnoise(vec3f(s * 6., sd, 9.))) - .5; let mid = vec3f(vnoise(vec3f(s * 17., sd, 4.)), .5, vnoise(vec3f(s * 17., sd, 6.))) - .5; let small = vec3f(hash1(vec3f(j, sd, 2.)), .5, hash1(vec3f(j, sd, 5.))) - .5;
  p += (big * 11. + mid * 4.5 + small * .9) * min(1., (1. - g) * 7.) + vec3f(cos(fork * 2.4 + born), 0., sin(fork * 2.4 + born)) * fork * 7. * s * step(.5, fork);
  let side = normalize(cross(F.fwd.xyz, vec3f(.1, 1., 0.))) * (f32(v & 1u) - .5) * select(.34, .13, fork > 0.) * (1. - .5 * s * step(.5, fork)); let q = p + side; return SV(F.vp * vec4f(q, 1.), vec2f(f32(v & 1u) * 2. - 1., 0.), vec4f(vec3f(14., 18., 30.) * F.sunCol.w, 1.), q, 0.); }
@fragment fn fsBolt(i: SV) -> @location(0) vec4f { let a = 1. - abs(i.q.x); return vec4f(i.c.rgb * a * a * a, 0.); }
`;
export const PARTS = FRAME + /* wgsl */`
struct P { pos: vec3f, life: f32, vel: vec3f, size: f32 }
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read_write> p: array<P>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { let i = id.x; if (i >= arrayLength(&p)) { return; } var q = p[i]; let dt = min(F.jit.w, .05); let f = f32(i); q.life -= dt;
  if (q.life <= 0.) { let a = hash1(vec3f(f, F.cam.w, 1.)) * 6.283; let r = sqrt(hash1(vec3f(f, 2., F.cam.w))) * 22.; q.pos = vec3f(F.storm.x + cos(a) * r, 1. + hash1(vec3f(F.cam.w, f, 3.)) * 4., F.storm.y + sin(a) * r); q.vel = vec3f(0.); q.life = 2. + 6. * hash1(vec3f(f, 4., 4.)); q.size = .03 + .12 * hash1(vec3f(f, 6., 1.)) * hash1(vec3f(f, 3., 8.)); }
  let d = q.pos.xz - F.storm.xy; let r = length(d) + .1; let core = 2.5 + q.pos.y * .22; let spin = F.storm.z * 26. * min(r / core, core / r); let t = vec2f(-d.y, d.x) / r; let w = vec3f(t.x * spin - d.x / r * (r - core) * .9, F.storm.z * 15. * exp(-abs(r - core) * .25) - 3., t.y * spin - d.y / r * (r - core) * .9) + (vec3f(hash1(q.pos * 3.), hash1(q.pos * 3. + 9.), hash1(q.pos * 3. + 5.)) - .5) * 9.;
  q.vel += (w - q.vel) * (1. - exp(-dt * 3.5)); q.pos += q.vel * dt; p[i] = q; }`;
export const FOG = FRAME + SKY + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var shadowT: texture_depth_2d_array;
@group(0) @binding(2) var cmp: sampler_comparison;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var was: texture_3d<f32>;
@group(0) @binding(5) var now: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4) fn scatter(@builtin(global_invocation_id) id: vec3u) { let dim = vec3f(textureDimensions(now)); let j = fract(ign(vec2f(id.xy)) + F.jit.z * .618); let uv = (vec2f(id.xy) + .5) / dim.xy; let vz = depthOf((f32(id.z) + j) / dim.z); let q = uv * vec2f(2., -2.) + vec2f(-1., 1.); let ray = F.fwd.xyz + F.right.xyz * q.x + F.up.xyz * q.y; let p = F.cam.xyz + ray * vz;
  let t = F.cam.w; let n = vnoise(p * vec3f(.07, .16, .07) + vec3f(t * .1, 0., t * .06)) * .65 + vnoise(p * .23 - vec3f(t * .16, t * .05, 0.)) * .35; var d = .0016 + .013 * exp(-max(p.y - 1., 0.) * .09) * smoothstep(.32, .75, n); let fall = p - vec3f(1.5, 6., 33.); d += .06 * exp(-dot(fall * vec3f(.07, .13, .1), fall * vec3f(.07, .13, .1))); 
  let a = p.xz - F.storm.xy; let core = 2.5 + p.y * .22; d += F.storm.z * .11 * exp(-pow(length(a) - core, 2.) * .12) * step(0., 46. - p.y); d *= 1. + F.sun.w * .9;
  var c = 2; if (vz < F.splits.x) { c = 0; } else if (vz < F.splits.y) { c = 1; } let s = F.sunVp[c] * vec4f(p, 1.); let sh = textureSampleCompareLevel(shadowT, cmp, s.xy * vec2f(.5, -.5) + .5, c, s.z); let co = dot(normalize(ray), F.sun.xyz); let g = .62; let ph = (1. - g * g) / (12.566 * pow(1. + g * g - 2. * g * co, 1.5));
  var L = F.sunCol.rgb * sh * (ph * .8 + .012) + sky(vec3f(0., .5, 0.)) * .11; for (var i = 0; i < 8; i++) { let l = F.lights[i * 2]; let v = l.xyz - p; let d2 = dot(v, v); if (l.w > 0. && d2 < l.w * l.w) { let w = 1. - d2 / (l.w * l.w); L += F.lights[i * 2 + 1].rgb * w * w * .08 / (d2 + 2.); } }
  var o = vec4f(L * d, d); let rel = F.cam.xyz + ray * depthOf((f32(id.z) + .5) / dim.z) - F.camPrev.xyz; let pz = dot(rel, F.fwdPrev.xyz); let pu = vec2f(dot(rel, F.rightPrev.xyz) / dot(F.rightPrev.xyz, F.rightPrev.xyz), dot(rel, F.upPrev.xyz) / dot(F.upPrev.xyz, F.upPrev.xyz)) / pz * vec2f(.5, -.5) + .5;
  if (pz > 0. && all(pu > vec2f(0.)) && all(pu < vec2f(1.))) { o = mix(textureSampleLevel(was, lin, vec3f(pu, sliceOf(pz)), 0.), o, .12); } textureStore(now, id, o); }`;
export const FOGSUM = FRAME + /* wgsl */`
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var dst: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn sum(@builtin(global_invocation_id) id: vec3u) { let dim = textureDimensions(src); var a = vec4f(0., 0., 0., 1.); var z0 = 0.; for (var z = 0u; z < dim.z; z++) { let z1 = depthOf(f32(z + 1u) / f32(dim.z)); let s = textureLoad(src, vec3u(id.xy, z), 0); let t = exp(-s.a * (z1 - z0)); a = vec4f(a.rgb + a.a * s.rgb * (1. - t) / max(s.a, 1e-5), a.a * t); z0 = z1; textureStore(dst, vec3u(id.xy, z), a); } }`;
const FULLV = /* wgsl */`struct FS { @builtin(position) p: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> FS { let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return FS(vec4f(u * vec2f(2., -2.) + vec2f(-1., 1.), 0., 1.), u); }
`;
// Rebuild the full picture over time from the smaller one, using each point's own motion.
export const TAA = FRAME + FULLV + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var mot: texture_2d<f32>;
@group(0) @binding(3) var dep: texture_depth_2d;
@group(0) @binding(4) var old: texture_2d<f32>;
@group(0) @binding(5) var lin: sampler;
fn toY(c: vec3f) -> vec3f { let k = c / (1. + max(c.r, max(c.g, c.b))); return vec3f(dot(k, vec3f(.25, .5, .25)), dot(k, vec3f(.5, 0., -.5)), dot(k, vec3f(-.25, .5, -.25))); }
fn toC(y: vec3f) -> vec3f { let t = y.x - y.z; let k = clamp(vec3f(t + y.y, y.x + y.z, t - y.y), vec3f(0.), vec3f(.995)); return k / (1. - max(k.r, max(k.g, k.b))); }
@fragment fn fs(i: FS) -> @location(0) vec4f { let ip = i.uv * F.res.xy; let base = vec2i(floor(ip)); let lim = vec2i(F.res.xy) - 1; let off = F.jit.xy * vec2f(.5, -.5) * F.res.xy; var best = 0.; var at = base; var m1 = vec3f(0.); var m2 = vec3f(0.); var sum = vec3f(0.); var ws = 0.;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let c = clamp(base + vec2i(x, y), vec2i(0), lim); let v = toY(textureLoad(cur, c, 0).rgb); m1 += v; m2 += v * v; let d = vec2f(c) + .5 - off - ip; let w = exp(-dot(d, d) * 2.6); sum += v * w; ws += w; if ((x == 0) == (y == 0)) { let z = textureLoad(dep, c, 0); if (z > best) { best = z; at = c; } } } }
  let now = sum / ws; let mv = textureLoad(mot, at, 0).xy; let huv = i.uv - mv; m1 /= 9.; let sd = sqrt(max(m2 / 9. - m1 * m1, vec3f(0.)));
  if (any(huv < vec2f(0.)) || any(huv > vec2f(1.)) || F.jit.z < 1.) { return vec4f(toC(now), 1.); }
  let sp = huv * F.out.xy; let c1 = floor(sp - .5) + .5; let f = sp - c1; let w0 = f * (-.5 + f * (1. - .5 * f)); let w1 = 1. + f * f * (-2.5 + 1.5 * f); let w2 = f * (.5 + f * (2. - 1.5 * f)); let w3 = f * f * (-.5 + .5 * f); let w12 = w1 + w2; let t0 = (c1 - 1.) * F.out.zw; let t3 = (c1 + 2.) * F.out.zw; let t12 = (c1 + w2 / w12) * F.out.zw;
  var h = textureSampleLevel(old, lin, vec2f(t12.x, t0.y), 0.) * w12.x * w0.y + textureSampleLevel(old, lin, vec2f(t0.x, t12.y), 0.) * w0.x * w12.y + textureSampleLevel(old, lin, t12, 0.) * w12.x * w12.y + textureSampleLevel(old, lin, vec2f(t3.x, t12.y), 0.) * w3.x * w12.y + textureSampleLevel(old, lin, vec2f(t12.x, t3.y), 0.) * w12.x * w3.y;
  h /= w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y; var hy = toY(max(h.rgb, vec3f(0.))); let speed = length(mv * F.out.xy); let k = mix(1.6, 1.0, clamp(speed * .1, 0., 1.)); hy = clamp(hy, m1 - sd * k, m1 + sd * k);
  let near = clamp(ws * .55, .25, 1.); let a = mix(.10, .22, clamp(speed * .05, 0., 1.)) * near; return vec4f(toC(mix(hy, now, a)), 1.); }`;
export const DOWN = FULLV + /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@fragment fn down(i: FS) -> @location(0) vec4f { let t = 1. / vec2f(textureDimensions(src)); var c = textureSampleLevel(src, lin, i.uv, 0.) * 4.; for (var k = 0; k < 4; k++) { let o = vec2f(f32(k & 1), f32(k >> 1u)) * 2. - 1.; c += textureSampleLevel(src, lin, i.uv + o * t, 0.); } return min(c / 8., vec4f(40.)); }
@fragment fn up(i: FS) -> @location(0) vec4f { let t = .75 / vec2f(textureDimensions(src)); var c = vec4f(0.); for (var k = 0; k < 4; k++) { let o = vec2f(f32(k & 1), f32(k >> 1u)) * 2. - 1.; c += textureSampleLevel(src, lin, i.uv + o * t, 0.); } return vec4f(c.rgb * .25, .55); }`;
export const EYE = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> e: array<f32, 4>;
@compute @workgroup_size(1) fn main() { let d = textureDimensions(src); var s = 0.; for (var y = 0u; y < d.y; y++) { for (var x = 0u; x < d.x; x++) { s += log2(max(dot(textureLoad(src, vec2u(x, y), 0).rgb, vec3f(.2126, .7152, .0722)), 1e-3)); } } let want = clamp(.17 / exp2(s / f32(d.x * d.y)), .35, 3.2); if (e[1] < .5) { e[0] = want; e[1] = 1.; } else { e[0] += (want - e[0]) * .04; } }`;
export const FINAL = FRAME + FULLV + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> e: array<f32, 4>;
fn film(x: vec3f) -> vec3f { let m = mat3x3f(.842, .0423, .0424, .0784, .878, .0784, .0792, .0792, .879); var v = clamp((log2(max(m * x, vec3f(1e-6))) + 12.47393) / 16.5, vec3f(0.), vec3f(1.)); let q = v * v; let r = q * q; v = 15.5 * r * q - 40.14 * r * v + 31.96 * r - 6.868 * q * v + .4298 * q + .1191 * v - .00232;
  let l = dot(v, vec3f(.2126, .7152, .0722)); v = l + (pow(max(v, vec3f(0.)), vec3f(1.18)) * 1.04 - l) * 1.28; let n = mat3x3f(1.196, -.0528, -.0529, -.098, 1.1519, -.098, -.099, -.0989, 1.151); return clamp(n * v, vec3f(0.), vec3f(1.)); }
@fragment fn fs(i: FS) -> @location(0) vec4f { let p = vec2i(i.uv * F.out.xy); let m = vec2i(F.out.xy) - 1; let c = textureLoad(src, clamp(p, vec2i(0), m), 0).rgb; let a = textureLoad(src, clamp(p + vec2i(0, -1), vec2i(0), m), 0).rgb; let b = textureLoad(src, clamp(p + vec2i(-1, 0), vec2i(0), m), 0).rgb; let d = textureLoad(src, clamp(p + vec2i(1, 0), vec2i(0), m), 0).rgb; let g = textureLoad(src, clamp(p + vec2i(0, 1), vec2i(0), m), 0).rgb;
  let lo = min(min(a, b), min(d, g)); let hi = max(max(a, b), max(d, g)); let s = c + (c - (a + b + d + g) * .25) * .55; let x = mix(clamp(s, min(lo, c), max(hi, c) * 1.06), textureSampleLevel(bloom, lin, i.uv, 0.).rgb, .045) * e[0]; let v = i.uv - .5; return vec4f(film(x * (1. - dot(v, v) * .35)) + (ign(i.p.xy) - .5) / 255., 1.); }`;
