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
fn sky(d: vec3f) -> vec3f { let t = clamp(d.y, 0., 1.); let calm = mix(vec3f(.62, .74, .72), vec3f(.50, .66, .74), pow(t, .7)); let dark = mix(vec3f(.17, .19, .21), vec3f(.05, .06, .08), pow(t, .5));
  let s = max(dot(d, F.sun.xyz), 0.); return mix(calm * 1.55, dark, F.sun.w) + F.sunCol.rgb * (pow(s, 5.) * .10 + pow(s, 24.) * .12 + pow(s, 900.) * 2.) * (1. - F.sun.w * .95) + vec3f(.5, .6, .9) * F.sunCol.w * .35 * (1. - t * .5); }
`;
export const CULL = /* wgsl */`
struct Inst { pos: vec3f, kind: u32, rot: vec4f, scale: vec3f, seed: f32 }
struct Kind { center: vec3f, radius: f32, off: u32, cap: u32, d0: f32, d1: f32, views: u32, near: f32, k0: u32, k1: u32 }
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
  let c = o.pos + rot(o.rot, K.center * o.scale); let r = K.radius * max(o.scale.x, max(o.scale.y, o.scale.z)); let far = distance(o.pos.xz, C.cam.xz) - K.near;
  let lod = select(select(2u, 1u, far < K.d1), 0u, far < K.d0);
  for (var v = 0u; v < 4u; v++) { let V = C.views[v]; if (V.on == 0u || (K.views & (1u << v)) == 0u) { continue; } var ok = true;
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
@group(0) @binding(9) var mapT: texture_2d<f32>;
struct VIn { @location(0) p: vec3f, @location(1) n: vec4f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) id: u32 }
struct VOut { @builtin(position) clip: vec4f, @location(0) wp: vec3f, @location(1) n: vec3f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) @interpolate(flat) kind: u32, @location(5) now: vec3f, @location(6) was: vec3f }
fn rot(q: vec4f, v: vec3f) -> vec3f { let t = 2. * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn sway(p: vec3f, w: f32, seed: f32, t: f32) -> vec3f { let g = .35 + F.storm.z * 2.6; let a = t * (1.1 + F.storm.z * 1.5) + seed * 6.28 + p.x * .05;
  return vec3f(sin(a) + .5 * sin(a * 2.3 + p.z * .4), .35 * sin(a * 1.7 + 1.), cos(a * .8) + .4 * sin(a * 3.1 + p.x)) * w * w * .16 * g; }
const FIRSTMOVING: u32 = @@MOVING@@;
fn place(i: u32, p: vec3f, w: f32) -> vec3f { let o = inst[i]; let q = o.pos + rot(o.rot, p * o.scale); return q + sway(o.pos, w, o.seed, F.cam.w); }
fn placeBefore(i: u32, p: vec3f, w: f32) -> vec3f { if (i >= FIRSTMOVING) { let o = before[i - FIRSTMOVING]; return o.pos + rot(o.rot, p * o.scale); } let o = inst[i]; return o.pos + rot(o.rot, p * o.scale) + sway(o.pos, w, o.seed, F.fwd.w); }
// Ground and water height anywhere, smoothly between the half-metre cells. x ground, y water surface.
fn hCell(c: vec2i, k: f32) -> vec2f { let q = clamp(c, vec2i(0), vec2i(511)); return mix(vec2f(textureLoad(h0, q, 0).xy), vec2f(textureLoad(h1, q, 0).xy), k) / 65535. * F.heights.y + F.heights.x; }
fn hAt(xz: vec2f, k: f32) -> vec2f { let u = (xz + 128.) * 2.; let i = floor(u); let f = u - i; let c = vec2i(i); if (f.x + f.y < .01) { return hCell(c, k); } return mix(mix(hCell(c, k), hCell(c + vec2i(1, 0), k), f.x), mix(hCell(c + vec2i(0, 1), k), hCell(c + vec2i(1, 1), k), f.x), f.y); }
fn emitV(now: vec3f, was: vec3f, n: vec3f, t: vec4f, uv: vec2f, kind: u32) -> VOut { var o: VOut; o.clip = F.vp * vec4f(now, 1.); o.wp = now; o.n = n; o.t = t; o.uv = uv; o.kind = kind; o.now = (F.vpc * vec4f(now, 1.)).xyw; o.was = (F.vpp * vec4f(was, 1.)).xyw; return o; }
@vertex fn vsMesh(v: VIn) -> VOut { let o = inst[v.id]; return emitV(place(v.id, v.p, v.n.w), placeBefore(v.id, v.p, v.n.w), rot(o.rot, v.n.xyz), vec4f(rot(o.rot, v.t.xyz), v.t.w), v.uv, o.kind); }
fn chunk(v: VIn, water: bool) -> VOut { let o = inst[v.id]; let xz = o.pos.xz + v.p.xz * 16.; let a = hAt(xz, F.heights.z); let b = hAt(xz, F.heights.w); let sk = v.p.y * 1.5; let y = select(a.x + sk, a.y, water); let yb = select(b.x + sk, b.y, water);
  let e = hAt(xz + vec2f(.5, 0.), 1.) - hAt(xz - vec2f(.5, 0.), 1.); let f = hAt(xz + vec2f(0., .5), 1.) - hAt(xz - vec2f(0., .5), 1.); let n = normalize(select(vec3f(-e.x, 1., -f.x), vec3f(-e.y, 1., -f.y), water));
  return emitV(vec3f(xz.x, y, xz.y), vec3f(xz.x, yb, xz.y), n, vec4f(1., 0., 0., a.y - a.x), xz * .30, o.kind); }
@vertex fn vsChunk(v: VIn) -> VOut { return chunk(v, false); }
@vertex fn vsWater(v: VIn) -> VOut { return chunk(v, true); }
fn motion(now: vec3f, was: vec3f) -> vec2f { return (now.xy / now.z - was.xy / was.z) * vec2f(.5, -.5); }
`;
export const SHADOW = FRAME + GEOM + /* wgsl */`
@group(1) @binding(0) var<uniform> which: vec4u;
struct SOut { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) layer: u32 }
@vertex fn vsS(v: VIn) -> SOut { var o: SOut; o.clip = F.sunVp[which.x] * vec4f(place(v.id, v.p, v.n.w), 1.); o.uv = v.uv; o.layer = (inst[v.id].kind >> 8u) & 255u; return o; }
@vertex fn vsSC(v: VIn) -> SOut { let o = inst[v.id]; let xz = o.pos.xz + v.p.xz * 16.; var r: SOut; r.clip = F.sunVp[which.x] * vec4f(xz.x, hAt(xz, F.heights.z).x + v.p.y * 1.5, xz.y, 1.); return r; }
@fragment fn fsCut(i: SOut) { if (textureSample(colorT, samp, i.uv, i.layer).a < .5) { discard; } }
`;
const LIGHT = /* wgsl */`
@group(1) @binding(0) var shadowT: texture_depth_2d_array;
@group(1) @binding(1) var cmp: sampler_comparison;
@group(1) @binding(2) var fogT: texture_3d<f32>;
@group(1) @binding(3) var visT: texture_3d<f32>;
@group(1) @binding(4) var dirT: texture_3d<f32>;
@group(1) @binding(5) var bouT: texture_3d<f32>;
const LOW = vec3f(@@LOW@@); const SPAN = vec3f(@@SPAN@@);
fn skyAmb() -> vec3f { return mix(vec3f(.95, 1.18, 1.22), vec3f(.16, .18, .21), F.sun.w) + vec3f(.5, .6, .9) * F.sunCol.w * .3; }
fn bounceK() -> vec3f { return mix(vec3f(1.), vec3f(.13, .16, .20), F.sun.w); }
override FULL: bool = true;
const TAPS = array<vec2f, 8>(vec2f(-.326, -.406), vec2f(-.840, -.074), vec2f(-.696, .457), vec2f(-.203, .621), vec2f(.962, -.195), vec2f(.473, -.480), vec2f(.519, .767), vec2f(.185, -.893));
fn sunlit(p: vec3f, n: vec3f, vz: f32, px: vec2f) -> f32 { var c = 2; if (vz < F.splits.x) { c = 0; } else if (vz < F.splits.y) { c = 1; } let tx = F.texel[c];
  let q = F.sunVp[c] * vec4f(p + n * tx * 1.6 + F.sun.xyz * tx * .8, 1.); let uv = q.xy * vec2f(.5, -.5) + .5; let a = ign(px + 5.588 * (F.jit.z % 64.)) * 6.2832; let r = mat2x2f(cos(a), sin(a), -sin(a), cos(a)) * (1.8 * F.texel.w); var s = 0.;
  for (var i = 0; i < 8; i++) { s += textureSampleCompareLevel(shadowT, cmp, uv + r * TAPS[i], c, q.z); } return s * .125; }
// One look into the shadow picture instead of eight: enough for water, whose surface moves anyway.
fn sunOnce(p: vec3f, vz: f32, px: vec2f) -> f32 { var c = 2; if (vz < F.splits.x) { c = 0; } else if (vz < F.splits.y) { c = 1; } let q = F.sunVp[c] * vec4f(p + F.sun.xyz * F.texel[c] * 2., 1.); let a = ign(px + 5.588 * (F.jit.z % 64.)) * 6.2832; return textureSampleCompareLevel(shadowT, cmp, q.xy * vec2f(.5, -.5) + .5 + vec2f(cos(a), sin(a)) * F.texel.w, c, q.z); }
fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f { let a = max(rough * rough, .02); let h = normalize(v + l); let nh = max(dot(n, h), 0.); let nl = max(dot(n, l), 0.); let nv = abs(dot(n, v)) + 1e-3; let d = nh * nh * (a * a - 1.) + 1.;
  return a * a / (PI * d * d) * .5 / mix(2. * nl * nv, nl + nv, a) * (f0 + (1. - f0) * pow(1. - max(dot(v, h), 0.), 5.)) * nl; }
fn lit(alb: vec3f, n: vec3f, p: vec3f, g: vec3f, rough: f32, ao: f32, metal: f32, thin: f32, px: vec2f) -> vec3f { // n: detailed direction, g: direction of the surface itself
  let toC = F.cam.xyz - p; let vz = -dot(toC, F.fwd.xyz); let v = normalize(toC); let l = F.sun.xyz; let f0 = mix(vec3f(.04), alb, metal); let dif = alb * (1. - metal); let sh = sunlit(p, g, vz, px);
  var c = F.sunCol.rgb * sh * (dif / PI * max(dot(n, l), 0.) + ggx(n, v, l, rough, f0));
  c += F.sunCol.rgb * sh * thin * alb * vec3f(1.05, 1.15, .55) * (pow(max(dot(-v, l), 0.), 4.) * .36 + .12 * max(dot(-n, l), 0.));
  let w = (p + g * 1.5 - LOW) / SPAN; let V = textureSampleLevel(visT, clampS, w, 0.); let D = textureSampleLevel(dirT, clampS, w, 0.).xyz; let B = textureSampleLevel(bouT, clampS, w, 0.).rgb * bounceK();
  let amb = (skyAmb() * max(V.x + dot(V.yzw, n), .015) + B * max(1. + 2. * dot(D, n), .2)) * ao; let r = reflect(-v, n); let fr = f0 + (1. - f0) * pow(1. - max(dot(n, v), 0.), 5.) * (1. - rough); let seen = clamp(V.x + dot(V.yzw, r) * 1.5, 0., 1.);
  c += dif * amb + alb * thin * skyAmb() * V.x * ao * .18 + fr * mix(B * 1.5, sky(normalize(vec3f(r.x, abs(r.y), r.z))), seen) * ao * (1. - .6 * rough);
  if (FULL) { for (var i = 0; i < 8; i++) { let L = F.lights[i * 2]; let col = F.lights[i * 2 + 1].rgb; let d = L.xyz - p; let d2 = dot(d, d); if (d2 < L.w * L.w && L.w > 0.) { let ld = d / sqrt(d2); let w = 1. - d2 / (L.w * L.w); c += col * w * w / (d2 + 1.) * (dif / PI * max(dot(n, ld), 0.) + ggx(n, v, ld, rough, f0)); } } }
  return c; }
fn foggy(c: vec3f, px: vec2f, vz: f32) -> vec3f { if (!FULL) { return c; } let f = textureSampleLevel(fogT, clampS, vec3f(px * F.res.zw, sliceOf(vz)), 0.); return c * f.a + f.rgb; }
struct Out { @location(0) c: vec4f, @location(1) m: vec2f }
fn done(c: vec3f, i: VOut) -> Out { let vz = dot(i.wp - F.cam.xyz, F.fwd.xyz); return Out(vec4f(foggy(c, i.clip.xy, vz), 1.), motion(i.now, i.was)); }
fn grain(p: vec3f, n: vec3f) -> vec2f { let a = abs(n); if (a.y > max(a.x, a.z)) { return p.xz; } if (a.x > a.z) { return vec2f(p.z, -p.y); } return vec2f(p.x, -p.y); }
fn bump(s: vec2f, n: vec3f, t: vec4f) -> vec3f { let q = s * 2. - 1.; let T = normalize(t.xyz - n * dot(n, t.xyz)); return normalize(T * q.x + cross(n, T) * sign(t.w) * q.y + n * sqrt(max(.05, 1. - dot(q, q)))); }
`;
export const MAIN = FRAME + SKY + GEOM + LIGHT + /* wgsl */`
const L_GROUND = @@ground@@; const L_PATH = @@path@@; const L_CLIFF = @@cliffA@@; const L_MOSS = @@moss@@; const L_LITTER = @@litter@@; const L_SAND = @@water@@; const L_BARK = @@bark@@u; const L_MAGUS = @@magus@@u; const L_ARMS = @@weapons@@u;
@fragment fn fsMesh(i: VOut) -> Out { let n0 = normalize(i.n); let L = (i.kind >> 8u) & 255u; var moss = f32((i.kind >> 16u) & 255u) / 255.; let tint = f32(i.kind >> 24u) / 255.; let ao = abs(i.t.w);
  let a = textureSample(colorT, samp, i.uv, L); let s0 = textureSample(surfT, samp, i.uv, L); let gp = grain(i.wp, n0) * .55; let dx = dpdx(gp); let dy = dpdy(gp); var alb = a.rgb; var s = s0; var n = bump(s0.xy, n0, i.t); let figure = L == L_MAGUS || L == L_ARMS; let metal = select(0., clamp(a.a * 2.2, 0., 1.) * step(a.a, .55), figure); let glow = select(0., smoothstep(.6, .9, a.a), L == L_ARMS);
  if (L == L_BARK) { let q = vnoise(vec3f(i.wp.x * .35, i.wp.y * .10, i.wp.z * .35)); let rib = vnoise(vec3f(i.wp.x * 1.7, i.wp.y * .13, i.wp.z * 1.7)); let l = dot(alb, vec3f(.34)) / .143; alb *= mix(vec3f(.31, .29, .28), vec3f(1.02, .84, .72), q * .35 + tint * .65) * clamp(pow(l, .55), .38, 1.7) * mix(.62, 1.30, smoothstep(.25, .75, rib)); }
  else if (L == u32(L_CLIFF) || L == @@cliffB@@u) { alb *= mix(vec3f(.36, .39, .39), vec3f(.58, .59, .56), tint) * mix(.62, 1.25, vnoise(vec3f(i.wp.x * .5, i.wp.y * .16, i.wp.z * .5))); }
  else if (figure) { alb *= select(vec3f(1.), vec3f(.60, .50, .43), L == L_MAGUS); alb += vec3f(.012, .017, .011) * pow(1. - abs(dot(n0, normalize(F.cam.xyz - i.wp))), 2.5) * (1. - metal) * (1. - glow); } // the soft edge of wool
  else { alb *= mix(.82, 1.18, tint); }
  if (L == u32(L_PATH)) { let k = textureSampleLevel(mapT, clampS, (i.wp.xz + 128.25) / 256., 0.).x; moss = mix(.95, -.42, smoothstep(.25, .7, k)); alb *= vec3f(.82, .69, .54); }
  if (moss > .01) { let big = vnoise(i.wp * vec3f(.55, .35, .55)) * .65 + vnoise(i.wp * 2.3) * .35; let w = smoothstep(.42, .72, n.y * select(.42, .72, L == L_BARK) + select(.22, -.04, L == L_BARK) + moss * .55 + (big - .5) * .75 - a.a * select(.22, .08, L == L_BARK) - select(0., clamp((i.wp.y - 3.) * .035, 0., .45) - .13 * smoothstep(4., -1.5, i.wp.y), L == L_BARK)); if (w > .01) { let m = textureSampleGrad(colorT, samp, gp, L_MOSS, dx, dy); let ms = textureSampleGrad(surfT, samp, gp, L_MOSS, dx, dy); alb = mix(alb, m.rgb * mix(vec3f(.17, .18, .085), vec3f(.38, .38, .17), smoothstep(.3, .75, vnoise(i.wp * 1.3 + 7.))), w); n = normalize(mix(n, bump(ms.xy, n0, vec4f(select(vec3f(1., 0., 0.), vec3f(0., 0., 1.), abs(n0.x) > .7), 1.)), w * .8)); s = mix(s, vec4f(s.xy, .95, ms.w), w); } }
  let damp = clamp((-1.5 - i.wp.y) * .10, 0., .45); alb *= 1. - damp * .6; return done(lit(alb, n, i.wp, n0, s.z * (1. - damp), min(s.w, 1.) * ao, metal, 0., i.clip.xy) + vec3f(1.6, 4.4, 7.) * glow, i); }
// Leaves smaller than a pixel become soft over a few frames instead of clumping.
@fragment fn fsLeaf(i: VOut, @builtin(front_facing) ff: bool) -> Out { let L = (i.kind >> 8u) & 255u; let tint = f32(i.kind >> 24u) / 255.; let a = textureSample(colorT, samp, i.uv, L); let s = textureSample(surfT, samp, i.uv, L); let fw = max(length(dpdx(i.uv)), length(dpdy(i.uv))) * 1020.; let edge = mix(.5, .22 + .50 * fract(ign(i.clip.xy) + F.jit.z * .618), clamp((fw - 1.2) * .7, 0., 1.)); if (a.a < edge) { discard; } let n0 = normalize(i.n); let n = bump(mix(vec2f(.5), s.xy, .7), n0, i.t);
  let green = select(select(select(vec3f(1.), vec3f(.80, .56, .30), L == @@ivy@@u), vec3f(.92, .60, .48), L == @@fern@@u), vec3f(.74, .54, .50), L == @@grass@@u); return done(lit(a.rgb * green * mix(vec3f(.46, .54, .34), vec3f(.80, .80, .53), tint), n, i.wp, n0, s.z, s.w * select(abs(i.t.w), i.t.w * i.t.w, L == @@fern@@u || L == @@grass@@u), 0., 1., i.clip.xy), i); }
@fragment fn fsGround(i: VOut) -> Out { let n = normalize(i.n); let k = textureSample(mapT, clampS, (i.wp.xz + 128.25) / 256.); let wet = max(smoothstep(-.6, .25, i.t.w + .3), k.z * .8); let q = vnoise(vec3f(i.wp.xz * .8, 1.)); let q2 = vnoise(vec3f(i.wp.xz * .13, 5.));
  let ux = dpdx(i.uv); let uy = dpdy(i.uv); let g = textureSampleGrad(colorT, samp, i.uv, L_GROUND, ux, uy); let gs = textureSampleGrad(surfT, samp, i.uv, L_GROUND, ux, uy); let li = textureSampleGrad(colorT, samp, i.uv * 1.3, L_LITTER, ux * 1.3, uy * 1.3);
  var alb = mix(li.rgb * vec3f(.62, .60, .48), g.rgb * mix(vec3f(.33, .30, .19), vec3f(.55, .49, .31), q2), smoothstep(.12, .62, k.y + (q - .5) * .7 + (g.a - .5) * .35)); var s = gs;
  let p = smoothstep(.30, .62, k.x + (q - .5) * .35 - (g.a - .5) * .3); if (p > .01) { let c = textureSampleGrad(colorT, samp, i.uv * 1.15, L_PATH, ux * 1.15, uy * 1.15); alb = mix(alb, c.rgb * vec3f(.82, .69, .54), p); s = mix(s, textureSampleGrad(surfT, samp, i.uv * 1.15, L_PATH, ux * 1.15, uy * 1.15), p); }
  let steep = smoothstep(.80, .64, n.y + (q - .5) * .12); let gp = grain(i.wp, n) * .11; let cx = dpdx(gp); let cy = dpdy(gp); if (steep > .01) { let c = textureSampleGrad(colorT, samp, gp, L_CLIFF, cx, cy); let mo = smoothstep(.45, .7, q2 * .6 + q * .4 + n.y * .25); alb = mix(alb, c.rgb * mix(vec3f(.80, .80, .76), vec3f(.36, .46, .20), mo), steep); s = mix(s, textureSampleGrad(surfT, samp, gp, L_CLIFF, cx, cy), steep); }
  alb *= mix(1., .42, wet * (1. - .9 * p)); s.z = mix(s.z, .28, wet * .8 * (1. - .7 * p)); s.w *= mix(.25, 1., max(k.w, p * .85)); return done(lit(alb, bump(s.xy, n, vec4f(select(vec3f(1., 0., 0.), vec3f(0., 0., 1.), abs(n.x) > .6), 1.)), i.wp, n, s.z, s.w, 0., 0., i.clip.xy), i); }
struct FS { @builtin(position) p: vec4f, @location(0) uv: vec2f }
@vertex fn vsFull(@builtin(vertex_index) i: u32) -> FS { let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return FS(vec4f(u * vec2f(2., -2.) + vec2f(-1., 1.), 0., 1.), u); }
@fragment fn fsSky(i: FS) -> Out { let q = i.uv * vec2f(2., -2.) + vec2f(-1., 1.); let d = F.fwd.xyz + F.right.xyz * q.x + F.up.xyz * q.y; let was = F.vpp * vec4f(d, 0.); return Out(vec4f(foggy(sky(normalize(d)) * mix(vec3f(.42, .44, .45), vec3f(1.), F.sun.w), i.p.xy, FARF), 1.), (q - was.xy / was.w) * vec2f(.5, -.5)); }
struct P { pos: vec3f, life: f32, vel: vec3f, size: f32 }
@group(2) @binding(0) var<storage, read> parts: array<P>;
@vertex fn vsPart(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> VOut { let p = parts[k]; let a = f32(v) * 2.0944 + p.life * 9. + f32(k); let e = p.size * select(0., 1., p.life > 0.); let off = (F.right.xyz / length(F.right.xyz) * cos(a) + F.up.xyz / length(F.up.xyz) * sin(a)) * e; let n = normalize(vec3f(sin(p.life * 7. + f32(k)), .7, cos(p.life * 5.)));
  return emitV(p.pos + off, p.pos + off - p.vel * F.jit.w, n, vec4f(1., 0., 0., 1.), vec2f(fract(f32(k) * .618), 0.), 0u); }
@fragment fn fsPart(i: VOut) -> Out { let alb = mix(vec3f(.16, .10, .05), vec3f(.10, .16, .05), i.uv.x); let n = normalize(i.n); return done(lit(alb, n, i.wp, n, .8, 1., 0., .3, i.clip.xy), i); }
`;
export const GLASS = FRAME + SKY + GEOM + LIGHT + /* wgsl */`
@group(2) @binding(0) var behind: texture_2d<f32>;
@group(2) @binding(1) var depthT: texture_depth_2d;
@fragment fn fsWater(i: VOut) -> Out { let vz = dot(i.wp - F.cam.xyz, F.fwd.xyz); if (i.t.w < .004) { discard; } let t = F.cam.w; let fast = clamp(1. - i.n.y, 0., 1.);
  let w1 = textureSample(surfT, samp, i.wp.xz * .30 - vec2f(t * .10, -t * .32), L_SAND); let w2 = textureSample(surfT, samp, i.wp.xz * .83 - vec2f(t * .05, -t * .7), L_SAND); let a = w1.xy + w2.yx - 1.; let n = normalize(normalize(i.n) + vec3f(a.x, 0., a.y) * (.35 + fast));
  let v = normalize(F.cam.xyz - i.wp); let uv0 = i.clip.xy * F.res.zw; let vzB0 = .15 / max(textureLoad(depthT, vec2i(i.clip.xy), 0), 1e-5); let uv = clamp(uv0 + n.xz * .04 * clamp(vzB0 - vz, 0., 1.), vec2f(.002), vec2f(.998)); let vzB = .15 / max(textureLoad(depthT, vec2i(uv * F.res.xy), 0), 1e-5);
  let thick = max(min(vzB, 80.) - vz, 0.); let under = textureSampleLevel(behind, clampS, uv, 0.).rgb * exp(-thick * vec3f(.55, .24, .28)) + vec3f(.012, .035, .032) * (1. - exp(-thick * .5));
  let fr = .02 + .98 * pow(1. - max(dot(n, v), 0.), 5.); let r = reflect(-v, n); let sh = sunOnce(i.wp, vz, i.clip.xy); let foam = smoothstep(.10, .55, fast * 1.2 + (a.x + a.y) * .5 + clamp((w1.x + w2.x - 1.) * 1.6 + .5, 0., 1.) * .42 - .12) * smoothstep(.0, .05, i.t.w);
  let V = textureSampleLevel(visT, clampS, (i.wp + vec3f(0., 1.5, 0.) - LOW) / SPAN, 0.); let seen = clamp(V.x + V.z, 0., 1.); let amb = skyAmb() * seen; var c = mix(under, sky(normalize(vec3f(r.x, abs(r.y) + .05, r.z))) * seen, fr) + F.sunCol.rgb * sh * ggx(n, v, F.sun.xyz, .12, vec3f(.02)); c = mix(c, amb * .80 + F.sunCol.rgb * sh * .22, foam);
  return done(c, i); }
const L_SAND = @@water@@;
// Falling water: three thin sheets of streaks that speed up as they drop
@vertex fn vsFall(v: VIn) -> VOut { let o = inst[v.id]; let p = v.p * o.scale + vec3f(sin(F.cam.w * 3. + v.p.y * 14.) * .03, 0., cos(F.cam.w * 4.3 + v.p.y * 11. + v.uv.x * 9.) * .05) * (1. - v.p.y) * o.scale.x; let now = o.pos + rot(o.rot, p); let sp = 3. + sqrt(max(1. - v.p.y, 0.) * o.scale.y * 2. * 9.81) * .75; var r = emitV(now, now + vec3f(0., sp * F.jit.w, 0.), rot(o.rot, v.n.xyz), vec4f(o.scale.xy, sp, f32(v.id)), v.uv, o.kind); return r; }
@fragment fn fsFall(i: VOut) -> Out { let vz = dot(i.wp - F.cam.xyz, F.fwd.xyz); let b = .15 / max(textureLoad(depthT, vec2i(i.clip.xy), 0), 1e-5); let sheet = floor(i.uv.x * .9999); let u = fract(i.uv.x * .9999); let y = i.uv.y; let W = i.t.x; let H = i.t.y; let t = F.cam.w; let q = sqrt(y * H * 2. / 9.81 + .02) - t; // how long ago this water left the lip
  let c1 = vnoise(vec3f(u * W * .55 + sheet * 7.3, q * .9, sheet)); let c2 = vnoise(vec3f(u * W * 1.7 + sheet * 3.1, q * 1.3, 4. + sheet)); let c3 = vnoise(vec3f(u * W * 4.6 + sheet * 1.7, q * 2.1, 9. + sheet)); let dens = c1 * .42 + c2 * .34 + c3 * .24;
  let lim = .40 + .55 * c1 + .16 * y; let torn = smoothstep(lim, lim - .34, abs(u - .5) * 2.); let a = clamp(smoothstep(.30, .58, dens + .10 * y - sheet * .03) * .95, 0., 1.) * torn * smoothstep(0., .02, y + .012) * smoothstep(1., .88, y) * clamp((b - vz) * 2. + .2, 0., 1.); if (a < .01) { discard; }
  let n = normalize(i.n); let V = textureSampleLevel(visT, clampS, (i.wp + n * 2. - LOW) / SPAN, 0.); let sh = sunlit(i.wp + n * .4, n, vz, i.clip.xy); let k = mix(.30, 1.30, smoothstep(.36, .66, dens)); let c = vec3f(.84, .94, 1.) * k * (skyAmb() * clamp(V.x + dot(V.yzw, n), .22, 1.) * 1.15 + F.sunCol.rgb * vec3f(.80, .95, 1.2) * sh * .11); return Out(vec4f(foggy(c, i.clip.xy, vz), a), motion(i.now, i.was)); }
const FALLS = array<vec4f, 3>(@@FALLS@@); const DIRS = array<vec2f, 3>(@@DIRS@@);
struct SV { @builtin(position) p: vec4f, @location(0) q: vec2f, @location(1) c: vec4f, @location(2) wp: vec3f, @location(3) s: f32 }
// Soft clouds: spray at the falls, dust in the storm, smoke and fire.
@vertex fn vsSoft(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> SV { let q = vec2f(f32(v & 1u), f32((v >> 1u) & 1u)) * 2. - 1.; let f = f32(k); let h1_ = hash1(vec3f(f, 1., 2.)); let h2 = hash1(vec3f(f, 5., 9.)); let h3 = hash1(vec3f(f, 8., 3.)); let storm = k >= 96u; let t = fract(F.cam.w * mix(.12, .35, h1_) + h2); var p: vec3f; var s: f32; var c: vec4f;
  if (!storm) { let f_ = FALLS[k % 3u]; let d_ = DIRS[k % 3u]; let far = t * h3 * f_.w * 1.6; p = f_.xyz + vec3f(d_.x, 0., d_.y) * (far + .3) + vec3f(d_.y, 0., -d_.x) * (h1_ - .5) * f_.w * (1.2 + t * 1.4) + vec3f(0., t * (1. + 3. * h2) + .2, 0.); s = f_.w * (.30 + t * .55); c = vec4f(vec3f(1.), .16 * (1. - t) * smoothstep(0., .15, t)); }
  else if (k % 3u == 0u) { let l = F.lights[(k % 6u + 2u) * 2u].xyz; p = l + vec3f((h1_ - .5) * 5. + t * 3., t * 7. - 1., (h3 - .5) * 5.); s = 1.6 * (1. - t * .6); c = vec4f(vec3f(5., 1.6, .25) * (1. - t), .5 * (1. - t)); }
  else { let a = h1_ * 6.28 + F.cam.w * (2.5 - 1.5 * h3) + t * 5.; let r = 2.5 + h3 * 3. + t * t * 13.; p = vec3f(F.storm.x + cos(a) * r, -6. + t * 40., F.storm.y + sin(a) * r); s = 2.5 + t * 6.; c = vec4f(.36, .30, .23, .28 * (1. - t) * smoothstep(0., .1, t)); }
  let w = p + (F.right.xyz / length(F.right.xyz) * q.x + F.up.xyz / length(F.up.xyz) * q.y) * s; return SV(F.vp * vec4f(w, 1.), q, c, w, f); }
@fragment fn fsSoft(i: SV) -> @location(0) vec4f { let r = 1. - dot(i.q, i.q); if (r <= 0.) { discard; } let vz = dot(i.wp - F.cam.xyz, F.fwd.xyz); let b = .15 / max(textureLoad(depthT, vec2i(i.p.xy), 0), 1e-5); let n = vnoise(vec3f(i.q * 2.2 + i.s, F.cam.w * .7)); let a = i.c.a * r * smoothstep(.15, .75, n + r * .35) * clamp((b - vz) * .6, 0., 1.) * smoothstep(.4, 2.5, vz);
  let V = textureSampleLevel(visT, clampS, (i.wp - LOW) / SPAN, 0.); let amb = skyAmb() * (V.x + .1) * 1.1 + F.sunCol.rgb * sunlit(i.wp, vec3f(0., 1., 0.), vz, i.p.xy) * .10; let c = select(i.c.rgb * amb, i.c.rgb, i.c.r > 1.01); return vec4f(foggy(c, i.p.xy, vz) , a); }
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
  if (q.life <= 0.) { let a = hash1(vec3f(f, F.cam.w, 1.)) * 6.283; let r = sqrt(hash1(vec3f(f, 2., F.cam.w))) * 22.; q.pos = vec3f(F.storm.x + cos(a) * r, -5. + hash1(vec3f(F.cam.w, f, 3.)) * 5., F.storm.y + sin(a) * r); q.vel = vec3f(0.); q.life = 2. + 6. * hash1(vec3f(f, 4., 4.)); q.size = .03 + .12 * hash1(vec3f(f, 6., 1.)) * hash1(vec3f(f, 3., 8.)); }
  let d = q.pos.xz - F.storm.xy; let r = length(d) + .1; let core = 2.5 + (q.pos.y + 6.) * .22; let spin = F.storm.z * 26. * min(r / core, core / r); let t = vec2f(-d.y, d.x) / r; let w = vec3f(t.x * spin - d.x / r * (r - core) * .9, F.storm.z * 15. * exp(-abs(r - core) * .25) - 3., t.y * spin - d.y / r * (r - core) * .9) + (vec3f(hash1(q.pos * 3.), hash1(q.pos * 3. + 9.), hash1(q.pos * 3. + 5.)) - .5) * 9.;
  q.vel += (w - q.vel) * (1. - exp(-dt * 3.5)); q.pos += q.vel * dt; p[i] = q; }`;
export const FOG = FRAME + SKY + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var shadowT: texture_depth_2d_array;
@group(0) @binding(2) var cmp: sampler_comparison;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var was: texture_3d<f32>;
@group(0) @binding(5) var now: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var visT: texture_3d<f32>;
const LOW = vec3f(@@LOW@@); const SPAN = vec3f(@@SPAN@@); const FALLS = array<vec4f, 3>(@@FALLS@@); const DIRS = array<vec2f, 3>(@@DIRS@@);
@compute @workgroup_size(4, 4, 4) fn scatter(@builtin(global_invocation_id) id: vec3u) { let dim = vec3f(textureDimensions(now)); let j = fract(ign(vec2f(id.xy)) + F.jit.z * .618); let uv = (vec2f(id.xy) + .5) / dim.xy; let vz = depthOf((f32(id.z) + j) / dim.z); let q = uv * vec2f(2., -2.) + vec2f(-1., 1.); let ray = F.fwd.xyz + F.right.xyz * q.x + F.up.xyz * q.y; let p = F.cam.xyz + ray * vz;
  let t = F.cam.w; let n = vnoise(p * vec3f(.040, .14, .040) + vec3f(t * .05, p.x * .012, t * .03)) * .60 + vnoise(p * vec3f(.13, .34, .13) - vec3f(t * .09, t * .03, 0.)) * .40; let away = length(p.xz - F.cam.xz); // thin air, a bank that lies in the ravine, wisps between the trunks, spray at each fall
  var d = (.0010 + .0012 * smoothstep(30., 130., away)) * mix(1., .30, smoothstep(12., 38., p.y)) + .125 * smoothstep(-3.5, -9., p.y) * smoothstep(.30, .66, n) * smoothstep(5., 16., away) + .24 * smoothstep(-2.5, -9., p.y) * smoothstep(.2, .6, n) + .036 * exp(-pow((p.y + 3.) * .19, 2.)) * smoothstep(.50, .74, n) * smoothstep(34., 62., away) + .016 * exp(-pow((p.y - 18. - 5. * sin(p.x * .05 + 1.)) * .13, 2.)) * smoothstep(.46, .80, n) * smoothstep(40., 60., away) + .0022 * smoothstep(0., 45., p.x) * smoothstep(35., 70., away) * smoothstep(64., 24., p.y);
  for (var i = 0; i < 3; i++) { let f = (p - FALLS[i].xyz - vec3f(DIRS[i].x, .4, DIRS[i].y) * FALLS[i].w * .7) / (FALLS[i].w * vec3f(1.9, 1.3, 1.9)); d += .085 * exp(-dot(f, f)) * (.3 + n); }
  let a = p.xz - F.storm.xy; let core = 2.5 + max(p.y + 6., 0.) * .22; d += F.storm.z * .11 * exp(-pow(length(a) - core, 2.) * .12) * step(0., 46. - p.y); d *= 1. + F.sun.w * .9;
  var c = 2; if (vz < F.splits.x) { c = 0; } else if (vz < F.splits.y) { c = 1; } let s = F.sunVp[c] * vec4f(p, 1.); let sh = textureSampleCompareLevel(shadowT, cmp, s.xy * vec2f(.5, -.5) + .5, c, s.z); let co = dot(normalize(ray), F.sun.xyz); let g = .66; let ph = (1. - g * g) / (12.566 * pow(1. + g * g - 2. * g * co, 1.5));
  let V = textureSampleLevel(visT, lin, (p - LOW) / SPAN, 0.); var L = F.sunCol.rgb * vec3f(.84, 1., 1.20) * sh * (ph * .85 + .022) + sky(vec3f(0., .4, 0.)) * (.12 + .55 * clamp(V.x * 1.25, 0., 1.)) * .46; for (var i = 0; i < 8; i++) { let l = F.lights[i * 2]; let v = l.xyz - p; let d2 = dot(v, v); if (l.w > 0. && d2 < l.w * l.w) { let w = 1. - d2 / (l.w * l.w); L += F.lights[i * 2 + 1].rgb * w * w * .08 / (d2 + 2.); } }
  var o = vec4f(L * d, d); let rel = F.cam.xyz + ray * depthOf((f32(id.z) + .5) / dim.z) - F.camPrev.xyz; let pz = dot(rel, F.fwdPrev.xyz); let pu = vec2f(dot(rel, F.rightPrev.xyz) / dot(F.rightPrev.xyz, F.rightPrev.xyz), dot(rel, F.upPrev.xyz) / dot(F.upPrev.xyz, F.upPrev.xyz)) / pz * vec2f(.5, -.5) + .5;
  if (pz > 0. && all(pu > vec2f(0.)) && all(pu < vec2f(1.))) { o = mix(textureSampleLevel(was, lin, vec3f(pu, sliceOf(pz)), 0.), o, max(.12, 1. / (F.jit.z + 1.))); } textureStore(now, id, o); }`;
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
@compute @workgroup_size(1) fn main() { let d = textureDimensions(src); var s = 0.; for (var y = 0u; y < d.y; y++) { for (var x = 0u; x < d.x; x++) { s += log2(max(dot(textureLoad(src, vec2u(x, y), 0).rgb, vec3f(.2126, .7152, .0722)), 1e-3)); } } let want = clamp(.100 / exp2(s / f32(d.x * d.y)), .35, 3.2); if (e[1] < .5) { e[0] = want; e[1] = 1.; } else { e[0] += (want - e[0]) * .04; } }`;
export const FINAL = FRAME + FULLV + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> e: array<f32, 4>;
fn film(x: vec3f) -> vec3f { let m = mat3x3f(.842, .0423, .0424, .0784, .878, .0784, .0792, .0792, .879); var v = clamp((log2(max(m * x, vec3f(1e-6))) + 12.47393) / 16.5, vec3f(0.), vec3f(1.)); let q = v * v; let r = q * q; v = 15.5 * r * q - 40.14 * r * v + 31.96 * r - 6.868 * q * v + .4298 * q + .1191 * v - .00232;
  v = pow(max(v, vec3f(0.)), vec3f(1.62)) * 1.50; let l = dot(v, vec3f(.2126, .7152, .0722)); v = mix(v * vec3f(.98, 1., .99), v * vec3f(1.005, 1., .985), smoothstep(.12, .62, l)); v = l + (v - l) * 1.04; let n = mat3x3f(1.196, -.0528, -.0529, -.098, 1.1519, -.098, -.099, -.0989, 1.151); return clamp(n * v, vec3f(0.), vec3f(1.)); }
@fragment fn fs(i: FS) -> @location(0) vec4f { let p = vec2i(i.uv * F.out.xy); let m = vec2i(F.out.xy) - 1; let c = textureLoad(src, clamp(p, vec2i(0), m), 0).rgb; let a = textureLoad(src, clamp(p + vec2i(0, -1), vec2i(0), m), 0).rgb; let b = textureLoad(src, clamp(p + vec2i(-1, 0), vec2i(0), m), 0).rgb; let d = textureLoad(src, clamp(p + vec2i(1, 0), vec2i(0), m), 0).rgb; let g = textureLoad(src, clamp(p + vec2i(0, 1), vec2i(0), m), 0).rgb;
  let lo = min(min(a, b), min(d, g)); let hi = max(max(a, b), max(d, g)); let s = c + (c - (a + b + d + g) * .25) * .55; let x = mix(clamp(s, min(lo, c), max(hi, c) * 1.06), textureSampleLevel(bloom, lin, i.uv, 0.).rgb, .045) * e[0]; let v = i.uv - .5; return vec4f(film(x * (1. - dot(v, v) * .35)) + (ign(i.p.xy) - .5) / 255., 1.); }`;
/** Put the pack's own numbers (layers, falls, size of the baked light, first moving thing) into the code. */
export function fill(code, pack, count) { const m = pack.meshes, L = pack.textures.layers, f = x => Number(x).toFixed(4), vals = { MOVING: count + 'u', LOW: m.light.low.map(f).join(), SPAN: m.light.high.map((v, i) => f(v - m.light.low[i])).join(), FALLS: m.falls.map(q => `vec4f(${[q.x, q.foot, 100 - q.d, q.w].map(f).join()})`).join(), DIRS: m.falls.map(q => `vec2f(${f(Math.sin(q.yaw))}, ${f(Math.cos(q.yaw))})`).join() }; return code.replace(/@@(\w+)@@/g, (_, k) => { const v = vals[k] ?? L.indexOf(k); if (v === -1) throw new Error('no layer ' + k); return v; }); }
