// Water that flows and loose ground that slides, on an N x N grid. Volume is conserved exactly up to rounding.
// solid + loose = ground height, water = depth on top. All arrays are padded by one cell on every side.
#include <stdint.h>
#include <wasm_simd128.h>
#define MAXN 512
#define P (MAXN + 8)
#define F static float __attribute__((aligned(16)))
F solid[P * P]; F loose[P * P]; F water[P * P]; F fx[P * P]; F fy[P * P]; F top[P * P]; F k[P * P]; F mx[P * P]; F my[P * P];
static uint16_t packed[MAXN * MAXN * 2] __attribute__((aligned(16)));
static int N = MAXN; static float DX = 0.5f;
#define EX(n) __attribute__((export_name(n)))
#define AT(x, y) (((y) + 2) * P + (x) + 4)
#define V v128_t
#define L(a) wasm_v128_load(&(a))
#define S(a, v) wasm_v128_store(&(a), v)
#define ADD wasm_f32x4_add
#define SUB wasm_f32x4_sub
#define MUL wasm_f32x4_mul
#define MAX wasm_f32x4_pmax
#define MIN wasm_f32x4_pmin
#define SP wasm_f32x4_splat
EX("solid") float *g_solid(void) { return solid; } EX("loose") float *g_loose(void) { return loose; } EX("water") float *g_water(void) { return water; }
EX("fluxX") float *g_fx(void) { return fx; } EX("fluxY") float *g_fy(void) { return fy; }
EX("packed") uint16_t *g_packed(void) { return packed; } EX("stride") int stride(void) { return P; } EX("origin") int origin(void) { return AT(0, 0); }
EX("init") void init(int n, float dx) { N = n; DX = dx; for (int i = 0; i < P * P; i++) solid[i] = loose[i] = water[i] = fx[i] = fy[i] = mx[i] = my[i] = top[i] = k[i] = 0; }

// Scale what leaves each cell so that no cell gives away more than it has, then move it.
static void move(float *restrict q, float *restrict ax, float *restrict ay, float c) {
  const V zero = SP(0), one = SP(1), eps = SP(1e-9f), vc = SP(c);
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x += 4) { int i = AT(x, y);
    V out = ADD(ADD(MAX(L(ax[i]), zero), MAX(SUB(zero, L(ax[i - 1])), zero)), ADD(MAX(L(ay[i]), zero), MAX(SUB(zero, L(ay[i - P])), zero)));
    S(k[i], MIN(one, wasm_f32x4_div(L(q[i]), ADD(MUL(out, vc), eps)))); }
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x += 4) { int i = AT(x, y); V a = L(ax[i]), b = L(ay[i]), ki = L(k[i]);
    S(ax[i], MUL(a, wasm_v128_bitselect(ki, L(k[i + 1]), wasm_f32x4_gt(a, zero)))); S(ay[i], MUL(b, wasm_v128_bitselect(ki, L(k[i + P]), wasm_f32x4_gt(b, zero)))); }
  for (int y = 0; y < N; y++) { ax[AT(N - 1, y)] = 0; ax[AT(-1, y)] = 0; } for (int x = 0; x < N; x++) { ay[AT(x, N - 1)] = 0; ay[AT(x, -1)] = 0; }
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x += 4) { int i = AT(x, y);
    S(q[i], MAX(zero, ADD(L(q[i]), MUL(vc, ADD(SUB(L(ax[i - 1]), L(ax[i])), SUB(L(ay[i - P]), L(ay[i]))))))); }
}
EX("flow") void flow(float dt) {
  const V zero = SP(0), g = SP(9.81f * dt / DX), fr = SP(1.f - 0.25f * dt), cap = SP(12.f);
  for (int y = 0; y < N; y++) { for (int x = 0; x < N; x += 4) { int i = AT(x, y); S(top[i], ADD(L(solid[i]), L(loose[i]))); } top[AT(N, y)] = top[AT(N - 1, y)]; water[AT(N, y)] = 0; }
  for (int x = 0; x < N; x += 4) { S(top[AT(x, N)], L(top[AT(x, N - 1)])); S(water[AT(x, N)], zero); }
#define FACE(f, o) { V a = L(top[i]), b = L(top[i + o]), A = ADD(a, L(water[i])), B = ADD(b, L(water[i + o])); V d = MAX(SUB(MAX(A, B), MAX(a, b)), zero); \
    V u = ADD(MUL(L(f[i]), fr), MUL(MUL(g, d), SUB(A, B))); V lim = MUL(d, cap); S(f[i], MAX(SUB(zero, lim), MIN(lim, u))); }
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x += 4) { int i = AT(x, y); FACE(fx, 1) FACE(fy, P) }
  move(water, fx, fy, dt / DX);
}
// Loose ground steeper than its resting slope moves downhill. tan(34 deg) = 0.6745
EX("slide") void slide(float slope, float rate) {
  const V zero = SP(0), t = SP(slope * DX), r = SP(rate);
  for (int y = 0; y < N; y++) { for (int x = 0; x < N; x += 4) { int i = AT(x, y); S(top[i], ADD(L(solid[i]), L(loose[i]))); } top[AT(N, y)] = top[AT(N - 1, y)]; }
  for (int x = 0; x < N; x += 4) S(top[AT(x, N)], L(top[AT(x, N - 1)]));
#define SL(f, o) { V d = SUB(L(top[i]), L(top[i + o])); S(f[i], MUL(r, ADD(MAX(SUB(d, t), zero), MIN(ADD(d, t), zero)))); }
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x += 4) { int i = AT(x, y); SL(mx, 1) SL(my, P) }
  move(loose, mx, my, 1.f);
}
// Ground and water surface as 16-bit heights (2 mm steps) for the picture. Dry cells sit just below the ground.
EX("pack") void pack(float lo, float range) {
  const V a = SP(-lo), m = SP(65535.f / range), dry = SP(0.004f), under = SP(-0.25f), hi = SP(65535.f), zero = SP(0);
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x += 4) { int i = AT(x, y); V s = ADD(L(solid[i]), L(loose[i])), w = L(water[i]);
    V sf = ADD(s, wasm_v128_bitselect(w, under, wasm_f32x4_gt(w, dry)));
    V p = wasm_i32x4_trunc_sat_f32x4(MIN(hi, MAX(zero, MUL(ADD(s, a), m)))), q = wasm_i32x4_trunc_sat_f32x4(MIN(hi, MAX(zero, MUL(ADD(sf, a), m))));
    V o = wasm_v128_or(p, wasm_i32x4_shl(q, 16)); wasm_v128_store(&packed[(y * N + x) * 2], o); }
}
EX("total") double total(int which) { float *q = which ? loose : water; double s = 0; for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) s += q[AT(x, y)]; return s; }
EX("add") void add(int which, float cx, float cy, float r, float amount) { float *q = which == 0 ? water : which == 1 ? loose : solid;
  int x0 = cx - r, x1 = cx + r + 1, y0 = cy - r, y1 = cy + r + 1; if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (x1 > N) x1 = N; if (y1 > N) y1 = N;
  for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) { float dx = x - cx, dy = y - cy, f = 1 - (dx * dx + dy * dy) / (r * r); if (f > 0) { float v = q[AT(x, y)] + amount * f; q[AT(x, y)] = which < 2 && v < 0 ? 0 : v; } } }
