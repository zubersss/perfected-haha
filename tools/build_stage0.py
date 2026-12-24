"""Build the stage 0 data pack: python -I tools/build_stage0.py textures|meshes <assets> <cards dir> <web/data>
Scans: Poly Haven (CC0). Vertex = 24 bytes: pos f32x3, normal+sway snorm8x4, tangent snorm8x4, uv f16x2."""
import bpy, sys, os, json, math, glob
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
WHAT = sys.argv[-4]; A, C, OUT = [os.path.abspath(p) for p in sys.argv[-3:]]
R = 1020  # a multiple of 4, 5 and 6: WebGPU wants whole compressed blocks
rng = np.random.default_rng(7)

# ---------- textures: two arrays, colour (rgb + cut-out) and surface (normal xy, roughness, occlusion)
def im(p, mode='RGB'): return np.asarray(Image.open(p).convert(mode).resize((R, R), Image.LANCZOS), np.float32) / 255
def scan(i, k): return next(iter(glob.glob(f'{A}/{i}/textures/*{k}*')), None)
def layer(i, alpha=None):
    c, n = im(scan(i, 'diff')), im(scan(i, 'nor_gl')); one = lambda k, v: im(scan(i, k), 'L') if scan(i, k) else np.full((R, R), v, np.float32)
    arm = im(scan(i, '_arm')) if scan(i, '_arm') else np.stack([one('_ao', 1.), one('_rough', .8), one('_none', 0.)], 2)
    a = np.ones((R, R, 1), np.float32) if alpha is None else im(alpha, 'L')[..., None]
    return np.concatenate([c, a], 2), np.concatenate([n[..., :2], arm[..., 1:2], arm[..., 0:1]], 2)
def fill(c, a):  # spread colour under the cut-out so mips do not pick up a dark rim
    w = a.copy(); col = c * a
    for _ in range(7):
        s = 2 ** (_ + 1); k = lambda x: np.asarray(Image.fromarray(x).resize((R // s, R // s), Image.BOX).resize((R, R), Image.BILINEAR))
        cw = k(w[..., 0])[..., None]; cc = np.stack([k(col[..., i]) for i in range(3)], 2)
        c = np.where(a > .5, c, np.where(cw > 1e-3, cc / np.maximum(cw, 1e-3), c)); a = np.maximum(a, (cw > 1e-3) * 1.0).astype(np.float32)
    return c.astype(np.float32)
def cards():
    c, n = im(f'{C}/card_color.png', 'RGBA'), im(f'{C}/card_normal.png', 'RGBA'); a = c[..., 3:]
    c3 = np.where(a > .02, c[..., :3], 0); nn = n[..., :2] * a + .5 * (1 - a)
    return np.concatenate([fill(c3.astype(np.float32), (a > .5).astype(np.float32)), a], 2), np.concatenate([nn, np.full_like(a, .62), np.full_like(a, .9)], 2)
LAYERS = ['bark', 'ground', 'cliff', 'moss', 'fir', 'fern', 'boulder', 'sand']
def make(name):
    return {'bark': lambda: layer('metasequoia_bark'), 'ground': lambda: layer('forrest_ground_01'), 'cliff': lambda: layer('rock_face_03'), 'moss': lambda: layer('mossy_rock'),
            'fir': cards, 'fern': lambda: layer('fern_02', f'{A}/fern_02/alpha.png'), 'boulder': lambda: layer('boulder_01'), 'sand': lambda: layer('damp_sand')}[name]()
def encode(name):
    import astc_encoder as E
    out = []; cut = name in ('fir', 'fern'); col, nrm = make(name)
    for which, x, b in (('c', col, 6), ('n', nrm, 5)):
        srgb = which == 'c'; blobs = []; cur = x.copy()
        if srgb: cur[..., :3] = cur[..., :3] ** 2.2
        cover = (x[..., 3] > .5).mean(); s = R
        cfg = E.ASTCConfig(E.ASTCProfile.LDR_SRGB if srgb else E.ASTCProfile.LDR, b, b, 1, 60)
        ctx = E.ASTCContext(cfg); sw = E.ASTCSwizzle.from_str('RGBA')
        while s >= 1:
            y = cur.copy()
            if srgb:
                y[..., :3] = np.clip(y[..., :3], 0, 1) ** (1 / 2.2)
                if cut and s < R and s > 4:  # keep leaves as dense in the distance as they are up close
                    lo, hi = .2, 6.
                    for _ in range(14):
                        m = (lo + hi) / 2
                        if (np.clip(y[..., 3] * m, 0, 1) > .5).mean() < cover: lo = m
                        else: hi = m
                    y[..., 3] = np.clip(y[..., 3] * hi, 0, 1)
            img = E.ASTCImage(E.ASTCType.U8, s, s, 1, (np.clip(y, 0, 1) * 255 + .5).astype(np.uint8).tobytes())
            blobs.append(ctx.compress(img, sw)); s //= 2
            if s: cur = np.stack([np.asarray(Image.fromarray(cur[..., k].astype(np.float32)).resize((s, s), Image.BOX)) for k in range(4)], 2)
        out.append(blobs)
    return out

# ---------- meshes
VB, IB, META = [], [], {}
vcount = icount = 0
def f16(x): return np.asarray(x, np.float16)
def add(name, layer_, lods, cut=False):
    global vcount, icount
    r = 0; rec = []
    for P, N, T, UV, S, I in lods:
        J = np.asarray(I, np.int64).reshape(-1, 3); fn = np.cross(P[J[:, 1]] - P[J[:, 0]], P[J[:, 2]] - P[J[:, 0]]); good = float(((fn * np.asarray(N)[J[:, 0]]).sum(1) > -1e-9).mean())
        if not cut and name != 'chunk': assert good > .9, f'{name}: triangles face inwards ({good})'
        n = len(P); v = np.zeros(n, dtype=[('p', '<f4', 3), ('n', 'i1', 4), ('t', 'i1', 4), ('u', '<f2', 2)])
        v['p'] = P; v['n'][:, :3] = np.clip(np.round(np.asarray(N) * 127), -127, 127); v['n'][:, 3] = np.clip(np.asarray(S) * 127, 0, 127)
        v['t'][:, :3] = np.clip(np.round(np.asarray(T)[:, :3] * 127), -127, 127); v['t'][:, 3] = 127 * np.sign(np.asarray(T)[:, 3]); v['u'] = f16(UV)
        I = np.asarray(I, np.uint32).ravel(); VB.append(v.tobytes()); IB.append(I.tobytes())
        rec.append({'first': icount, 'count': len(I), 'base': vcount}); vcount += n; icount += len(I); r = max(r, float(np.linalg.norm(P, axis=1).max()))
    META[name] = {'layer': layer_, 'cut': cut, 'radius': round(r, 3), 'lods': rec}
    print(name, [x['count'] // 3 for x in rec])
def tangents(P, N, UV, I):
    I = np.asarray(I).reshape(-1, 3); a, b, c = (P[I[:, k]] for k in range(3)); ua, ub, uc = (UV[I[:, k]] for k in range(3))
    e1, e2, d1, d2 = b - a, c - a, ub - ua, uc - ua; r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(np.abs(r) < 1e-12, 1, 1 / np.where(r == 0, 1, r))[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r; bt = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r; T = np.zeros_like(P); B = np.zeros_like(P)
    for k in range(3): np.add.at(T, I[:, k], t); np.add.at(B, I[:, k], bt)
    T = T - N * (T * N).sum(1, keepdims=True); L = np.linalg.norm(T, axis=1, keepdims=True); T = np.where(L > 1e-9, T / np.maximum(L, 1e-9), [1, 0, 0])
    return np.concatenate([T, np.where((np.cross(N, T) * B).sum(1, keepdims=True) < 0, -1, 1)], 1)
def normals(P, I):
    I = np.asarray(I).reshape(-1, 3); f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]); N = np.zeros_like(P)
    for k in range(3): np.add.at(N, I[:, k], f)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
def scan_mesh(i, obj, ratios, scale=1.0, sway=0.0):
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=f'{A}/{i}/{i}.gltf'); o = bpy.data.objects[obj]; out = []
    import bmesh; bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); bm.to_mesh(o.data); bm.free()
    if o.data.attributes.get('custom_normal'): o.data.attributes.remove(o.data.attributes['custom_normal'])
    o.data.shade_smooth()
    for q in ratios:
        m = o.modifiers.new('d', 'DECIMATE'); m.ratio = q; me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); me.calc_loop_triangles(); me.calc_tangents()
        uv = me.uv_layers.active.data; V = {}; I = []; rows = []
        for t in me.loop_triangles:
            for l in t.loops:
                lp = me.loops[l]; u = uv[l].uv; key = (lp.vertex_index, round(u[0], 4), round(u[1], 4), round(lp.normal[0], 1), round(lp.normal[2], 1))
                if key not in V:
                    V[key] = len(rows); p = me.vertices[lp.vertex_index].co; n = lp.normal; tg = lp.tangent
                    rows.append((p[0] * scale, p[2] * scale, -p[1] * scale, n[0], n[2], -n[1], tg[0], tg[2], -tg[1], lp.bitangent_sign, u[0], 1 - u[1], p[2] * scale))
                I.append(V[key])
        a = np.array(rows, np.float32); o.to_mesh_clear(); o.modifiers.remove(m); a[:, 1] -= 0
        out.append((a[:, :3], a[:, 3:6], a[:, 6:10], a[:, 10:12], np.clip(a[:, 12] * sway, 0, 1), I))
    return out
def tube(seg, rows, H=80.0, r0=4.0):
    """Stand-in redwood trunk: flared root buttresses, fluted bark. Bark itself is the scan."""
    a = np.linspace(0, 2 * np.pi, seg + 1); v = np.linspace(0, 1, rows + 1) ** 1.6; aa, vv = np.meshgrid(a, v); h = vv * H
    r = r0 * (1 - .72 * vv) * (1 + .75 * np.exp(-h / 2.6) + .1 * np.exp(-h / 12)); r *= 1 + (.22 * np.exp(-h / 3.5) + .012) * np.sin(aa * 7 + np.sin(aa * 2) * 1.3) + .02 * np.sin(aa * 23 + h * .07) * (seg > 30)
    P = np.stack([np.cos(aa) * r, h - 1.5, np.sin(aa) * r], 2).reshape(-1, 3).astype(np.float32); UV = np.stack([aa / (2 * np.pi) * 7, h / 3.6], 2).reshape(-1, 2).astype(np.float32); I = []
    w = seg + 1
    for y in range(rows):
        for x in range(seg): i = y * w + x; I += [i, i + w, i + 1, i + 1, i + w, i + w + 1]
    N = normals(P, I); N = N.reshape(rows + 1, w, 3); m = N[:, 0] + N[:, -1]; m /= np.linalg.norm(m, axis=1, keepdims=True); N[:, 0] = N[:, -1] = m; N = N.reshape(-1, 3)
    assert (N[:, 0] * P[:, 0] + N[:, 2] * P[:, 2]).mean() > 0, 'trunk is inside out'
    return P, N, tangents(P, N, UV, I), UV, np.zeros(len(P)), I
def branch(n, sub, seg):
    """One 7 m bough: a stem plus drooping leaf cards photographed from the scanned saplings."""
    g = np.random.default_rng(3); Ps, UVs, Ns, Is, Ss = [], [], [], [], []; base = 0; L = 7.0
    rects = [(0.0, 0.0, .5, 1.0, 1.0), (.5, 0.0, 1.0, .5, .55), (.5, .5, 1.0, 1.0, .55)]
    stem = lambda t: np.array([L * t, .5 * t - 1.7 * t * t, .25 * math.sin(t * 5)])
    for k in range(n):
        t = .12 + .88 * (k + .5) / n; side = -1 if k % 2 else 1; q = rects[k % 3]; size = (4.4 - 2.0 * t) * (1.25 if n < 8 else 1); W = size * (.5 if q[4] == 1 else .9); H_ = size * (1 if q[4] == 1 else .9)
        yaw = side * (1.05 - .75 * t) + g.normal() * .15; d = np.array([math.cos(yaw), -.16 + g.normal() * .08, math.sin(yaw)]); d /= np.linalg.norm(d); roll = g.normal() * .55
        s = np.cross(d, [0, 1, 0]); s /= np.linalg.norm(s); u = np.cross(s, d); s = s * math.cos(roll) + u * math.sin(roll); nrm = np.cross(s, d); o = stem(t)
        for j in range(sub + 1):
            for i in (0, 1):
                f = j / sub; p = o + d * H_ * f + s * W * (i - .5) - np.array([0, 1, 0]) * H_ * .22 * f * f
                Ps.append(p); UVs.append((q[0] + (q[2] - q[0]) * i, q[3] - (q[3] - q[1]) * f)); nn = nrm * (1 if nrm[1] > 0 else -1) * .55 + np.array([0, .6, 0]) + (p - np.array([3, -1.5, 0])) * .1; Ns.append(nn / np.linalg.norm(nn)); Ss.append(min(1, .25 + .11 * np.linalg.norm(p)))
        for j in range(sub): b = base + j * 2; Is += [b, b + 1, b + 2, b + 2, b + 1, b + 3]
        base += 2 * (sub + 1)
    P = np.array(Ps, np.float32); N = np.array(Ns, np.float32); UV = np.array(UVs, np.float32)
    if seg:  # stem, sampled from the brown stem strip of the atlas
        rows = 5
        for j in range(rows + 1):
            c = stem(j / rows)
            for i in range(seg): a = 2 * math.pi * i / seg; dd = np.array([0, math.cos(a), math.sin(a)]); P = np.vstack([P, c + dd * .11 * (1.05 - j / rows)]); N = np.vstack([N, dd]); UV = np.vstack([UV, [.2445 + .002 * (i % 2), .86 - .1 * (j % 2)]]); Ss.append(.1 * j)
        for j in range(rows):
            for i in range(seg): a, b = base + j * seg + i, base + j * seg + (i + 1) % seg; Is += [a, a + seg, b, b, a + seg, b + seg]
    P = P.astype(np.float32); N = N.astype(np.float32); return P, N, tangents(P, N, UV.astype(np.float32), Is), UV, np.array(Ss), Is
def box(bev, hx=.5, hy=.5, hz=.5):
    P, N, UV, I = [], [], [], []
    for ax in range(3):
        for s in (-1, 1):
            u, v = (ax + 1) % 3, (ax + 2) % 3; b = len(P); g = [-1, -1 + bev, 1 - bev, 1] if bev else [-1, 1]; k = len(g)
            for a in g:
                for c in g:
                    p = np.zeros(3); p[ax] = s * (1 - (bev * .6 if bev and (abs(a) == 1 or abs(c) == 1) else 0)); p[u] = a; p[v] = c; n = np.zeros(3); n[ax] = s
                    if bev: n[u] = .7 * a * (abs(a) == 1); n[v] = .7 * c * (abs(c) == 1)
                    P.append(p); N.append(n / np.linalg.norm(n)); UV.append(((a + 1) * .25 + .13 * ax, (c + 1) * .25))
            for i in range(k - 1):
                for j in range(k - 1): q = b + i * k + j; f = [q, q + k, q + 1, q + 1, q + k, q + k + 1]; I += f if s > 0 else f[::-1]
    P = (np.array(P) * [hx, hy, hz]).astype(np.float32); N = np.array(N, np.float32); UV = np.array(UV, np.float32); return P, N, tangents(P, N, UV, I), UV, np.zeros(len(P)), I
def sword(k):
    """Stand-in blade for load only (the real one is stage 3)."""
    st = [(0, .02, .02), (.02, .028, .028), (.05, .018, .018), (.2, .016, .016), (.22, .12, .02), (.25, .12, .02), (.26, .03, .008), (.9, .026, .006), (1.0, .001, .001)]; P, UV, I = [], [], []
    for y, w, d in st:
        for i in range(k): a = 2 * math.pi * i / k; P.append((math.cos(a) * w, (y - .5) * 1.25, math.sin(a) * d)); UV.append((i / k, y))
    for r in range(len(st) - 1):
        for i in range(k): a, b = r * k + i, r * k + (i + 1) % k; I += [a, a + k, b, b, a + k, b + k]
    P = np.array(P, np.float32); N = normals(P, I); UV = np.array(UV, np.float32); return P, N, tangents(P, N, UV, I), UV, np.zeros(len(P)), I
def grid(n):
    g = np.linspace(0, 1, n + 1); x, z = np.meshgrid(g, g); P = np.stack([x, np.zeros_like(x), z], 2).reshape(-1, 3); I = []; w = n + 1
    for j in range(n):
        for i in range(n): a = j * w + i; I += [a, a + w, a + 1, a + 1, a + w, a + w + 1]
    b = len(P); edge = [i for i in range(w)] + [n * w + i for i in range(w)] + [i * w for i in range(w)] + [i * w + n for i in range(w)]; sk = P[edge].copy(); sk[:, 1] = -1  # skirts hide cracks between detail levels
    for e in range(4):
        for i in range(n): a, c = edge[e * w + i], edge[e * w + i + 1]; p, q = b + e * w + i, b + e * w + i + 1; I += [a, p, c, c, p, q] + [a, c, p, c, q, p]
    P = np.vstack([P, sk]).astype(np.float32); o = np.zeros_like(P); o[:, 1] = 1; return P, o, np.tile([1, 0, 0, 1.], (len(P), 1)), P[:, [0, 2]], np.zeros(len(P)), I

# ---------- ground: 256 x 256 m of canyon, half a metre per cell
def fbm(n, f0, oct_, seed):
    g = np.random.default_rng(seed); out = np.zeros((n, n)); amp = 1.
    for o in range(oct_):
        f = f0 * 2 ** o; k = f + 3; q = g.normal(size=(k, k)); c = np.linspace(0, f, n, endpoint=False) + 1; i = c.astype(int); t = c - i; t = t * t * (3 - 2 * t)
        r = q[i][:, :] * (1 - t)[:, None] + q[i + 1][:, :] * t[:, None]; out += amp * (r[:, i] * (1 - t) + r[:, i + 1] * t); amp *= .5
    return out
def ground():
    n = 512; x = (np.arange(n) + .5) / 2 - 128; X, Z = np.meshgrid(x, x); st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
    n1, n2 = fbm(n, 6, 5, 1), fbm(n, 40, 3, 2); xr = 11 * np.sin(Z * .028) + 4 * np.sin(Z * .07 + 1); d = np.abs(X - xr) + n1 * 1.5
    h = -1.6 + 3.4 * st(3.5, 11, d) + 1.3 * st(12, 50, d) + n1 * .7 * st(6, 20, d) + n2 * .1
    h += (24 + 3 * n1) * st(62, 74, np.abs(X - xr * .5) + 6 * n1) ** .8
    step = st(38, 45, Z + 3 * n1 - .06 * np.abs(X - xr)); h += step * (13 - np.clip(h - 6, 0, 13) * .8) + .012 * (Z + 128)
    return h.astype(np.float32)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    # argument WHAT: "textures" or "meshes"; independent, so they can run side by side
    if WHAT == 'textures':
        info = {}
        with ProcessPoolExecutor(4) as ex: tex = list(ex.map(encode, LAYERS))
        for k, w in ((0, 'color'), (1, 'surface')):
            mips = len(tex[0][k]); open(f'{OUT}/{w}.bin', 'wb').write(b''.join(tex[l][k][m] for m in range(mips) for l in range(len(LAYERS))))
            info[w] = {'size': R, 'layers': len(LAYERS), 'mips': mips, 'block': 6 if k == 0 else 5}
        json.dump({'layers': LAYERS, **info}, open(f'{OUT}/textures.json', 'w'), indent=1); print(info)
    else:
        add('trunk', 0, [tube(56, 38), tube(28, 26), tube(10, 8)]); add('branch', 4, [branch(16, 3, 4), branch(9, 2, 3), branch(4, 1, 0)], True)
        add('fern', 5, scan_mesh('fern_02', 'fern_02_b', (.09, .038, .018), 1.5, .55), True); add('boulder', 6, scan_mesh('boulder_01', 'boulder_01', (.011, .0045, .002)))
        add('block', 3, [box(.12), box(0), box(0)]); add('sword', -1, [sword(8), sword(5), sword(4)]); add('chunk', 1, [grid(32), grid(16), grid(8)])
        open(f'{OUT}/mesh.bin', 'wb').write(b''.join(VB) + b''.join(IB)); h = ground(); q = np.clip((h + 16) / 128 * 65535, 0, 65535).astype('<u2'); open(f'{OUT}/ground.bin', 'wb').write(q.tobytes())
        json.dump({'vertexBytes': vcount * 24, 'indexBytes': icount * 4, 'meshes': META, 'ground': {'n': 512, 'cell': .5, 'min': -16, 'range': 128}}, open(f'{OUT}/meshes.json', 'w'), indent=1)
        Image.fromarray((np.clip((h + 4) / 50, 0, 1) * 255).astype(np.uint8)).save(f'{C}/ground.png'); print('ground', h.min(), h.max())
