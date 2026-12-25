"""Make every model of the canyon, one cached file each: python -I tools/parts.py <work dir> <name> ...   (names below; independent, so they can run side by side)
<work dir> holds assets/ (Poly Haven scans), cut/ (leaf pictures), tsgout/ (shapes made from the user's pictures). Writes parts/<name>.npz with four arrays per detail level."""
import sys, os, math; import numpy as np
W = os.path.abspath(sys.argv[1]); A = W + '/assets'; os.makedirs(W + '/parts', exist_ok=True)
def norm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def normals(P, I):
    I = np.asarray(I).reshape(-1, 3); f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]); N = np.zeros_like(P, dtype=np.float64)
    for k in range(3): np.add.at(N, I[:, k], f)
    return norm(N).astype(np.float32)
def tangents(P, N, UV, I):
    I = np.asarray(I).reshape(-1, 3); a, b, c = (P[I[:, k]] for k in range(3)); ua, ub, uc = (UV[I[:, k]] for k in range(3)); e1, e2, d1, d2 = b - a, c - a, ub - ua, uc - ua
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(np.abs(r) < 1e-12, 0, 1 / np.where(r == 0, 1, r))[:, None]; t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r; bt = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r; T = np.zeros_like(P); B = np.zeros_like(P)
    for k in range(3): np.add.at(T, I[:, k], t); np.add.at(B, I[:, k], bt)
    T = T - N * (T * N).sum(1, keepdims=True); L = np.linalg.norm(T, axis=1, keepdims=True); T = np.where(L > 1e-9, T / np.maximum(L, 1e-9), [1, 0, 0]); return np.concatenate([T, np.where((np.cross(N, T) * B).sum(1, keepdims=True) < 0, -1, 1)], 1).astype(np.float32)
def shade(P, N, tree_src, rays=40, reach=None, floor=None):
    """Open sky seen from each corner (0..1), against the model itself."""
    import bpy; from mathutils.bvhtree import BVHTree; from mathutils import Vector
    V, F = tree_src; t = BVHTree.FromPolygons(V.tolist(), F.tolist()); g = np.random.default_rng(4); reach = reach or float(np.linalg.norm(V.max(0) - V.min(0))) * .35; out = np.zeros(len(P)); e = reach * .004
    k = np.arange(rays) + .5; ph = k * 2.399963; ct = np.sqrt(1 - k / rays); sn = np.sqrt(k / rays); H = np.stack([np.cos(ph) * sn, np.sin(ph) * sn, ct], 1)
    for i, (p, n) in enumerate(zip(P, N)):
        a = np.array([0, 0, 1.]) if abs(n[2]) < .9 else np.array([1., 0, 0]); x = np.cross(a, n); x /= np.linalg.norm(x) + 1e-9; y = np.cross(n, x); D = H[:, :1] * x + H[:, 1:2] * y + H[:, 2:] * n; o = Vector(p + n * e); s = 0.
        for d in D.tolist():
            h = t.ray_cast(o, Vector(d), reach)[3]; s += 1. if h is None else min(1., h / reach) ** .7 * .8
        out[i] = s / rays
    return out
def save(name, lods, **meta):
    d = {}
    for i, (P, N, T, UV, S, AO, I) in enumerate(lods):
        J = np.asarray(I, np.int64).reshape(-1, 3); d.update({f'P{i}': np.asarray(P, np.float32), f'N{i}': np.asarray(N, np.float32), f'T{i}': np.asarray(T, np.float32), f'U{i}': np.asarray(UV, np.float32), f'S{i}': np.broadcast_to(np.asarray(S, np.float32), len(P)), f'A{i}': np.broadcast_to(np.asarray(AO, np.float32), len(P)), f'I{i}': J.astype(np.uint32).ravel()})
        if not meta.get('cut') and not meta.get('open'): fn = np.cross(P[J[:, 1]] - P[J[:, 0]], P[J[:, 2]] - P[J[:, 0]]); good = ((fn * np.asarray(N)[J[:, 0]]).sum(1) > -1e-9).mean(); assert good > (.88 if i == 0 else .7), f'{name}: triangles face inwards ({good})'
    np.savez(f'{W}/parts/{name}.npz', n=len(lods), **d); print(name, [len(l[6]) // 3 if np.ndim(l[6]) == 1 else len(l[6]) for l in lods], 'size', np.round(lods[0][0].min(0), 2), np.round(lods[0][0].max(0), 2), flush=True)
def smooth_out(lods):
    """Drop repeated corners (same place, picture position and direction)."""
    return lods
# ---------- scans
def scan(asset, objs, ratios, scale=1., sway=0., ao=True, warp=None, centre=True, tint=None):
    import bpy, bmesh
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=f'{A}/{asset}/{asset}.gltf'); out = []
    for q in ratios:
        parts = []
        for name, loc, yaw, s in objs:
            o = bpy.data.objects[name]; c = o.copy(); c.data = o.data.copy(); bpy.context.scene.collection.objects.link(c); bm = bmesh.new(); bm.from_mesh(c.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); bm.to_mesh(c.data); bm.free()
            if c.data.attributes.get('custom_normal'): c.data.attributes.remove(c.data.attributes['custom_normal'])
            c.data.shade_smooth(); m = c.modifiers.new('d', 'DECIMATE'); m.ratio = min(1., q); e = c.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = e.to_mesh(); me.calc_loop_triangles(); nl = len(me.loops)
            v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); li = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', li); uv = np.empty(nl * 2, np.float32); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); nr = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get('vector', nr); nr = nr.reshape(-1, 3); tr = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('loops', tr)
            key = np.concatenate([li[:, None].astype(np.float64), np.round(uv, 4), np.round(nr, 1)], 1); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1); P = v[li[first]]; Nn = nr[first]; U = uv[first]; I = inv[tr]; e.to_mesh_clear()
            P = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1); Nn = np.stack([Nn[:, 0], Nn[:, 2], -Nn[:, 1]], 1); cy, sy = math.cos(yaw), math.sin(yaw); R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); parts.append((P @ R.T * s + np.array(loc), Nn @ R.T, np.stack([U[:, 0], 1 - U[:, 1]], 1), I)); bpy.data.objects.remove(c)
        b = 0; I = []
        for p in parts: I.append(p[3] + b); b += len(p[0])
        P = np.concatenate([p[0] for p in parts]).astype(np.float32) * scale; N = np.concatenate([p[1] for p in parts]).astype(np.float32); U = np.concatenate([p[2] for p in parts]).astype(np.float32); I = np.concatenate(I)
        if centre is True and not out: off = np.array([(P[:, 0].min() + P[:, 0].max()) / 2, 0 if sway else (P[:, 1].min() + P[:, 1].max()) / 2, (P[:, 2].min() + P[:, 2].max()) / 2], np.float32)
        if centre is True: P = P - off
        if warp: P = warp(P).astype(np.float32); N = normals_split(P, I)
        out.append([P, N, tangents(P, N, U, I), U, np.clip(np.maximum(P[:, 1], 0) * sway, 0, 1) if sway else 0., 1., I])
    if ao:
        src = (out[min(1, len(out) - 1)][0], np.asarray(out[min(1, len(out) - 1)][6]).reshape(-1, 3))
        for l in out: l[5] = shade(l[0], l[1], src, 24)
    return out
def normals_split(P, I):  # smooth across picture seams
    _, inv = np.unique(np.round(P, 4), axis=0, return_inverse=True); inv = inv.reshape(-1); J = np.asarray(I).reshape(-1, 3); f = np.cross(P[J[:, 1]] - P[J[:, 0]], P[J[:, 2]] - P[J[:, 0]]); N = np.zeros((inv.max() + 1, 3))
    for k in range(3): np.add.at(N, inv[J[:, k]], f)
    return norm(N)[inv].astype(np.float32)
# ---------- shapes from the user's pictures
def shape(name, turn=0.):
    z = np.load(f'{W}/tsgout/{name}.mesh.npz'); P = z['v'].astype(np.float64); F = z['f']; import trimesh; m = trimesh.Trimesh(P, F, process=True); parts = m.split(only_watertight=False); m = max(parts, key=lambda q: len(q.faces)) if len(parts) > 1 and name not in ('hourglass', 'gourd', 'staff', 'bow') else m
    P, F = np.asarray(m.vertices), np.asarray(m.faces); fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); vol = (P[F[:, 0]] * fn).sum() / 6; F = F if vol > 0 else F[:, ::-1]; c, s = math.cos(turn), math.sin(turn); return P @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T, F
def simplify(P, F, n):
    import fast_simplification as fs
    if n >= len(F): return P, F
    p, f = fs.simplify(P.astype(np.float32), F.astype(np.int32), target_count=int(n), agg=5); return p.astype(np.float64), f
def borrow(p, P, N):  # direction of the finest surface nearest to each corner
    from scipy.spatial import cKDTree; d, i = cKDTree(P).query(p, k=6); return norm((N[i] * (1 / (d + 1e-4))[..., None]).sum(1))
def trunk(name, turn=0., grow=24.):
    """The base of the redwood comes from picture 4; above it the same outline is carried up and narrows."""
    P, F = shape(name, turn); y0, y1 = P[:, 1].min(), P[:, 1].max(); yc = y1 - (y1 - y0) * .10; import trimesh; m = trimesh.Trimesh(P, F, process=False)
    sec = m.section(plane_origin=[0, yc, 0], plane_normal=[0, 1, 0]); loops = max(sec.discrete, key=lambda q: np.ptp(q[:, 0])); c = np.array([(loops[:, 0].min() + loops[:, 0].max()) / 2, 0, (loops[:, 2].min() + loops[:, 2].max()) / 2]); r0 = np.hypot(loops[:, 0] - c[0], loops[:, 2] - c[2]).mean()
    P = (P - c - [0, y0, 0]) / r0 - [0, .95, 0]; y0 += .95 * r0; rho = np.hypot(P[:, 0], P[:, 2]); t = np.clip((rho - 1.35) / 1.35, 0, 1); t = t * (0 if name == 'bridge' else 1) + (t * ((P[:, 0] > -1.) | (np.abs(P[:, 2]) > 1.9)) if name == 'bridge' else 0); P[:, 1] = np.where(P[:, 1] > 0, P[:, 1] * (1 - .92 * t * t * (3 - 2 * t)), P[:, 1]); P[:, 1] -= 0 if name == 'bridge' else .55 * np.clip((rho - 1.8) / 1.5, 0, 1) ** 2;  # the lumpy root ends lie under the ground and dive into it
    N = normals(P, F); yc = (yc - y0) / r0; ang = np.linspace(0, 2 * np.pi, 257); L = (loops - c) / r0; la, lr = np.arctan2(L[:, 2], L[:, 0]), np.hypot(L[:, 0], L[:, 2]); o = np.argsort(la); prof = np.interp((ang + np.pi) % (2 * np.pi) - np.pi, np.concatenate([la[o] - 2 * np.pi, la[o], la[o] + 2 * np.pi]), np.tile(lr[o], 3))
    print(name, 'height of base', round(yc, 2), 'widest', round(np.hypot(P[:, 0], P[:, 2]).max(), 2), 'profile', prof.min().round(2), prof.max().round(2)); lods = []; sub = simplify(P, F, 9000); keep = P[:, 1] < yc + .02
    for tri, seg, rows in ((17000, 64, 26), (5000, 28, 12), (1250, 12, 7)):
        p, f = simplify(P, F, tri); inside = (p[f][..., 1] < yc + .03).all(1); low = min(p[f][~inside][..., 1].min(), yc) if (~inside).any() else yc; f = f[inside]; used, inv = np.unique(f, return_inverse=True); p = p[used]; f = inv.reshape(-1, 3); n = borrow(p, P, N)
        a = np.arctan2(p[:, 2], p[:, 0]); r = np.hypot(p[:, 0], p[:, 2]); v = -(p[:, 1] - .8 * np.maximum(r - 1, 0)) ; # cut triangles that cross the back seam so the bark does not smear
        ta = a[f]; cross = (ta.max(1) - ta.min(1)) > np.pi; base = len(p); fi = f.copy(); extra = {}; add = []
        for t in np.where(cross)[0]:
            for k in range(3):
                if a[f[t, k]] < 0:
                    if f[t, k] not in extra: extra[f[t, k]] = base + len(add); add.append(f[t, k])
                    fi[t, k] = extra[f[t, k]]
        add = np.array(add, int); p = np.concatenate([p, p[add]]); n = np.concatenate([n, n[add]]); a = np.concatenate([a, a[add] + 2 * np.pi]); v = np.concatenate([v, v[add]]); uv = np.stack([a / (2 * np.pi) * 7, v / 2.5], 1)
        t = np.linspace(0, 1, rows + 1) ** 1.35; h = yc + (grow - yc) * t; h[0] = low - .06  # reaches down inside the base as far as its lowest missing triangle, so no gap can open
        an = np.linspace(-np.pi, np.pi, seg + 1); pr = np.interp((an + np.pi) % (2 * np.pi) , (ang + 0) , np.interp((ang - np.pi), np.concatenate([la[o] - 2 * np.pi, la[o], la[o] + 2 * np.pi]), np.tile(lr[o], 3)))
        rr = (1 + (pr[None] - 1) * np.exp(-3 * t)[:, None]) * (1 - .66 * t)[:, None] * (1 + .012 * np.sin(an * 9 + h[:, None] * .4)); q = np.stack([np.cos(an) * rr, np.broadcast_to(h[:, None], rr.shape), np.sin(an) * rr], 2).reshape(-1, 3); w = seg + 1; g = np.arange(rows)[:, None] * w + np.arange(seg); fc = np.stack([g, g + w, g + 1, g + 1, g + w, g + w + 1], -1).reshape(-1, 3); qn = normals(q, fc).reshape(rows + 1, w, 3); e = norm(qn[:, 0] + qn[:, -1]); qn[:, 0] = qn[:, -1] = e; qn = qn.reshape(-1, 3); quv = np.stack([np.broadcast_to(an / (2 * np.pi) * 7, rr.shape), np.broadcast_to(-h[:, None] / 2.5, rr.shape)], 2).reshape(-1, 2)
        ao = np.concatenate([shade(p.astype(np.float64), n, sub, 32, 4.), np.ones(len(q))]); PP = np.concatenate([p, q]).astype(np.float32); NN = np.concatenate([n, qn]).astype(np.float32); UU = np.concatenate([uv, quv]).astype(np.float32); II = np.concatenate([fi, fc + len(p)]); lods.append((PP, NN, tangents(PP, NN, UU, II), UU, 0., ao, II))
    save(name, lods)
# ---------- things put together from pictures of real leaves
class Build:
    def __init__(s): s.P, s.N, s.U, s.S, s.A, s.I, s.n = [], [], [], [], [], [], 0
    def put(s, P, N, U, S, A, I): k = len(P); s.P.append(np.asarray(P, float)); s.N.append(np.asarray(N, float)); s.U.append(np.asarray(U, float)); s.S.append(np.broadcast_to(np.asarray(S, float), k)); s.A.append(np.broadcast_to(np.asarray(A, float), k)); s.I.append(np.asarray(I).reshape(-1, 3) + s.n); s.n += k
    def out(s): P, N, U = (np.concatenate(x).astype(np.float32) for x in (s.P, s.N, s.U)); I = np.concatenate(s.I); N = norm(N); return P, N, tangents(P, N, U, I), U, np.concatenate(s.S), np.concatenate(s.A), I
    def card(s, o, d, side, W, H, rect, sub, bend=0., puff=None, sway=(.2, .9), ao=(.7, 1.), curl=0.):
        """A bent strip that carries one leaf picture; its stem end is at o and it runs along d. rect: u0, v at the stem, u1, v at the tip."""
        d = np.asarray(d, float); d /= np.linalg.norm(d); side = np.asarray(side, float); side -= d * (side @ d); side /= np.linalg.norm(side); nr = np.cross(side, d); nr = nr if nr[1] >= 0 else -nr; m = 3 if curl else 2
        t = np.linspace(0, 1, sub + 1); u = np.linspace(-.5, .5, m); T, X = np.meshgrid(t, u, indexing='ij'); P = o + d * (T * H)[..., None] + side * (X * W)[..., None] - np.array([0, 1., 0]) * (bend * H * T * T)[..., None] - nr * (curl * W * np.abs(X) * 2)[..., None]
        N = np.broadcast_to(nr, P.shape) * .6 + np.array([0, .45, 0]); N = N + (P - puff) * .16 if puff is not None else N; U = np.stack([rect[0] + (rect[2] - rect[0]) * (X + .5), rect[1] + (rect[3] - rect[1]) * T], 2); g = np.arange(sub)[:, None] * m + np.arange(m - 1); I = np.stack([g, g + 1, g + m, g + m, g + 1, g + m + 1], -1).reshape(-1, 3)
        s.put(P.reshape(-1, 3), N.reshape(-1, 3), U.reshape(-1, 2), (sway[0] + (sway[1] - sway[0]) * T).ravel(), (ao[0] + (ao[1] - ao[0]) * T).ravel(), I)
    def tube(s, C, r, seg, uv=(1., .5), sway=0., ao=1.):
        C = np.asarray(C, float); r = np.broadcast_to(np.asarray(r, float), len(C)); D = norm(np.gradient(C, axis=0)); a = np.linspace(0, 2 * np.pi, seg + 1); ref = np.array([0, 1., 0]) if abs(D[0][1]) < .8 else np.array([1., 0, 0]); X = norm(np.cross(ref, D)); Y = np.cross(D, X); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        N = X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None]; P = C[:, None] + N * r[:, None, None]; U = np.stack([np.broadcast_to(a / (2 * np.pi) * uv[0], P.shape[:2]), np.broadcast_to(L[:, None] * uv[1], P.shape[:2])], 2); w = seg + 1; g = np.arange(len(C) - 1)[:, None] * w + np.arange(seg); I = np.stack([g, g + 1, g + w, g + w, g + 1, g + w + 1], -1).reshape(-1, 3); s.put(P.reshape(-1, 3), N.reshape(-1, 3), U.reshape(-1, 2), np.repeat(np.broadcast_to(sway, len(C)), w), ao, I)
CELL = [(0., .5, .5, 0.), (0., 1., .5, .5), (.5, 1., 1., .5)]; TREE = (.5, .5, 1., 0.); UP = np.array([0, 1., 0])
def limb_line(L, n, seed=2): t = np.linspace(0, 1, n); return np.stack([L * t, .10 * L * t - .20 * L * t * t + .02 * L * np.sin(t * 7 + seed), .05 * L * np.sin(t * 5 + seed)], 1)
def bough():
    """One 8 m limb's worth of foliage: many small sprays in flat, overlapping layers, as redwoods carry them."""
    lods = []; L = 8.
    for n, sub, k in ((66, 1, 1.), (36, 1, 1.42), (15, 1, 2.3)):
        g = np.random.default_rng(3); b = Build(); C = lambda t: np.array([L * t, .10 * L * t - .20 * L * t * t + .02 * L * math.sin(t * 7 + 2), .05 * L * math.sin(t * 5 + 2)])
        for i in range(n):  # sprays grow from side twigs, in clumps with air between them
            t = .20 + .80 * ((i * .618034) % 1); sd = -1 if i % 2 else 1; out = (1.9 - 1.3 * t) * ((i * .7548) % 1); yaw = sd * (1.15 - .8 * t) + g.normal() * .35; d = np.array([math.cos(yaw), .10 + g.normal() * .20 - .12 * t, math.sin(yaw)]); a = norm(np.cross(d, UP)); up = np.cross(a, d); roll = g.normal() * .5; H = (1.75 - .45 * t) * k * (.8 + .4 * g.random()); clump = .20 * math.sin(t * 19) + .10; o = C(t) + np.array([math.cos(yaw), 0, math.sin(yaw)]) * out + UP * (clump * (1 + out) + g.normal() * .10 - .10 * out); r = CELL[i % 3]; r = r if g.random() < .5 else (r[2], r[1], r[0], r[3]); low = np.clip(.62 + (o[1] - C(t)[1]) * .55 + .15 * out, .34, 1)
            b.card(o, d, a * math.cos(roll) + up * math.sin(roll), H * .98, H, r, sub, .22, np.array([4.2, -1.1, 0]), (.2 + .4 * t, .45 + .5 * t), (low * .75, low))
        lods.append(b.out())
    save('bough', lods, cut=True); lods = []
    for n, seg in ((9, 6), (6, 4), (4, 3)): b = Build(); c = limb_line(L * .93, n); b.tube(c, np.linspace(.17, .022, n), seg, (1., .6), np.linspace(0, .55, n), .75); lods.append(b.out())
    save('limb', lods, open=True)
def fir():
    """A young fir, 8 m: a real one photographed branch by branch from above, set back on its stem in whorls."""
    lods = []; H = 8.
    for rows, per, sub in ((17, 7, 1), (11, 6, 1), (0, 0, 1)):
        g = np.random.default_rng(8); b = Build()
        if rows:
            b.tube([[0, y, 0] for y in np.linspace(-.3, H * .97, 5)], np.linspace(.10, .012, 5), 5 if rows > 12 else 3, (.012, .004), 0., .5); b.U[-1] = b.U[-1] * [1, .2] + [.243, .44]
            for j in range(rows):
                t = (j + .3) / rows; y = H * (.07 + .90 * t ** 1.05); R = (1.75 * (1 - t) ** .85 + .22) * (1.13 if rows < 12 else 1)
                for i in range(max(3, round(per * (1 - .4 * t)))): a = j * 2.1 + i * 2 * math.pi / max(3, round(per * (1 - .4 * t))) + g.normal() * .2; d = np.array([math.cos(a), .16 + .5 * t - .22 * (1 - t), math.sin(a)]); s = norm(np.cross(d, UP)); ro = (-1) ** i * (.35 + .5 * g.random()); s = s * math.cos(ro) + np.cross(s, norm(d)) * math.sin(ro); h = R * (.8 + .4 * g.random()); b.card(np.array([0, y, 0]), d, s, h * .92, h, CELL[(i + j) % 3], sub + (rows > 12), .22 * (1 - t), np.array([0, y - 1.3, 0]), (.05, .2 + .4 * t), (.28, 1.))
            for a in (.4, 1.45, 2.5): b.card(np.array([0, -.05, 0]), UP, np.array([math.cos(a), 0, math.sin(a)]), 6.2, H * 1.02, (.5, .495, 1., .005), 1, 0, np.array([0, 1., 0]), (0., .5), (.45, .9))
        else:
            for a in (0, 1.05, 2.1): b.card(np.array([0, -.05, 0]), UP, np.array([math.cos(a), 0, math.sin(a)]), 6.8, H * 1.02, (.5, .495, 1., .005), 1, 0, np.array([0, 1., 0]), (0., .5), (.5, 1.))
        lods.append(b.out())
    save('fir', lods, cut=True)
FROND = [(.080, .955, .240, .105), (.305, .765, .462, .020), (.705, .900, .845, .105)]  # three fronds photographed on the fern scan's own picture
def fern():
    """A sword fern: a ring of arching fronds, each one the scan's own picture on a bent strip."""
    lods = []
    for n, sub, curl, wide in ((19, 6, .10, 1.35), (13, 3, 0., 1.5), (8, 2, 0., 2.0)):
        g = np.random.default_rng(6); b = Build()
        for i in range(n):
            t = (i + .5) / n; a = i * 2.39996 + g.normal() * .15; e = math.radians(48 + 34 * t + g.normal() * 6); H = (1.10 - .22 * t) * g.uniform(.85, 1.12); u = FROND[i % 3]; r = .05 * (1 - t); b.card(np.array([math.cos(a) * r, -.02, math.sin(a) * r]), np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)]), np.array([-math.sin(a), g.normal() * .15, math.cos(a)]), H * .19 * wide, H, u, sub, .34 + .20 * t, None, (0., .8), (.30, 1.), curl)
        lods.append(b.out())
    save('fern', lods, cut=True)
def arching(P):  # a dead trunk bent into a root: leaves the tree high, comes down, dives into the soil and gets thinner
    h = np.abs(P[:, 0]).max(); q = (1 - P[:, 0] / h) / 2; k = 1.25 - .80 * q ** 1.2; return np.stack([P[:, 0], P[:, 1] * k + h * (.30 - .52 * q ** 2.1), P[:, 2] * k + h * .07 * np.sin(q * 6)], 1)
TUFTS = [(.205, .885, .475, .752), (.585, .868, .775, .760), (.030, .985, .195, .872), (.255, .985, .485, .885), (.580, .985, .775, .885)]  # the tufts photographed on the grass scan's own picture: u0, v at the root, u1, v at the tip
def grass():
    lods = []
    for n, k, blades in ((11, 1., 5), (9, 1.12, 0), (4, 1.75, 0)):
        g = np.random.default_rng(5); b = Build()
        for i in range(n):
            r = .56 * math.sqrt((i + .5) / n); a = i * 2.39996 + g.random(); o = np.array([math.cos(a) * r, -.03, math.sin(a) * r]); u = TUFTS[i % 5]; H = .27 * k * (.8 + .5 * g.random()); W_ = H * (u[2] - u[0]) / (u[1] - u[3]) * .95
            for t in ((0, 1.57) if k < 1.5 else (g.random() * 3,)): e = a * 3 + t; b.card(o, np.array([g.normal() * .12, 1, g.normal() * .12]), np.array([math.cos(e), 0, math.sin(e)]), W_, H, u, 1, 0, None, (0., .9), (.42, 1.)); b.N[-1][:] = [0, 1., 0]
        out = list(b.out())
        if blades: x = scan('grass_medium_01', [(f'grass_medium_01_{q}_LOD0', (math.cos(i * 2.4 + 1) * .1 * (i + 1), 0, math.sin(i * 2.4 + 1) * .1 * (i + 1)), i * 1.3, 1.5) for i, q in enumerate(('tall_a', 'tall_b', 'tall_c', 'tiny_a', 'tall_b')[:blades])], (.20,), 1., 1.1, False, centre=False)[0]; x[1] = norm(x[1] * .4 + [0, .8, 0]); m = len(out[0]); out = [np.concatenate([out[0], x[0]]), np.concatenate([out[1], x[1]]), np.concatenate([out[2], tangents(x[0], x[1].astype(np.float32), x[3], x[6])]), np.concatenate([out[3], x[3]]), np.concatenate([out[4], np.broadcast_to(x[4], len(x[0]))]), np.concatenate([out[5], np.clip(.45 + 1.5 * x[0][:, 1], .4, 1)]), np.concatenate([out[6], np.asarray(x[6]).reshape(-1, 3) + m])]
        lods.append(out)
    save('grass', lods, cut=True)
def clump(name, asset, objs, n, area, ratios, scale, sway, seed, keep=(1., 1., 1.)):
    g = np.random.default_rng(seed); put = []
    for i in range(n): r = area * math.sqrt((i + .5) / n); a = i * 2.39996 + g.random(); put.append((objs[i % len(objs)], (math.cos(a) * r, 0, math.sin(a) * r), g.random() * 6.28, scale * (.75 + .5 * g.random())))
    out = []
    for q, k in zip(ratios, keep): m = max(2, round(n * k)); out += scan(asset, [(o, l, y, s * (1 + .5 * (1 - k))) for o, l, y, s in put[:m]], (q,), 1., sway, False, centre=False)
    for l in out: h = l[0][:, 1]; l[5] = np.clip(.45 + .55 * h / max(1e-3, np.percentile(h, 80)), .4, 1); l[1] = norm(l[1] * .5 + [0, .8, 0]).astype(np.float32); l[2] = tangents(l[0], l[1], l[3], l[6])
    save(name, out, cut=True)
def leafcards(name, n, sizes, rect_grid, box, seed, hang, sway):
    """Ivy lying on bark or lichen hanging from limbs."""
    lods = []
    for m, k in ((n, 1.), (max(2, n // 2), 1.3), (max(1, n // 4), 1.8)):
        g = np.random.default_rng(seed); b = Build()
        for i in range(m):
            W_, H_ = sizes[0] * k * (.8 + .4 * g.random()), sizes[1] * (.75 + .5 * g.random()) * (1 + .4 * (k - 1)); c = i % (rect_grid[0] * rect_grid[1]); cx, cy = c % rect_grid[0], c // rect_grid[0]; u0, u1 = cx / rect_grid[0], (cx + 1) / rect_grid[0]; v0, v1 = cy / rect_grid[1], (cy + 1) / rect_grid[1]
            p = np.array([(g.random() - .5) * box[0], -g.random() * box[1], (g.random() - .5) * box[2]])
            if hang: a = g.random() * 6.28; b.card(p, np.array([.05, -1, .03]), np.array([math.cos(a), 0, math.sin(a)]), W_, H_, (u0, v0, u1, v1), 2, 0, None, (0., sway), (.8, 1.))
            else: tl = g.normal() * .35; b.card(p + [0, H_ * .5, 0], np.array([math.sin(tl) * .5, -1, .02]), np.array([1., math.sin(tl) * .5, 0]), W_, H_, (u0, v0, u1, v1), 1, 0, None, (.02, sway), (.75, 1.)); b.N[-1][:] = [0, .25, 1.]
        lods.append(b.out())
    save(name, lods, cut=True)
def box_uv(P, F, size):  # each triangle takes the picture from the side it faces
    fn = np.abs(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])); ax = fn.argmax(1); key = F * 3 + ax[:, None]; q, inv = np.unique(key.ravel(), return_inverse=True); vi, a = q // 3, q % 3; p = P[vi]; uv = np.where((a == 0)[:, None], p[:, [2, 1]], np.where((a == 1)[:, None], p[:, [0, 2]], p[:, [0, 1]])) / size; uv[:, 1] *= -1; return vi, uv, inv.reshape(-1, 3)
def stone(name, src, height, tris, uvsize, clip=None, turn=0.):
    P, F = shape(src, turn); lo, hi = P.min(0), P.max(0); P = (P - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) * (height / (hi[1] - lo[1]))
    if clip:
        import trimesh; m = trimesh.Trimesh(P, F, process=False)
        m.merge_vertices(); m = max(m.split(only_watertight=False), key=lambda q: len(q.faces)); trimesh.repair.fill_holes(m)
        for o, n in clip: m = m.slice_plane(o, n, cap=m.is_watertight, engine='earcut')
        P, F = np.asarray(m.vertices), np.asarray(m.faces); P = P - [(P[:, 0].min() + P[:, 0].max()) / 2, P[:, 1].min(), (P[:, 2].min() + P[:, 2].max()) / 2]; P = P * (height / P[:, 1].max())
    N = normals(P, F); sub = simplify(P, F, 6000); lods = []
    for t in tris: p, f = simplify(P, F, t); n = norm(borrow(p, P, N) + normals(p, f) * .5); vi, uv, i = box_uv(p, f, uvsize); ao = shade(p, n, sub, 40, height * .5); q = p[vi].astype(np.float32); m = n[vi].astype(np.float32); uv = uv.astype(np.float32); lods.append((q, m, tangents(q, m, uv, i), uv, 0., ao[vi], i))
    save(name, lods)
def sheet():  # falling water, 1 x 1: leaves the lip, drops, spreads a little
    lods = []
    for nx, ny in ((14, 26), (8, 14), (4, 8)):
        b = Build()
        for k in range(3): t = np.linspace(0, 1, ny + 1); x = np.linspace(-.5, .5, nx + 1); T, X = np.meshgrid(t, x, indexing='ij'); w = (.62 + .55 * T ** .7) * (1 - .10 * k); P = np.stack([X * w, 1 - T ** (1.25 - .1 * k), .035 + .05 * k + .17 * np.sqrt(T) + .05 * np.cos(X * 9 + k * 2) * (.3 + T)], 2); N = np.stack([X * .5, T * 0 + .2, T * 0 + 1], 2); g = np.arange(ny)[:, None] * (nx + 1) + np.arange(nx); b.put(P.reshape(-1, 3), N.reshape(-1, 3), np.stack([X + .5 + k, T], 2).reshape(-1, 2), 0., 1., np.stack([g, g + nx + 1, g + 1, g + 1, g + nx + 1, g + nx + 2], -1))
        lods.append(b.out())
    save('fall', lods, cut=True)
def grid():
    lods = []
    for n in (64, 32, 8):
        g = np.linspace(0, 1, n + 1); x, z = np.meshgrid(g, g); P = np.stack([x, np.zeros_like(x), z], 2).reshape(-1, 3); w = n + 1; a = np.arange(n)[:, None] * w + np.arange(n); I = [np.stack([a, a + w, a + 1, a + 1, a + w, a + w + 1], -1).reshape(-1, 3)]; r = np.arange(w); edge = np.concatenate([r, n * w + r, r * w, r * w + n]); sk = P[edge].copy(); sk[:, 1] = -1; b = len(P)
        for e in range(4): i = np.arange(n); A_, B_ = edge[e * w + i], edge[e * w + i + 1]; p, q = b + e * w + i, b + e * w + i + 1; I += [np.stack(t, 1) for t in ((A_, p, B_), (B_, p, q), (A_, B_, p), (B_, q, p))]
        P = np.vstack([P, sk]).astype(np.float32); lods.append((P, np.tile([0, 1., 0], (len(P), 1)), np.tile([1., 0, 0, 1], (len(P), 1)), P[:, [0, 2]], 0., 1., np.concatenate(I)))
    save('chunk', lods, open=True)
def block():  # a cut stone from the ruins: only for the speed test's 1,200 loose blocks
    lods = []
    for bev in (.14, 0, 0):
        b = Build(); g = [-.5, -.5 + bev * .5, .5 - bev * .5, .5] if bev else [-.5, .5]; k = len(g)
        for ax in range(3):
            for s in (-1, 1):
                u, v = (ax + 1) % 3, (ax + 2) % 3; P = np.zeros((k * k, 3)); N = np.zeros((k * k, 3)); A_, C_ = (q.ravel() for q in np.meshgrid(g, g, indexing='ij')); e = (np.abs(A_) == .5) | (np.abs(C_) == .5); P[:, ax] = s * (.5 - (bev * .3 if bev else 0) * e); P[:, u] = A_; P[:, v] = C_; N[:, ax] = s
                if bev: N[:, u] = 1.4 * A_ * (np.abs(A_) == .5); N[:, v] = 1.4 * C_ * (np.abs(C_) == .5)
                q = np.arange(k - 1)[:, None] * k + np.arange(k - 1); I = np.stack([q, q + k, q + 1, q + 1, q + k, q + k + 1], -1).reshape(-1, 3); b.put(P, N, np.stack([A_ * .5 + .3 * ax, C_ * .5], 1), 0., 1. - .35 * e * bool(bev), I if s > 0 else I[:, ::-1])
        lods.append(b.out())
    save('block', lods)
R1 = 'rock_moss_set_01_rock0'
PARTS = dict(trunk=lambda: trunk('trunk'), bridge=lambda: trunk('bridge'), bough=bough, fir=fir, sheet=sheet, grid=grid,
  cliffA=lambda: save('cliffA', scan('coastal_cliff_02', [('coastal_cliff_02_LOD0', (0, 0, 0), 0, 1)], (.0066, .0026, .0009))), cliffB=lambda: save('cliffB', scan('namaqualand_cliff_02', [('drone_rock_02_LOD0', (0, 0, 0), 0, 1)], (.0150, .0052, .0018))),
  rockA=lambda: save('rockA', scan('rock_moss_set_01', [(R1 + '4', (0, 0, 0), 0, .5)], (.070, .020, .005))), rockB=lambda: save('rockB', scan('rock_moss_set_01', [(R1 + '2', (0, 0, 0), 0, .4)], (.070, .020, .005))), rockC=lambda: save('rockC', scan('rock_moss_set_01', [(R1 + '5', (0, 0, 0), 0, .4)], (.050, .015, .004))),
  roots=lambda: save('roots', scan('root_cluster_01', [('root_cluster_01', (0, 0, 0), 0, 1)], (.015, .005, .0014)), open=True), log=lambda: save('log', scan('dead_tree_trunk_02', [('dead_tree_trunk_02', (0, 0, 0), 0, 1)], (.022, .008, .0026), warp=arching), open=True),
  fern=fern,
  grass=grass, block=block,
  flower=lambda: clump('flower', 'celandine_01', [f'celandine_01_{k}_LOD0' for k in 'abe'], 5, .34, (.20, .08, .035), 1.35, 1., 6, (1., .8, .4)),
  ivy=lambda: leafcards('ivy', 9, (.95, .95), (2, 2), (1.1, 2.6, .06), 4, False, .12), lichen=lambda: leafcards('lichen', 7, (.55, 1.25), (4, 1), (2.6, .15, .5), 9, True, .9),
  arch=lambda: stone('arch', 'arch', 1., (9000, 3200, 900), .55), pillar=lambda: stone('pillar', 'arch', 1., (2200, 800, 260), .55, [((-.16, 0, 0), (-1, 0, 0)), ((0, .62, 0), (0, -1, 0))]))
if __name__ == '__main__':
    for n in sys.argv[2:]: PARTS[n]()
