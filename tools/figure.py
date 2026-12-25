"""Turn the shapes made from the user's pictures of the magus and his six weapons into game models: python -I tools/figure.py <work dir> unwrap|paint|join ...
unwrap <name> <triangles>: cleaner, smaller mesh with its own picture space. paint <name>: colours from the front, side and back pictures. join: weapons into the hand and onto the body."""
import sys, os, math, json; import numpy as np; from PIL import Image
W = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from parts import normals, tangents, simplify, shape, norm, borrow, shade
def picture(n): a = np.asarray(Image.open(f"{W}/cut/{n.lstrip('~')}.png").convert('RGBA'), np.float32) / 255; return a[:, ::-1] if n[0] == '~' else a  # ~ mirrors it, for the side no picture shows
def floor(a): H = a.shape[0]; low = np.where(a[..., 3] > .5)[0].max(); c = a[..., :3]; mx = c.max(2); return (np.arange(H)[:, None] > low - H * .16) & (mx > .24) & (mx - c.min(2) < .13 * mx + .01)  # the floor's grey shadow is not part of him
def box(a, t=.5): y, x = np.where(a > t); return x.min(), x.max() + 1, y.min(), y.max() + 1
def unwrap(shapes, R=1020):
    """shapes: name -> (points, triangles, wanted triangles, how much picture it gets). All share one picture."""
    import xatlas; a = xatlas.Atlas(); keep = {}
    for n, (P, F, tris, big) in shapes.items(): M = normals(P, F); p, f = simplify(P, F, tris); q = borrow(p, P, M); a.add_mesh((p * big).astype(np.float32), f.astype(np.uint32), q.astype(np.float32)); keep[n] = (p, q, P, F, M)
    c = xatlas.ChartOptions(); c.max_iterations = 2; k = xatlas.PackOptions(); k.resolution = R; k.padding = 3; k.bilinear = True; a.generate(c, k); out = {}; s = max(a.width, a.height)
    for i, (n, (p, q, P, F, M)) in enumerate(keep.items()): vm, idx, uv = a[i]; out[n] = dict(P=p[vm], N=q[vm], F=idx.astype(np.int64), U=uv * [a.width / s, a.height / s], V=P, G=F, M=M)
    print('unwrapped', {n: len(v['F']) for n, v in out.items()}, 'pieces', a.chart_count, 'used', round(a.utilization, 2), 'picture', a.width, a.height); return out
def raster(U, F, R):  # which triangle covers each picture point, and where in it
    T = np.full((R, R), -1); B = np.zeros((R, R, 3), np.float32); uv = U * R - .5
    for i, t in enumerate(F):
        q = uv[t]; x0, y0 = np.floor(q.min(0) - 1).astype(int).clip(0); x1, y1 = (np.ceil(q.max(0) + 1).astype(int) + 1).clip(0, R); X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); d = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1])
        if abs(d) < 1e-9 or not X.size: continue
        b = ((X - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (Y - q[0, 1])) / d; c = ((q[1, 0] - q[0, 0]) * (Y - q[0, 1]) - (X - q[0, 0]) * (q[1, 1] - q[0, 1])) / d; a = 1 - b - c; m = (a > -.02) & (b > -.02) & (c > -.02); T[Y[m], X[m]] = i; B[Y[m], X[m]] = np.stack([a, b, c], 2)[m]
    return T, B
def spread(C, ok, n=24):  # grow colour outwards into empty picture space so seams stay clean
    from scipy.ndimage import distance_transform_edt; i = distance_transform_edt(~ok, return_distances=False, return_indices=True); return C[i[0], i[1]]
def paint(name, z, views, C, S, done, metal=None, glow=None, R=1020, up=(0, 1, 0)):
    """views: list of (picture, direction to the viewer, weight). The picture's outline is fitted to the shape's outline as seen from that side."""
    import trimesh; from trimesh.ray.ray_pyembree import RayMeshIntersector; from scipy.spatial import cKDTree; from scipy.ndimage import binary_erosion
    P, N, F, U, V, G, M = (z[k] for k in ('P', 'N', 'F', 'U', 'V', 'G', 'M')); T, B = raster(U, F, R); ok = T >= 0; f = F[T[ok]]; b = B[ok][..., None]; p = (P[f] * b).sum(1); n = norm((N[f] * b).sum(1)); d, i = cKDTree(V).query(p, k=4); fine = norm((M[i] * (1 / (d + 1e-4))[..., None]).sum(1)); fine = np.where((fine * n).sum(1, keepdims=True) > .2, fine, n)
    ray = RayMeshIntersector(trimesh.Trimesh(V, G, process=False)); col = np.zeros((len(p), 3)); wt = np.zeros(len(p)); yy = np.array(up, float); size = np.linalg.norm(V.max(0) - V.min(0))
    for pic, dv, k in views:
        a = picture(pic); x0, x1, y0, y1 = box(a[..., 3]); inside = binary_erosion((a[..., 3] > .97) & ~(floor(a) if 'magus' in pic else False), iterations=max(2, a.shape[0] // 350)); dv = np.array(dv, float); dv /= np.linalg.norm(dv); rv = np.cross(yy, dv); sx, sy = V @ rv, V @ yy; u = x0 + (p @ rv - sx.min()) / (sx.max() - sx.min()) * (x1 - x0); v = y1 - (p @ yy - sy.min()) / (sy.max() - sy.min()) * (y1 - y0); H, Wd = a.shape[:2]; ui, vi = u.clip(0, Wd - 1).astype(int), v.clip(0, H - 1).astype(int); s = a[vi, ui]
        seen = ~ray.intersects_any(p + fine * size * .004, np.broadcast_to(dv, p.shape)); w = np.clip(fine @ dv, 0, 1) ** 2.5 * k * seen * inside[vi, ui] * (1 if 'side' not in pic else (np.abs(p[:, 0]) > .34) | (p[:, 1] < .72) | (p[:, 1] > 1.28)); col += s[:, :3] ** 2.2 * w[:, None]; wt += w
    good = wt > .02; col[good] /= wt[good, None]; d, i = cKDTree(p[good] + fine[good] * size * .03).query(p[~good] + fine[~good] * size * .03, k=5); col[~good] = col[good][i].mean(1); print(name, 'seen in the pictures', round(good.mean(), 2), 'missing colour filled from its neighbours')
    t = tangents(P.astype(np.float32), N.astype(np.float32), U.astype(np.float32), F); ta = (t[f] * b).sum(1); tx = norm(ta[:, :3] - n * (ta[:, :3] * n).sum(1, keepdims=True)); ty = np.cross(n, tx) * np.sign(ta[:, 3:]); c = np.clip(col, 0, 1) ** (1 / 2.2); mx, mn = c.max(1), c.min(1); sat = (mx - mn) / np.maximum(mx, .05); gold = np.clip((c[:, 0] - c[:, 2] - .16) * 5, 0, 1) * np.clip((c[:, 0] - .34) * 6, 0, 1) * np.clip(1.4 - np.abs(c[:, 1] / np.maximum(c[:, 0], .05) - .78) * 6, 0, 1)
    if metal is not None: gold = np.maximum(gold, metal(c, mx, sat))
    code = .45 * gold  # up to .45: how much it is metal; .9: it shines by itself
    if glow is not None: code = np.where(glow(c, mx, sat), .9, code)
    C[ok] = np.concatenate([c, code[:, None]], 1); S[ok] = np.stack([(fine * tx).sum(1) * .5 + .5, (fine * ty).sum(1) * .5 + .5, .86 - .46 * gold - .10 * np.clip(.25 - mx, 0, .25) * 2, np.ones(len(p))], 1); done |= ok
def relief(C, S, k=1.4):  # small folds and stitching that only the pictures know
    from scipy.ndimage import gaussian_filter; g = C[..., :3].mean(2); g = gaussian_filter(g, .8) - gaussian_filter(g, 7); dy, dx = np.gradient(g); S[..., 0] = np.clip(S[..., 0] - dx * k, .05, .95); S[..., 1] = np.clip(S[..., 1] + dy * k, .05, .95); return S
def lods(P, N, U, F, ratios):
    """Simpler versions that keep their place on the picture (Blender's edge collapse)."""
    import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); me = bpy.data.meshes.new('m'); key, inv = np.unique(np.round(P, 5), axis=0, return_inverse=True); inv = inv.reshape(-1); G = inv[F]; ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2]); G, FF = G[ok], F[ok]; me.from_pydata(key.tolist(), [], G.tolist()); uv = me.uv_layers.new(name='u'); 
    assert len(me.polygons) == len(G); uv.data.foreach_set('uv', U[FF].astype(np.float32).ravel()); o = bpy.data.objects.new('m', me); bpy.context.scene.collection.objects.link(o); me.shade_smooth(); out = []; from scipy.spatial import cKDTree; tree = cKDTree(P)
    for r in ratios:
        if r >= 1: p, n, u, i = P, N, U, F
        else:
            o.modifiers.clear(); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = r; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); q.calc_loop_triangles(); nl = len(q.loops); v = np.empty(len(q.vertices) * 3, np.float32); q.vertices.foreach_get('co', v); v = v.reshape(-1, 3); li = np.empty(nl, np.int32); q.loops.foreach_get('vertex_index', li); w = np.empty(nl * 2, np.float32); q.uv_layers.active.data.foreach_get('uv', w); w = w.reshape(-1, 2); t = np.empty(len(q.loop_triangles) * 3, np.int32); q.loop_triangles.foreach_get('loops', t); _, first, back = np.unique(np.concatenate([li[:, None], np.round(w, 4)], 1), axis=0, return_index=True, return_inverse=True); p, u, i = v[li[first]], w[first], back.reshape(-1)[t].reshape(-1, 3); e.to_mesh_clear(); d, k = tree.query(p, k=4); n = norm((N[k] * (1 / (d + 1e-4))[..., None]).sum(1)); n = norm(n + .5 * normals(p, i))
        out.append((p.astype(np.float32), n.astype(np.float32), u.astype(np.float32), i))
    return out
def finish(name, L, reach=.5):
    from parts import save; rows = []; big = min(L, key=lambda l: abs(len(l[3]) - 8000))
    for p, n, u, i in L: rows.append((p, n, tangents(p, n, u, i), u, 0., np.clip(shade(p.astype(float), n, (big[0].astype(float), big[3]), 32, reach), .12, 1), i))
    save(name, rows, open=True)
def blank(R=1020): return np.zeros((R, R, 4), np.float32), np.zeros((R, R, 4), np.float32), np.zeros((R, R), bool)
def keep(name, C, S, done, k): C, S = spread(C, done), spread(S, done); S = relief(C, S, k); np.savez(f'{W}/tsgout/{name}.tex.npz', c=C, n=S); Image.fromarray((C[..., :3].clip(0, 1) * 255).astype(np.uint8)).save(f'{W}/tsgout/{name}.tex.jpg')
# ---- the pose of the still view: staff arm bent, hand closed, the other arm at rest
def about(axis, ang):  # one turn matrix per angle
    x, y, z = axis; ang = np.asarray(ang, float)[..., None, None]; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
def turned(R): a = math.acos(max(-1, min(1, (np.trace(R) - 1) / 2))); v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); return v / (np.linalg.norm(v) + 1e-12), a
def ends(p, V, G, side):  # way along the skin from the fingertips, for the arm on that side
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import dijkstra; from scipy.spatial import cKDTree; e = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]); A = csr_matrix((np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), (e[:, 0], e[:, 1])), shape=(len(V),) * 2)
    k = np.where((V[:, 0] * side > .41) & (V[:, 1] > .6) & (V[:, 1] < 1.2))[0]; g = np.minimum(dijkstra(A, directed=False, indices=k[V[k, 1].argmin()], limit=1.2), 1.2); d, i = cKDTree(V).query(p, k=3); w = 1 / (d + 1e-5); at = lambda L: V[np.abs(g - L) < .012].mean(0); return (g[i] * w).sum(1) / w.sum(1), at
sm = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
def pose(z):
    P, N = z['P'].copy(), z['N'].copy(); V, G = z['V'], z['G']; g, at = ends(P, V, G, 1); wrist, tip, elbow, shoulder = at(.20), at(.02), at(.43), np.array([.20, 1.46, .02])
    dh = norm((tip - wrist)[None])[0]; inw = np.array([-1., 0, 0]); inw = norm((inw - dh * (inw @ dh))[None])[0]; grip = np.cross(inw, dh); grip *= np.sign(grip @ [0, 0, -1.]); hand = g < .30; q = P - wrist; t, a, u = q @ dh, q @ inw, q @ grip; tk, R0 = .075, .046; mid = np.median(a[(g < .16) & (g > .08)]); a = a - mid
    th = np.where(hand, np.clip((t - tk) / R0, 0, 2.3), 0); cu = th > 0; over = np.maximum(0, t - tk - 2.3 * R0); nt = tk + (R0 - a) * np.sin(th) + over * np.cos(th); na = R0 - (R0 - a) * np.cos(th) + over * np.sin(th); P[cu] = (wrist + dh * nt[:, None] + inw * (na + mid)[:, None] + grip * u[:, None])[cu]; M = about(np.cross(dh, inw), th); N = np.where(cu[:, None], (M @ N[..., None])[..., 0], N); hold = wrist + dh * tk + inw * (R0 + mid) + grip * .01
    d1 = norm(np.array([[.56, .04, -.80]]))[0]; up = np.array([.03, 1., -.02]); up = norm((up - d1 * (up @ d1))[None])[0]; dl = norm((wrist - elbow)[None])[0]; g0 = norm((grip - dl * (grip @ dl))[None])[0]; R = np.stack([d1, up, np.cross(d1, up)], 1) @ np.stack([dl, g0, np.cross(dl, g0)], 1).T; ax, an = turned(R); print('elbow turned by', round(math.degrees(an)), 'degrees; elbow', elbow.round(2), 'wrist', wrist.round(2))
    w = sm(.52, .36, g); M = about(ax, w * an); P = elbow + (M @ (P - elbow)[..., None])[..., 0]; N = (M @ N[..., None])[..., 0]; hold = elbow + R @ (hold - elbow)
    ax2, an2 = np.array([0, 0, -1.]), math.radians(-3); w = sm(.74, .50, g); M = about(ax2, w * an2); P = shoulder + (M @ (P - shoulder)[..., None])[..., 0]; N = (M @ N[..., None])[..., 0]; hold = shoulder + about(ax2, an2) @ (hold - shoulder)
    g, at = ends(z['P'], V, G, -1); s2 = shoulder * [-1, 1, 1]; w = sm(.74, .50, g); M = about(np.array([0, 0, 1.]), w * math.radians(15)); P = s2 + (M @ (P - s2)[..., None])[..., 0]; N = (M @ N[..., None])[..., 0]; print('the staff passes through', hold.round(3)); return P, norm(N), hold
TALL = 1.86
def magus(tris=26000):
    P, F = shape('magus_back'); P = P - [(P[:, 0].min() + P[:, 0].max()) / 2, P[:, 1].min(), np.median(P[:, 2])]; P = P * TALL / P[:, 1].max(); z = unwrap(dict(magus=(P, F, tris, 1.)))['magus']; C, S, done = blank()
    paint('magus', z, [('magus_back', (0, 0, 1), 1.), ('magus_front', (0, 0, -1), 1.), ('magus_side', (-1, 0, 0), .5), ('~magus_side', (1, 0, 0), .5)], C, S, done); keep('magus', C, S, done, 1.2); np.savez(f'{W}/tsgout/magus.flat.npz', **z); T = np.load(f'{W}/tsgout/magus.tex.npz')['c']; look(f'{W}/shots/magus.jpg', [(z['P'], z['N'], z['F'], z['U'], T)]); posed()
def posed():
    z = dict(np.load(f'{W}/tsgout/magus.flat.npz')); T = np.load(f'{W}/tsgout/magus.tex.npz')['c']; P, N, hold = pose(z); np.savez(f'{W}/tsgout/magus.posed.npz', P=P, N=N, F=z['F'], U=z['U'], hold=hold); look(f'{W}/shots/posed.jpg', [(P, N, z['F'], z['U'], T)], sides=(0, .9, math.pi * .75))
# ---- the six weapons: height, triangles, share of the picture, extra metal, own light
SILVER = lambda c, mx, sat: np.clip((.22 - sat) * 9, 0, 1) * np.clip((mx - .28) * 5, 0, 1); BLUE = lambda c, mx, sat: (c[:, 2] > c[:, 0] * 1.25) & (mx > .42)
ARMS = dict(staff=(1.78, 3400, 1.5, None, BLUE), bow=(1.42, 1900, 1.1, None, None), sword=(1.06, 1700, 1.2, None, None), sickle=(.50, 1300, 1.3, SILVER, None), gourd=(.27, 1500, 1.5, None, None), hourglass=(.25, 2600, 1.7, None, None))
THICK = dict(staff=[(0, 1.)], bow=[(0, .95)], sword=[(0, .8), (.20, .9), (.24, .42), (.33, .42), (.40, .46), (1, .40)], sickle=[(0, .16), (.50, .16), (.60, .95), (1, .9)])  # how round it is, from the top (0) to the bottom (1)
def outline(name, cells=560):
    """Long thin things: the outline in the user's picture, given thickness. Round where the picture shows a rod, flat where it shows a blade."""
    from scipy.ndimage import distance_transform_edt, maximum_filter, gaussian_filter, zoom; from skimage import measure; a = picture(name)[..., 3]; x0, x1, y0, y1 = box(a); a = np.pad(a[y0:y1, x0:x1], 12); k = cells / (y1 - y0); a = zoom(gaussian_filter(a, .35 / k), k, order=1); m = a > .5; d = distance_transform_edt(m); out = distance_transform_edt(~m); w = np.median(d[d > d.max() * .3]); r = np.hypot(*np.mgrid[-14:15, -14:15]); R = d.copy()
    for q in (3, 6, 10, 14): R = np.maximum(R, np.where(maximum_filter(d, footprint=r <= q) >= q * .8, maximum_filter(d, footprint=r <= q), 0))
    R = np.maximum(gaussian_filter(R, 2.5), 1.); t = np.linspace(0, 1, a.shape[0]); f = np.interp(t, *zip(*THICK[name]))[:, None]; z = f * R * np.sqrt(np.clip(1 - (1 - np.clip(d / R, 0, 1)) ** 2, 0, 1)); n = int(np.ceil(z.max())) + 3; zz = np.arange(-n, n + 1); F = np.where(m[..., None], np.abs(zz) - z[..., None], np.hypot(zz, out[..., None])); F = gaussian_filter(F.astype(np.float32), .6)
    v, t_, _, _ = measure.marching_cubes(F, 0., method='lewiner'); P = np.stack([v[:, 1], -v[:, 0], v[:, 2] - n], 1); np.savez(f'{W}/tsgout/{name}.mesh.npz', v=P.astype(np.float32), f=t_.astype(np.int32)); print(name, 'outline', a.shape, 'thickness', round(float(z.max()) * 2 / cells, 3), 'triangles', len(t_))
def outlines():
    for n in THICK: outline(n)
def arms():
    have = [n for n in ARMS if os.path.exists(f'{W}/tsgout/{n}.mesh.npz')]; raw = {}
    for n in have:
        P, F = shape(n); P = P - [(P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2, (P[:, 2].min() + P[:, 2].max()) / 2]; raw[n] = (P * ARMS[n][0] / np.ptp(P[:, 1]), F, ARMS[n][1], ARMS[n][2])
    z = unwrap(raw); C, S, done = blank()
    for n in have: paint(n, z[n], [(n, (0, 0, 1), 1.), ('~' + n, (0, 0, -1), 1.)], C, S, done, ARMS[n][3], ARMS[n][4])
    keep('weapons', C, S, done, 1.); C = np.load(f'{W}/tsgout/weapons.tex.npz')['c']; look(f'{W}/shots/arms.jpg', [(z[n]['P'] * (1.2 / ARMS[n][0]) + [(k % 6 - 2.5) * .75, 0, 0], z[n]['N'], z[n]['F'], z[n]['U'], C) for k, n in enumerate(have)], sides=(0, .6), n=1100); np.savez(f'{W}/tsgout/arms.flat.npz', **{f'{n}_{k}': z[n][k] for n in have for k in 'PNFU'}); worn()
def worn():
    """Every weapon in its place: staff in the hand; bow and sword crossed on the back; hourglass between the shoulders; sickle at the left hip, gourd at the right."""
    m = np.load(f'{W}/tsgout/magus.posed.npz'); body = lods(m['P'], m['N'], m['U'], m['F'], (1, .42, .14)); finish('magus', body, .5)
    if not os.path.exists(f'{W}/tsgout/arms.flat.npz'): return print('no weapons yet')
    a = np.load(f'{W}/tsgout/arms.flat.npz'); have = [n for n in ARMS if f'{n}_P' in a]; P = m['P']; hold = m['hold']; X, Y, Z = np.eye(3); turn = lambda *q: np.linalg.multi_dot([about(ax, math.radians(d)) for ax, d in q] + [np.eye(3), np.eye(3)])
    back = lambda x, y, r=.05: float(np.percentile(P[(np.abs(P[:, 0] - x) < r) & (np.abs(P[:, 1] - y) < r), 2], 97)); flank = lambda y, sd: float(np.percentile((P[:, 0] * sd)[(np.abs(P[:, 1] - y) < .06) & (np.abs(P[:, 2]) < .12) & (np.abs(P[:, 0]) < .36)], 97))
    place = {'staff': (turn((Z, -2.), (X, -2.)), None), 'bow': (turn((X, 6), (Z, 24)), [-.04, 1.10, max(back(-.12, 1.3), back(.05, .95)) + .055]), 'sword': (turn((X, 6), (Z, -33)), [.02, 1.13, max(back(.15, 1.35), back(-.1, .95)) + .025]), 'hourglass': (turn((X, 8),), [0, 1.38, back(0, 1.36) + .105]), 'sickle': (turn((Y, 90), (Z, 176)), [-flank(.98, -1) - .005, .86, -.03]), 'gourd': (turn((Y, 70), (Z, 4)), [flank(.98, 1) + .10, .90, -.05])}
    L = [[], [], []]
    for n in have:
        p, nn, f, u = (a[f'{n}_{k}'] for k in 'PNFU'); R, at = place[n]
        if n == 'staff': at = hold + R @ np.array([0, ARMS['staff'][0] / 2 - hold[1] + .015, 0]); ax = p[np.abs(p[:, 1] - (hold[1] - ARMS['staff'][0] / 2)) < .06][:, [0, 2]].mean(0); p = p - [ax[0], 0, ax[1]]; crystal = R @ np.array([0, ARMS['staff'][0] * .42, 0]) + at
        for k, q in enumerate(lods(p @ R.T + at, nn @ R.T, u, f, (1, .45, .16))): L[k].append(q)
    out = []
    for l in L: k = np.cumsum([0] + [len(q[0]) for q in l[:-1]]); out.append((*(np.concatenate([q[j] for q in l]) for j in range(3)), np.concatenate([q[3] + b for q, b in zip(l, k)])))
    finish('arms', out, .3); T, C = (np.load(f'{W}/tsgout/{n}.tex.npz')['c'] for n in ('magus', 'weapons')); np.savez(f'{W}/tsgout/crystal.npz', at=crystal if 'staff' in have else hold)
    o = out[0]; look(f'{W}/shots/worn.jpg', [(m['P'], m['N'], m['F'], m['U'], T), (o[0], o[1], o[3], o[2], C)], sides=(0, .8, math.pi * .8))
def look(out, models, sides=(0, math.pi / 2, math.pi), n=560, box_=None):
    """A model under plain light from several sides. models: list of (points, directions, triangles, picture places, colour picture)."""
    import trimesh; from trimesh.ray.ray_pyembree import RayMeshIntersector; A = np.concatenate([m[0] for m in models]); lo, hi = box_ or (A.min(0), A.max(0)); c = (lo + hi) / 2; s = (hi - lo).max() * .54; ims = []
    V = A; F = np.concatenate([m[2] + k for m, k in zip(models, np.cumsum([0] + [len(m[0]) for m in models[:-1]]))]); N = np.concatenate([m[1] for m in models]); U = np.concatenate([m[3] for m in models]); who = np.concatenate([np.full(len(m[2]), k) for k, m in enumerate(models)]); r = RayMeshIntersector(trimesh.Trimesh(V, F, process=False))
    for a in sides:
        f = norm(np.array([[-math.sin(a), -.10, -math.cos(a)]]))[0]; x = norm(np.cross(f, [0, 1., 0])[None])[0]; y = np.cross(x, f); u, v = np.meshgrid(np.linspace(-s, s, n), np.linspace(s, -s, n)); o = c + x * u.reshape(-1, 1) + y * v.reshape(-1, 1) - f * s * 5; loc, ir, it = r.intersects_location(o, np.broadcast_to(f, o.shape), multiple_hits=False); q = np.full((n * n, 3), .30); w = trimesh.triangles.points_to_barycentric(V[F[it]], loc)[..., None]; nn = norm((N[F[it]] * w).sum(1)); uv = (U[F[it]] * w).sum(1); col = np.zeros((len(it), 3))
        for k, m in enumerate(models): e = who[it] == k; T = m[4]; col[e] = T[(uv[e, 1] * T.shape[0]).astype(int).clip(0, T.shape[0] - 1), (uv[e, 0] * T.shape[1]).astype(int).clip(0, T.shape[1] - 1), :3]
        l = norm((-f * .7 + y * .6 + x * .45)[None])[0]; q[ir] = np.clip(col ** 2.2 * (.55 + 1.1 * np.clip(nn @ l, 0, 1))[:, None], 0, 1) ** (1 / 2.2); ims.append(q.reshape(n, n, 3))
    Image.fromarray((np.concatenate(ims, 1) * 255).astype(np.uint8)).save(out, quality=90)
if __name__ == '__main__':
    for w in sys.argv[2:]: dict(magus=magus, pose=posed, outlines=outlines, arms=arms, worn=worn)[w]()
