"""Turn the shapes made from the user's pictures of the magus and his six weapons into game models: python -I tools/figure.py <work dir> unwrap|paint|join ...
unwrap <name> <triangles>: cleaner, smaller mesh with its own picture space. paint <name>: colours from the front, side and back pictures. join: weapons into the hand and onto the body."""
import sys, os, math, json; import numpy as np; from PIL import Image
W = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from parts import normals, tangents, simplify, shape, norm, borrow, shade
def picture(n): return np.asarray(Image.open(f'{W}/cut/{n}.png').convert('RGBA'), np.float32) / 255
def box(a, t=.5): y, x = np.where(a > t); return x.min(), x.max() + 1, y.min(), y.max() + 1
def unwrap(name, tris):
    import xatlas; P, F = shape(name); fine = (P, F); p, f = simplify(P, F, tris); n = borrow(p, P, normals(P, F)); a = xatlas.Atlas(); a.add_mesh(p.astype(np.float32), f.astype(np.uint32), n.astype(np.float32)); c = xatlas.ChartOptions(); c.max_iterations = 2; k = xatlas.PackOptions(); k.resolution = 1020; k.padding = 3; k.bilinear = True; a.generate(c, k); vm, idx, uv = a[0]; np.savez(f'{W}/tsgout/{name}.uv.npz', P=p[vm], N=n[vm], F=idx, U=uv, V=P.astype(np.float32), G=F, M=normals(P, F)); print(name, 'triangles', len(idx), 'pieces', a.chart_count, 'used', round(a.utilization, 2))
def raster(U, F, R):  # which triangle covers each picture point, and where in it
    T = np.full((R, R), -1); B = np.zeros((R, R, 3), np.float32); uv = U * R - .5
    for i, t in enumerate(F):
        q = uv[t]; x0, y0 = np.floor(q.min(0) - 1).astype(int).clip(0); x1, y1 = (np.ceil(q.max(0) + 1).astype(int) + 1).clip(0, R); X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); d = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1])
        if abs(d) < 1e-9 or not X.size: continue
        b = ((X - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (Y - q[0, 1])) / d; c = ((q[1, 0] - q[0, 0]) * (Y - q[0, 1]) - (X - q[0, 0]) * (q[1, 1] - q[0, 1])) / d; a = 1 - b - c; m = (a > -.02) & (b > -.02) & (c > -.02); T[Y[m], X[m]] = i; B[Y[m], X[m]] = np.stack([a, b, c], 2)[m]
    return T, B
def spread(C, ok, n=24):  # grow colour outwards into empty picture space so seams stay clean
    from scipy.ndimage import distance_transform_edt; i = distance_transform_edt(~ok, return_distances=False, return_indices=True); return C[i[0], i[1]]
def paint(name, views, cell=None, R=1020, up=(0, 1, 0)):
    """views: list of (picture, direction to the viewer, weight). The picture's outline is fitted to the shape's outline as seen from that side."""
    import trimesh; from trimesh.ray.ray_pyembree import RayMeshIntersector; from scipy.spatial import cKDTree
    z = np.load(f'{W}/tsgout/{name}.uv.npz'); P, N, F, U, V, G, M = (z[k] for k in ('P', 'N', 'F', 'U', 'V', 'G', 'M')); T, B = raster(U, F, R); ok = T >= 0; f = F[T[ok]]; b = B[ok][..., None]; p = (P[f] * b).sum(1); n = norm((N[f] * b).sum(1)); d, i = cKDTree(V).query(p, k=4); fine = norm((M[i] * (1 / (d + 1e-4))[..., None]).sum(1)); fine = np.where((fine * n).sum(1, keepdims=True) > .2, fine, n)
    ray = RayMeshIntersector(trimesh.Trimesh(V, G, process=False)); col = np.zeros((len(p), 3)); wt = np.zeros(len(p)); yy = np.array(up, float); size = np.linalg.norm(V.max(0) - V.min(0))
    for pic, dv, k in views:
        a = picture(pic); x0, x1, y0, y1 = box(a[..., 3]); dv = np.array(dv, float); dv /= np.linalg.norm(dv); rv = np.cross(yy, dv); sx, sy = V @ rv, V @ yy; u = x0 + (p @ rv - sx.min()) / (sx.max() - sx.min()) * (x1 - x0); v = y1 - (p @ yy - sy.min()) / (sy.max() - sy.min()) * (y1 - y0); H, Wd = a.shape[:2]; ui, vi = u.clip(0, Wd - 1).astype(int), v.clip(0, H - 1).astype(int); s = a[vi, ui]
        seen = ~ray.intersects_any(p + fine * size * .004, np.broadcast_to(dv, p.shape)); w = np.clip(fine @ dv, 0, 1) ** 2.5 * k * seen * (s[:, 3] > .85); col += s[:, :3] ** 2.2 * w[:, None]; wt += w
    good = wt > .02; col[good] /= wt[good, None]; d, i = cKDTree(p[good] + fine[good] * size * .03).query(p[~good] + fine[~good] * size * .03, k=5); col[~good] = col[good][i].mean(1); print(name, 'seen in the pictures', round(good.mean(), 2), 'missing colour filled from its neighbours')
    t = tangents(P.astype(np.float32), N.astype(np.float32), U.astype(np.float32), F); ta = (t[f] * b[..., :1] if False else (t[f] * b).sum(1)); tx = norm(ta[:, :3] - n * (ta[:, :3] * n).sum(1, keepdims=True)); ty = np.cross(n, tx) * np.sign(ta[:, 3:]); C = np.zeros((R, R, 4), np.float32); S = np.zeros((R, R, 4), np.float32); c = np.clip(col, 0, 1) ** (1 / 2.2); mx, mn = c.max(1), c.min(1); sat = (mx - mn) / np.maximum(mx, .05); gold = np.clip((c[:, 0] - c[:, 2] - .16) * 5, 0, 1) * np.clip((c[:, 0] - .34) * 6, 0, 1) * np.clip(1.4 - np.abs(c[:, 1] / np.maximum(c[:, 0], .05) - .78) * 6, 0, 1)
    C[ok] = np.concatenate([c, gold[:, None]], 1); S[ok] = np.stack([(fine * tx).sum(1) * .5 + .5, (fine * ty).sum(1) * .5 + .5, .86 - .42 * gold - .10 * np.clip(.25 - mx, 0, .25) * 2, np.ones(len(p))], 1); return spread(C, ok), spread(S, ok)
def relief(C, S, k=1.4):  # small folds and stitching that only the pictures know
    from scipy.ndimage import gaussian_filter; g = C[..., :3].mean(2); g = gaussian_filter(g, .8) - gaussian_filter(g, 7); dy, dx = np.gradient(g); S[..., 0] = np.clip(S[..., 0] - dx * k, .05, .95); S[..., 1] = np.clip(S[..., 1] + dy * k, .05, .95); return S
