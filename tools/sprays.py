"""Compose leafy sprays from the single twigs photographed on the fir scan, so each needle keeps its real size: python -I tools/sprays.py <work dir>
Writes cut/fir_color.png and cut/fir_normal.png, one sheet of four cells: bottom left, bottom right, top left = sprays with the stem at the bottom edge; top right = a whole young fir from the side."""
import sys, os, math, glob; import numpy as np; from PIL import Image
W = os.path.abspath(sys.argv[1]); T = W + '/assets/fir_sapling_medium/textures/fir_sapling_medium_twigs_'; R = 1020; C = R // 2; SS = 2
col = Image.open(T + 'diff_2k.jpg').convert('RGB'); nor = Image.open(T + 'nor_gl_2k.jpg').convert('RGB'); K = col.size[0] / 1000
BOX = [(300, 390, 640, 785), (632, 450, 960, 840), (185, 30, 440, 325), (645, 30, 950, 385)]  # the four large twigs, in thousandths of the sheet
def twig(b):
    q = [int(v * K) for v in b]; c = np.asarray(col.crop(q), np.float32) / 255; n = np.asarray(nor.crop(q), np.float32) / 255; a = np.clip((c.max(2) - .06) * 9, 0, 1); from scipy.ndimage import label
    l, k = label(a > .3); big = np.bincount(l.ravel())[1:].argmax() + 1 if k else 1; a = a * (l == big); y, x = np.where(a > .5); s = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1)); return np.concatenate([c[s], a[s][..., None]], 2), n[s]
TW = [twig(b) for b in BOX]; print('twigs', [t[0].shape[:2] for t in TW])
class Sheet:
    def __init__(s, n): s.n = n; s.c = np.zeros((n, n, 4), np.float32); s.v = np.full((n, n, 2), .5, np.float32)
    def put(s, k, x, y, size, ang, dark, warm=0.):  # stem of twig k at x, y (pixels, y down); ang 0 = straight up, clockwise
        c, v = TW[k]; f = size / c.shape[0]; w, h = max(2, int(c.shape[1] * f)), max(2, int(size)); L = int(2 * max(w, h) + 4); P = Image.new('RGBA', (L, L)); q = Image.fromarray((c * 255).astype(np.uint8), 'RGBA').resize((w, h), Image.LANCZOS); P.paste(q, (L // 2 - w // 2, L // 2 - h)); V = Image.new('RGB', (L, L), (128, 128, 255)); V.paste(Image.fromarray((v * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), (L // 2 - w // 2, L // 2 - h))
        P = np.asarray(P.rotate(-math.degrees(ang), Image.BICUBIC), np.float32) / 255; V = np.asarray(V.rotate(-math.degrees(ang), Image.BILINEAR), np.float32) / 255 * 2 - 1; ca, sa = math.cos(ang), math.sin(ang); vx, vy = V[..., 0] * ca + V[..., 1] * sa, -V[..., 0] * sa + V[..., 1] * ca
        x0, y0 = int(x) - L // 2, int(y) - L // 2; X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(s.n, x0 + L), min(s.n, y0 + L)
        if X1 <= X0 or Y1 <= Y0: return
        m = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); M = (slice(Y0, Y1), slice(X0, X1)); a = P[m][..., 3:]; s.c[M][..., :3] = s.c[M][..., :3] * (1 - a) + P[m][..., :3] * np.array([1 + .25 * warm, 1 + .08 * warm, 1 - .2 * warm]) * dark * 1.3 * a; s.c[M][..., 3:] = np.maximum(s.c[M][..., 3:], a); s.v[M] = s.v[M] * (1 - a) + (np.stack([vx[m], vy[m]], 2) * .5 + .5) * a
    def stem(s, p, q, w0, w1):
        n = int(np.hypot(q[0] - p[0], q[1] - p[1])) * 2 + 1; yy, xx = np.mgrid[0:s.n, 0:s.n]
        for t in np.linspace(0, 1, max(2, n // 3)):
            x, y, w = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, w0 + (w1 - w0) * t; X, Y = slice(max(0, int(x - w - 1)), int(x + w + 2)), slice(max(0, int(y - w - 1)), int(y + w + 2)); d = np.hypot(xx[Y, X] - x, yy[Y, X] - y) < w; s.c[Y, X][d] = [.23, .17, .12, 1]
def spray(seed, spread, n=C * SS):
    g = np.random.default_rng(seed); s = Sheet(n); tip = lambda t: (n * (.5 + .05 * math.sin(t * 3 + seed)), n * (.995 - .86 * t)); s.stem(tip(0), tip(.5), n * .008, n * .005); s.stem(tip(.5), tip(.96), n * .005, n * .002); side = []
    for i in range(13): t = .10 + .84 * i / 12; sd = -1 if i % 2 else 1; side.append((t, sd, spread * (1 - .72 * abs(t - .34) ** 1.1) * (1 - .55 * t) * g.uniform(.8, 1.15)))
    jobs = []
    for t, sd, L in side:
        x, y = tip(t); a = sd * (1.18 - .62 * t + g.normal() * .08); m = max(2, int(L / .072))
        for j in range(m): u = (j + .6) / m; bx, by = x + math.sin(a) * L * n * u * .86, y - math.cos(a) * L * n * u * .86 + .035 * n * u * u; jobs.append((bx, by, a, u, t)); jobs.append((bx, by, a + (.75 if j % 2 else -.75), u, t))
        s.stem((x, y), (x + math.sin(a) * L * n * .8, y - math.cos(a) * L * n * .8 + .03 * n), n * .0035, n * .0015)
    for j in range(7): t = .55 + .42 * j / 6; jobs.append((*tip(t), (-.5 if j % 2 else .5) * (1 - t) * 1.6, 1., t))
    order = g.permutation(len(jobs))
    for r, i in enumerate(order): x, y, a, u, t = jobs[i]; e = r / len(jobs); s.put(int(g.integers(4)), x, y, n * g.uniform(.12, .175) * (1.08 - .25 * u), a + g.normal() * .22, (.42 + .62 * e) * (.72 + .32 * u) * g.uniform(.9, 1.1), g.random() * .8 * u)
    return s
def tree(seed, n=C * SS):
    g = np.random.default_rng(seed); s = Sheet(n); s.stem((n * .5, n * .998), (n * .5, n * .06), n * .006, n * .001); s.c[..., :3] *= .45; rows = 15; reach = g.uniform(.66, 1.15, (rows, 2)); lean = g.normal(0, .012, (rows, 2))  # whorls of uneven length, with air between them
    for pas in range(3):
        for j in range(rows):
            t = 1 - (j + .5) / rows; y0 = n * (.09 + .82 * t)
            for e, sd in enumerate((-1, 1)):
                y = y0 + n * lean[j, e]; L = n * (.03 + .33 * t ** .9) * reach[j, e] * (1 if pas < 2 else .6); m = max(1, int(L / (n * .040)))
                for k in range(-1, m): u = max(0, (k + .5) / m); x = n * .5 + sd * L * u; yy = y + n * (.075 * u - .045 * u * u) * t; s.put(int(g.integers(4)), x, yy, n * .085 * g.uniform(.8, 1.2), sd * (1.35 + .3 * u * t) + g.normal() * .3, (.34 + .24 * pas) * (.62 + .5 * u) * g.uniform(.88, 1.12) * (1.1 - .25 * t), g.random() * u * .7)
    for k in range(4): s.put(k, n * .5, n * (.045 + .02 * k), n * .07, (k - 1.5) * .25, .95, .5)
    return s
cells = [spray(3, .47), spray(11, .43), spray(23, .49), tree(5)]; A = np.zeros((R, R, 4), np.float32); V = np.full((R, R, 2), .5, np.float32); at = [(1, 0), (1, 1), (0, 0), (0, 1)]
for s, (r, c) in zip(cells, at):
    a = s.c[..., 3:]; s.c[..., :3] *= a; f = lambda z: np.stack([np.asarray(Image.fromarray(z[..., k]).resize((C, C), Image.BOX)) for k in range(z.shape[2])], 2); q = f(s.c); q[..., :3] /= np.maximum(q[..., 3:], 1e-3); m = 3; q[:m, :, 3] = 0; q[:, :m, 3] = 0; q[:, -m:, 3] = 0; q[-1:, :, 3] = 0; A[r * C:(r + 1) * C, c * C:(c + 1) * C] = q; V[r * C:(r + 1) * C, c * C:(c + 1) * C] = f(s.v); print('cell', r, c, 'covered', round(float((q[..., 3] > .5).mean()), 2))
Image.fromarray((np.clip(A, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(W + '/cut/fir_color.png'); nz = np.sqrt(np.clip(1 - ((V * 2 - 1) ** 2).sum(2), 0, 1)) * .5 + .5; Image.fromarray((np.dstack([V, nz, np.ones((R, R))]).clip(0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(W + '/cut/fir_normal.png')
