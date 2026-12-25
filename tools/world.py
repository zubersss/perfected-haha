"""Place everything in the canyon, bake its light, and write the pack: python -I tools/world.py <work dir> place|light|pack <web/data>
place -> work/world.npz (instances). light -> work/light.npz (sky and bounced light, traced with Embree). pack -> mesh.bin, meshes.json, ground.bin, world.bin, light.bin."""
import sys, os, json, math; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np; import canyon as c
W = os.path.abspath(sys.argv[1])
# name: picture layer, group, reach of the full and the simplified model (m), moss (0..1), sway kind
KINDS = {'trunk': ('bark', 'Solid', (40, 100), .75), 'bridge': ('bark', 'Solid', (72, 160), .9), 'limb': ('bark', 'Solid', (38, 95), .35), 'cliffA': ('cliffA', 'Solid', (80, 170), .22), 'cliffB': ('cliffB', 'Solid', (34, 85), .42),
  'rockA': ('rock', 'Solid', (22, 60), .55), 'rockB': ('rock', 'Solid', (22, 60), .55), 'rockC': ('rock', 'Solid', (22, 60), .55), 'roots': ('root', 'Solid', (30, 80), .55), 'log': ('root', 'Solid', (35, 90), .6), 'arch': ('stone', 'Solid', (60, 140), .6), 'pillar': ('stone', 'Solid', (40, 90), .6), 'deck': ('path', 'Solid', (60, 140), .40),
  'magus': ('magus', 'Solid', (25, 80), 0.), 'arms': ('weapons', 'Solid', (25, 80), 0.), 'block': ('stone', 'Solid', (40, 120), .3), 'sword': ('weapons', 'Solid', (30, 100), 0.), 'chunk': ('ground', 'Ground', (8, 46), 0.),
  'bough': ('fir', 'Cut', (42, 105), 0.), 'fir': ('fir', 'Cut', (45, 120), 0.), 'fern': ('fern', 'Cut', (15, 38), 0.), 'grass': ('grass', 'Cut', (9, 28), 0.), 'flower': ('flower', 'Cut', (11, 34), 0.), 'ivy': ('ivy', 'Cut', (30, 90), 0.), 'lichen': ('lichen', 'Cut', (35, 100), 0.), 'fall': ('water', 'Glass', (90, 160), 0.), 'river': ('water', 'Glass', (24, 60), 0.)}
MOVING = {'block': 1200, 'sword': 1000}
from textures import LAYERS
def qmul(a, b): ax, ay, az, aw = a; bx, by, bz, bw = b; return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)
def frame(x, y, z):  # rotation whose columns are x, y, z
    m = np.stack([x, y, z], 1); t = np.trace(m); q = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 1 + t]); 
    if q[3] < 1e-3: i = int(np.argmax(np.diag(m))); j, k = (i + 1) % 3, (i + 2) % 3; q = np.zeros(4); q[i] = 1 + m[i, i] - m[j, j] - m[k, k]; q[j] = m[j, i] + m[i, j]; q[k] = m[k, i] + m[i, k]; q[3] = m[k, j] - m[j, k]
    return tuple(q / np.linalg.norm(q))
def tilt(n, yaw, k=1.):  # stand on a slope
    n = np.array([n[0] * k, 1, n[2] * k]); n /= np.linalg.norm(n); x = np.array([math.cos(yaw), 0, -math.sin(yaw)]); x -= n * (x @ n); x /= np.linalg.norm(x); return frame(x, n, np.cross(x, n))
def load(n, l=0): z = np.load(f'{W}/parts/{n}.npz'); return z[f'P{l}'], z[f'I{l}'].reshape(-1, 3)
def deck(G):
    """The mossy stone bridge over the chasm: follows the path, thick at the banks, thin in the middle."""
    from parts import normals, tangents, save, shade; B = np.asarray(c.BRIDGE, float); lods = []; t = B[-1] - B[0]; L = np.hypot(*t); t /= L; ya, yb = float(G(B[0, 0] - t[0] * .5, 100 - B[0, 1] + t[1] * .5)), float(G(B[-1, 0] + t[0] * .5, 100 - B[-1, 1] - t[1] * .5)); ya, yb = max(ya, -.5), max(yb, -.7); st = c.st
    for ns, na in ((56, 36), (28, 20), (12, 10)):
        s = np.linspace(-.30, 1.16, ns + 1); a = np.linspace(0, 2 * np.pi, na + 1); S, A = np.meshgrid(s, a, indexing='ij'); q = np.clip(S, 0, 1) * (len(B) - 1); bx = np.interp(q, np.arange(len(B)), B[:, 0]) + t[0] * (S - np.clip(S, 0, 1)) * L; bd = np.interp(q, np.arange(len(B)), B[:, 1]) + t[1] * (S - np.clip(S, 0, 1)) * L; nx, nd = -t[1], t[0]; e = np.abs(S - .5) * 2
        lie = np.array([float(G(x_, 100 - d_)) for x_, d_ in zip(bx[:, 0], bd[:, 0])]) - .10; out_ = np.maximum(st(0., -.12, s), st(1., 1.10, s)); base = (ya + (yb - ya) * s) * (1 - out_) + np.minimum(lie, ya + (yb - ya) * s) * out_  # both ends sink into the banks
        rough = lambda k, p: np.sin(S * 17 * k + p + 3 * np.cos(A * 2 + p)) * np.cos(A * 3 * k + p * 2 + S * 5); half = 1.22 + .34 * np.minimum(e, 1.) ** 2 + .10 * rough(1, 1) + .05 * rough(2.3, 2); C_, S_ = np.cos(A), np.sin(A); sq = lambda v, p: np.sign(v) * np.abs(v) ** p; w = sq(C_, .75) * half; thick = .55 + 1.7 * e ** 2.2 + .16 * rough(1.6, 4); y = np.where(S_ > 0, .10 * np.minimum(1, S_ * 1.4) + .035 * rough(2, 3) * S_, sq(S_, .8) * thick) + base[:, None] + .10 * np.sin(np.clip(S, 0, 1) * np.pi) - .03
        P = np.stack([bx + nx * w, y, 100 - (bd + nd * w)], 2).reshape(-1, 3); W_ = na + 1; g = np.arange(ns)[:, None] * W_ + np.arange(na); I = np.stack([g, g + 1, g + W_, g + W_, g + 1, g + W_ + 1], -1).reshape(-1, 3); N = normals(P, I)
        if (N * (P - P.mean(0))).sum() < 0: I = I[:, ::-1]; N = -N
        top = np.abs(N[:, 1]) > .6; U = np.where(top[:, None], P[:, [0, 2]] * .33, np.stack([(P[:, 0] + P[:, 2]) * .33, -P[:, 1] * .33], 1)).astype(np.float32); P = P.astype(np.float32); lods.append((P, N, tangents(P, N, U, I), U, 0., np.clip(.35 + .65 * (N[:, 1] * .5 + .5), 0, 1), I))
    save('deck', lods, open=True)
def place():
    h, m = c.terrain(); G = c.Ground(h); deck(G); g = np.random.default_rng(12); out = {k: [] for k in KINDS}; M = lambda k, x, z: m[int(np.clip((z + 128) * 2, 0, 511)), int(np.clip((x + 128) * 2, 0, 511)), k]
    def nrm(x, z, e=.6): v = np.array([G(x - e, z) - G(x + e, z), 2 * e, G(x, z - e) - G(x, z + e)]); return v / np.linalg.norm(v)
    def put(k, x, y, z, q, s, moss=None, tint=None, layer=None): out[k].append((x, y, z, *q, *((s,) * 3 if np.isscalar(s) else s), g.random(), KINDS[k][3] if moss is None else moss, g.random() if tint is None else tint, LAYERS.index(layer or KINDS[k][0])))
    yaw = lambda a: (0, math.sin(a / 2), 0, math.cos(a / 2)); eye = np.array(c.EYE['pos'])
    # redwoods with their limbs, lichen and ivy
    have = {n: os.path.exists(f'{W}/parts/{n}.npz') for n in KINDS}; near = lambda x, z: math.hypot(x - eye[0], z - eye[2])
    for i, (x, d, r, a, k) in enumerate(c.TREES):
        z = 100 - d; k = k if have[k] else 'trunk'; ys = [float(G(x + math.cos(t) * r * 1.35, z + math.sin(t) * r * 1.35)) for t in np.linspace(0, 6.28, 9)[:-1]]; y = float(np.percentile(ys, 30)) - .12 * r; tall = max(24 * r * g.uniform(.86, 1.), min(116., near(x, z) * .56 + 9 - y)); put(k, x, y, z, yaw(a), (r, tall / 24, r), tint=0. if i < 2 else g.uniform(.35, .9)); far = near(x, z) > 150; n = (56 if far else 88) if i > 1 else 60
        first = {0: .185, 1: .18, 2: .37, 3: .36}.get(i, .34)
        for j in range(n):
            t = first + (1 - first - .015) * ((j + g.random()) / n) ** 1.12; an = j * 2.39996 + g.normal() * .3; hh = y + tall * t; rad = r * (1 - .66 * max(0, t - .1) / .9) * .82; s = (1.12 - .62 * t) * g.uniform(.72, 1.28) * (r / 3.2) ** .3 * (1.75 if far else 1.35 if near(x, z) > 80 else 1.18); pitch = g.uniform(.02, .26) - .28 * (1 - t); o = np.array([x + math.cos(an) * rad, hh, z + math.sin(an) * rad]); q = qmul(yaw(-an), (0, 0, math.sin(pitch / 2), math.cos(pitch / 2))); q = qmul(q, (math.sin(g.normal() * .11), 0, 0, 1)); q = tuple(np.array(q) / np.linalg.norm(q))
            sx_, sz_ = o[0] - c.SUN[0] / c.SUN[1] * o[1], o[2] - c.SUN[2] / c.SUN[1] * o[1]  # where its shadow falls: the canopy is open over the path and the bridge
            if min(math.hypot((sx_ - a_) / ra, (sz_ - b_) / rb) for a_, b_, ra, rb in c.GAPS) < 1 and g.random() < .85: continue
            put('bough', *o, q, s); put('limb', *o, q, s) if near(x, z) < 135 or j % 3 == 0 else None
            if t < .72 and near(x, z) < 110 and j % 2 == 0: b = s * g.uniform(2.4, 5.5); put('lichen', o[0] + math.cos(an) * b * math.cos(pitch), hh + b * math.sin(pitch) - .02 * b, o[2] + math.sin(an) * b * math.cos(pitch), yaw(-an), g.uniform(.7, 1.5))
        if near(x, z) < 120:  # ivy climbs a few strips of bark
            P, I = load(k, 1); P = P * [r, tall / 24, r]; ang = np.arctan2(P[:, 2], P[:, 0]); to = math.atan2(d, -x)
            for st, wa0 in enumerate({0: (.72, 1.02), 1: (2.62, 2.34), 2: (.35, 2.45, 2.7), 3: (3.0, 2.7, .55)}.get(i, (to + g.uniform(-1, 1),))):  # angles seen from above; the bark's own angle is this plus the tree's turn
                top = tall * {0: .125, 1: .14, 2: .2, 3: .2}.get(i, .16) * g.uniform(.8, 1.1); yy = .4
                while yy < top:
                    wa = wa0 + .05 * math.sin(yy * 1.3 + st) + g.normal() * .035; w = (ang - wa - a + np.pi) % (2 * np.pi) - np.pi; k_ = np.exp(-(w / .10) ** 2 - ((P[:, 1] - yy) / .5) ** 2) + 1e-12; rad = float((np.hypot(P[:, 0], P[:, 2]) * k_).sum() / k_.sum()) if k_.max() > .05 else r; rad = max(rad, r * .8)
                    f = np.array([math.cos(wa), .12, math.sin(wa)]); f /= np.linalg.norm(f); sx = np.cross([0, 1, 0], f); sx /= np.linalg.norm(sx); s = g.uniform(.75, 1.25) * (1.15 - .5 * yy / top); put('ivy', x + f[0] * (rad + .06), y + yy + 1.2 * s, z + f[2] * (rad + .06), frame(sx, np.cross(f, sx), f), (s * g.uniform(.6, .9), s, s)); yy += 1.55 * s
    # young firs
    for x, d, H in c.FIRS: put('fir', x, float(G(x, 100 - d)) - .1, 100 - d, yaw(g.random() * 6.28), H / 8)
    n0 = len(out['fir'])
    for _ in range(4000):
        x, z = g.uniform(-126, 126, 2)
        if len(out['fir']) - n0 > 300: break
        y = float(G(x, z)); s = nrm(x, z)[1]; rim = y > 14 or (near(x, z) > 60 and y > -8 and (abs(x - 1) > 24 or near(x, z) > 118))
        if s > .8 and rim and near(x, z) > 48 and M(2, x, z) < .2 and all(math.hypot(x - t[0], z - (100 - t[1])) > t[2] * 2 for t in c.TREES): put('fir', x, y - .1, z, yaw(g.random() * 6.28), g.uniform(.45, 1.5))
    # cliffs: scanned walls set along the steps; a piece that would stand in front of a waterfall, seen from the first view, is moved back into the hill
    gc = np.random.default_rng(31); import trimesh; seen = np.array([[f['x'] + math.cos(f['yaw']) * f['w'] * u, f['foot'] + (f['top'] - f['foot']) * v, 100 - f['d'] - math.sin(f['yaw']) * f['w'] * u] for f in c.FALLS for u in (-.3, 0, .3) for v in (.3, .5, .7, .88)]); eye = np.array(c.EYE['pos'])
    def hides(k, pos, rot, sc):
        P, I = load(k, 2); m_ = trimesh.Trimesh(turn(np.asarray(rot, float), P * sc) + pos, I, process=False); d_ = seen - eye; l_ = np.linalg.norm(d_, axis=1); hit, ray, _ = m_.ray.intersects_location(np.repeat(eye[None], len(d_), 0), d_ / l_[:, None], multiple_hits=False); return bool(len(hit)) and bool((np.linalg.norm(hit - eye, axis=1) < l_[ray] - .3).any())
    P = np.asarray(c.CLIFF, float); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]); s = 4.
    while s < L[-1]:
        x, d, H = [float(np.interp(s, L, P[:, k])) for k in range(3)]; e = 2.; xa, da = [float(np.interp(s + e, L, P[:, k]) - np.interp(s - e, L, P[:, k])) for k in range(2)]; l = math.hypot(xa, da); tx, tz = xa / l, -da / l; nx, nz = -tz, tx; foot = float(G(x + nx * 5, 100 - d + nz * 5)); hgt = max(H, 6.) ; big = hgt > 17; k = 'cliffA' if big or gc.random() < .45 else 'cliffB'; w0, h0 = (40.9, 10.04) if k == 'cliffA' else (20.2, 7.2)
        rows = 2 if hgt > 22 else 1; ww = 34 if big else (22 if k == 'cliffA' else 17)
        for j in range(rows):
            hh = hgt / rows * 1.22; yc = foot + hgt * (j + .5) / rows; push = (.6 - 1.5 * j + gc.normal() * .4); fr = frame(np.array([tx, 0, tz]), np.array([0, 1., 0]), np.array([nx, 0, nz])); sc = (ww / w0 * gc.uniform(.95, 1.15), hh / h0, ww / w0 * gc.uniform(1., 1.35)); at = lambda p: (x + nx * p, yc - .2, 100 - d + nz * p)
            for _ in range(12):
                if not hides(k, np.array(at(push)), fr, sc): break
                push -= .8
            else: continue
            put(k, *at(push), fr, sc, tint=gc.uniform(.3, .7))
        s += ww * .55
    # ledges of the ravine and the front chasm
    def ledge(line, w, y0, step, size, k='cliffB', skip=None, ease=0.):
        P = np.asarray(line, float); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]); s = 1.
        while s < L[-1]:
            x, d, _, rw = [float(np.interp(s, L, P[:, i])) for i in range(4)]; xa, da = [float(np.interp(s + 1, L, P[:, i]) - np.interp(s - 1, L, P[:, i])) for i in range(2)]; l = math.hypot(xa, da) + 1e-9; tx, tz = xa / l, -da / l
            for sd in (-1, 1):
                nx, nz = -tz * sd, tx * sd; r = rw + w
                for _ in range(24):
                    if float(G(x + nx * r, 100 - d + nz * r)) > y0 - 4: break
                    r += .35
                X, Z = x + nx * (r + .55 * size / 6), 100 - d + nz * (r + .55 * size / 6); top = float(G(x + nx * (r + 1.6), 100 - d + nz * (r + 1.6))); f = np.array([-nx, 0, -nz]); sx = np.cross([0, 1., 0], f); sc = size / 20.2 * g.uniform(.85, 1.2)
                if skip and skip(X, 100 - Z): continue
                put(k, X, top - 3.6 * sc * 1.5 - g.uniform(.05, .45), Z, qmul(frame(sx, np.array([0, 1., 0]), f), (0, 0, g.normal() * .05, 1)), (sc, sc * 1.55, sc), tint=g.uniform(.2, .8))
            s += step
    ledge(c.FORK, .3, 0, 3.0, 7.); ledge(c.VALLEY[:4], .4, 0, 5.0, 12.); ledge(c.RIVER[3:], .5, -5, 4.5, 8., skip=lambda x, d: d < 40)
    # ruins
    for x, d, H, a in c.ARCHES: put('arch', x, float(G(x, 100 - d)) - .15, 100 - d, yaw(a), H, tint=.5) if have['arch'] else None
    for x, d, H, a, lean in c.PILLARS: put('pillar', x, float(G(x, 100 - d)) - .1, 100 - d, qmul(yaw(a), (lean / 2, 0, 0, 1)), H, tint=.5) if have['pillar'] else None
    # the stone bridge over the chasm, with rocks set along both edges
    if have['deck']: put('deck', 0, 0, 0, (0, 0, 0, 1), 1., tint=.5)
    B = np.asarray(c.BRIDGE, float)
    for s in np.linspace(0, 1, 13):
        x, d = np.interp(s * (len(B) - 1), np.arange(len(B)), B[:, 0]), np.interp(s * (len(B) - 1), np.arange(len(B)), B[:, 1]); t = B[-1] - B[0]; t /= np.hypot(*t); nx, nd = -t[1], t[0]
        for sd in (-1, 1): r = 1.18 + g.uniform(-.12, .15); sz = g.uniform(.7, 1.25); put(('rockA', 'rockB', 'rockC')[g.integers(3)], x + nx * r * sd, -.35 - .42 * sz + g.normal() * .05 - .1 * abs(s - .5), 100 - (d + nd * r * sd), qmul(yaw(g.random() * 6.28), (g.normal() * .1, 0, g.normal() * .1, 1)), (sz * 1.2, sz * .95, sz * 1.2), moss=.95)
    # rocks named in the picture, then scattered ones
    for x, d, s, k in [(-6.0, 13.3, 1.15, 'rockB'), (-7.6, 14.3, 1.1, 'rockC'), (-6.7, 14.8, .9, 'rockA'), (-5.2, 15.1, .8, 'rockB'), (1.6, 11.6, .5, 'rockC'), (2.2, 12.6, .55, 'rockA'), (1.9, 10.2, .6, 'rockB'), (6.2, 16.2, .9, 'rockA'), (7.4, 14.8, 1.1, 'rockC'), (6.6, 12.2, .8, 'rockB'), (-8.4, 11.4, .8, 'rockA')]: put(k, x, float(G(x, 100 - d)) + .24 * s, 100 - d, tilt(nrm(x, 100 - d), g.random() * 6.28, .6), s, moss=.22)
    for _ in range(9000):
        if len(out['rockA']) + len(out['rockB']) + len(out['rockC']) > 760: break
        x, z = g.uniform(-124, 124, 2); y = float(G(x, z)); d = near(x, z); wet = M(2, x, z); p = .85 if wet > .25 else (.30 if nrm(x, z)[1] < .8 else .07)
        if d < 12 or g.random() > p or M(0, x, z) > .15 or ((x - c.MAGUS[0]) ** 2 + (z - 100 + c.MAGUS[1]) ** 2 < 9): continue
        s = .35 + g.random() ** 3 * (2.6 if d > 30 else 1.2); put(('rockA', 'rockB', 'rockC')[g.integers(3)], x, y + .02 * s, z, tilt(nrm(x, z), g.random() * 6.28, .7), s, moss=.25 if wet > .4 else None)
    # roots that run out from the two great trunks in front, and some over the ledges
    for x, d, s, a, pch, k in [(6.0, 21.3, (1.2, 1.1, 1.1), .7, .2, 'roots'), (-4.4, 57.5, (2.6, 2., 2.4), .5, .1, 'roots'), (-10.5, 60, (2.6, 2.2, 2.4), -.4, .1, 'roots'), (12.6, 49.5, (2.2, 2., 2.2), .2, .1, 'roots'), (21, 50, (2.2, 2., 2.2), 1.2, .1, 'roots')]:
        put(k, x, float(G(x, 100 - d)) + .28 * s[1], 100 - d, qmul(yaw(a), (0, 0, math.sin(pch / 2), math.cos(pch / 2))), s, moss=.8)
    half = float(np.abs(load('log', 0)[0][:, 0]).max())
    for x0, d0, x1, d1, th in [(-5.0, 15.6, -12.6, 18.8, 1.75), (-8.4, 13.2, -15.4, 18.6, 1.2), (3.6, 10.3, 12.4, 14.0, 1.75), (7.6, 15.6, 15., 19.2, 1.3), (6.2, 8.6, 13.6, 13.4, 1.45)]:  # tip, thick end at the tree, thickness
        L_ = math.hypot(x1 - x0, d1 - d0); y0, y1 = float(G(x0, 100 - d0)), float(G(x1, 100 - d1)) - .7; a = math.atan2(d1 - d0, x1 - x0); s = L_ / 2 / half; put('log', (x0 + x1) / 2, (y0 + y1) / 2 + .02, 100 - (d0 + d1) / 2, qmul(yaw(a), (0, 0, math.sin(math.atan2(y1 - y0, L_) / 2), math.cos(math.atan2(y1 - y0, L_) / 2))), (s, th * (.6 + .4 * s), th * (.6 + .4 * s)), moss=.42)
    # plants: only where the ground is green, open and not a path; thick close to the camera's ground
    def plants(k, n, lo, hi, size, need, close=1., seed=1, spread=0.):
        g2 = np.random.default_rng(seed); done = 0; f = c.fbm(256, 14, 3, seed + 40)
        for _ in range(n * 60):
            if done >= n: break
            r = lo + (hi - lo) * g2.random() ** close; a = g2.uniform(-1.0, 1.0) if g2.random() < .82 else g2.uniform(-3.14, 3.14); x, z = eye[0] + math.sin(a) * r, eye[2] - math.cos(a) * r
            if max(abs(x), abs(z)) > 125: continue
            gr, pa = M(1, x, z), M(0, x, z); u = f[int(np.clip(z + 128, 0, 255)), int(np.clip(x + 128, 0, 255))]
            if gr < need or pa > .12 or u < spread or ((x - c.MAGUS[0]) ** 2 + (z - 100 + c.MAGUS[1]) ** 2 < 1.1): continue
            if any(math.hypot(x - t[0], z - (100 - t[1])) < t[2] * 1.12 for t in c.TREES[:10]): continue
            nn = nrm(x, z)
            if nn[1] < .62: continue
            s = size[0] + (size[1] - size[0]) * g2.random(); put(k, x, float(G(x, z)) - .03 * s, z, tilt(nn, g2.random() * 6.28, .7), s); done += 1
    plants('grass', 2600, 5, 62, (.8, 1.5), .35, 1.25, 3); plants('fern', 560, 9, 110, (.55, 1.25), .3, 1.4, 4, .35); plants('flower', 90, 6, 26, (.45, .75), .4, 1.2, 5, .2)
    for x0, d0, rx, rd, n in [(-6.7, 8.6, 1.9, 1.7, 34), (-10.5, 11.5, 3.2, 2.4, 34), (7.6, 7.2, 1.6, 1.0, 14), (10.4, 10.4, 1.8, 1.2, 12), (-5.0, 16.2, 1.6, .9, 7), (2.3, 12.4, .5, .5, 3), (11.4, 21.5, 3., 2.4, 20), (-13.4, 17., 2., 1.4, 12), (9.6, 17.6, 2.6, 2.2, 26), (.3, 13.4, .35, .3, 3)]:  # the fern beds of the picture
        for _ in range(n): r, a = math.sqrt(g.random()), g.random() * 6.28; x, d = x0 + math.cos(a) * r * rx, d0 + math.sin(a) * r * rd; M(0, x, 100 - d) > .05 or G(x, 100 - d) < -3 or put('fern', x, float(G(x, 100 - d)) - .03, 100 - d, tilt(nrm(x, 100 - d), g.random() * 6.28, .7), g.uniform(.8, 1.5))
    for x0, d0, rx, rd, n in [(9.4, 17.6, 3.2, 3., 90), (6.4, 15.4, 1.6, 1.2, 26)]:  # the bank below the arch
        for _ in range(n): r, a = math.sqrt(g.random()), g.random() * 6.28; x, d = x0 + math.cos(a) * r * rx, d0 + math.sin(a) * r * rd; M(0, x, 100 - d) > .05 or G(x, 100 - d) < -3 or put('grass', x, float(G(x, 100 - d)) - .03, 100 - d, tilt(nrm(x, 100 - d), g.random() * 6.28, .7), g.uniform(.8, 1.5))
    for x, d, s in ((.25, 13.7, .42), (-.35, 12.9, .24), (-2.2, 15.9, .4)): put('rockC', x, float(G(x, 100 - d)) + .1 * s, 100 - d, tilt(nrm(x, 100 - d), x * 5, .6), s, moss=.5)  # stones where the bridge meets the bank
    for f in c.FALLS: put('fall', f['x'], f['foot'] - 1, 100 - f['d'], yaw(f['yaw']), (f['w'], f['top'] - f['foot'] + 1, 4. if f['top'] > 20 else 2.4))
    for j in range(16):
        for i in range(16): x, z = i * 16 - 128, j * 16 - 128; sub = h[j * 32:j * 32 + 33, i * 32:i * 32 + 33]; mid, half = float(sub.max() + sub.min()) / 2, float(sub.max() - sub.min()) / 2; big = max(16., math.hypot(11.4, half + 2) / 1.05); put('chunk', x, mid, z, (0, 0, 0, 1), (16, big, 16)); wet = m[j * 32:j * 32 + 32, i * 32:i * 32 + 32, 2].max() > .3; put('river', x, mid, z, (0, 0, 0, 1), (16, big, 16)) if wet else None
    if have['magus']: x, z = c.MAGUS[0], 100 - c.MAGUS[1]; y = float(G(x, z)) - .02; put('magus', x, y, z, yaw(-.16), 1., tint=.5); put('arms', x, y, z, yaw(-.16), 1., tint=.5) if have['arms'] else None
    sh = np.zeros((512, 512))  # how much stands on each spot: plants and rocks darken the ground around their feet for good
    for k, rad, am in (('grass', .5, .16), ('fern', .75, .34), ('flower', .4, .15), ('rockA', .55, .5), ('rockB', .6, .5), ('rockC', .55, .5), ('log', 1.2, .4), ('fir', .9, .45), ('pillar', .35, .5)):
        for r in out[k]: R_ = rad * max(r[7], r[9]) * 2 + .7; i, j = (r[0] + 128) * 2, (r[2] + 128) * 2; a, b_ = int(max(0, i - R_ - 1)), int(max(0, j - R_ - 1)); xx, yy = np.meshgrid(np.arange(a, min(512, a + int(2 * R_) + 3)), np.arange(b_, min(512, b_ + int(2 * R_) + 3))); sh[yy, xx] += am * np.clip(1 - np.hypot(xx - i, yy - j) / R_, 0, 1) if xx.size else 0
    m[..., 3] = np.exp(-sh); np.savez(f'{W}/world.npz', h=h, m=m, **{'k_' + k: np.array(v, np.float64).reshape(-1, 14) for k, v in out.items()}); print({k: len(v) for k, v in out.items()})
def rows(): z = np.load(f'{W}/world.npz'); return z['h'], z['m'], {k: z['k_' + k] for k in KINDS}
def turn(q, v): t = 2 * np.cross(q[..., :3], v); return v + q[..., 3:] * t + np.cross(q[..., :3], t)
DIM = (96, 32, 96); LOW, HIGH = np.array([-128., -26., -128.]), np.array([128., 70., 128.])
def light():
    """Sky seen and light bounced at 96 x 32 x 96 points. Leaves let half the light through. Two bounces."""
    import trimesh; from trimesh.ray.ray_pyembree import RayMeshIntersector; from scipy.ndimage import map_coordinates, distance_transform_edt; h, m, R = rows(); G = c.Ground(h); col = json.load(open(f'{W}/means.json')); V, F, A, L = [], [], [], []; n = 0; g = np.random.default_rng(2)
    a = np.linspace(-128, 127.4, 200); X, Z = np.meshgrid(a, a); P = np.stack([X, G(X, Z), Z], 2).reshape(-1, 3); q = np.arange(199)[:, None] * 200 + np.arange(199); I = np.stack([q, q + 200, q + 1, q + 1, q + 200, q + 201], -1).reshape(-1, 3); i, j = ((P[I].mean(1)[:, [0, 2]] + 128) * 2).astype(int).clip(0, 511).T; gr = m[j, i, 1:2]; V.append(P); F.append(I); A.append(np.array(col['ground']) * .9 * gr + (1 - gr) * np.array(col['cliffA']) * .7); L.append(np.zeros(len(I), bool)); n = len(P)
    for k in ('trunk', 'bridge', 'cliffA', 'cliffB', 'arch', 'pillar', 'deck', 'bough', 'fir', 'log', 'rockA', 'rockB', 'rockC'):
        if not len(R[k]): continue
        p, f = load(k, 2)
        for r in R[k]:
            if k[:4] == 'rock' and r[7] < .9: continue
            v = turn(r[3:7], p * r[7:10]) + r[:3]; V.append(v); F.append(f + n); n += len(v); L.append(np.full(len(f), k in ('bough', 'fir'))); A.append(np.broadcast_to(np.array(col[KINDS[k][0]]) * (1.3 if k in ('bough', 'fir') else 1), (len(f), 3)))
    V, F, A, L = (np.concatenate(x) for x in (V, F, A, L)); mesh = trimesh.Trimesh(V, F, process=False); ray = RayMeshIntersector(mesh); fn = np.asarray(mesh.face_normals); t0 = V[F[:, 0]]; print('traced scene', len(F), flush=True)
    def shoot(o, d, seed):  # first thing hit, leaves let some rays pass
        g = np.random.default_rng(seed); hit = np.full(len(o), -1); T = np.full(len(o), 1e9); live = np.arange(len(o)); o = o.copy(); base = np.zeros(len(o))
        for _ in range(4):
            if not len(live): break
            i = ray.intersects_first(o[live], d[live]); k = i >= 0; l, i = live[k], i[k]
            if not len(l): break
            den = (fn[i] * d[l]).sum(1); den = np.where(np.abs(den) < 1e-6, 1e-6, den); t = ((t0[i] - o[l]) * fn[i]).sum(1) / den; t = np.maximum(t, 0); s = L[i] & (g.random(len(l)) < .52); hit[l[~s]] = i[~s]; T[l[~s]] = base[l[~s]] + t[~s]; live = l[s]; base[live] += t[s] + .06; o[live] += d[live] * (t[s] + .06)[:, None]
        return hit, T
    nx, ny, nz = DIM; ax = [LOW[k] + (np.arange(DIM[k]) + .5) * (HIGH[k] - LOW[k]) / DIM[k] for k in range(3)]; gx, gy, gz = np.meshgrid(*ax, indexing='ij'); O = np.stack([gx, gy, gz], -1).reshape(-1, 3); nr = 40; k = np.arange(nr) + .5; ph = k * 2.399963; y = 1 - 2 * k / nr; r = np.sqrt(1 - y * y); D0 = np.stack([np.cos(ph) * r, y, np.sin(ph) * r], 1); S = c.SUN
    skyL = lambda d: np.where(d[:, 1] > -.02, .75 + .5 * np.clip(d @ np.array([.75, .66, 0]), 0, 1) ** 2, 0); ground = G(O[:, 0], O[:, 2]); air = O[:, 1] > ground - .6; idx = np.where(air)[0]; N = len(O); vis = np.zeros((N, 4)); hits = []; bad = np.zeros(N)
    for q in range(nr):  # one direction at a time, turned a little for each point so patterns do not line up
        a = (np.sin(idx * 12.9898) * 43758.5453) % 1 * 6.283; ca, sa = np.cos(a), np.sin(a); d = np.stack([D0[q, 0] * ca - D0[q, 2] * sa, np.full(len(idx), D0[q, 1]), D0[q, 0] * sa + D0[q, 2] * ca], 1); i, T = shoot(O[idx], d, q); s = np.where(i < 0, skyL(d), 0); vis[idx, 0] += s; vis[idx, 1:] += d * s[:, None]; k = i >= 0; back = k & ((fn[i] * d).sum(1) > 0) & ~L[i]; bad[idx] += back; e = idx[k]; hits.append((e, d[k].astype(np.float32), i[k], (O[e] + d[k] * T[k][:, None]).astype(np.float32)))
    vis[:, 1:] *= 2; vis /= nr; good = air & (bad < nr * .22); near_ = distance_transform_edt(~good.reshape(DIM), return_distances=False, return_indices=True); spread = lambda v: v.reshape(*DIM, -1)[tuple(near_)].reshape(N, -1); vis = spread(vis); print('sky', vis[:, 0].mean().round(3), 'usable', good.mean().round(3), flush=True)
    def sample(f, p, k): x = ((p - LOW) / (HIGH - LOW) * DIM - .5).T; return map_coordinates(f.reshape(*DIM, -1)[..., k], x, order=1, mode='nearest')
    SUNI, SKY = np.array([9.5, 7.9, 5.7]), np.array([.95, 1.18, 1.22]); bounce = np.zeros((N, 6)); lit = []
    for e, d, i, p in hits: nn = np.where(((fn[i] * d).sum(1) > 0)[:, None], -fn[i], fn[i]); c_ = nn @ S; k = c_ > 0; o = p[k] + nn[k] * .08; s = np.zeros(len(i)); s[k] = (shoot(o, np.broadcast_to(S, o.shape).copy(), 99)[0] < 0) * c_[k]; lit.append((nn, s))
    for b in range(2):
        L0, L1 = np.zeros((N, 3)), np.zeros((N, 3))
        for (e, d, i, p), (nn, s) in zip(hits, lit):
            pp = p + nn * 1.3; v = np.clip(sample(vis, pp, 0) + sum(sample(vis, pp, k + 1) * nn[:, k] for k in range(3)), 0, 2); rad = SUNI / math.pi * s[:, None] + SKY * v[:, None]
            if b: rad = rad + np.stack([sample(bounce, pp, k) for k in range(3)], 1)
            rad = rad * A[i]; np.add.at(L0, e, rad); np.add.at(L1, e, d * rad.mean(1, keepdims=True))
        bounce = spread(np.concatenate([L0 / nr, L1 / nr], 1)); print('bounce', b, bounce[:, :3].mean(0).round(4), flush=True)
    np.savez(f'{W}/light.npz', vis=vis.astype(np.float32), col=bounce[:, :3].astype(np.float32), dir=np.clip(bounce[:, 3:] / np.maximum(bounce[:, :3].mean(1, keepdims=True), 1e-5), -1, 1).astype(np.float32))
def crystal(R): f = f'{W}/tsgout/crystal.npz'; return [round(float(v), 3) for v in turn(R['magus'][0, 3:7], np.load(f)['at']) + R['magus'][0, :3]] if len(R['magus']) and os.path.exists(f) else None
def pack(out):
    h, m, R = rows(); VB, IB, kinds, inst = [], [], [], []; vc = ic = 0; mesh = {}
    src = {'river': 'chunk', 'sword': 'limb' if not os.path.exists(f'{W}/parts/sword.npz') else 'sword'}
    for i, (k, (layer, group, reach, moss)) in enumerate(KINDS.items()):
        f = src.get(k, k); f = f if os.path.exists(f'{W}/parts/{f}.npz') else 'rockA'
        if f not in mesh:
            z = np.load(f'{W}/parts/{f}.npz'); rec = []; P0 = z['P0']; ce = (P0.min(0) + P0.max(0)) / 2; rad = 0.
            for l in range(int(z['n'])):
                P, N, T, U, S, A, I = (z[f'{q}{l}'] for q in 'PNTUSAI'); v = np.zeros(len(P), dtype=[('p', '<f4', 3), ('n', 'i1', 4), ('t', 'i1', 4), ('u', '<f2', 2)]); v['p'] = P; v['n'][:, :3] = np.clip(np.round(N * 127), -127, 127); v['n'][:, 3] = np.clip(S * 127, 0, 127); v['t'][:, :3] = np.clip(np.round(T[:, :3] * 127), -127, 127); v['t'][:, 3] = np.sign(T[:, 3]) * np.clip(np.round(A * 127), 8, 127); v['u'] = U.astype(np.float16)
                VB.append(v.tobytes()); IB.append(I.astype('<u4').tobytes()); rec.append(dict(first=ic, count=len(I), base=vc)); vc += len(P); ic += len(I); rad = max(rad, float(np.linalg.norm(P - ce, axis=1).max()))
            mesh[f] = (ce, rad, rec)
        ce, rad, rec = mesh[f]; ce, rad = (np.array([.5, 0, .5]), 1.05) if f == 'chunk' else (ce, rad); r = R[k]; e = np.zeros((len(r), 12), '<f4')
        if len(r): e[:, :3] = r[:, :3]; e[:, 3] = (i | (r[:, 13].astype(np.uint32) << 8) | (np.clip(r[:, 11] * 255, 0, 255).astype(np.uint32) << 16) | (np.clip(r[:, 12] * 255, 0, 255).astype(np.uint32) << 24)).astype('<u4').view('<f4'); e[:, 4:8] = r[:, 3:7] / np.linalg.norm(r[:, 3:7], axis=1, keepdims=True); e[:, 8:11] = r[:, 7:10]; e[:, 11] = r[:, 10]
        inst.append(e.tobytes()); kinds.append(dict(name=k, layer=LAYERS.index(layer), group=group, center=[round(float(x), 3) for x in ce], radius=round(rad, 3), reach=list(reach), count=MOVING.get(k, len(r)), lods=rec))
    open(f'{out}/mesh.bin', 'wb').write(b''.join(VB) + b''.join(IB)); open(f'{out}/world.bin', 'wb').write(b''.join(inst)); q = np.clip((h - c.LO) / c.RANGE * 65535, 0, 65535).astype('<u2'); open(f'{out}/ground.bin', 'wb').write(q.tobytes() + (np.clip(m, 0, 1) * 255).astype(np.uint8).tobytes())
    z = np.load(f'{W}/light.npz'); order = lambda v: v.reshape(*DIM, -1).transpose(2, 1, 0, 3).reshape(-1, v.shape[-1]); sn = lambda v: np.clip(np.round(v * 127), -127, 127).astype(np.int8); col = np.maximum(order(z['col']), 0); ex = np.clip(np.ceil(np.log2(np.maximum(col.max(1), 1e-6) * 1.002)) , -15, 16); sc = 2. ** (ex - 9); r9 = np.clip(np.round(col / sc[:, None]), 0, 511).astype(np.uint32); rgbe = r9[:, 0] | r9[:, 1] << 9 | r9[:, 2] << 18 | (ex + 15).astype(np.uint32) << 27; d = np.concatenate([order(z['dir']), np.ones((len(col), 1))], 1)
    open(f'{out}/light.bin', 'wb').write(sn(np.clip(order(z['vis']), -1, 1)).tobytes() + sn(d).tobytes() + rgbe.astype('<u4').tobytes())
    json.dump(dict(vertexBytes=vc * 24, indexBytes=ic * 4, kinds=kinds, ground=dict(n=512, cell=.5, min=c.LO, range=c.RANGE), light=dict(dim=DIM, low=LOW.tolist(), high=HIGH.tolist()), eye=c.EYE, sun=[round(float(v), 5) for v in c.SUN], crystal=crystal(R), falls=c.FALLS, springs=c.SPRINGS, drains=c.DRAINS, river=[p[:2] + (p[2], p[3]) for p in c.RIVER]), open(f'{out}/meshes.json', 'w'), indent=1); print('static', sum(len(R[k]) for k in KINDS), {f: os.path.getsize(f'{out}/{f}') for f in ('mesh.bin', 'world.bin', 'ground.bin', 'light.bin')})
if __name__ == '__main__': place() if sys.argv[2] == 'place' else light() if sys.argv[2] == 'light' else pack(sys.argv[3])
