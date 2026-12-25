"""Where everything stands in the redwood canyon. All positions were measured from the reference picture:
a point at picture position (u, v) and depth d lies at x = (u - 1288) / 1554 * d, y = 4.04 + (805 - v) / 1554 * d (picture 2576 x 1449, 50 degrees high).
World: x right, y up, camera at z = 100 looking towards -z, so z = 100 - d. The magus stands at height 0. Pure numpy and scipy."""
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import zoom, gaussian_filter
N, CELL, LO, RANGE = 512, .5, -32., 128.
EYE = dict(pos=[0., 4.04, 100.], yaw=float(np.pi), pitch=.052, fov=50.)
SUN = np.array([.66, .70, -.30]) / np.linalg.norm([.66, .70, -.30])
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
def at(u, v, d): return ((u - 1288) / 1554 * d, 4.04 + (805 - v) / 1554 * d, 100 - d)
def fbm(n, f0, octaves, seed):
    g = np.random.default_rng(seed); out = np.zeros((n, n)); amp = 1.
    for o in range(octaves):
        f = f0 * 2 ** o; q = g.normal(size=(f + 3, f + 3)); c = np.linspace(0, f, n, endpoint=False) + 1; i = c.astype(int); t = c - i; t = t * t * (3 - 2 * t)
        r = q[i] * (1 - t)[:, None] + q[i + 1] * t[:, None]; out += amp * (r[:, i] * (1 - t) + r[:, i + 1] * t); amp *= .5
    return out
def line(pts, X, D):
    """Distance to a polyline, signed (+ on the left of its direction), and values carried along it."""
    P = np.asarray(pts, float); best = np.full(X.shape, 1e9); sign = np.ones(X.shape); val = np.zeros(X.shape + (P.shape[1] - 2,))
    for a, b in zip(P[:-1], P[1:]):
        e = b[:2] - a[:2]; L = e @ e; t = np.clip(((X - a[0]) * e[0] + (D - a[1]) * e[1]) / L, 0, 1); dx, dy = X - a[0] - e[0] * t, D - a[1] - e[1] * t; q = np.hypot(dx, dy); m = q < best - 1e-9
        s = np.sign(e[0] * dy - e[1] * dx); best = np.where(m, q, best); sign = np.where(m, np.where(s == 0, 1, s), sign); val = np.where(m[..., None], a[2:] + (b[2:] - a[2:]) * t[..., None], val)
    return best, sign, val
CONTROL = [(0, 0, .5), (-4, 6, .05), (0, 11.4, 0), (-1.5, 14.5, -.25), (-8, 13, .15), (-11, 15.5, .1), (-17.4, 22, .5), (-30, 8, 2.5), (-32, 24, 1.2), (-60, 10, 9), (-62, 40, 7), (-100, 20, 14), (-100, 60, 10), (-40, -10, 5), (0, -20, 2.5), (40, -10, 5), (100, -10, 16),
  (8, 12, .5), (4.5, 18, -.3), (2.6, 28, -1.3), (10, 23, -1.1), (15.5, 32, -2.4), (16.8, 20, .35), (12, 11, .9), (20, 9, 1.8), (32, 12, 3.4), (36, 32, 1.0), (54, 18, 8), (100, 20, 15), (16.7, 55, -5.2), (4, 34, -2.6), (9, 43, -4.4), (24, 43, -3.2), (26, 60, -3.6), (6, 57, -6.1), (3, 66, -6.4),
  (-16.8, 70, -6.6), (-7, 62, -5.9), (-26, 60, -6.2), (-23.6, 54, -5.9), (-14, 56, -6.0), (-2.5, 58, -6.2), (-38, 107, -7), (-12.5, 88, -7), (-44, 90, -3.2), (-60, 70, 1), (-8.8, 127, -6.6), (5, 110, -6.6), (19, 125, -1.6), (2, 150, -6), (14, 170, -5.8), (30, 100, -2), (-50, 122, -5.2), (-28, 130, -6), (0, 210, 4), (60, 210, 12), (-70, 210, 12), (100, 100, 6), (-100, 130, 4)]
CLIFF = [(-128, 52, 24), (-90, 74, 27), (-70, 104, 31), (-58, 128, 34), (-48, 137, 34), (-38, 139.5, 32), (-24, 146, 25), (-10, 158, 19), (6, 176, 13.5), (22, 181, 12), (32, 160, 12), (31, 120, 12), (25.5, 95, 11.5), (27, 78, 11.5), (34, 73, 11.8), (50, 69, 13), (64, 55, 13), (82, 38, 13), (128, 24, 14)]
RIVER = [(14, 172, -7, 3), (6, 130, -7.4, 3), (8, 95, -8.2, 2.8), (7.5, 74, -8.9, 2.2), (6.6, 61, -9.8, 1.9), (3, 53, -11.2, 1.9), (-3, 46, -14, 2.4), (-9, 38, -16.5, 4)]
VALLEY = [(-3.5, 25.5, -17, 6.2), (-10, 28.4, -18, 6.4), (-19, 38, -20, 6.2), (-40, 40, -22, 8.5), (-128, 38, -25, 10)]   # the misty drop behind the ledge
FORK = [(3.4, -14, -20, 2.6), (2.9, 4, -18, 2.0), (3.1, 9, -17.5, 1.75), (2.9, 13, -17, 1.6), (1.5, 16.4, -16.5, 1.25), (-.6, 20.5, -16.5, 2.4), (-3.5, 25.5, -17, 5)]   # the chasm at the front, under the stone bridge
PATH = [(-9, 2), (-5.2, 6), (-3.3, 9.6), (-1.6, 12.4), (-.5, 14.9), (1.4, 16.5), (3.4, 17.6), (5.6, 19), (8.2, 22), (12, 26.8), (15.4, 31.6), (20, 38), (23, 50)]
BRIDGE = [(-.9, 14.9), (.3, 15.6), (1.5, 16.5), (2.7, 17.2), (3.9, 17.9)]
FALLS = [dict(x=-52.6, d=132.6, top=28.2, foot=-6.0, w=9.2, yaw=.62), dict(x=35.2, d=71.6, top=10.7, foot=-3.2, w=4.0, yaw=-.12), dict(x=13.6, d=177.6, top=6.4, foot=-7, w=4.4, yaw=0.)]
SPRINGS = [(14, -70, 8, .012), (13.6, -72, 5, .02), (-50.5, -27, 9, .010), (35, 31.5, 6, .008)]  # x, z, radius (cells), depth added each sixtieth of a second
DRAINS = [(-122, 62, 26, .5), (-70, 62, 14, .02), (20, 127, 12, .5)]
def terrain():
    """Ground height (512 x 512, half a metre per cell) and four maps: path, green, wet, open (1 = nothing overhead)."""
    ax = np.arange(N) * CELL - 128; X, Z = np.meshgrid(ax, ax); D = 100 - Z; C = np.array(CONTROL, float); g = np.linspace(0, N - 1, 65) * CELL - 128; gx, gz = np.meshgrid(g, g)
    base = RBFInterpolator(C[:, :2], C[:, 2], kernel='thin_plate_spline', smoothing=.4)(np.stack([gx.ravel(), 100 - gz.ravel()], 1)).reshape(65, 65); h = zoom(base, (N - 1) / 64 + 1e-9, order=3)[:N, :N]
    if h.shape != (N, N): h = np.pad(h, ((0, N - h.shape[0]), (0, N - h.shape[1])), 'edge')
    n1, n2, n3 = fbm(N, 6, 5, 1), fbm(N, 40, 3, 2), fbm(N, 18, 4, 5); near = st(26, 8, np.hypot(X - 1, D - 12)); rough = 1 - .85 * near; h = h + (n1 * .55 + n2 * .10) * rough + n2 * .045
    d, s, v = line(CLIFF, X, D); q = d * s + n3 * .9 + n1 * .4; up = st(1.2, 4.2, q); step = st(5, 9, q + n1 * 2) * 3.0
    cliff = v[..., 0] * up + (step + np.clip(q - 3, 0, 60) * .16) * (q > 0); talus = 3.2 * st(9, 0, np.abs(q)) * (q < 0) * (D > 60); h = h + cliff + talus * (1 + .6 * n2)
    whole = h.copy()  # before the river and the chasms are cut
    for L, k in ((RIVER, 1.4), (VALLEY, 9.), (FORK, 16.)):
        d, _, v = line(L, X, D); w = v[..., 1] * (1 + (.16 if L is RIVER else .10) * n3) + n2 * .1; h = np.minimum(h, v[..., 0] + np.maximum(0, d - w) * k + n2 * .25)
    for f in FALLS:  # a pool worn into the foot of each waterfall
        sx, sz = np.sin(f['yaw']), np.cos(f['yaw']); q = np.hypot((X - f['x'] - sx * f['w'] * .75), (D - f['d'] + sz * f['w'] * .75) * 1.1) - f['w'] * .85; h = np.minimum(h, f['foot'] - .9 + np.maximum(0, q) * 1.3 + 40 * st(.4, 1.6, -((X - f['x']) * sx - (D - f['d']) * sz) - .2))
    for x, d, r, *_ in TREES:  # every redwood stands on a firm mound of its own
        q = np.hypot(X - x, D - d); i, j = int(np.clip((x + 128) * 2, 0, N - 1)), int(np.clip((228 - d) * 2, 0, N - 1)); ring = (q > r * 1.2) & (q < r * 2.6); y = np.percentile(h[ring], 72) if ring.any() else h[j, i]; w = st(r * 3.0, r * 2.0, q); h = np.where(h < y, h + (y - h) * w, h + (np.minimum(h, y + .5 * r) - h) * w)
    pd, _, _ = line(PATH, X, D); path = st(1.55, .75, pd + n2 * .26 + n3 * .14 - .75 * st(17, 11, np.hypot(X, D))); over = path; path = path * (h > -9); flat = gaussian_filter(np.where(near > .02, np.maximum(h, whole - .35), h), 2); h = h * (1 - .7 * path * near) + (flat - .05) * .7 * path * near
    gy, gxx = np.gradient(h, CELL); slope = np.hypot(gy, gxx); rd, _, rv = line(RIVER, X, D); wet = st(6, 1.5, rd - rv[..., 1]) * (h < rv[..., 0] + 2.2)
    for f in FALLS: wet = np.maximum(wet, st(13, 4, np.hypot(X - f['x'], D - f['d'] + 4)))
    green = st(1.15, .55, slope) * (1 - path) * (1 - .8 * wet) * np.clip(.86 + .3 * n3, 0, 1); return h.astype(np.float32), np.stack([over, green, wet, np.ones_like(h)], 2).astype(np.float32)
class Ground:
    def __init__(s, h): s.h = h
    def __call__(s, x, z):
        u = np.clip((np.asarray(x) + 128) / CELL, 0, N - 1.001); v = np.clip((np.asarray(z) + 128) / CELL, 0, N - 1.001); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j; h = s.h
        return (h[j, i] * (1 - a) + h[j, i + 1] * a) * (1 - b) + (h[j + 1, i] * (1 - a) + h[j + 1, i + 1] * a) * b
def quat(yaw, pitch=0., roll=0.):
    cy, sy, cp, sp, cr, sr = [f(a / 2) for a in (yaw, pitch, roll) for f in (np.cos, np.sin)]; return (cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr, cy * cp * sr - sy * sp * cr, cy * cp * cr + sy * sp * sr)
# Redwoods: x, depth, trunk radius, turn, mesh. The first eight are the ones in the picture.
TREES = [(-18.9, 22.5, 3.45, 0., 'trunk'), (18.1, 19.6, 3.25, 2.4, 'trunk'), (-16.8, 70, 3.4, 0., 'trunk'), (16.7, 55, 3.3, 0., 'bridge'), (-8.8, 127, 2.9, 1.9, 'trunk'), (19, 125, 2.75, 3.9, 'trunk'), (-44, 88, 3.6, 5.1, 'trunk'), (45, 112, 2.9, .9, 'trunk'), (50.5, 90, 3.4, 2.9, 'trunk'), (-61, 165, 2.6, 4., 'trunk'),
  (-27, 172, 2.6, 1., 'trunk'), (-5, 190, 2.5, 2., 'trunk'), (27, 196, 2.7, 3., 'trunk'), (43, 168, 2.8, 4.5, 'trunk'), (62, 140, 3, 5.5, 'trunk'), (-40, 197, 2.8, .4, 'trunk'), (-82, 150, 3, 1.4, 'trunk'), (76, 108, 3.1, 2.2, 'trunk'), (-72, 66, 3.1, 3.3, 'trunk'), (4, 160, 2.2, 5., 'trunk'), (60, 188, 2.8, .2, 'trunk'), (-14, 215, 2.8, 2., 'trunk'), (14, 220, 2.6, 1., 'trunk'),
  (44, 34, 3.2, 1.2, 'trunk'), (38, 6, 3, 4.2, 'trunk'), (64, 62, 3., 5., 'trunk'), (72, 26, 3.3, 3., 'trunk'), (-40, 44, 3.1, 2.6, 'trunk'), (-42, 6, 3.2, 1.1, 'trunk'), (96, 60, 3, 0., 'trunk'), (-100, 100, 3, 0., 'trunk'), (100, 150, 3, 1., 'trunk'), (29.4, 35.5, 3.0, 1.3, 'trunk'), (36.5, 44, 3.3, 2.2, 'trunk'), (74, 142, 3.1, .4, 'trunk'), (88, 168, 3.0, 1.9, 'trunk'), (29, 20, 3.0, 2., 'trunk'), (-24.5, 101, 2.7, 1., 'trunk'), (-14.5, 152, 2.7, 3., 'trunk')]
# Small firs: x, depth, height
MAGUS = (-2.5, 11.4)  # x, depth
GAPS = [(-1.2, 87.5, 4.2, 4.2), (13, 74, 4.5, 4), (17, 47, 5, 7), (-15, 32, 5, 7), (8, 50.5, 8, 3), (-25, 36, 9, 4)]  # sunlit places on the ground: x, z, half width, half depth
FIRS = [(-17.4, 31, 8.0), (19.9, 32.5, 7.4), (17.3, 41, 2.6), (22.6, 47, 3.4), (-1.6, 101, 6.5), (1.4, 104, 4.2), (32.8, 79, 8.4), (36.6, 86, 9.6), (41.5, 80, 7), (29.6, 84, 6), (45.5, 76, 9.5), (55, 72, 9), (39, 98, 9), (-61, 134, 9), (-55, 142, 8), (-40, 143, 7), (-36, 146, 10), (-30, 148, 8), (-20, 154, 9), (-12, 163, 8), (-66, 120, 9), (-73, 112, 10), (12, 186, 8), (2, 182, 9), (-28, 34, 6), (-26, 78, 5), (-52, 78, 7), (8, 118, 6), (30, 112, 8), (24.5, 66, 3.5), (-21, 100, 6)]
ARCHES = [(15.6, 32, 4.9, -.12), (-36.6, 107, 7.4, .16), (-40.6, 106.4, 7.2, .16), (-12.6, 88, 8.6, .3)]  # x, depth, height, turn
PILLARS = [(-23.7, 54, 4.4, .3, .1), (-6.9, 67, 5.4, .6, .06), (9.3, 61, 2.6, 1., 0), (8.35, 25, 1.35, .3, .03), (9.35, 24.6, 2.05, .9, .08), (-30, 92, 3, 0, 0), (6.4, 28.5, .8, 1.5, .2)]
