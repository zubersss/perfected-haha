"""Draw every fetched clip as nine poses from the side, and flag broken data. usage: python -I tools/check_mocap.py <clone dir> <out dir>"""
import json, sys, os, numpy as np
from PIL import Image, ImageDraw
M = .056444  # one unit of this conversion in metres
def load(p):
    names, par, off, chan, stack, t = [], [], [], [], [], open(p).read().split('MOTION'); end = False
    for l in t[0].splitlines():
        w = l.split()
        if not w: continue
        if w[0] in ('ROOT', 'JOINT', 'End'): names.append(w[1] if w[0] != 'End' else names[stack[-1]] + 'End'); par.append(stack[-1] if stack else -1); chan.append([]); off.append([0, 0, 0]); cur = len(names) - 1
        elif w[0] == '{': stack.append(cur)
        elif w[0] == '}': stack.pop()
        elif w[0] == 'OFFSET': off[cur] = [float(x) for x in w[1:4]]
        elif w[0] == 'CHANNELS': chan[cur] = w[2:]
    r = t[1].strip().splitlines(); dt = float(r[1].split()[-1]); return names, par, np.array(off), chan, dt, np.array([[float(x) for x in l.split()] for l in r[2:]])
def rot(a, d):
    a = np.radians(d); c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a); return a, c, s, z, o
def R(ax, deg):
    _, c, s, z, o = rot(ax, deg); m = {'X': [o, z, z, z, c, -s, z, s, c], 'Y': [c, z, s, z, o, z, -s, z, c], 'Z': [c, -s, z, s, c, z, z, z, o]}[ax]; return np.stack(m, -1).reshape(-1, 3, 3)
def calm(R3, most=8):
    """Foot markers were often lost while running, so the ankle flicks for a few frames. Find frames that stand out from their neighbours and turn smoothly across them."""
    from numpy import linalg as L
    q = np.zeros((len(R3), 4)); m = R3; K = np.zeros((len(R3), 4, 4))  # quaternion as the largest eigenvector, which has no flips
    K[:, 0, 0] = m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]; K[:, 1, 1] = m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2]; K[:, 2, 2] = m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]; K[:, 3, 3] = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i, j, v in ((0, 1, m[:, 0, 1] + m[:, 1, 0]), (0, 2, m[:, 0, 2] + m[:, 2, 0]), (1, 2, m[:, 1, 2] + m[:, 2, 1]), (0, 3, m[:, 2, 1] - m[:, 1, 2]), (1, 3, m[:, 0, 2] - m[:, 2, 0]), (2, 3, m[:, 1, 0] - m[:, 0, 1])): K[:, i, j] = K[:, j, i] = v
    q = L.eigh(K)[1][:, :, 3]
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] *= -1
    step = np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1))); jump = np.flatnonzero(step > most)
    bad = np.zeros(len(q), bool)
    for i in jump: bad[max(0, i - 2):i + 4] = True
    good = ~bad
    if not bad.any() or good.sum() < 4: return R3, 0
    for k in range(4): q[bad, k] = np.interp(np.flatnonzero(bad), np.flatnonzero(good), q[good, k])
    q /= L.norm(q, axis=1)[:, None]; x, y, z, w = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3), int(bad.sum())
def pose(p):
    names, par, off, chan, dt, F = load(p); n = len(F); P = np.zeros((n, len(names), 3)); G = np.zeros((n, len(names), 3, 3)); k = 0
    for j in range(len(names)):
        r, t = np.broadcast_to(np.eye(3), (n, 3, 3)), np.broadcast_to(off[j], (n, 3)).copy()
        for c in chan[j]:
            if 'position' in c: t[:, 'XYZ'.index(c[0])] += F[:, k]
            else: r = r @ R(c[0], F[:, k])
            k += 1
        if names[j] in ('LeftFoot', 'RightFoot', 'LeftToeBase', 'RightToeBase'): r = calm(np.array(r))[0]
        q = par[j]; G[:, j] = r if q < 0 else G[:, q] @ r; P[:, j] = t if q < 0 else P[:, q] + (G[:, q] @ t[..., None])[..., 0]
    return names, par, P * M, G, dt
cfg, src, out = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mocap.json')))['clips'], sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); rows, H, W = [], 150, 1080
for use, ids in cfg.items():
    for c in ids:
        names, par, P, G, dt = pose(f"{src}/data/{int(c.split('_')[0]):03d}/{c}.bvh"); P, G = P[1:], G[1:]  # the first frame of this conversion is a T-pose
        I = names.index; v = np.linalg.norm(np.diff(P, axis=0), axis=2) / dt; path = np.linalg.norm(np.diff(P[::12, 0][:, [0, 2]], axis=0), axis=1).sum(); sec = len(P) * dt; go = np.linalg.norm(P[-1, 0, [0, 2]] - P[0, 0, [0, 2]]); mid = len(P) // 2
        side = P[mid, I('LeftUpLeg')] - P[mid, I('RightUpLeg')]; side[1] = 0; side /= np.linalg.norm(side); f = np.array([side[2], 0, -side[0]]); d = P[-1, 0] - P[0, 0]; d[1] = 0; fwd = d / np.linalg.norm(d) if go > 1.5 else f
        if go <= 1.5: fwd = f * .8 + side * .6; fwd /= np.linalg.norm(fwd)
        bad = (['jump in the data %.0f m/s' % v.max()] if v.max() > 25 else []) + (['not a number'] if not np.isfinite(P).all() else []); tall = P[:, I('Head'), 1].max() - P[..., 1].min()
        im = Image.new('RGB', (W, H), (246, 244, 238)); g = ImageDraw.Draw(im); lo = P[..., 1].min(); s = 56
        for k in range(9):
            q = P[int((k + .5) / 9 * len(P))]; x0 = 190 + k * 100; X = (q - q[0]) @ fwd * s + x0; Y = H - 12 - (q[:, 1] - lo) * s
            for j, p in enumerate(par):
                if p >= 0: nm = names[j]; g.line((X[p], Y[p], X[j], Y[j]), fill=(40, 90, 60) if 'Left' in nm or nm[0] == 'L' and nm[1].isupper() else (170, 90, 40) if 'Right' in nm or nm[0] == 'R' and nm[1].isupper() else (30, 30, 30), width=3)
        g.line((130, H - 12, W, H - 12), fill=(180, 175, 165)); g.multiline_text((6, 8), f"{use}\n{c}\n{sec:.1f} s\n{path / sec:.1f} m/s\n" + '\n'.join(bad), fill=(0, 0, 0)); rows.append(im); print(f"{use:22} {c:7} {sec:5.1f} s  {path / sec:4.1f} m/s  height {tall:.2f} m  fastest joint {v.max():5.1f} m/s  {' '.join(bad)}")
for i in range(0, len(rows), 12):
    part = rows[i:i + 12]; sh = Image.new('RGB', (W, H * len(part)), 'white'); [sh.paste(r, (0, k * H)) for k, r in enumerate(part)]; sh.save(f'{out}/clips{i // 12}.png')
