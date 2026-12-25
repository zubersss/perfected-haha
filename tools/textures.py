"""Picture layers for the canyon, one cached file each: python -I tools/textures.py <work dir> layer <name> ...   |   pack <web/data>
Colour (rgb + cut-out, ASTC 6x6) and surface (normal xy, roughness, occlusion, ASTC 5x5). Scans: Poly Haven and ambientCG (CC0); ivy and lichen: the user's own pictures."""
import sys, os, glob, json; import numpy as np; from PIL import Image
W = os.path.abspath(sys.argv[1]); A, G, C = W + '/assets', W + '/acg', W + '/cut'; R = 1020; os.makedirs(W + '/layers', exist_ok=True)
LAYERS = ['bark', 'ground', 'path', 'cliffA', 'cliffB', 'rock', 'moss', 'fir', 'fern', 'boulder', 'water', 'ivy', 'lichen', 'grass', 'flower', 'root', 'stone', 'magus', 'weapons', 'litter']; GRID = {'fir': (2, 2), 'ivy': (2, 2), 'lichen': (4, 1), 'grass': (4, 4), 'fern': (2, 2), 'flower': (3, 3)}; CUT = {'fir', 'fern', 'ivy', 'lichen', 'grass', 'flower'}
def im(p, mode='RGB', size=R):
    i = Image.open(p)
    if i.mode.startswith('I'): return np.asarray(Image.fromarray(np.asarray(i).astype(np.float32) / 65535).resize((size, size), Image.BILINEAR)).clip(0, 1)
    return np.asarray(i.convert(mode).resize((size, size), Image.LANCZOS), np.float32) / 255
def find(i, k): return next(iter(sorted(glob.glob(f'{A}/{i}/textures/*{k}*'))), None)
def ph(i, alpha=None, pre=''):
    c, n = im(find(i, pre + '_diff')), im(find(i, pre + '_nor_gl')); one = lambda k, v: im(find(i, k), 'L') if find(i, k) else np.full((R, R), v, np.float32); arm = im(find(i, pre + '_arm')) if find(i, pre + '_arm') else np.stack([one('_ao', 1.), one('_rough', .8), one('_none', 0.)], 2)
    a = np.ones((R, R, 1), np.float32) if alpha is None else im(alpha, 'L')[..., None]; return np.concatenate([c, a], 2), np.concatenate([n[..., :2], arm[..., 1:2], arm[..., 0:1]], 2)
def acg(i):
    f = lambda k, m='RGB': im(glob.glob(f'{G}/{i}/*_{k}.jpg')[0], m); return np.concatenate([f('Color'), f('Displacement', 'L')[..., None]], 2), np.concatenate([f('NormalGL')[..., :2], f('Roughness', 'L')[..., None], f('AmbientOcclusion', 'L')[..., None]], 2)
def fill(c, a):
    w, col = a.copy(), c * a
    for k in range(8):
        s = 2 ** (k + 1); f = lambda x: np.asarray(Image.fromarray(x).resize((max(1, R // s),) * 2, Image.BOX).resize((R, R), Image.BILINEAR)); cw = f(w[..., 0])[..., None]; cc = np.stack([f(col[..., i]) for i in range(3)], 2); c = np.where(a > .5, c, np.where(cw > 1e-3, cc / np.maximum(cw, 1e-3), c)); a = np.maximum(a, (cw > 1e-3) * 1.).astype(np.float32)
    return c.astype(np.float32)
def bumps(c, a, k=2.2):  # a soft surface for pictures that came without one
    g = c.mean(2) * a[..., 0]; g = np.asarray(Image.fromarray(g).resize((R // 2, R // 2), Image.BOX).resize((R, R), Image.BICUBIC)); dy, dx = np.gradient(g); n = np.stack([-dx * R * .012 * k, dy * R * .012 * k, np.ones_like(g)], 2); n /= np.linalg.norm(n, axis=2, keepdims=True); return n[..., :2] * .5 + .5
def cut(col, nrm=None, rough=.6):
    c = im(f'{C}/{col}.png', 'RGBA'); a = c[..., 3:]; c3 = fill(np.where(a > .02, c[..., :3], 0).astype(np.float32), (a > .5).astype(np.float32)); n = im(f'{C}/{nrm}.png', 'RGBA')[..., :2] if nrm else bumps(c3, a); n = n * a + .5 * (1 - a); return np.concatenate([c3, a], 2), np.concatenate([n, np.full_like(a, rough), np.full_like(a, .95)], 2)
def alpha_of(i): return next(iter(sorted(glob.glob(f'{A}/{i}/alpha*.png') + glob.glob(f'{A}/{i}/textures/*alpha*'))), None)
def leaf(i):
    c, n = ph(i, alpha_of(i)); c[..., :3] = fill(np.where(c[..., 3:] > .3, c[..., :3], 0).astype(np.float32), (c[..., 3:] > .5).astype(np.float32)); return c, n
def flower():  # the celandine, its petals turned white as in the picture
    c, n = leaf('celandine_01'); r, g, b = c[..., 0], c[..., 1], c[..., 2]; y = np.clip((r - .55) * 6, 0, 1) * np.clip((r - b - .25) * 6, 0, 1); w = (r * .9 + .08)[..., None] * np.array([1., .99, .94]); c[..., :3] = c[..., :3] * (1 - y[..., None]) + w * y[..., None]; return c, n
def tall(x, nx, ny):  # the picture repeated nx times across and ny times down
    return np.stack([np.tile(np.asarray(Image.fromarray(x[..., k].astype(np.float32)).resize((R // nx, R // ny), Image.LANCZOS)), (ny, nx)) for k in range(x.shape[2])], 2)
def bark():
    """Redwood: long plates and deep furrows from one scanned bark, fibres from another, coloured by depth. The model stretches it 2.4 times along the trunk."""
    from scipy.ndimage import gaussian_filter as blur; B = W + '/barks/x_Bark001/Bark001_1K-JPG_'; f = lambda k, m: im(B + k + '.jpg', m); d = f('Displacement', 'L'); lo, hi = np.percentile(d, 2), np.percentile(d, 98); d = np.clip((d - lo) / (hi - lo), 0, 1); wrap = dict(mode='wrap'); c2, n2 = ph('japanese_cedar_bark'); c2, n2 = tall(c2[..., :3], 2, 3), tall(n2[..., :2], 2, 3); fib = c2.mean(2); fib = (fib - blur(fib, 14, **wrap)); fib = np.clip(fib / (2.5 * fib.std()), -1, 1)
    c3 = im(W + '/barks/bark_brown_02.jpg').mean(2); c3 = c3 - blur(c3, 18, **wrap); c3 = np.clip(c3 / (2.5 * c3.std()), -1, 1); long = blur(d, (16, 1.2), **wrap); long = np.clip((long - np.percentile(long, 4)) / (np.percentile(long, 92) - np.percentile(long, 4)), 0, 1); h = np.clip(.62 * long + .26 * d + .12 + .10 * c3 + .07 * fib, 0, 1)
    dy, dx = np.gradient(np.pad(h, 4, mode='wrap')); dx, dy = (blur(v, .7)[4:-4, 4:-4] for v in (dx, dy)); n = np.stack([-dx * 15 + (n2[..., 0] - .5) * .8, dy * 6 + (n2[..., 1] - .5) * .5, np.ones_like(h)], 2); n /= np.linalg.norm(n, axis=2, keepdims=True); ao = np.clip(1 - 1.6 * np.maximum(0, blur(h, 9, **wrap) - h), .25, 1) * (.45 + .55 * np.clip(h * 1.7, 0, 1))
    stops = np.array([[.085, .058, .045], [.235, .155, .115], [.42, .295, .225], [.585, .465, .375]]); x = np.array([0, .32, .68, 1.]); hue = blur(c2, (40, 6, 0), **wrap); hue = hue / hue.mean((0, 1)); col = np.stack([np.interp(h, x, stops[:, k]) for k in range(3)], 2) * (1 + .22 * fib[..., None]) * (1 + .30 * c3[..., None]) * np.clip(hue, .8, 1.25); return np.concatenate([np.clip(col, 0, 1), h[..., None]], 2).astype(np.float32), np.concatenate([n[..., :2] * .5 + .5, np.clip(.93 - .1 * h, 0, 1)[..., None], ao[..., None]], 2).astype(np.float32)
def solid(i):
    c, n = ph(i); d = c[..., :3].mean(2); lo, hi = np.percentile(d, 2), np.percentile(d, 98); c[..., 3] = np.clip((d - lo) / (hi - lo), 0, 1) * .6 + .4 * n[..., 3]; return c, n
def baked(n): z = np.load(f'{W}/tsgout/{n}.tex.npz'); return z['c'].astype(np.float32), z['n'].astype(np.float32)
MAKE = dict(bark=bark, ground=lambda: acg('Ground037'), path=lambda: solid('rocky_trail'), cliffA=lambda: solid('coastal_cliff_02'), cliffB=lambda: solid('namaqualand_cliff_02'), rock=lambda: solid('rock_moss_set_01'), moss=lambda: acg('Moss001'), fir=lambda: cut('fir_color', 'fir_normal', .58), fern=lambda: leaf('fern_02'), boulder=lambda: solid('boulder_01'), water=lambda: solid('damp_sand'),
  ivy=lambda: cut('ivy', None, .66), lichen=lambda: cut('lichen', None, .85), grass=lambda: leaf('grass_medium_01'), flower=flower, root=lambda: solid('root_cluster_01'), stone=lambda: solid('rock_wall_15'), magus=lambda: baked('magus'), weapons=lambda: baked('weapons'), litter=lambda: solid('forest_ground_04'))
def encode(name):
    import astc_encoder as E; col, nrm = MAKE[name](); out = {}
    for w, x, b in (('c', col, 6), ('n', nrm, 5)):
        srgb = w == 'c'; cur = x.astype(np.float32).copy(); cur[..., :3] = cur[..., :3] ** 2.2 if srgb else cur[..., :3]; s = R; ctx = E.ASTCContext(E.ASTCConfig(E.ASTCProfile.LDR_SRGB if srgb else E.ASTCProfile.LDR, b, b, 1, 60)); sw = E.ASTCSwizzle.from_str('RGBA'); m = 0
        while s >= 1:
            y = cur.copy(); y[..., :3] = np.clip(y[..., :3], 0, 1) ** (1 / 2.2) if srgb else y[..., :3]
            if srgb and name in CUT and 4 < s < R:  # leaves stay as dense far away as they are up close, each picture on the sheet for itself
                nx, ny = GRID.get(name, (1, 1))
                for cy in range(ny):
                    for cx in range(nx):
                        q = (slice(cy * s // ny, max(cy * s // ny + 1, (cy + 1) * s // ny)), slice(cx * s // nx, max(cx * s // nx + 1, (cx + 1) * s // nx))); Q = (slice(cy * R // ny, (cy + 1) * R // ny), slice(cx * R // nx, (cx + 1) * R // nx)); cover = (x[Q][..., 3] > .5).mean() * 1.06; lo, hi = .2, 30.
                        for _ in range(16): k = (lo + hi) / 2; lo, hi = (k, hi) if (np.clip(y[q][..., 3] * k, 0, 1) > .5).mean() < cover else (lo, k)
                        y[q + (3,)] = np.clip(y[q][..., 3] * hi ** .85, 0, 1)
            out[f'{w}{m}'] = np.frombuffer(ctx.compress(E.ASTCImage(E.ASTCType.U8, s, s, 1, (np.clip(y, 0, 1) * 255 + .5).astype(np.uint8).tobytes()), sw), np.uint8); m += 1; s //= 2
            if s: cur = np.stack([np.asarray(Image.fromarray(cur[..., k]).resize((s, s), Image.BOX)) for k in range(4)], 2)
    c = col[..., :3] ** 2.2; k = col[..., 3] > .5 if name in CUT else np.ones((R, R), bool); np.savez(f'{W}/layers/{name}.npz', mips=m, mean=c[k].mean(0), **out); Image.fromarray((np.clip(np.concatenate([col[::2, ::2, :3] * (col[::2, ::2, 3:] if name in CUT else 1), np.dstack([nrm[::2, ::2, :2], np.ones((510, 510))])], 1), 0, 1) * 255).astype(np.uint8)).save(f'{W}/layers/{name}.jpg'); print(name, 'mean', np.round(c[k].mean(0), 3), flush=True)
if __name__ == '__main__':
    if sys.argv[2] == 'layer':
        for n in sys.argv[3:]: encode(n)
    else:
        out = sys.argv[3]; have = [n for n in LAYERS if os.path.exists(f'{W}/layers/{n}.npz')]; z = {n: np.load(f'{W}/layers/{n if n in have else "stone"}.npz') for n in LAYERS}; info = {'layers': LAYERS, 'mean': [[round(float(v), 4) for v in z[n]['mean']] for n in LAYERS]}
        for w, f, b in (('c', 'color', 6), ('n', 'surface', 5)): mips = int(z['bark']['mips']); open(f'{out}/{f}.bin', 'wb').write(b''.join(z[n][f'{w}{m}'].tobytes() for m in range(mips) for n in LAYERS)); info[f] = {'size': R, 'layers': len(LAYERS), 'mips': mips, 'block': b}
        json.dump(info, open(f'{out}/textures.json', 'w'), indent=1); print('missing (stone stands in):', [n for n in LAYERS if n not in have], {f: os.path.getsize(f'{out}/{f}.bin') for f in ('color', 'surface')})
