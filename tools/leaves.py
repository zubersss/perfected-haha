"""Photograph boughs of the scanned 9 m fir (real needles) onto one atlas of four cells.
usage: python -I tools/leaves.py <assets dir> <out dir>   -> fir_color.png (RGBA), fir_normal.png
Cells (1 x 1 atlas, y up): bottom left, bottom right, top left = boughs seen from above, stem at the bottom edge; top right = the whole tree from the side."""
import bpy, sys, os, math
import numpy as np
A, OUT = [os.path.abspath(p) for p in sys.argv[-2:]]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=f'{A}/fir_sapling_medium/fir_sapling_medium.gltf'); sc = bpy.context.scene
src = {o.name.split('_LOD')[0][-1]: o for o in bpy.data.objects if o.type == 'MESH'}
def bough(o, z0, z1, mid, half, cell, turn):
    """Keep only the needles and wood in one wedge of one height band, lay the bough flat with its stem at the bottom of the cell."""
    c = o.copy(); c.data = o.data.copy(); sc.collection.objects.link(c); c.parent = None; me = c.data; n = len(me.vertices); P = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3)
    a = np.arctan2(P[:, 1], P[:, 0]); d = np.abs((a - math.radians(mid) + np.pi) % (2 * np.pi) - np.pi); r = np.hypot(P[:, 0], P[:, 1]); keep = (P[:, 2] > z0) & (P[:, 2] < z1) & (d < math.radians(half)) & (r > .12)
    import bmesh; bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v, k in zip(bm.verts, keep) if not k], context='VERTS'); bm.to_mesh(me); bm.free()
    P = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3); t = math.pi / 2 - math.radians(mid); R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); Q = P[:, :2] @ R.T; lo, hi = Q.min(0), Q.max(0)
    s = .485 / max(hi[1], (hi[0] - lo[0])); c.rotation_mode = 'XYZ'; c.rotation_euler = (0, 0, t); c.scale = (s, s, s); c.location = (cell[0] + .25 - s * (lo[0] + hi[0]) / 2, cell[1] + .006, -s * z0); print('bough', len(P), round(s, 3), lo.round(2), hi.round(2))
cells = [bough(src['a'], 3.6, 5.7, -8, 34, (0, 0), 0), bough(src['a'], 3.4, 5.4, 232, 36, (.5, 0), 0), bough(src['a'], 2.2, 4.4, -112, 34, (0, .5), 0)]
t = src['b']; t.parent = None; P = np.empty(len(t.data.vertices) * 3, np.float32); t.data.vertices.foreach_get('co', P); P = P.reshape(-1, 3); lo, hi = P.min(0), P.max(0); s = .485 / (hi[2] - lo[2]); t.rotation_mode = 'XYZ'; t.rotation_euler = (-math.pi / 2, 0, 0); t.scale = (s, s, s); t.location = (.75 - s * (lo[0] + hi[0]) / 2, .505 - s * lo[2], 0)
for k in 'ac': src[k].hide_render = True
cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; cam.ortho_scale = 1; cam.clip_end = 40; co = bpy.data.objects.new('c', cam); co.location = (.5, .5, 10); sc.collection.objects.link(co); sc.camera = co
sc.render.engine = 'CYCLES'; sc.cycles.samples = 10; sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0; sc.cycles.transparent_max_bounces = 8; sc.render.film_transparent = True; sc.view_settings.view_transform = 'Raw'; sc.render.resolution_x = sc.render.resolution_y = 1020
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
def emit(m, normal):
    nt = m.node_tree; out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); e = nt.nodes.new('ShaderNodeEmission')
    if normal:
        g = nt.nodes.new('ShaderNodeNewGeometry'); a = nt.nodes.new('ShaderNodeVectorMath'); a.operation = 'MULTIPLY_ADD'; a.inputs[1].default_value = (.5, .5, .5); a.inputs[2].default_value = (.5, .5, .5); nt.links.new(g.outputs['Normal'], a.inputs[0]); nt.links.new(a.outputs[0], e.inputs[0])
    else:
        t = next(n for n in nt.nodes if n.type == 'TEX_IMAGE' and 'diff' in n.image.name); t.image.colorspace_settings.name = 'Non-Color'; nt.links.new(t.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], out.inputs[0])
for normal, name in ((False, 'fir_color.png'), (True, 'fir_normal.png')):
    for m in bpy.data.materials:
        if m.node_tree and m.users: emit(m, normal)
    sc.render.filepath = f'{OUT}/{name}'; bpy.ops.render.render(write_still=True)
