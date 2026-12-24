"""Photograph scanned fir saplings (real needle geometry) onto a leaf-card atlas.
usage: python -I tools/cards.py <assets dir> <out dir>    -> card_color.png (RGBA), card_normal.png"""
import bpy, sys, os
A, OUT = [os.path.abspath(p) for p in sys.argv[-2:]]
RES = 1024
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=f'{A}/fir_sapling/fir_sapling.gltf')
sc = bpy.context.scene
obs = {o.name: o for o in bpy.data.objects if o.type == 'MESH'}
# atlas: a = left half (512x1024), b = right top, c = right bottom. World units: atlas is 1 x 1.
place = {'fir_sapling_a': (0.25, 0.5, 0.5, 1.0), 'fir_sapling_b': (0.75, 0.75, 0.5, 0.5), 'fir_sapling_c': (0.75, 0.25, 0.5, 0.5)}
for n, (cx, cy, w, h) in place.items():
    o = obs[n]; o.parent = None; o.rotation_mode = 'XYZ'
    bb = [v.co for v in o.data.vertices]; lo = [min(v[i] for v in bb) for i in range(3)]; hi = [max(v[i] for v in bb) for i in range(3)]
    s = 0.97 * min(w / (hi[0] - lo[0]), h / (hi[2] - lo[2]))
    o.scale = (s, s, s); o.rotation_euler = (0, 0, 0)
    o.location = (cx - s * (lo[0] + hi[0]) / 2, 0, cy - s * (lo[2] + hi[2]) / 2)
cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; cam.ortho_scale = 1; cam.clip_end = 20
co = bpy.data.objects.new('c', cam); co.location = (0.5, -5, 0.5); co.rotation_euler = (1.5707963, 0, 0); sc.collection.objects.link(co); sc.camera = co
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 12; sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0; sc.cycles.transparent_max_bounces = 8
sc.render.resolution_x = sc.render.resolution_y = RES; sc.render.film_transparent = True; sc.view_settings.view_transform = 'Raw'
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'; sc.render.image_settings.color_depth = '8'
mats = [m for m in bpy.data.materials if m.node_tree]
def emit(m, normal):
    nt = m.node_tree; out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); e = nt.nodes.new('ShaderNodeEmission')
    if normal:
        g = nt.nodes.new('ShaderNodeNewGeometry'); v = nt.nodes.new('ShaderNodeVectorTransform'); v.vector_type = 'NORMAL'; v.convert_from = 'WORLD'; v.convert_to = 'CAMERA'
        a = nt.nodes.new('ShaderNodeVectorMath'); a.operation = 'MULTIPLY_ADD'; a.inputs[1].default_value = (0.5, 0.5, -0.5); a.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(g.outputs['Normal'], v.inputs[0]); nt.links.new(v.outputs[0], a.inputs[0]); nt.links.new(a.outputs[0], e.inputs[0])
    else:
        t = next(n for n in nt.nodes if n.type == 'TEX_IMAGE' and 'diff' in n.image.name); t.image.colorspace_settings.name = 'Non-Color'; nt.links.new(t.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], out.inputs[0])
for normal, name in ((False, 'card_color.png'), (True, 'card_normal.png')):
    for m in mats: emit(m, normal)
    sc.render.filepath = f'{OUT}/{name}'; bpy.ops.render.render(write_still=True)
