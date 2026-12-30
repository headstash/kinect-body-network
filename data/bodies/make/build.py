# Two realistic adult bodies from MPFB (MakeHuman's data, CC0), each slider a shape key: blend + glb + pictures.
# Run by build.sh, which gives Blender a profile of its own with MPFB in it.
import bpy, math, os, sys, numpy as np
from mathutils import Vector
from bl_ext.user_default.mpfb.services import HumanService, TargetService
from bl_ext.user_default.mpfb.services.locationservice import LocationService
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = LocationService.get_mpfb_data('targets')
PEOPLE = {'man': dict(gender=1.0, height=.55, proportions=.75), 'woman': dict(gender=0.0, height=.5, proportions=.75)}
MACRO = {'muscle +': dict(muscle=1.0), 'muscle -': dict(muscle=0.0), 'weight +': dict(weight=1.0), 'weight -': dict(weight=0.0), 'older': dict(age=1.0)}
both = lambda p: [f'{p[0]}/{s}-{p[1]}' for s in 'lr']
DETAIL = {'shoulders': both(('arms', 'upperarm-shoulder-muscle')), 'upper arms': both(('arms', 'upperarm-muscle')),
  'forearms': both(('arms', 'lowerarm-muscle')), 'chest': ['torso/torso-muscle-pectoral'], 'back': ['torso/torso-muscle-dorsi'],
  'v shape': ['torso/torso-vshape'], 'stomach tone': ['stomach/stomach-tone'], 'thighs': both(('legs', 'upperleg-muscle')),
  'calves': both(('legs', 'lowerleg-muscle'))}

def macro(**kw):
    d = TargetService.get_default_macro_info_dict(); d.update(kw); return d
def mixed(o):
    kb = o.data.shape_keys.key_blocks; n = len(o.data.vertices)
    def co(k):
        a = np.empty(n * 3, np.float32); k.data.foreach_get('co', a); return a.reshape(-1, 3)
    base = co(kb[0]); r = base.copy()
    for k in kb[1:]: r += (co(k) - base) * k.value
    return r
def human(**kw):
    return HumanService.create_human(feet_on_ground=False, macro_detail_dict=macro(**kw))
def body_mask(o):
    names = {o.vertex_groups[n].index for n in ('body', 'helper-l-eye', 'helper-r-eye')}
    return np.array([any(g.group in names for g in v.groups) for v in o.data.vertices])
def mat(name, col, rough):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; return m

def build(name, who):
    o = human(**who); base = mixed(o); keep = body_mask(o)
    ground = lambda c: c - np.array([0, 0, c[keep][:, 2].min()], np.float32)
    keys = {}
    for k, ch in MACRO.items():
        h = human(**{**who, **ch}); keys[k] = ground(mixed(h)); bpy.data.objects.remove(h)
    for k, files in DETAIL.items():
        for sign, end in (('+', 'incr'), ('-', 'decr')):
            c = base.copy()
            for f in files:
                t = human(**who); before = mixed(t)
                TargetService.load_target(t, os.path.join(TARGETS, f'{f}-{end}.target.gz'), weight=1.0)
                c += mixed(t) - before; bpy.data.objects.remove(t)
            assert np.abs(c - base).max() > 1e-4, (k, sign)
            keys[f'{k} {sign}'] = ground(c)
    base = ground(base)
    # one plain mesh of the base, the skeleton fitted to it, then the sliders
    o.shape_key_clear(); o.data.vertices.foreach_set('co', base.ravel()); o.data.update()
    rig = HumanService.add_builtin_rig(o, 'game_engine')
    o.name = o.data.name = name; rig.name = rig.data.name = name + ' skeleton'
    o.shape_key_add(name='Basis')
    for k, c in keys.items():
        s = o.shape_key_add(name=k, from_mix=False); s.data.foreach_set('co', c.ravel()); s.value = 0
    # shorts, a top and eyes are only materials on the skin
    o.data.materials.clear()
    for m in (mat('skin', (.55, .33, .24), .45), mat('clothes', (.03, .035, .045), .7), mat('eyes', (.75, .75, .75), .15)): o.data.materials.append(m)
    gn = {g.index: g.name for g in o.vertex_groups}; bones = {b.name for b in rig.data.bones}
    dom = []
    for v in o.data.vertices:
        w = [(g.weight, gn[g.group]) for g in v.groups if gn[g.group] in bones]; dom.append(max(w)[1] if w else '')
    eye = {o.vertex_groups[n].index for n in ('helper-l-eye', 'helper-r-eye')}
    H = base[keep][:, 2].max()
    for p in o.data.polygons:
        z = p.center.z / H; d = dom[p.vertices[0]]
        if any(g.group in eye for g in o.data.vertices[p.vertices[0]].groups): p.material_index = 2
        elif d.startswith(('pelvis', 'thigh', 'spine')) and .40 < z < .575: p.material_index = 1
        elif name == 'woman' and d.startswith(('spine', 'clavicle', 'upperarm')) and .675 < z < .79 and abs(p.center.x) < .19: p.material_index = 1
        p.use_smooth = True
    for m in [m for m in o.modifiers if m.type == 'MASK']: o.modifiers.remove(m)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(~keep)[0]], context='VERTS'); bm.to_mesh(o.data); bm.free()
    for g in list(o.vertex_groups):
        if g.name not in bones: o.vertex_groups.remove(g)
    print('BUILT', name, len(o.data.vertices), 'height', round(float(H), 3), list(keys))
    return o, rig

def light():
    s = bpy.context.scene; s.render.engine = 'CYCLES'; s.cycles.device = 'CPU'; s.cycles.samples = 48; s.cycles.use_denoising = True
    s.render.threads_mode = 'FIXED'; s.render.threads = 12; s.view_settings.view_transform = 'AgX'
    w = s.world or bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (.05, .055, .065, 1)
    for loc, e, size in (((-3, -2.5, 3.2), 260, .8), ((3.5, -1, 2.2), 90, 1), ((1.5, 3, 3), 200, 1)):
        l = bpy.data.lights.new('l', 'AREA'); l.energy = e; l.size = size; ob = bpy.data.objects.new('l', l); s.collection.objects.link(ob)
        ob.location = loc; ob.rotation_euler = (Vector((0, 0, 1.1)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    c = bpy.data.cameras.new('c'); c.type = 'ORTHO'; c.ortho_scale = 2.0; co = bpy.data.objects.new('c', c); s.collection.objects.link(co)
    co.location = (0, -6, .93); co.rotation_euler = (math.pi / 2, 0, 0); s.camera = co
    s.render.resolution_x, s.render.resolution_y = 660, 1000

args = sys.argv[sys.argv.index('--') + 1:]
name = args[0]
bpy.ops.wm.read_homefile(use_empty=True)
o, rig = build(name, PEOPLE[name])
kb = o.data.shape_keys.key_blocks
bpy.ops.export_scene.gltf(filepath=f'{OUT}/{name}.glb', export_format='GLB', export_morph=True, export_morph_normal=True, export_skins=True, export_animations=False, export_apply=False)
sub = o.modifiers.new('smooth', 'SUBSURF'); sub.levels = 1; sub.render_levels = 2
bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/{name}.blend')
light()
allup = {f'{k} +': .8 for k in DETAIL}
SHOTS = [('1 least muscle', {'muscle -': 1}, 0), ('2 middle', {}, 0), ('3 most muscle', {'muscle +': 1}, 0),
         ('4 most and each part up', {'muscle +': 1, **allup}, 0), ('5 same from behind', {'muscle +': 1, **allup}, 155), ('6 heavy', {'weight +': 1}, 0)]
for t, v, turn in SHOTS:
    for k in kb[1:]: k.value = v.get(k.name, 0)
    rig.rotation_euler = (0, 0, math.radians(turn))
    bpy.context.scene.render.filepath = f'{OUT}/pictures/{name} {t}.png'; bpy.ops.render.render(write_still=True)
