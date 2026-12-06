"""ClariCase destination objects, rendered in Blender (Cycles).

Eleven team objects share one material family (clear and smoked glass with
spectral "fire", chrome, brushed titanium, champagne metal) and one lighting
world: the same deep-space nebula, star field and studio strips that the live
three.js sculpture reflects (mode "env" bakes that world to an equirect HDR).

Run:
  Blender -b --factory-startup --python space_objects.py -- --mode preview --out DIR
  Blender -b --factory-startup --python space_objects.py -- --mode turntable --out DIR
  Blender -b --factory-startup --python space_objects.py -- --mode env --out DIR

Coordinates: Blender Z is up and the viewer looks from -Y, which matches the
three.js scene (three (x, y, z) == Blender (x, -z, y)).
"""

import argparse
import math
import os
import sys
from math import cos, pi, radians, sin

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--mode", default="preview", choices=["preview", "turntable", "env", "sculpture"])
parser.add_argument("--out", required=True)
parser.add_argument("--only", default="")
parser.add_argument("--res", type=int, default=0)
parser.add_argument("--samples", type=int, default=0)
parser.add_argument("--frames", type=int, default=36)
parser.add_argument("--sweep", type=float, default=24.0)
args = parser.parse_args(argv)

TEAMS = ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11"]
LENS = 70.0
ELEVATION = 12.0
FILL = 0.92


def hexcolor(value, scale=1.0):
    r, g, b = ((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return (lin[0] * scale, lin[1] * scale, lin[2] * scale, 1.0)


# --------------------------------------------------------------------------
# Scene, render settings, world
# --------------------------------------------------------------------------


def setup_scene(res, samples, transparent=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type == "METAL"
        scene.cycles.device = "GPU"
    except Exception as error:  # CPU still works, only slower
        print("GPU unavailable:", error)
    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.004
    c.use_denoising = True
    try:
        c.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    c.max_bounces = 32
    c.transmission_bounces = 32
    c.glossy_bounces = 16
    c.diffuse_bounces = 4
    c.transparent_max_bounces = 16
    c.sample_clamp_indirect = 12
    c.blur_glossy = 0.2
    c.caustics_reflective = True
    c.caustics_refractive = True
    scene.render.film_transparent = transparent
    try:
        c.film_transparent_glass = False
    except Exception:
        pass
    scene.render.filter_size = 1.0
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    settings = scene.render.image_settings
    settings.file_format = "PNG"
    settings.color_mode = "RGBA"
    settings.color_depth = "16"
    settings.compression = 15
    view = scene.view_settings
    view.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            view.look = look
            break
        except Exception:
            continue
    view.exposure = 0.35
    return scene


def build_world(scene):
    world = bpy.data.worlds.new("ClariCase Space")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputWorld")
    bg = N.new("ShaderNodeBackground")
    L.new(bg.outputs[0], out.inputs["Surface"])
    coord = N.new("ShaderNodeTexCoord")
    direction = coord.outputs["Generated"]

    def math_node(op, a=None, b=None):
        m = N.new("ShaderNodeMath")
        m.operation = op
        for index, value in ((0, a), (1, b)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                m.inputs[index].default_value = value
            else:
                L.new(value, m.inputs[index])
        return m.outputs[0]

    def mix(blend):
        node = N.new("ShaderNodeMix")
        node.data_type = "RGBA"
        node.blend_type = blend
        node.inputs["Factor"].default_value = 1.0
        colour_in = [s for s in node.inputs if s.type == "RGBA"]
        colour_out = [s for s in node.outputs if s.type == "RGBA"][0]
        return colour_in[0], colour_in[1], colour_out, node

    # Nebula: soft violet clouds, densest up and to the left of the viewer
    # and in a band behind, a few warm wisps; the rest is near-black space.
    noise = N.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.7
    noise.inputs["Detail"].default_value = 12.0
    noise.inputs["Roughness"].default_value = 0.62
    noise.inputs["Distortion"].default_value = 0.35
    L.new(direction, noise.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.38, (0, 0, 0, 1)
    els[1].position, els[1].color = 0.86, (0.42, 0.33, 0.85, 1)
    for pos, col in [(0.5, (0.010, 0.008, 0.028, 1)), (0.62, (0.05, 0.032, 0.13, 1)), (0.74, (0.15, 0.10, 0.36, 1))]:
        e = els.new(pos)
        e.color = col
    L.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    mask_noise = N.new("ShaderNodeTexNoise")
    mask_noise.inputs["Scale"].default_value = 0.65
    mask_noise.inputs["Detail"].default_value = 2.0
    L.new(direction, mask_noise.inputs["Vector"])
    mask = N.new("ShaderNodeMapRange")
    mask.inputs["From Min"].default_value = 0.42
    mask.inputs["From Max"].default_value = 0.72
    L.new(mask_noise.outputs["Fac"], mask.inputs["Value"])

    neb_a, neb_b, neb_out, _ = mix("MULTIPLY")
    L.new(ramp.outputs["Color"], neb_a)
    L.new(mask.outputs["Result"], neb_b)

    # Warm wisp in the lower right, like the three.js backdrop's warm lobe.
    warm_noise = N.new("ShaderNodeTexNoise")
    warm_noise.inputs["Scale"].default_value = 2.6
    warm_noise.inputs["Detail"].default_value = 8.0
    L.new(direction, warm_noise.inputs["Vector"])
    warm_dir = N.new("ShaderNodeVectorMath")
    warm_dir.operation = "DOT_PRODUCT"
    L.new(direction, warm_dir.inputs[0])
    warm_dir.inputs[1].default_value = (0.62, -0.55, -0.56)
    warm_lobe = math_node("POWER", warm_dir.outputs["Value"], 6.0)
    warm_lobe = math_node("MULTIPLY", warm_lobe, warm_noise.outputs["Fac"])
    warm_lobe = math_node("MULTIPLY", warm_lobe, 0.35)
    warm_a, warm_b, warm_out, warm_node = mix("MIX")
    warm_a.default_value = (0, 0, 0, 1)
    warm_b.default_value = (0.75, 0.42, 0.22, 1)
    L.new(warm_lobe, warm_node.inputs["Factor"])

    # Stars: two Voronoi layers, a dense faint one and a sparse bright one.
    def stars(scale, size, threshold, gain):
        v = N.new("ShaderNodeTexVoronoi")
        v.feature = "F1"
        v.inputs["Scale"].default_value = scale
        v.inputs["Randomness"].default_value = 1.0
        L.new(direction, v.inputs["Vector"])
        d = N.new("ShaderNodeMapRange")
        d.inputs["From Min"].default_value = size
        d.inputs["From Max"].default_value = 0.0
        L.new(v.outputs["Distance"], d.inputs["Value"])
        sep = N.new("ShaderNodeSeparateColor")
        L.new(v.outputs["Color"], sep.inputs[0])
        pick = N.new("ShaderNodeMapRange")
        pick.inputs["From Min"].default_value = threshold
        pick.inputs["From Max"].default_value = 1.0
        L.new(sep.outputs[0], pick.inputs["Value"])
        bright = math_node("POWER", pick.outputs["Result"], 2.0)
        star = math_node("MULTIPLY", d.outputs["Result"], bright)
        star = math_node("POWER", star, 1.6)
        return math_node("MULTIPLY", star, gain)

    star_sum = math_node("ADD", stars(140.0, 0.16, 0.55, 3.0), stars(48.0, 0.07, 0.93, 22.0))
    star_a, star_b, star_out, _ = mix("MULTIPLY")
    star_a.default_value = (0.86, 0.86, 1.0, 1)
    star_value = N.new("ShaderNodeCombineColor")
    for i in range(3):
        L.new(star_sum, star_value.inputs[i])
    L.new(star_value.outputs[0], star_b)

    add1_a, add1_b, add1_out, _ = mix("ADD")
    L.new(neb_out, add1_a)
    L.new(warm_out, add1_b)
    add2_a, add2_b, add2_out, _ = mix("ADD")
    L.new(add1_out, add2_a)
    L.new(star_out, add2_b)
    base_a, base_b, base_out, _ = mix("ADD")
    base_b.default_value = hexcolor(0x07090E)
    L.new(add2_out, base_a)
    L.new(base_out, bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    return world


def look_at(obj, target=(0, 0, 0), up="Y"):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", up).to_euler()


def add_strips(scene, camera_visible, gain=1.0):
    """The same four radiance strips as the three.js studio (now Blender-made)."""
    strips = [
        ((3.8, 1.5), (0, -3.4, 3.6), 0xE2E6FF, 3.0),
        ((0.65, 5.5), (-3.8, -0.8, 0.4), 0xB1A3FF, 2.5),
        ((0.45, 4.0), (3.8, -1.0, -0.8), 0xFFCFA8, 1.6),
        ((1.1, 3.5), (0.4, 3.8, 0.8), 0x809BC8, 0.8),
    ]
    made = []
    for i, (size, pos, color, strength) in enumerate(strips):
        bpy.ops.mesh.primitive_plane_add(size=1, location=pos)
        plane = bpy.context.active_object
        plane.name = f"Strip{i}"
        plane.scale = (size[0], size[1], 1)
        # Planes face +Z; point that face at the origin.
        direction = Vector((0, 0, 0)) - plane.location
        plane.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
        mat = bpy.data.materials.new(f"Strip{i}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = hexcolor(color)
        em.inputs["Strength"].default_value = strength * gain
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        plane.data.materials.append(mat)
        plane.visible_camera = camera_visible
        plane.visible_shadow = False
        made.append(plane)
    return made


def add_nebula_backdrop():
    """The live scene puts a violet nebula behind the glass; so does this one.
    Seen only through refraction and reflection, never by the camera."""
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0.6, 6.5, 0.8))
    plane = bpy.context.active_object
    plane.name = "NebulaBackdrop"
    plane.scale = (18, 14, 1)
    plane.rotation_euler = (radians(90), 0, 0)
    mat, N, L, out = _new_material("NebulaBackdrop")
    tc = N.new("ShaderNodeTexCoord")
    grad = N.new("ShaderNodeTexGradient")
    grad.gradient_type = "SPHERICAL"
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.1, 2.1, 2.1)
    mp.inputs["Location"].default_value = (-0.05, 0.08, 0)
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    L.new(mp.outputs[0], grad.inputs["Vector"])
    noise = N.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 10
    noise.inputs["Roughness"].default_value = 0.6
    L.new(tc.outputs["Object"], noise.inputs["Vector"])
    shape = N.new("ShaderNodeMath")
    shape.operation = "MULTIPLY"
    L.new(grad.outputs["Fac"], shape.inputs[0])
    L.new(noise.outputs["Fac"], shape.inputs[1])
    ramp = N.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0, 0, 0, 1)
    els[1].position, els[1].color = 0.62, (0.55, 0.46, 1.0, 1)
    for pos, col in [(0.12, (0.012, 0.01, 0.03, 1)), (0.28, (0.07, 0.05, 0.2, 1)), (0.45, (0.24, 0.18, 0.58, 1))]:
        e = els.new(pos)
        e.color = col
    L.new(shape.outputs[0], ramp.inputs["Fac"])
    em = N.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.6
    L.new(ramp.outputs["Color"], em.inputs["Color"])
    L.new(em.outputs[0], out.inputs["Surface"])
    plane.data.materials.append(mat)
    plane.visible_camera = False
    plane.visible_shadow = False
    return plane


def add_front_softbox():
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0.8, -9.5, 2.6))
    plane = bpy.context.active_object
    plane.name = "FrontSoftbox"
    plane.scale = (9, 4.5, 1)
    direction = Vector((0, 0, 0)) - plane.location
    plane.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    mat, N, L, out = _new_material("FrontSoftbox")
    tc = N.new("ShaderNodeTexCoord")
    grad = N.new("ShaderNodeTexGradient")
    grad.gradient_type = "SPHERICAL"
    L.new(tc.outputs["Object"], grad.inputs["Vector"])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.78, 0.76, 1.0, 1)
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.85
    L.new(grad.outputs["Fac"], mul.inputs[0])
    L.new(mul.outputs[0], em.inputs["Strength"])
    L.new(em.outputs[0], out.inputs["Surface"])
    plane.data.materials.append(mat)
    plane.visible_camera = False
    plane.visible_shadow = False


def add_lights():
    """Key, violet rim and warm fill: the live scene's lights, rebuilt as area lights."""
    rig = [
        ("Key", (-3.0, -5.0, 4.0), 0xE9E7FF, 900.0, 0.7),
        ("Rim", (3.2, 1.6, 1.3), 0x8D88FF, 520.0, 1.4),
        ("RimLeft", (-3.4, 2.2, 0.6), 0xB1A3FF, 260.0, 1.0),
        ("Warm", (-3.0, -2.0, -2.2), 0xFFCBAA, 160.0, 0.9),
        ("Glint", (2.2, -4.2, 2.8), 0xFFFFFF, 140.0, 0.12),
    ]
    for name, pos, color, power, size in rig:
        data = bpy.data.lights.new(name, "AREA")
        data.energy = power
        data.size = size
        data.color = hexcolor(color)[:3]
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        obj.location = pos
        look_at(obj)
        obj.visible_camera = False


def add_camera(scene, res):
    data = bpy.data.cameras.new("Camera")
    data.lens = LENS
    data.sensor_width = 36
    data.sensor_fit = "HORIZONTAL"
    cam = bpy.data.objects.new("Camera", data)
    bpy.context.collection.objects.link(cam)
    half = math.atan(18 / LENS)
    distance = 1.0 / math.sin(half * FILL)
    e = radians(ELEVATION)
    cam.location = (0, -distance * cos(e), distance * sin(e))
    look_at(cam)
    scene.camera = cam
    return cam


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------


def _new_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    out = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
    return m, m.node_tree.nodes, m.node_tree.links, out


def glass(name, tint=(1, 1, 1), rough=0.0, ior=1.5, spread=0.03, absorb=None, density=0.0, glow=None, glow_strength=0.0):
    """Clear glass with spectral fire: three glass lobes, one per primary,
    each with its own index of refraction."""
    m, N, L, out = _new_material(name)
    lobes = []
    for k, channel in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
        g = N.new("ShaderNodeBsdfGlass")
        try:
            g.distribution = "MULTI_GGX"
        except Exception:
            pass
        g.inputs["Color"].default_value = (tint[0] * channel[0], tint[1] * channel[1], tint[2] * channel[2], 1)
        g.inputs["Roughness"].default_value = rough
        g.inputs["IOR"].default_value = ior + (k - 1) * spread
        lobes.append(g)
    a = N.new("ShaderNodeAddShader")
    L.new(lobes[0].outputs[0], a.inputs[0])
    L.new(lobes[1].outputs[0], a.inputs[1])
    b = N.new("ShaderNodeAddShader")
    L.new(a.outputs[0], b.inputs[0])
    L.new(lobes[2].outputs[0], b.inputs[1])
    surface = b.outputs[0]
    if glow:
        em = N.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = glow
        em.inputs["Strength"].default_value = glow_strength
        fres = N.new("ShaderNodeLayerWeight")
        fres.inputs["Blend"].default_value = 0.35
        mul = N.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = glow_strength
        L.new(fres.outputs["Facing"], mul.inputs[0])
        L.new(mul.outputs[0], em.inputs["Strength"])
        c = N.new("ShaderNodeAddShader")
        L.new(surface, c.inputs[0])
        L.new(em.outputs[0], c.inputs[1])
        surface = c.outputs[0]
    L.new(surface, out.inputs["Surface"])
    if absorb and density > 0:
        vol = N.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = absorb
        vol.inputs["Density"].default_value = density
        L.new(vol.outputs[0], out.inputs["Volume"])
    return m


def metal(name, base, rough=0.08, aniso=0.0, brushed=0.0, coat=0.0):
    m, N, L, out = _new_material(name)
    p = N.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = base
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = rough
    p.inputs["Anisotropic"].default_value = aniso
    if coat:
        p.inputs["Coat Weight"].default_value = coat
        p.inputs["Coat Roughness"].default_value = 0.02
    if brushed:
        tc = N.new("ShaderNodeTexCoord")
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.5, 420.0, 420.0)
        L.new(tc.outputs["Object"], mp.inputs["Vector"])
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 3.0
        nz.inputs["Detail"].default_value = 6.0
        L.new(mp.outputs[0], nz.inputs["Vector"])
        bump = N.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = brushed
        bump.inputs["Distance"].default_value = 0.002
        L.new(nz.outputs["Fac"], bump.inputs["Height"])
        L.new(bump.outputs["Normal"], p.inputs["Normal"])
    L.new(p.outputs[0], out.inputs["Surface"])
    return m


def lacquer(name, base, rough=0.18, coat=1.0, sheen=0.0):
    m, N, L, out = _new_material(name)
    p = N.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = base
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.03
    if sheen:
        p.inputs["Sheen Weight"].default_value = sheen
        p.inputs["Sheen Tint"].default_value = (0.8, 0.72, 1.0, 1)
    L.new(p.outputs[0], out.inputs["Surface"])
    return m


def emission(name, color, strength):
    m, N, L, out = _new_material(name)
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    L.new(em.outputs[0], out.inputs["Surface"])
    return m


def materials():
    return {
        "glass": glass("Glass", tint=(0.97, 0.96, 1.0), ior=1.5, spread=0.035),
        "glass_lilac": glass(
            "LilacGlass", tint=(0.9, 0.86, 1.0), ior=1.52, spread=0.03, absorb=(0.72, 0.6, 1.0, 1), density=0.9,
            glow=(0.62, 0.55, 1.0, 1), glow_strength=0.35,
        ),
        "glass_smoke": glass(
            "SmokedGlass", tint=(0.92, 0.9, 1.0), ior=1.52, spread=0.025, absorb=(0.32, 0.26, 0.48, 1), density=3.2,
        ),
        "frost": glass(
            "FrostedGlass", tint=(0.93, 0.9, 1.0), rough=0.2, ior=1.5, spread=0.02, absorb=(0.82, 0.74, 1.0, 1), density=0.6,
        ),
        "chrome": metal("Chrome", (0.93, 0.93, 0.97, 1), rough=0.05),
        "titanium": metal("Titanium", (0.74, 0.72, 0.82, 1), rough=0.16, aniso=0.75, brushed=0.06),
        "steel": metal("Steel", (0.72, 0.72, 0.78, 1), rough=0.14, aniso=0.4, brushed=0.04),
        "champagne": metal("Champagne", (0.98, 0.87, 0.7, 1), rough=0.1),
        "satin_lilac": metal("SatinLilac", (0.66, 0.56, 0.98, 1), rough=0.26, aniso=0.5),
        "black": lacquer("Lacquer", (0.012, 0.011, 0.018, 1), rough=0.22),
        "rubber": lacquer("Rubber", (0.014, 0.013, 0.018, 1), rough=0.55, coat=0.12),
        "wax": lacquer("Wax", (0.3, 0.17, 0.68, 1), rough=0.3, coat=1.0, sheen=0.4),
        "glow_lilac": emission("GlowLilac", (0.7, 0.62, 1.0, 1), 7.0),
        "glow_warm": emission("GlowWarm", (1.0, 0.78, 0.55, 1), 9.0),
        "glow_sand": emission("GlowSand", (1.0, 0.76, 0.5, 1), 1.05),
    }


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def bm_cylinder(r, depth, segs=96, r2=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r, radius2=r if r2 is None else r2, depth=depth)
    return bm


def bm_sphere(r, segs=64, rings=32):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=r)
    return bm


def bm_box(sx, sy, sz):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    return bm


def bm_torus(R, r, segs=128, rsegs=28, arc=2 * pi, start=0.0, cap=True):
    bm = bmesh.new()
    closed = abs(arc - 2 * pi) < 1e-6
    count = segs if closed else segs + 1
    rings = []
    for i in range(count):
        t = start + arc * i / segs
        c = Vector((cos(t), sin(t), 0))
        rings.append([bm.verts.new(c * (R + r * cos(2 * pi * j / rsegs)) + Vector((0, 0, r * sin(2 * pi * j / rsegs)))) for j in range(rsegs)])
    for i in range(segs):
        a = rings[i]
        b = rings[(i + 1) % count]
        for j in range(rsegs):
            bm.faces.new((a[j], a[(j + 1) % rsegs], b[(j + 1) % rsegs], b[j]))
    if not closed and cap:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def bm_prism(points, depth):
    """Extrude a closed 2D outline (XY) along Z, centred on Z=0."""
    bm = bmesh.new()
    verts = [bm.verts.new((x, y, -depth / 2)) for x, y in points]
    face = bm.faces.new(verts)
    res = bmesh.ops.extrude_face_region(bm, geom=[face])
    top = [e for e in res["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=(0, 0, depth), verts=top)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def rounded_rect(w, h, radius, seg=14):
    pts = []
    corners = [(w / 2 - radius, h / 2 - radius, 0), (-w / 2 + radius, h / 2 - radius, 90), (-w / 2 + radius, -h / 2 + radius, 180), (w / 2 - radius, -h / 2 + radius, 270)]
    for cx, cy, a0 in corners:
        for k in range(seg + 1):
            a = radians(a0 + 90 * k / seg)
            pts.append((cx + radius * cos(a), cy + radius * sin(a)))
    return pts


def bm_lathe(profile, segs=128):
    """Spin a (radius, z) profile about Z."""
    bm = bmesh.new()
    verts = [bm.verts.new((max(r, 0.0), 0, z)) for r, z in profile]
    edges = [bm.edges.new((verts[i], verts[i + 1])) for i in range(len(verts) - 1)]
    bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * pi, steps=segs, use_merge=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def xform(bm, loc=(0, 0, 0), rot=(0, 0, 0), scale=None):
    m = Matrix.Translation(loc) @ Euler([radians(a) for a in rot], "XYZ").to_matrix().to_4x4()
    if scale:
        m = m @ Matrix.Diagonal((*scale, 1))
    bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
    return bm


def part(bm, name, mat, parent, bevel=0.0, segs=4, angle=32, smooth=True, solidify=0.0, subsurf=0):
    for f in bm.faces:
        f.smooth = smooth
    if smooth:
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0) > radians(angle):
                e.smooth = False
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.parent = parent
    me.materials.append(mat)
    if solidify:
        s = ob.modifiers.new("Solidify", "SOLIDIFY")
        s.thickness = solidify
        s.offset = -1
        s.use_even_offset = True
    if bevel:
        b = ob.modifiers.new("Bevel", "BEVEL")
        b.width = bevel
        b.segments = segs
        b.limit_method = "ANGLE"
        b.angle_limit = radians(angle)
        b.harden_normals = smooth
        try:
            b.miter_outer = "MITER_ARC"
        except Exception:
            pass
    if subsurf:
        s = ob.modifiers.new("Subsurf", "SUBSURF")
        s.levels = s.render_levels = subsurf
    return ob


def tube(points, radius, mat, parent, name, resolution=24):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 8
    cu.use_fill_caps = True
    cu.resolution_u = resolution
    sp = cu.splines.new("NURBS")
    sp.points.add(len(points) - 1)
    for p, co in zip(sp.points, points):
        p.co = (*co, 1.0)
    sp.use_endpoint_u = True
    sp.order_u = min(4, len(points))
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    ob.parent = parent
    cu.materials.append(mat)
    return ob


def text(body, size, mat, parent, name, loc, rot=(90, 0, 0), extrude=0.004, align="LEFT"):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = size
    cu.extrude = extrude
    cu.bevel_depth = extrude * 0.35
    cu.bevel_resolution = 3
    cu.align_x = align
    cu.align_y = "CENTER"
    cu.space_character = 1.08
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    ob.parent = parent
    ob.location = loc
    ob.rotation_euler = [radians(a) for a in rot]
    cu.materials.append(mat)
    return ob


def empty(name, parent=None):
    ob = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(ob)
    ob.parent = parent
    return ob


# --------------------------------------------------------------------------
# The eleven objects. Each builder fills `o` (oriented for a 3/4 hero view);
# front faces -Y. Sizes are free: everything is normalised afterwards.
# --------------------------------------------------------------------------


def card_body(o, M, mat, thickness, name):
    bm = bm_prism(rounded_rect(1.7, 1.07, 0.1), thickness)
    xform(bm, rot=(90, 0, 0))
    return part(bm, name, mat, o, bevel=0.009, segs=5)


def build_T03(o, M):  # Credit cards: brushed titanium card, champagne chip, no brand
    t = 0.04
    card_body(o, M, M["titanium"], t, "Card")
    front = -t / 2
    plate = bm_prism(rounded_rect(0.25, 0.2, 0.035), 0.008)
    part(xform(plate, loc=(-0.5, front - 0.002, 0.1), rot=(90, 0, 0)), "ChipBase", M["black"], o, bevel=0.002, segs=2)
    for cx in (-0.0565, 0.0565):
        for cz in (-0.064, 0.0, 0.064):
            pad = bm_prism(rounded_rect(0.105, 0.056, 0.012), 0.006)
            part(xform(pad, loc=(-0.5 + cx, front - 0.0075, 0.1 + cz), rot=(90, 0, 0)), "ChipPad", M["champagne"], o, bevel=0.0018, segs=2)
    for k, R in enumerate((0.05, 0.08, 0.11)):
        arc = bm_torus(R, 0.0075, segs=32, rsegs=10, arc=radians(80), start=radians(-40))
        part(xform(arc, loc=(-0.25, front - 0.004, 0.1), rot=(90, 0, 0)), f"Wave{k}", M["chrome"], o)
    text("5310  7720  0418  2026", 0.108, M["champagne"], o, "Number", (-0.69, front - 0.004, -0.2), extrude=0.006)
    text("VALID THRU  09/31", 0.045, M["chrome"], o, "Valid", (-0.69, front - 0.003, -0.34), extrude=0.0025)
    o.rotation_euler = Euler((radians(-6), radians(7), radians(-30)), "XYZ")


def build_T10(o, M):  # Prepaid cards: frosted lilac glass card with a satin ribbon and bow
    t = 0.06
    card_body(o, M, M["frost"], t, "Card")
    band_x, band_w, gap = 0.42, 0.15, 0.004
    for side in (-1, 1):
        strip = bm_box(band_w, 0.012, 1.07 + 0.02)
        part(xform(strip, loc=(band_x, side * (t / 2 + gap + 0.006), 0)), "BandFace", M["satin_lilac"], o, bevel=0.003, segs=3)
    for side in (-1, 1):
        cap = bm_box(band_w, t + 2 * (gap + 0.012), 0.012)
        part(xform(cap, loc=(band_x, 0, side * (1.07 / 2 + 0.016))), "BandCap", M["satin_lilac"], o, bevel=0.003, segs=3)
    cross = bm_box(1.7 + 0.02, 0.012, band_w)
    part(xform(cross, loc=(0, -(t / 2 + gap + 0.018), 0.18)), "BandCross", M["satin_lilac"], o, bevel=0.003, segs=3)
    knot_at = Vector((band_x, -(t / 2 + 0.05), 0.18))
    for k, (rz, ry) in enumerate(((35, 20), (-35, -20))):
        loop = bm_torus(0.13, 0.03, segs=64, rsegs=16)
        part(xform(loop, loc=knot_at + Vector((0.13 if k == 0 else -0.13, -0.01, 0.03)), rot=(90 + ry, 0, rz), scale=(1.0, 0.78, 1.0)), f"Bow{k}", M["satin_lilac"], o)
    part(xform(bm_sphere(0.05), loc=knot_at + Vector((0, -0.01, 0.0))), "Knot", M["satin_lilac"], o)
    for k, ang in enumerate((-115, -65)):
        tail = bm_box(0.06, 0.01, 0.26)
        part(xform(tail, loc=knot_at + Vector((0.11 * cos(radians(ang)), 0.004, 0.11 * sin(radians(ang)) - 0.06)), rot=(0, ang + 90, 0)), f"Tail{k}", M["satin_lilac"], o, bevel=0.002, segs=2)
    text("PREPAID", 0.06, M["chrome"], o, "Label", (-0.7, -(t / 2) - 0.003, -0.34), extrude=0.003)
    o.rotation_euler = Euler((radians(-5), radians(-6), radians(28)), "XYZ")


def build_T01(o, M):  # Credit reporting: score dial under glass
    gt, gy = 0.14, -0.02
    part(xform(bm_cylinder(0.82, gt), loc=(0, gy, 0), rot=(90, 0, 0)), "Lens", M["glass"], o, bevel=0.03, segs=6)
    part(xform(bm_torus(0.845, 0.06, segs=160, rsegs=28), loc=(0, gy - gt / 2 + 0.01, 0), rot=(90, 0, 0)), "Bezel", M["chrome"], o)
    back = gy + gt / 2 + 0.045
    part(xform(bm_cylinder(0.86, 0.06), loc=(0, back, 0), rot=(90, 0, 0)), "Case", M["titanium"], o, bevel=0.02, segs=4)
    face_y = back - 0.03 - 0.004
    span0, span = radians(210), radians(240)
    palette = [(0.42, 0.26, 1.0), (0.26, 0.38, 1.0), (0.16, 0.62, 1.0), (0.3, 0.86, 0.95), (1.0, 0.42, 0.78), (1.0, 0.56, 0.24)]
    for k, col in enumerate(palette):
        a0 = span0 - span * k / len(palette)
        arc = bm_torus(0.6, 0.026, segs=24, rsegs=10, arc=-(span / len(palette)) * 0.94, start=a0)
        mat = emission(f"Score{k}", (*col, 1), 1.15)
        part(xform(arc, loc=(0, face_y, 0), rot=(90, 0, 0)), f"Score{k}", mat, o)
    for k in range(25):
        a = span0 - span * k / 24
        major = k % 6 == 0
        tick = bm_box(0.012 if major else 0.007, 0.012, 0.1 if major else 0.055)
        r = 0.71
        part(xform(tick, loc=(r * cos(a), face_y, r * sin(a)), rot=(0, -math.degrees(a) + 90, 0)), "Tick", M["chrome"], o)
    needle_a = radians(38)
    needle = bm_cylinder(0.022, 0.6, segs=24, r2=0.004)
    xform(needle, loc=(0, 0, 0.3))
    part(xform(needle, loc=(0, face_y - 0.022, 0), rot=(0, 90 - math.degrees(needle_a), 0), scale=(1, 0.45, 1)), "Needle", M["chrome"], o)
    part(xform(bm_cylinder(0.065, 0.03), loc=(0, face_y - 0.022, 0), rot=(90, 0, 0)), "Pivot", M["champagne"], o, bevel=0.008, segs=3)
    o.rotation_euler = Euler((radians(-8), radians(0), radians(24)), "XYZ")


def build_T02(o, M):  # Debt collection: sealed notice
    t = 0.07
    body = bm_prism(rounded_rect(1.5, 0.98, 0.05), t)
    part(xform(body, rot=(90, 0, 0)), "Envelope", M["frost"], o, bevel=0.012, segs=5)
    front = -t / 2
    flap = bm_prism([(-0.73, 0.47), (0.0, -0.06), (0.73, 0.47)], 0.026)
    part(xform(flap, loc=(0, front - 0.017, 0), rot=(90, 0, 0)), "Flap", M["glass"], o, bevel=0.008, segs=4, angle=20)
    for side in (-1, 1):
        tube([(side * 0.72, front - 0.006, -0.46), (side * 0.36, front - 0.006, -0.25), (side * 0.1, front - 0.006, -0.1)], 0.006, M["chrome"], o, "Seam")
    seal_c = Vector((0, front - 0.06, -0.04))
    pts = []
    for k in range(180):
        a = 2 * pi * k / 180
        r = 0.18 * (1 + 0.05 * sin(9 * a) + 0.02 * sin(23 * a + 1.3))
        pts.append((r * cos(a), r * sin(a)))
    seal = bm_prism(pts, 0.055)
    part(xform(seal, loc=seal_c, rot=(90, 0, 0)), "Seal", M["wax"], o, bevel=0.018, segs=5, angle=40)
    part(xform(bm_torus(0.115, 0.012, segs=96, rsegs=12), loc=seal_c + Vector((0, -0.03, 0)), rot=(90, 0, 0)), "SealRing", M["wax"], o)
    star = []
    for k in range(10):
        a = pi / 2 + 2 * pi * k / 10
        r = 0.07 if k % 2 == 0 else 0.03
        star.append((r * cos(a), r * sin(a)))
    part(xform(bm_prism(star, 0.014), loc=seal_c + Vector((0, -0.03, 0)), rot=(90, 0, 0)), "SealStar", M["champagne"], o, bevel=0.003, segs=2, angle=20)
    o.rotation_euler = Euler((radians(-7), radians(4), radians(-24)), "XYZ")


def build_T04(o, M):  # Bank accounts: vault door
    d = 0.24
    part(xform(bm_cylinder(0.8, d), rot=(90, 0, 0)), "Door", M["steel"], o, bevel=0.03, segs=5)
    part(xform(bm_torus(0.84, 0.065, segs=160), rot=(90, 0, 0)), "Frame", M["titanium"], o)
    fy = -d / 2
    for R, r in ((0.63, 0.018), (0.47, 0.012)):
        part(xform(bm_torus(R, r, segs=160, rsegs=14), loc=(0, fy, 0), rot=(90, 0, 0)), "Groove", M["chrome"], o)
    for k in range(12):
        a = 2 * pi * k / 12 + pi / 12
        bolt = bm_cylinder(0.038, 0.05, segs=32)
        part(xform(bolt, loc=(0.72 * cos(a), fy - 0.012, 0.72 * sin(a)), rot=(90, 0, 0)), "Bolt", M["champagne"], o, bevel=0.012, segs=3)
    wy = fy - 0.16
    part(xform(bm_torus(0.3, 0.032, segs=128, rsegs=18), loc=(0, wy, 0), rot=(90, 0, 0)), "Wheel", M["chrome"], o)
    for k in range(3):
        a = 2 * pi * k / 3 + pi / 2
        spoke = bm_cylinder(0.018, 0.44, segs=20)
        xform(spoke, loc=(0, 0, 0.22))
        part(xform(spoke, loc=(0, wy, 0), rot=(0, 90 - math.degrees(a), 0)), "Spoke", M["chrome"], o)
        part(xform(bm_sphere(0.045, 32, 16), loc=(0.42 * cos(a), wy, 0.42 * sin(a))), "Knob", M["chrome"], o)
    hub = bm_cylinder(0.09, 0.16, segs=64)
    part(xform(hub, loc=(0, fy - 0.08, 0), rot=(90, 0, 0)), "Hub", M["chrome"], o, bevel=0.015, segs=3)
    part(xform(bm_cylinder(0.065, 0.03, segs=64), loc=(0, wy - 0.02, 0), rot=(90, 0, 0)), "Lens", M["glass_lilac"], o, bevel=0.008, segs=3)
    part(xform(bm_torus(0.068, 0.006, segs=64, rsegs=8), loc=(0, wy - 0.018, 0), rot=(90, 0, 0)), "LensGlow", M["glow_lilac"], o)
    o.rotation_euler = Euler((radians(-6), radians(0), radians(26)), "XYZ")


def build_T05(o, M):  # Money transfers & digital currency: coin inside a looping arrow
    coin = bm_lathe([(0, 0.05), (0.42, 0.05), (0.46, 0.045), (0.48, 0.03), (0.49, 0.0), (0.48, -0.03), (0.46, -0.045), (0.42, -0.05), (0, -0.05)], segs=160)
    part(xform(coin, rot=(90, 0, 0)), "Coin", M["champagne"], o, angle=50)
    for k in range(120):
        a = 2 * pi * k / 120
        ridge = bm_box(0.012, 0.07, 0.008)
        part(xform(ridge, loc=(0.492 * cos(a), 0, 0.492 * sin(a)), rot=(0, -math.degrees(a), 0)), "Reed", M["champagne"], o)
    for side in (-1, 1):
        part(xform(bm_torus(0.38, 0.014, segs=128, rsegs=12), loc=(0, side * 0.05, 0), rot=(90, 0, 0)), "Rim", M["champagne"], o)
        part(xform(bm_cylinder(0.16, 0.014, segs=6), loc=(0, side * 0.055, 0), rot=(90, 30, 0)), "Hex", M["chrome"], o, bevel=0.004, segs=2, angle=20)
    loop = empty("Loop", o)
    loop.rotation_euler = Euler((radians(68), radians(-14), radians(8)), "XYZ")
    arc = bm_torus(0.78, 0.05, segs=160, rsegs=20, arc=radians(292), start=radians(110))
    part(arc, "Arc", M["glass_lilac"], loop)
    end = radians(110 + 292)
    head = bm_cylinder(0.105, 0.24, segs=48, r2=0.0)
    xform(head, loc=(0, 0, 0.12))
    part(xform(head, loc=(0.78 * cos(end), 0.78 * sin(end), 0), rot=(-90, 0, math.degrees(end))), "Head", M["glass_lilac"], loop, bevel=0.01, segs=3, angle=40)
    o.rotation_euler = Euler((radians(-4), radians(0), radians(30)), "XYZ")


def build_T06(o, M):  # Mortgages: glass house, lit from inside
    house = bm_prism([(-0.55, -0.5), (0.55, -0.5), (0.55, 0.12), (0.0, 0.62), (-0.55, 0.12)], 0.78)
    part(xform(house, rot=(90, 0, 0)), "House", M["glass"], o, bevel=0.028, segs=6, angle=20)
    slope = math.degrees(math.atan2(0.5, 0.55))
    for side in (-1, 1):
        length = math.hypot(0.55, 0.5) + 0.1
        roof = bm_box(length, 0.92, 0.04)
        cx = side * 0.55 / 2 + side * 0.02
        cz = (0.12 + 0.62) / 2 + 0.035
        part(xform(roof, loc=(cx, 0, cz), rot=(0, side * slope, 0)), "Roof", M["titanium"], o, bevel=0.01, segs=4)
    part(xform(bm_box(0.11, 0.11, 0.24), loc=(0.3, 0.12, 0.5)), "Chimney", M["titanium"], o, bevel=0.01, segs=3)
    door = bm_prism(rounded_rect(0.2, 0.33, 0.06), 0.03)
    part(xform(door, loc=(0, -0.39 - 0.02, -0.335), rot=(90, 0, 0)), "Door", M["champagne"], o, bevel=0.006, segs=3)
    part(xform(bm_sphere(0.017, 24, 12), loc=(0.055, -0.43, -0.335)), "Knob", M["chrome"], o)
    pane = emission("WindowLight", (1.0, 0.8, 0.58, 1), 2.6)
    for side in (-1, 1):
        frame = bm_prism(rounded_rect(0.21, 0.21, 0.03), 0.012)
        part(xform(frame, loc=(side * 0.3, -0.39 - 0.008, -0.02), rot=(90, 0, 0)), "WindowFrame", M["chrome"], o, bevel=0.003, segs=2)
        for cx in (-0.045, 0.045):
            for cz in (-0.045, 0.045):
                glass_pane = bm_prism(rounded_rect(0.078, 0.078, 0.012), 0.006)
                part(xform(glass_pane, loc=(side * 0.3 + cx, -0.39 - 0.017, -0.02 + cz), rot=(90, 0, 0)), "Pane", pane, o)
    part(xform(bm_box(1.24, 0.94, 0.05), loc=(0, 0, -0.53)), "Plinth", M["steel"], o, bevel=0.012, segs=4)
    o.rotation_euler = Euler((radians(-6), radians(0), radians(-32)), "XYZ")


def build_T07(o, M):  # Student loans: graduation cap in smoked glass
    board = bm_prism(rounded_rect(1.22, 1.22, 0.025, seg=6), 0.05)
    part(xform(board, loc=(0, 0, 0.2), rot=(0, 0, 45)), "Board", M["black"], o, bevel=0.014, segs=5)
    skull = bm_lathe([(0, 0.17), (0.43, 0.17), (0.43, 0.15), (0.41, -0.12), (0.4, -0.14), (0, -0.14)], segs=128)
    part(skull, "Skull", M["glass_smoke"], o, bevel=0.01, segs=4, angle=30)
    part(xform(bm_torus(0.405, 0.016, segs=128, rsegs=14), loc=(0, 0, -0.13)), "Band", M["champagne"], o)
    part(xform(bm_cylinder(0.05, 0.035, segs=48), loc=(0, 0, 0.245)), "Button", M["chrome"], o, bevel=0.01, segs=3)
    corner = Vector((0.0, -0.86, 0.23))
    tube([(0, 0, 0.26), (0.0, -0.35, 0.252), (0.0, -0.7, 0.24), (0.0, -0.84, 0.2), (0.0, -0.86, 0.02), (0.0, -0.86, -0.12)], 0.012, M["champagne"], o, "Cord")
    tassel = bm_lathe([(0, -0.1), (0.03, -0.1), (0.05, -0.14), (0.075, -0.34), (0.0, -0.36)], segs=64)
    part(xform(tassel, loc=(0, -0.86, 0.0)), "Tassel", M["champagne"], o)
    part(xform(bm_cylinder(0.035, 0.05, segs=32), loc=(0, -0.86, -0.12)), "Cap", M["chrome"], o, bevel=0.008, segs=2)
    o.rotation_euler = Euler((radians(26), radians(-4), radians(-12)), "XYZ")


def build_T08(o, M):  # Vehicle finance: wheel
    part(xform(bm_torus(0.68, 0.21, segs=160, rsegs=40), rot=(90, 0, 0), scale=(1, 1, 0.82)), "Tyre", M["rubber"], o)
    barrel = bm_lathe([(0.5, 0.15), (0.47, 0.13), (0.47, -0.13), (0.5, -0.15)], segs=160)
    part(xform(barrel, rot=(90, 0, 0)), "Barrel", M["chrome"], o)
    for side in (-1, 1):
        part(xform(bm_torus(0.5, 0.025, segs=160, rsegs=14), loc=(0, side * 0.15, 0), rot=(90, 0, 0)), "Lip", M["chrome"], o)
    part(xform(bm_cylinder(0.36, 0.02, segs=96), loc=(0, 0.06, 0), rot=(90, 0, 0)), "Rotor", M["steel"], o, bevel=0.004, segs=2)
    caliper = bm_torus(0.33, 0.06, segs=24, rsegs=12, arc=radians(55), start=radians(20))
    part(xform(caliper, loc=(0, 0.04, 0), rot=(90, 0, 0), scale=(1, 1, 1.3)), "Caliper", M["satin_lilac"], o)
    for k in range(5):
        a = 2 * pi * k / 5
        for twist in (-7, 7):
            spoke = bm_box(0.05, 0.035, 0.38)
            xform(spoke, loc=(0, 0, 0.3))
            part(xform(spoke, loc=(0, -0.08, 0), rot=(0, 90 - math.degrees(a) + twist, 0)), "Spoke", M["chrome"], o, bevel=0.012, segs=3)
    part(xform(bm_cylinder(0.14, 0.12, segs=96), loc=(0, -0.08, 0), rot=(90, 0, 0)), "Hub", M["chrome"], o, bevel=0.02, segs=4)
    for k in range(5):
        a = 2 * pi * k / 5 + pi / 5
        part(xform(bm_cylinder(0.02, 0.04, segs=6), loc=(0.09 * cos(a), -0.15, 0.09 * sin(a)), rot=(90, 0, 0)), "Lug", M["champagne"], o, bevel=0.004, segs=2, angle=20)
    part(xform(bm_cylinder(0.05, 0.02, segs=64), loc=(0, -0.15, 0), rot=(90, 0, 0)), "CentreCap", M["glass_lilac"], o, bevel=0.006, segs=3)
    o.rotation_euler = Euler((radians(-6), radians(0), radians(28)), "XYZ")


def build_T09(o, M):  # Personal & short-term loans: hourglass of light
    profile = []
    for k in range(41):
        z = -0.62 + 1.24 * k / 40
        u = abs(z) / 0.62
        r = 0.045 + 0.31 * math.sin(min(1.0, u * 1.08) * pi / 2) ** 1.6 - (0.06 * max(0.0, u - 0.85) / 0.15)
        profile.append((r, z))
    shell = bm_lathe([(0.0, -0.62)] + profile + [(0.0, 0.62)], segs=128)
    part(shell, "Bulbs", M["glass"], o, solidify=0.014)
    for side in (-1, 1):
        part(xform(bm_cylinder(0.43, 0.065), loc=(0, 0, side * 0.67)), "Cap", M["chrome"], o, bevel=0.018, segs=4)
    for k in range(3):
        a = 2 * pi * k / 3 + pi / 2
        part(xform(bm_cylinder(0.024, 1.28, segs=24), loc=(0.39 * cos(a), 0.39 * sin(a), 0)), "Pillar", M["chrome"], o)
    pile = bm_lathe([(0, -0.6), (0.26, -0.6), (0.22, -0.52), (0.12, -0.42), (0.0, -0.37)], segs=96)
    part(pile, "Pile", M["glow_sand"], o)
    top = bm_lathe([(0.0, 0.07), (0.1, 0.16), (0.2, 0.24), (0.23, 0.27), (0.0, 0.27)], segs=96)
    part(top, "TopSand", M["glow_sand"], o)
    part(bm_cylinder(0.005, 0.44, segs=12), "Stream", M["glow_sand"], o)
    o.rotation_euler = Euler((radians(-5), radians(8), radians(10)), "XYZ")


def build_T11(o, M):  # Debt & credit management: balance scale
    part(xform(bm_cylinder(0.4, 0.06), loc=(0, 0, -0.62)), "Base", M["steel"], o, bevel=0.015, segs=4)
    part(xform(bm_cylinder(0.28, 0.05), loc=(0, 0, -0.565)), "Step", M["chrome"], o, bevel=0.012, segs=3)
    part(xform(bm_cylinder(0.034, 1.0, segs=32), loc=(0, 0, -0.06)), "Pillar", M["chrome"], o)
    part(xform(bm_sphere(0.075, 48, 24), loc=(0, 0, 0.52)), "Finial", M["glass_lilac"], o)
    part(xform(bm_box(1.5, 0.04, 0.05), loc=(0, 0, 0.42)), "Beam", M["chrome"], o, bevel=0.012, segs=3)
    part(xform(bm_cylinder(0.05, 0.08, segs=48), loc=(0, 0, 0.42), rot=(90, 0, 0)), "Pivot", M["champagne"], o, bevel=0.01, segs=3)
    for side in (-1, 1):
        x = side * 0.72
        part(xform(bm_torus(0.03, 0.008, segs=32, rsegs=8), loc=(x, 0, 0.4), rot=(90, 0, 0)), "Hook", M["chrome"], o)
        for k in range(3):
            a = 2 * pi * k / 3 + pi / 2
            tube([(x, 0, 0.38), (x + 0.24 * cos(a), 0.24 * sin(a), -0.1)], 0.0045, M["chrome"], o, "Chain")
        pan = bm_lathe([(0.0, -0.2), (0.12, -0.195), (0.2, -0.17), (0.25, -0.12), (0.26, -0.1)], segs=96)
        part(xform(pan, loc=(x, 0, 0)), "Pan", M["glass"], o, solidify=0.012)
        part(xform(bm_torus(0.26, 0.01, segs=96, rsegs=10), loc=(x, 0, -0.1)), "PanRim", M["champagne"], o)
    o.rotation_euler = Euler((radians(-4), radians(0), radians(-18)), "XYZ")


BUILDERS = {
    "T01": build_T01, "T02": build_T02, "T03": build_T03, "T04": build_T04, "T05": build_T05, "T06": build_T06,
    "T07": build_T07, "T08": build_T08, "T09": build_T09, "T10": build_T10, "T11": build_T11,
}


def descendants(root):
    out = []
    stack = list(root.children)
    while stack:
        ob = stack.pop()
        out.append(ob)
        stack.extend(ob.children)
    return out


def normalise(fit, orient):
    """Centre the object on the turntable axis and scale it to unit radius."""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for ob in descendants(orient):
        if ob.type not in {"MESH", "CURVE", "FONT"}:
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ev.matrix_world
        pts.extend(mw @ v.co for v in me.vertices)
        ev.to_mesh_clear()
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    centre = (lo + hi) / 2
    radius = max((p - centre).length for p in pts)
    scale = 1.0 / radius
    fit.scale = (scale, scale, scale)
    fit.location = -centre * scale
    bpy.context.view_layer.update()


def build_object(team, M):
    turn = empty("Turntable")
    fit = empty("Fit", turn)
    orient = empty("Orient", fit)
    BUILDERS[team](orient, M)
    normalise(fit, orient)
    return turn


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------


def render_still(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def run_objects(turntable):
    teams = [t for t in args.only.split(",") if t] or TEAMS
    res = args.res or (576 if turntable else 384)
    samples = args.samples or (384 if turntable else 96)
    for team in teams:
        scene = setup_scene(res, samples)
        build_world(scene)
        add_strips(scene, camera_visible=False, gain=1.6)
        add_nebula_backdrop()
        add_front_softbox()
        add_lights()
        add_camera(scene, res)
        M = materials()
        turn = build_object(team, M)
        folder = os.path.join(args.out, team)
        os.makedirs(folder, exist_ok=True)
        if turntable:
            for f in range(args.frames):
                yaw = -args.sweep + 2 * args.sweep * f / (args.frames - 1)
                turn.rotation_euler = (0, 0, radians(yaw))
                render_still(os.path.join(folder, f"f{f:02d}.png"))
        else:
            turn.rotation_euler = (0, 0, 0)
            render_still(os.path.join(args.out, f"{team}.png"))
        print("DONE", team, flush=True)


def run_env():
    """Bake the same space world and strips to an equirect HDR for three.js."""
    scene = setup_scene(1, args.samples or 64, transparent=False)
    scene.render.resolution_x = args.res or 2048
    scene.render.resolution_y = (args.res or 2048) // 2
    build_world(scene)
    add_strips(scene, camera_visible=True)
    data = bpy.data.cameras.new("Pano")
    data.type = "PANO"
    try:
        data.panorama_type = "EQUIRECTANGULAR"
    except Exception:
        data.cycles.panorama_type = "EQUIRECTANGULAR"
    cam = bpy.data.objects.new("Pano", data)
    bpy.context.collection.objects.link(cam)
    # Image centre looks along +X, right is -Y: three.js equirect convention.
    cam.rotation_euler = (radians(90), 0, radians(-90))
    scene.camera = cam
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "HDR"
    scene.render.image_settings.color_mode = "RGB"
    os.makedirs(args.out, exist_ok=True)
    full = os.path.join(args.out, "space-full.hdr")
    render_still(full)
    # Shipped at half the rendered size: four samples per shipped pixel, and
    # three.js bakes it in ~80 ms. The full 2048 map froze the page for
    # ~0.4 s while baking reflections no one could tell apart.
    image = bpy.data.images.load(full)
    image.scale(image.size[0] // 2, image.size[1] // 2)
    image.save(filepath=os.path.join(args.out, "space.hdr"))
    print("DONE env", flush=True)


def run_sculpture():
    """A still of the live trefoil sculpture for the no-WebGL fallback."""
    res = args.res or 760
    scene = setup_scene(res, args.samples or 384)
    build_world(scene)
    add_strips(scene, camera_visible=False, gain=1.6)
    add_nebula_backdrop()
    add_lights()
    add_camera(scene, res)
    M = materials()
    root = empty("Sculpture")
    chrome = metal("Silver", (0.97, 0.97, 1.0, 1), rough=0.09, coat=1.0)

    def point(t):
        k = 2 + 0.48 * cos(3 * t)
        x, y, z = k * cos(2 * t) * 0.52, k * sin(2 * t) * 0.52, sin(3 * t) * 0.44
        return Vector((x, -z, y))  # three -> Blender

    segments, sections = 360, 24
    bm = bmesh.new()
    rings = []
    for i in range(segments):
        t = 2 * pi * i / segments
        c = point(t)
        tangent = (point(t + 0.001) - point(t - 0.001)).normalized()
        normal = Vector((0, -1, 0)).cross(tangent).normalized()  # three +Z -> Blender -Y
        binormal = tangent.cross(normal).normalized()
        twist = sin(t * 3) * 0.5 + t
        u = normal * cos(twist) + binormal * sin(twist)
        v = tangent.cross(u).normalized()
        ring = []
        for j in range(sections):
            a = 2 * pi * j / sections
            ca, sa = cos(a), sin(a)
            wide = math.copysign(abs(ca) ** 0.5, ca) * 0.245
            thin = math.copysign(abs(sa) ** 0.5, sa) * 0.065
            ring.append(bm.verts.new(c + u * wide + v * thin))
        rings.append(ring)
    for i in range(segments):
        a, b = rings[i], rings[(i + 1) % segments]
        for j in range(sections):
            bm.faces.new((a[j], a[(j + 1) % sections], b[(j + 1) % sections], b[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    part(bm, "Trefoil", chrome, root, angle=180)
    root.rotation_euler = Euler((radians(-17), radians(-23), radians(26)), "XYZ")
    fit = empty("Fit")
    root.parent = fit
    normalise(fit, root)
    os.makedirs(args.out, exist_ok=True)
    render_still(os.path.join(args.out, "sculpture.png"))
    print("DONE sculpture", flush=True)


if __name__ == "__main__":
    if args.mode in ("preview", "turntable"):
        run_objects(args.mode == "turntable")
    elif args.mode == "env":
        run_env()
    else:
        run_sculpture()
