"""Export all eleven original team sculptures as browser-ready geometry.

Blender -b --factory-startup --python art/blender/export_team_meshes.py -- --out web/public/meshes
Geometry comes from the original builders. Cycles-specific materials are
translated to glTF PBR; reflections remain dynamic in the browser.
"""
import json
from pathlib import Path
import runpy
import bpy

source = runpy.run_path(str(Path(__file__).with_name("space_objects.py")))
out = Path(source["args"].out)
out.mkdir(parents=True, exist_ok=True)
report = {}

def web_material(original):
    mat = bpy.data.materials.new("Live_" + original.name)
    mat.use_nodes = True
    p = mat.node_tree.nodes.get("Principled BSDF")
    old = next((n for n in original.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if old:
        for key in ("Base Color", "Metallic", "Roughness", "Coat Weight", "Coat Roughness", "Anisotropic"):
            p.inputs[key].default_value = old.inputs[key].default_value
    elif any(n.type == "EMISSION" for n in original.node_tree.nodes) and not any(n.type == "BSDF_GLASS" for n in original.node_tree.nodes):
        emission = next(n for n in original.node_tree.nodes if n.type == "EMISSION")
        p.inputs["Base Color"].default_value = emission.inputs["Color"].default_value
        p.inputs["Emission Color"].default_value = emission.inputs["Color"].default_value
        p.inputs["Emission Strength"].default_value = emission.inputs["Strength"].default_value
        p.inputs["Roughness"].default_value = 0.15
    else:
        lobes = [n for n in original.node_tree.nodes if n.type == "BSDF_GLASS"]
        if not lobes:
            raise ValueError(f"Unsupported material: {original.name}")
        # Recombine the original spectral lobes into a glTF transmission tint.
        tint = tuple(min(1.0, sum(n.inputs["Color"].default_value[c] for n in lobes)) for c in range(3))
        p.inputs["Base Color"].default_value = (*tint, 1.0)
        p.inputs["Transmission Weight"].default_value = 1.0
        p.inputs["Roughness"].default_value = max(0.045, lobes[0].inputs["Roughness"].default_value)
        p.inputs["IOR"].default_value = sum(n.inputs["IOR"].default_value for n in lobes) / len(lobes)
    return mat

teams = source["args"].only.split(",") if source["args"].only else source["TEAMS"]
for team in teams:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root = source["build_object"](team, source["materials"]())
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    converted, materials = [], {}
    for obj in source["descendants"](root):
        if obj.type not in ("MESH", "CURVE", "FONT"):
            continue
        evaluated = obj.evaluated_get(dg)
        mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=dg)
        mesh.transform(obj.matrix_world)
        original = obj.data.materials[0]
        if original.name not in materials:
            materials[original.name] = web_material(original)
        mesh.materials.clear()
        mesh.materials.append(materials[original.name])
        live = bpy.data.objects.new("Live_" + obj.name, mesh)
        bpy.context.collection.objects.link(live)
        converted.append(live)
    # One object per material keeps the draw-call cost bounded.
    joined = []
    groups = [[o for o in converted if o.data.materials[0] == mat] for mat in materials.values()]
    for parts in groups:
        bpy.ops.object.select_all(action="DESELECT")
        for part in parts:
            part.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        joined.append(bpy.context.object)
    bpy.ops.object.select_all(action="DESELECT")
    triangles = 0
    for obj in joined:
        obj.select_set(True)
        obj.data.calc_loop_triangles()
        triangles += len(obj.data.loop_triangles)
    path = out / f"{team}.glb"
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_cameras=False, export_lights=False, export_animations=False)
    report[team] = {"triangles": triangles, "draw_groups": len(joined), "bytes": path.stat().st_size,
                    "source": "art/blender/space_objects.py", "materials": list(materials)}
(out / "team-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
