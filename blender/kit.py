"""Blender 共用工具（在 Blender 裡 import）：場景、材質、大量實例（方塊／球）、逐格算圖。
做法：動作全部由外面的 Python 先算好（或在這裡用數學算），Blender 只負責「把每一格擺好 → 算圖」。
大量物件用 Geometry Nodes 的 Instance on Points：一個網格的每個頂點＝一個實例，
頂點屬性 s（大小）、col（顏色）、rot（旋轉）會帶到實例上，材質用 Attribute(Instancer) 讀顏色。
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


def flag(name):
    return name in argv


def reset(res=1080, fps=30, engine="EEVEE", samples=32):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.resolution_x = res
    sc.render.resolution_y = int(round(res * 16 / 9 / 2) * 2)
    sc.render.resolution_percentage = 100
    sc.render.fps = fps
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    if engine == "EEVEE":
        sc.render.engine = "BLENDER_EEVEE"
        e = sc.eevee
        e.taa_render_samples = samples
        e.use_gtao = True
        e.gtao_distance = 0.4
        e.use_soft_shadows = True
        e.shadow_cube_size = "1024"
        e.shadow_cascade_size = "2048"
        e.use_ssr = True
        e.use_ssr_refraction = True
        e.use_bloom = False
    else:
        sc.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev
                prefs.get_devices()
                for d in prefs.devices:
                    d.use = True
                sc.cycles.device = "GPU"
                break
            except Exception:
                continue
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    sc.view_settings.look = "None"
    w = bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    return sc


def world_color(rgb, strength=1.0):
    bg = bpy.context.scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*rgb, 1)
    bg.inputs[1].default_value = strength


def mat(name, color=(0.8, 0.8, 0.8), rough=0.4, metal=0.0, trans=0.0, emit=0.0, ior=1.45, coat=0.0, attr=None, alpha=1.0):
    """Principled 材質。attr='col' 時顏色改讀實例的 col 屬性。"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["IOR"].default_value = ior
    for k in ("Transmission Weight", "Transmission"):
        if k in p.inputs:
            p.inputs[k].default_value = trans
            break
    for k in ("Coat Weight", "Clearcoat"):
        if k in p.inputs and coat:
            p.inputs[k].default_value = coat
            break
    if emit:
        for k in ("Emission Color", "Emission"):
            if k in p.inputs:
                p.inputs[k].default_value = (*color, 1)
                break
        p.inputs["Emission Strength"].default_value = emit
    if attr:
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = "INSTANCER"
        a.attribute_name = attr
        nt.links.new(a.outputs["Color"], p.inputs["Base Color"])
        if emit:
            for k in ("Emission Color", "Emission"):
                if k in p.inputs:
                    nt.links.new(a.outputs["Color"], p.inputs[k])
                    break
    if trans > 0 or alpha < 1:
        m.blend_method = "BLEND" if alpha < 1 else "OPAQUE"
        m.use_screen_refraction = trans > 0
        m.show_transparent_back = False
        if alpha < 1:
            p.inputs["Alpha"].default_value = alpha
    return m


def assign(obj, m):
    obj.data.materials.clear()
    obj.data.materials.append(m)
    return obj


def smooth(obj):
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def cube(loc=(0, 0, 0), size=(1, 1, 1), m=None, bevel=0.0, name="cube"):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new("bev", "BEVEL")
        b.width = bevel
        b.segments = 3
        b.limit_method = "NONE"
    if m:
        assign(o, m)
    return o


def sphere(loc=(0, 0, 0), r=1.0, m=None, seg=48, name="sphere"):
    bpy.ops.mesh.primitive_uv_sphere_add(location=loc, radius=r, segments=seg, ring_count=seg // 2)
    o = smooth(bpy.context.object)
    o.name = name
    if m:
        assign(o, m)
    return o


def cylinder(loc=(0, 0, 0), r=1.0, depth=1.0, m=None, seg=64, rot=(0, 0, 0), name="cyl", bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(location=loc, radius=r, depth=depth, vertices=seg, rotation=rot)
    o = bpy.context.object
    o.name = name
    for p in o.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    if bevel:
        b = o.modifiers.new("bev", "BEVEL")
        b.width = bevel
        b.segments = 3
        b.limit_method = "ANGLE"
        o.data.use_auto_smooth = True if hasattr(o.data, "use_auto_smooth") else None
    if m:
        assign(o, m)
    return o


def area_light(loc, target=(0, 0, 0), energy=500, size=3.0, color=(1, 1, 1), name="L"):
    bpy.ops.object.light_add(type="AREA", location=loc)
    l = bpy.context.object
    l.name = name
    l.data.energy = energy
    l.data.size = size
    l.data.color = color
    l.data.use_shadow = True
    look_at(l, target)
    return l


def sun(rot=(0.6, 0.2, 0.8), energy=3.0, angle=0.05):
    bpy.ops.object.light_add(type="SUN")
    l = bpy.context.object
    l.rotation_euler = rot
    l.data.energy = energy
    l.data.angle = angle
    return l


def look_at(obj, target):
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def camera(loc, target, lens=50):
    bpy.ops.object.camera_add(location=loc)
    c = bpy.context.object
    c.data.lens = lens
    c.data.clip_start = 0.01
    c.data.clip_end = 500
    look_at(c, target)
    bpy.context.scene.camera = c
    return c


def studio_floor(color=(0.8, 0.8, 0.8), rough=0.6, size=80, z=0.0):
    """無縫攝影棚背景（地板往後彎上去）。"""
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    o = bpy.context.object
    o.name = "floor"
    assign(o, mat("floor", color, rough))
    return o


# ---------- 大量實例 ----------

def instancer(name, template, m=None):
    """回傳一個點雲物件：之後用 set_points 擺放。template 是要複製的物件（會被隱藏）。"""
    template.hide_render = True
    template.hide_viewport = True
    if m:
        assign(template, m)
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ng = bpy.data.node_groups.new(name + "_gn", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    iop = N.new("GeometryNodeInstanceOnPoints")
    oi = N.new("GeometryNodeObjectInfo")
    oi.inputs[0].default_value = template
    oi.transform_space = "ORIGINAL"
    sca = N.new("GeometryNodeInputNamedAttribute")
    sca.data_type = "FLOAT_VECTOR"
    sca.inputs[0].default_value = "s"
    rot = N.new("GeometryNodeInputNamedAttribute")
    rot.data_type = "FLOAT_VECTOR"
    rot.inputs[0].default_value = "rot"
    L = ng.links
    L.new(gi.outputs[0], m2p.inputs[0])
    L.new(m2p.outputs[0], iop.inputs["Points"])
    L.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    L.new(sca.outputs["Attribute"], iop.inputs["Scale"])
    L.new(rot.outputs["Attribute"], iop.inputs["Rotation"])
    L.new(iop.outputs[0], go.inputs[0])
    mod = ob.modifiers.new("inst", "NODES")
    mod.node_group = ng
    return ob


def set_points(ob, pos, scale=None, col=None, rot=None):
    """pos (N,3)、scale (N,) 或 (N,3)、col (N,3) 0–1 線性色、rot (N,3) 尤拉角。"""
    me = ob.data
    me.clear_geometry()
    n = len(pos)
    if n == 0:
        return
    me.vertices.add(n)
    me.vertices.foreach_set("co", np.asarray(pos, np.float32).ravel())
    if scale is None:
        scale = np.ones((n, 3))
    scale = np.asarray(scale, np.float32)
    if scale.ndim == 1:
        scale = np.repeat(scale[:, None], 3, 1)
    if rot is None:
        rot = np.zeros((n, 3))
    for nm, typ, val in (("s", "FLOAT_VECTOR", scale), ("col", "FLOAT_COLOR", col), ("rot", "FLOAT_VECTOR", rot)):
        if nm in me.attributes:
            me.attributes.remove(me.attributes[nm])
        if val is None:
            continue
        a = me.attributes.new(nm, typ, "POINT")
        v = np.asarray(val, np.float32)
        if nm == "col":
            v = np.concatenate([v.reshape(n, 3), np.ones((n, 1), np.float32)], 1)
        a.data.foreach_set("color" if nm == "col" else "vector", v.ravel())
    me.update()


# ---------- 算圖 ----------

def srgb2lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def render_frames(outdir, n_frames, set_frame, only=None, meta=None):
    """逐格：set_frame(i) 擺好場景 → 存 frames/f_####.png（i 從 1 開始）。only＝只算這些格（測試用）。
    已經存在的畫面會跳過（中斷後可以接著算）。"""
    sc = bpy.context.scene
    fdir = os.path.join(outdir, "frames")
    os.makedirs(fdir, exist_ok=True)
    if meta is not None:
        meta = dict(meta, fps=sc.render.fps, frames=n_frames, res=[sc.render.resolution_x, sc.render.resolution_y])
        with open(os.path.join(outdir, "timeline.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
    todo = list(only) if only else list(range(1, n_frames + 1))
    parts, part = arg("--parts", 1, int), arg("--part", 0, int)
    if parts > 1 and not only:                      # 雲端平行算圖：N 台機器各算連續的一段（--part 0..N-1 --parts N）
        lo, hi = n_frames * part // parts, n_frames * (part + 1) // parts
        todo = list(range(lo + 1, hi + 1))
        print(f"PART {part}/{parts} frames {lo + 1}-{hi}", flush=True)
    t0 = time.time()
    for k, i in enumerate(todo):
        path = os.path.join(fdir, f"f_{i:04d}.png")
        if os.path.exists(path) and not only:
            continue
        sc.frame_set(i)
        set_frame(i)
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        el = time.time() - t0
        if k == 0:                                  # 雲端診斷：這一格是用哪張顯示卡（或 CPU 軟體 llvmpipe）算的
            try:
                import gpu
                print("GPU_RENDERER", gpu.platform.renderer_get(), flush=True)
            except Exception:
                pass
        print(f"FRAME {i} ({k + 1}/{len(todo)}) {el / (k + 1):.2f}s/frame", flush=True)
    print("RENDER_DONE", f"{time.time() - t0:.0f}s", flush=True)
