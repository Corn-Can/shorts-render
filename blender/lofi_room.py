"""長影片背景：雨夜窗邊書桌（無角色），10 秒無縫循環。
所有動態都是 10 秒（300 格）的整數週期：貼圖捲動整數個 tile、燈光閃爍用整數週期的正弦。
算 0..299 格 → 第 300 格與第 0 格相同 → 重複播放無接縫。

  blender -b -P blender/lofi_room.py -- --test          # 只算第 0、150 格的低解析度測試圖
  blender -b -P blender/lofi_room.py -- --res 1920      # 正式：輸出 300 張 PNG
  --theme rain_night｜snow_night｜dusk_rain｜teal_rain｜dawn_clear（見 THEMES）  --out 輸出資料夾
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
LOOP = 300  # 格數（30 fps × 10 秒）


def arg(name, default):
    return argv[argv.index(name) + 1] if name in argv else default


OUT = os.path.abspath(arg("--out", os.path.join(REPO, "out", "longform", "scene")))

# 每集換一種時段／天氣／配色（--theme），避免每集畫面一樣。rain_night＝第 1 集的原樣。
# sky：天空板 地平線→中段→高空；world：環境光 低→高；haze：三層城市剪影；weather：rain／snow／clear；orb：moon／sun
THEMES = {
    "rain_night": dict(sky=("#b4588f", "#5a3584", "#1a1236"), world=("#a0508f", "#160f30"), haze=("#3a2a66", "#4a3478", "#5a3f88"),
                       win="#ffc98a", city_emit=(2.2, 1.5, 1.0), orb="moon", orb_col="#fff1f8", orb_str=3.5, halo="#e9c8ff", orb_z=17,
                       wall="#2a1f45", frame="#1c1530", desk="#3b2638", desk_f="#24182a", curtain="#4b2f7a",
                       win_fill="#9a86ff", win_fill_e=90, fill="#ffb3d9", lamp=420, weather="rain",
                       rain=("#cdbcff", "#a996e6"), trails="#e9ddff", dots="#ddd0ff", books=("#6a4aa0", "#c78bb8", "#3f5a8a")),
    "snow_night": dict(sky=("#4f6f9f", "#26386e", "#0b1230"), world=("#4a6a9a", "#0d1228"), haze=("#22305a", "#2c3a6a", "#3a4a7a"),
                       win="#ffd9a0", city_emit=(2.0, 1.4, 1.0), orb="moon", orb_col="#f4f8ff", orb_str=3.2, halo="#c8dcff", orb_z=17,
                       wall="#1f2740", frame="#141a2c", desk="#3a2c2a", desk_f="#211a1c", curtain="#2f4a72",
                       win_fill="#8fb0ff", win_fill_e=90, fill="#ffd0b0", lamp=460, weather="snow",
                       rain=("#f4f8ff", "#dce6ff"), trails="#e6efff", dots="#e8f0ff", books=("#3f5a8a", "#c9a27a", "#8a3f4a")),
    "dusk_rain": dict(sky=("#f0a070", "#b85a78", "#33204c"), world=("#e08a70", "#2a1838"), haze=("#5a3050", "#6a3a5a", "#7a4a6a"),
                      win="#ffe0a0", city_emit=(1.8, 1.3, 0.9), orb="sun", orb_col="#ffd8a8", orb_str=2.6, halo="#ffc8a0", orb_z=13,
                      wall="#3a2535", frame="#24161f", desk="#4a2e2a", desk_f="#2a1a1c", curtain="#5e3448",
                      win_fill="#ffb090", win_fill_e=110, fill="#ffc0a0", lamp=380, weather="rain",
                      rain=("#ffd8c8", "#e8b0b0"), trails="#ffe6dc", dots="#ffe0d6", books=("#a04a5a", "#e0b070", "#5a4a8a")),
    "teal_rain": dict(sky=("#3a9a9a", "#1d5a6a", "#0a1a26"), world=("#3a8a8a", "#08161c"), haze=("#173a48", "#1d4656", "#255466"),
                      win="#ffd890", city_emit=(2.2, 1.5, 1.0), orb="moon", orb_col="#effff9", orb_str=3.2, halo="#bff0ea", orb_z=17,
                      wall="#142a32", frame="#0d1c22", desk="#2e2a26", desk_f="#1c1a18", curtain="#1f5a5a",
                      win_fill="#7fe0d0", win_fill_e=90, fill="#ffc0a8", lamp=440, weather="rain",
                      rain=("#c0fff0", "#90d8d0"), trails="#dafff6", dots="#cff5ee", books=("#2f7a6a", "#e0a080", "#3a4a7a")),
    "dawn_clear": dict(sky=("#ffb890", "#c8a8d0", "#5a6aa8"), world=("#ffc8b0", "#3a4a80"), haze=("#6a6a90", "#7a7aa0", "#8a8ab0"),
                       win="#ffe8c0", city_emit=(0.9, 0.7, 0.5), orb="sun", orb_col="#fff0d8", orb_str=3.0, halo="#ffe0c0", orb_z=12,
                       wall="#3a3550", frame="#26223a", desk="#4a3a38", desk_f="#2c2426", curtain="#7a6a9a",
                       win_fill="#ffd8c0", win_fill_e=150, fill="#ffd0c0", lamp=300, weather="clear",
                       rain=("#ffffff", "#ffffff"), trails="#fff4ec", dots="#fff0e6", books=("#7a6aa0", "#e0a0a0", "#6a8aa0")),
}
THEME = arg("--theme", "rain_night")
T = THEMES[THEME]


def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def col(h, a=1.0):
    h = h.lstrip("#")
    return (*[lin(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)], a)


# ---------- 貼圖（numpy 產生，全部可平鋪） ----------
def image(name, arr):
    """arr: (H, W, 4) float，第 0 列＝圖片底部（Blender 慣例）。"""
    h, w = arr.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=False)
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.pack()
    return img


def stamp(a, cx, cy, r, val):
    """在環狀（可平鋪）畫布上蓋一個抗鋸齒圓點，取最大值。"""
    H, W = a.shape
    n = int(math.ceil(r)) + 2
    ys = np.arange(int(cy) - n, int(cy) + n + 1)
    xs = np.arange(int(cx) - n, int(cx) + n + 1)
    d = np.sqrt((ys[:, None] + 0.5 - cy) ** 2 + (xs[None, :] + 0.5 - cx) ** 2)
    v = np.clip(r - d + 0.5, 0, 1) * val
    ix = np.ix_(ys % H, xs % W)
    a[ix] = np.maximum(a[ix], v)


def tex_glass_trails(seed=1, W=512, H=1024):
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W))
    for _ in range(38):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        L, w, ph = rng.uniform(80, 420), rng.uniform(1.0, 2.2), rng.uniform(0, 6.28)
        for t in np.arange(0, L, 1.0):
            k = 1 - t / L
            stamp(a, x + 1.6 * math.sin(t / 30 + ph), y + t, w * (0.45 + 0.55 * k), 0.32 * k ** 0.6)
        stamp(a, x, y - 2, rng.uniform(3.5, 6.5), 0.85)
    return a


def tex_glass_dots(seed=2, W=512, H=512):
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W))
    for _ in range(700):
        stamp(a, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.8, 3.2) ** 1.2, rng.uniform(0.35, 0.8))
    return a


def tex_rain(seed=3, W=256, H=1024):
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W))
    for _ in range(220):
        x, y, L, v = int(rng.uniform(0, W)), rng.uniform(0, H), rng.uniform(25, 110), rng.uniform(0.15, 0.5)
        ys = (np.arange(int(y), int(y + L)) % H)
        a[ys, x] = np.maximum(a[ys, x], v * np.linspace(0.3, 1, len(ys)))
    return a


def tex_noise(seed=4, W=256, H=512, cut=3.5):
    """週期性雜訊（FFT 低通），上下左右都可平鋪。"""
    rng = np.random.default_rng(seed)
    F = np.fft.rfft2(rng.standard_normal((H, W)))
    fy = np.fft.fftfreq(H)[:, None] * H
    fx = np.fft.rfftfreq(W)[None, :] * W
    F *= np.exp(-(fx ** 2 + (fy / 2) ** 2) / (2 * cut ** 2))
    v = np.fft.irfft2(F, s=(H, W))
    return (v - v.min()) / (v.max() - v.min())


def tex_snow(seed, W=512, H=512, r=(1.0, 2.6)):
    """雪花：大小不一的柔和圓點（可平鋪）。"""
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W))
    for _ in range(260):
        stamp(a, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(*r), rng.uniform(0.4, 0.95))
    return a


def rgba(alpha, rgb=(1, 1, 1)):
    h, w = alpha.shape
    out = np.ones((h, w, 4))
    out[..., :3] = rgb
    out[..., 3] = alpha
    return out


def tex_screen(W=512, H=320):
    y, x = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
    img = np.zeros((H, W, 4))
    top, bot = np.array(col("#2a1b55")[:3]), np.array(col("#6a3fb5")[:3])
    img[..., :3] = bot * (1 - y[..., None]) + top * y[..., None]
    img[..., 3] = 1
    # 頻譜條
    for i in range(24):
        x0 = 0.12 + i * 0.032
        hgt = 0.12 + 0.45 * abs(math.sin(i * 0.7) * math.cos(i * 0.31)) + 0.08
        m = (x > x0) & (x < x0 + 0.02) & (y > 0.22) & (y < 0.22 + hgt)
        img[m, :3] = np.array(col("#e8c9ff")[:3]) * (0.6 + 0.4 * y[m, None])
    m = (np.abs(y - 0.16) < 0.006) & (x > 0.12) & (x < 0.88)
    img[m, :3] = np.array(col("#b58cff")[:3])
    return img


# ---------- 材質 ----------
def principled(name, color, rough=0.6, emit=None, strength=0.0, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = col(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = col(emit)
        b.inputs["Emission Strength"].default_value = strength
    return m


def emission(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = col(color)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs[0])
    return m, em


def scroll(nt, mapping, axis, tiles):
    """讓 Mapping 的位置在 0..LOOP 格內線性移動整數個 tile。"""
    for f, v in ((0, 0.0), (LOOP, float(tiles))):
        mapping.inputs["Location"].default_value[axis] = v
        mapping.inputs["Location"].keyframe_insert("default_value", index=axis, frame=f)
    linearize(nt)


def linearize(idblock):
    ad = idblock.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"


def alpha_layer(name, img, color, strength, scale=(1, 1), tiles=0, axis=1, extra_mask=None):
    """可捲動的半透明發光貼圖層。回傳材質。"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.blend_method = "BLEND"
    m.shadow_method = "NONE"
    m.show_transparent_back = False
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale[0], scale[1], 1)
    L.new(tc.outputs["UV"], mp.inputs["Vector"])
    tx = N.new("ShaderNodeTexImage")
    tx.image = img
    tx.extension = "REPEAT"
    L.new(mp.outputs[0], tx.inputs["Vector"])
    fac = tx.outputs["Alpha"]
    if extra_mask:
        fac = extra_mask(nt, tc, fac)
    tr = N.new("ShaderNodeBsdfTransparent")
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = col(color)
    em.inputs["Strength"].default_value = strength
    mix = N.new("ShaderNodeMixShader")
    L.new(fac, mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(em.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs[0])
    if tiles:
        scroll(nt, mp, axis, tiles)
    return m


def steam_mask(nt, tc, fac):
    """蒸氣形狀：底部淡入、往上消散、左右收窄。"""
    N, L = nt.nodes, nt.links
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["UV"], sep.inputs[0])

    def m_(op, a, b=None, clamp=False):
        n = N.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                L.new(x, n.inputs[i])
        return n.outputs[0]
    u, v = sep.outputs["X"], sep.outputs["Y"]
    side = m_("POWER", m_("SUBTRACT", 1.0, m_("ABSOLUTE", m_("MULTIPLY_ADD", u, 2.0) if False else m_("SUBTRACT", m_("MULTIPLY", u, 2.0), 1.0)), clamp=True), 1.6)
    bottom = m_("MULTIPLY", v, 6.0, clamp=True)
    top = m_("POWER", m_("SUBTRACT", 1.0, v, clamp=True), 1.4)
    shaped = m_("MULTIPLY", m_("MULTIPLY", side, bottom), top)
    thr = m_("MULTIPLY", m_("SUBTRACT", fac, 0.38, clamp=True), 2.2, clamp=True)
    return m_("MULTIPLY", m_("MULTIPLY", thr, shaped), 0.42)


# ---------- 幾何 ----------
def box(name, x0, x1, y0, y1, z0, z1, mat, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=2, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    ob = bpy.context.object
    ob.name = name
    ob.scale = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
    bpy.ops.object.transform_apply(scale=True)
    ob.data.materials.append(mat)
    if bevel:
        b = ob.modifiers.new("Bevel", "BEVEL")
        b.width = bevel
        b.segments = 3
    return ob


def cyl(name, x, y, z0, z1, r, mat, verts=48, r2=None):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=r if r2 is None else r2, depth=z1 - z0,
                                    location=(x, y, (z0 + z1) / 2))
    ob = bpy.context.object
    ob.name = name
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob


def plane(name, loc, size, rot, mat):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    ob.scale = (size[0], size[1], 1)
    ob.data.materials.append(mat)
    return ob


def sphere(name, loc, r, mat, seg=24):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg // 2, radius=r, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob


# ---------- 場景 ----------
WY = 0.6          # 牆面 y
WX, WZ0, WZ1 = 1.5, 1.0, 2.7   # 窗戶開口


def build_city():
    rng = np.random.default_rng(11)
    for li, (y, span, n, haze, emit) in enumerate(((7, 9, 14, T["haze"][0], T["city_emit"][0]), (14, 16, 18, T["haze"][1], T["city_emit"][1]),
                                                     (28, 30, 22, T["haze"][2], T["city_emit"][2]))):
        m = bpy.data.materials.new(f"City{li}")
        m.use_nodes = True
        nt = m.node_tree
        N, L = nt.nodes, nt.links
        N.clear()
        out = N.new("ShaderNodeOutputMaterial")
        tc = N.new("ShaderNodeTexCoord")
        br = N.new("ShaderNodeTexBrick")
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Mortar Size"].default_value = 0.09
        br.inputs["Brick Width"].default_value = 0.22 * (1 + li * 0.6)
        br.inputs["Row Height"].default_value = 0.3 * (1 + li * 0.6)
        br.inputs["Color1"].default_value = col(haze)
        br.inputs["Color2"].default_value = col(T["win"])
        br.inputs["Mortar"].default_value = col(haze)
        br.inputs["Bias"].default_value = -0.75
        br.offset = 0.0
        sp = N.new("ShaderNodeSeparateXYZ")
        L.new(tc.outputs["Object"], sp.inputs[0])
        cb = N.new("ShaderNodeCombineXYZ")
        L.new(sp.outputs["X"], cb.inputs["X"])
        L.new(sp.outputs["Z"], cb.inputs["Y"])
        L.new(cb.outputs[0], br.inputs["Vector"])
        em = N.new("ShaderNodeEmission")
        L.new(br.outputs["Color"], em.inputs["Color"])
        em.inputs["Strength"].default_value = emit
        L.new(em.outputs[0], out.inputs[0])
        xs = np.sort(rng.uniform(-span, span, n))
        for i, x in enumerate(xs):
            w = rng.uniform(0.8, 2.2) * (1 + li * 0.5)
            top = rng.uniform(*((0.9, 3.0), (1.6, 4.6), (1.2, 5.8))[li])
            box(f"Bld{li}_{i}", x - w / 2, x + w / 2, y, y + w, -8, top, m)


def build_sky():
    """遠方天空板：地平線粉紫 → 高空深紫，加一顆月亮。"""
    m = bpy.data.materials.new("SkyGrad")
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = N.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.3
    cr.elements[0].color = col(T["sky"][0])
    cr.elements[1].position = 0.62
    cr.elements[1].color = col(T["sky"][2])
    mid = cr.elements.new(0.42)
    mid.color = col(T["sky"][1])
    L.new(sep.outputs["Z"], ramp.inputs["Fac"])
    em = N.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    L.new(ramp.outputs["Color"], em.inputs["Color"])
    L.new(em.outputs[0], out.inputs[0])
    plane("Sky", (0, 70, 7), (160, 40), (math.radians(90), 0, 0), m)
    z, r = T["orb_z"], (1.6 if T["orb"] == "moon" else 2.6)            # 太陽：大一點、低一點，光暈更大
    moon, _ = emission("Moon", T["orb_col"], T["orb_str"])
    sphere("Moon", (-14, 68, z), r, moon)
    halo = alpha_layer("Halo", image("HaloTex", rgba(np.clip(1 - np.hypot(*np.mgrid[-1:1:128j, -1:1:128j]), 0, 1) ** 2.5 * 0.5)), T["halo"], 1.2)
    hs = 12 if T["orb"] == "moon" else 22
    plane("Halo", (-14, 67, z), (hs, hs), (math.radians(90), 0, 0), halo)


def build_room():
    wall = principled("Wall", T["wall"], 0.9)
    frame = principled("Frame", T["frame"], 0.5)
    desk = principled("Desk", T["desk"], 0.45)
    # 牆面（留窗洞）
    box("WallL", -4, -WX, WY, WY + 0.15, 0, 3.4, wall)
    box("WallR", WX, 4, WY, WY + 0.15, 0, 3.4, wall)
    box("WallB", -WX, WX, WY, WY + 0.15, 0, WZ0, wall)
    box("WallT", -WX, WX, WY, WY + 0.15, WZ1, 3.4, wall)
    # 窗框
    t = 0.05
    box("FrL", -WX, -WX + t, WY - 0.02, WY + 0.15, WZ0, WZ1, frame)
    box("FrR", WX - t, WX, WY - 0.02, WY + 0.15, WZ0, WZ1, frame)
    box("FrT", -WX, WX, WY - 0.02, WY + 0.15, WZ1 - t, WZ1, frame)
    box("FrB", -WX - 0.08, WX + 0.08, WY - 0.12, WY + 0.15, WZ0 - 0.03, WZ0 + 0.03, frame)
    box("FrMid", -0.025, 0.025, WY, WY + 0.12, WZ0, WZ1, frame)
    box("FrH", -WX, WX, WY, WY + 0.12, 1.88, 1.92, frame)
    # 書桌
    box("Desk", -2.6, 2.6, -0.55, WY - 0.02, 0.72, 0.78, desk, bevel=0.01)
    box("DeskFront", -2.6, 2.6, -0.52, -0.5, 0.0, 0.72, principled("DeskF", T["desk_f"], 0.7))
    # 窗簾（正弦皺褶）
    cur = principled("Curtain", T["curtain"], 0.85)
    for s in (-1, 1):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=40, y_subdivisions=2, size=1)
        ob = bpy.context.object
        ob.name = f"Curtain{s}"
        for v in ob.data.vertices:
            u = v.co.x + 0.5
            v.co = Vector((s * (WX - 0.15 + u * 0.75), WY - 0.08 - 0.06 * math.sin(u * 2 * math.pi * 5), 0.85 + (v.co.y + 0.5) * 2.4))
        ob.data.materials.append(cur)
        bpy.ops.object.shade_smooth()
        ob.modifiers.new("Solid", "SOLIDIFY").thickness = 0.01


def build_desk_items():
    # 筆電
    lap = principled("Laptop", "#cfc6e6", 0.35, metal=0.3)
    box("LapBase", -0.3, 0.3, -0.2, 0.18, 0.78, 0.8, lap, bevel=0.008)
    scr = bpy.data.materials.new("Screen")
    scr.use_nodes = True
    nt = scr.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    tx = N.new("ShaderNodeTexImage")
    tx.image = image("ScreenTex", tex_screen())
    em = N.new("ShaderNodeEmission")
    L.new(tx.outputs["Color"], em.inputs["Color"])
    L.new(em.outputs[0], out.inputs[0])
    for f in range(LOOP + 1):  # 螢幕亮度：每 10 秒 2 次緩慢呼吸
        em.inputs["Strength"].default_value = 1.6 + 0.35 * math.sin(2 * math.pi * 2 * f / LOOP)
        em.inputs["Strength"].keyframe_insert("default_value", frame=f)
    lid = box("LapLid", -0.3, 0.3, 0.17, 0.19, 0.8, 1.17, lap, bevel=0.008)
    lid.rotation_euler.x = math.radians(-12)
    s = plane("LapScreen", (0, 0.165, 0.985), (0.54, 0.33), (math.radians(90), 0, 0), scr)
    s.parent = lid
    s.matrix_parent_inverse = lid.matrix_world.inverted()
    # 檯燈
    lampm = principled("Lamp", "#2b2140", 0.4, metal=0.5)
    cyl("LampBase", -1.15, 0.25, 0.78, 0.81, 0.13, lampm)
    cyl("LampArm", -1.15, 0.25, 0.81, 1.35, 0.015, lampm)
    head = cyl("LampHead", -1.0, 0.18, 1.25, 1.42, 0.16, lampm, r2=0.05)
    head.rotation_euler = (math.radians(20), math.radians(25), 0)
    bulb_m, _ = emission("Bulb", "#ffd6a0", 60)
    sphere("LampBulb", (-0.97, 0.16, 1.27), 0.045, bulb_m)
    sp = bpy.data.lights.new("LampSpot", "SPOT")
    sp.energy = T["lamp"]
    sp.color = col("#ffb877")[:3]
    sp.spot_size = math.radians(95)
    sp.spot_blend = 0.6
    sp.shadow_soft_size = 0.15
    so = bpy.data.objects.new("LampSpot", sp)
    so.location = (-0.97, 0.16, 1.26)
    so.rotation_euler = (math.radians(18), math.radians(22), 0)
    bpy.context.collection.objects.link(so)
    # 馬克杯＋蒸氣
    mug = principled("Mug", "#efe6ff", 0.3)
    cyl("Mug", 0.85, -0.12, 0.78, 0.92, 0.065, mug)
    cyl("Coffee", 0.85, -0.12, 0.905, 0.91, 0.06, principled("Coffee", "#3a2418", 0.2))
    bpy.ops.mesh.primitive_torus_add(major_radius=0.04, minor_radius=0.011, location=(0.925, -0.12, 0.85), rotation=(math.radians(90), 0, 0))
    bpy.context.object.data.materials.append(mug)
    steam_img = image("SteamTex", rgba(tex_noise()))
    sm = alpha_layer("Steam", steam_img, "#f3eaff", 1.2, scale=(1, 1), tiles=-2, extra_mask=steam_mask)
    for i, rz in enumerate((0, 90)):
        plane(f"Steam{i}", (0.85, -0.12, 1.15), (0.22, 0.45), (math.radians(90), 0, math.radians(rz)), sm)
    # 書堆
    for i, (h, c, dx) in enumerate(((0.05, T["books"][0], 0), (0.04, T["books"][1], 0.02), (0.06, T["books"][2], -0.015))):
        z0 = 0.78 + sum(x[0] for x in ((0.05,), (0.04,), (0.06,))[:i])
        box(f"Book{i}", -1.85 + dx, -1.45 + dx, 0.0, 0.3, z0, z0 + h, principled(f"Book{i}", c, 0.7), bevel=0.004)
    # 盆栽
    cyl("Pot", 1.55, 0.3, 0.78, 0.98, 0.11, principled("Pot", "#d9cfe8", 0.6), r2=0.09)
    leaf = principled("Leaf", "#3f7a5a", 0.6)
    rng = np.random.default_rng(5)
    for i in range(9):
        a = i / 9 * 2 * math.pi
        ob = sphere(f"Leaf{i}", (1.55 + 0.1 * math.cos(a), 0.3 + 0.1 * math.sin(a), 1.12 + rng.uniform(0, 0.12)), 1.0, leaf, seg=16)
        ob.scale = (0.05, 0.13, 0.025)
        ob.rotation_euler = (rng.uniform(-0.6, 0.6), math.radians(35), a)


def build_window_fx():
    wx = T["weather"]
    if wx == "rain":   # 窗外雨絲（快速下落：每 10 秒 5 個 tile）
        rain = alpha_layer("Rain", image("RainTex", rgba(tex_rain() * 0.7)), T["rain"][0], 0.9, scale=(5, 2), tiles=5)
        plane("RainNear", (0, 2.2, 1.9), (9, 5), (math.radians(90), 0, 0), rain)
        rain2 = alpha_layer("Rain2", image("RainTex2", rgba(tex_rain(seed=8))), T["rain"][1], 0.9, scale=(9, 3), tiles=3)
        plane("RainFar", (0, 5, 2.0), (16, 8), (math.radians(90), 0, 0), rain2)
    elif wx == "snow":  # 雪：圓點慢慢飄（每 10 秒 1 個 tile），兩層速度不同
        near = alpha_layer("Snow", image("SnowTex", rgba(tex_snow(21) * 0.9)), T["rain"][0], 1.1, scale=(4, 2), tiles=1)
        plane("SnowNear", (0, 2.2, 1.9), (9, 5), (math.radians(90), 0, 0), near)
        far = alpha_layer("Snow2", image("SnowTex2", rgba(tex_snow(22, r=(0.6, 1.4)) * 0.7)), T["rain"][1], 0.9, scale=(8, 3), tiles=1)
        plane("SnowFar", (0, 5, 2.0), (16, 8), (math.radians(90), 0, 0), far)
    # 玻璃：下雨才有水痕（每 10 秒 1 個 tile）；靜止的小水珠／霜點都有
    if wx == "rain":
        trails = alpha_layer("GlassTrails", image("TrailTex", rgba(tex_glass_trails() * 0.55)), T["trails"], 0.45, scale=(2, 1), tiles=1)
        plane("GlassTrails", (0, WY + 0.07, (WZ0 + WZ1) / 2), (2 * WX, WZ1 - WZ0), (math.radians(90), 0, 0), trails)
    dots = alpha_layer("GlassDots", image("DotTex", rgba(tex_glass_dots() * (0.45 if wx == "rain" else 0.2))), T["dots"], 0.35, scale=(3, 1.7))
    plane("GlassDots", (0, WY + 0.068, (WZ0 + WZ1) / 2), (2 * WX, WZ1 - WZ0), (math.radians(90), 0, 0), dots)
    # 小燈串（垂掛曲線＋整數週期閃爍）
    wire = principled("Wire", "#1a1426", 0.5)
    n = 17
    for i in range(n):
        u = i / (n - 1)
        x = -WX + 0.1 + u * (2 * WX - 0.2)
        z = WZ1 - 0.06 - 0.16 * (1 - (2 * u - 1) ** 2)
        c = ("#ffd08a", "#ff9ccf", "#c9a2ff")[i % 3]
        m, em = emission(f"Fairy{i}", c, 6)
        k, ph = (1, 2, 3)[i % 3], i * 1.7
        for f in range(LOOP + 1):
            em.inputs["Strength"].default_value = 5 + 3.5 * math.sin(2 * math.pi * k * f / LOOP + ph)
            em.inputs["Strength"].keyframe_insert("default_value", frame=f)
        sphere(f"Fairy{i}", (x, WY - 0.06, z), 0.022, m, seg=12)
        if i < n - 1:
            u2 = (i + 1) / (n - 1)
            x2 = -WX + 0.1 + u2 * (2 * WX - 0.2)
            z2 = WZ1 - 0.06 - 0.16 * (1 - (2 * u2 - 1) ** 2)
            mid = Vector(((x + x2) / 2, WY - 0.06, (z + z2) / 2 + 0.01))
            ln = math.hypot(x2 - x, z2 - z)
            bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.003, depth=ln, location=mid,
                                                rotation=(0, math.atan2(x2 - x, z2 - z), 0))
            bpy.context.object.data.materials.append(wire)


def build_world_and_lights():
    sc = bpy.context.scene
    w = bpy.data.worlds.new("Sky")
    w.use_nodes = True
    nt = w.node_tree
    N, L = nt.nodes, nt.links
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = N.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.5
    cr.elements[0].color = col(T["world"][0])
    cr.elements[1].position = 0.62
    cr.elements[1].color = col(T["world"][1])
    L.new(sep.outputs["Z"], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], N["Background"].inputs["Color"])
    N["Background"].inputs["Strength"].default_value = 0.8
    sc.world = w
    # 窗戶透進來的冷色光
    a = bpy.data.lights.new("WindowFill", "AREA")
    a.energy = T["win_fill_e"]
    a.color = col(T["win_fill"])[:3]
    a.shape = "RECTANGLE"
    a.size, a.size_y = 2 * WX, WZ1 - WZ0
    ao = bpy.data.objects.new("WindowFill", a)
    ao.location = (0, WY + 0.2, (WZ0 + WZ1) / 2)
    ao.rotation_euler = (math.radians(-90), 0, 0)
    bpy.context.collection.objects.link(ao)
    p = bpy.data.lights.new("Fill", "POINT")
    p.energy = 40
    p.color = col(T["fill"])[:3]
    po = bpy.data.objects.new("Fill", p)
    po.location = (0.5, -2.5, 2.0)
    bpy.context.collection.objects.link(po)


def setup(res, samples):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x = res
    sc.render.resolution_y = int(res * 9 / 16)
    sc.render.fps = 30
    sc.frame_start, sc.frame_end = 0, LOOP - 1
    e = sc.eevee
    e.taa_render_samples = samples
    e.use_bloom = True
    e.bloom_threshold = 0.9
    e.bloom_intensity = 0.06
    e.bloom_radius = 5.0
    e.use_gtao = True
    e.use_soft_shadows = True
    e.shadow_cube_size = "1024"
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Punchy"
    except TypeError:
        pass
    cam = bpy.data.cameras.new("Cam")
    cam.lens = 30
    cam.dof.use_dof = True
    cam.dof.focus_distance = 3.7
    cam.dof.aperture_fstop = 1.4
    co = bpy.data.objects.new("Cam", cam)
    bpy.context.collection.objects.link(co)
    co.location = (0.0, -3.3, 1.22)
    d = Vector((0.0, WY, 1.62)) - co.location
    co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.camera = co
    sc.render.image_settings.file_format = "PNG"


if __name__ == "__main__":
    test = "--test" in argv
    res = int(arg("--res", "960" if test else "1920"))
    samples = int(arg("--samples", "24" if test else "64"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup(res, samples)
    build_world_and_lights()
    build_sky()
    build_city()
    build_room()
    build_window_fx()
    build_desk_items()
    for idb in [m.node_tree for m in bpy.data.materials if m.node_tree] + [m for m in bpy.data.materials]:
        linearize(idb)
    os.makedirs(OUT, exist_ok=True)
    sc = bpy.context.scene
    print("THEME", THEME, flush=True)
    if test:
        for f in (0, 150):
            sc.frame_set(f)
            sc.render.filepath = os.path.join(OUT, "frames", f"test_{f:03d}.png")
            bpy.ops.render.render(write_still=True)
            try:
                import gpu
                print("GPU_RENDERER", gpu.platform.renderer_get(), flush=True)
            except Exception:
                pass
    else:
        sc.render.filepath = os.path.join(OUT, "frames", "f_")
        n, k = int(arg("--parts", "1")), int(arg("--part", "0"))      # 雲端平行：N 台各算連續的一段
        sc.frame_start, sc.frame_end = LOOP * k // n, LOOP * (k + 1) // n - 1
        bpy.ops.render.render(animation=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "lofi_room.blend"))
