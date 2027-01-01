"""切割影片（eggcut.py）可以換的東西：每一種回傳 (網格 bmesh, 外皮材質, 切面材質, 中文名, 英文名)。
切面材質一律用「物件座標」算顏色（碎塊移動時座標不變），所以切到哪裡都看得到正確的內部結構。
要加新東西：寫一個 make_xxx()，加進 OBJECTS。
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import kit

L = kit.srgb2lin


# ---------- 節點小工具 ----------
class NT:
    def __init__(self, name, rough=0.5):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.p = self.t.nodes["Principled BSDF"]
        self.p.inputs["Roughness"].default_value = rough
        self.co = self.t.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        sep = self.t.nodes.new("ShaderNodeSeparateXYZ")
        self.t.links.new(self.co, sep.inputs[0])
        self.x, self.y, self.z = sep.outputs

    def link(self, a, b):
        self.t.links.new(a, b)

    def math(self, op, a, b=None, c=None):
        n = self.t.nodes.new("ShaderNodeMath")
        n.operation = op
        for k, v in enumerate((a, b, c)):
            if v is None:
                continue
            if not isinstance(v, bpy.types.NodeSocket):
                n.inputs[k].default_value = float(v)
            else:
                self.link(v, n.inputs[k])
        return n.outputs[0]

    def vec(self, op, a, b=None):
        n = self.t.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if not isinstance(v, bpy.types.NodeSocket):
                n.inputs[k].default_value = tuple(v)
            else:
                self.link(v, n.inputs[k])
        return n.outputs["Value"] if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else n.outputs["Vector"]

    def ramp(self, fac, stops):
        cr = self.t.nodes.new("ShaderNodeValToRGB")
        els = cr.color_ramp.elements
        els[0].position, els[0].color = stops[0][0], (*stops[0][1], 1)
        els[1].position, els[1].color = stops[-1][0], (*stops[-1][1], 1)
        for pos, col in stops[1:-1]:
            e = els.new(pos)
            e.color = (*col, 1)
        self.link(fac, cr.inputs["Fac"])
        return cr.outputs["Color"]

    def mix(self, fac, a, b):
        n = self.t.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        self.link(fac, n.inputs["Factor"])
        for sock, v in ((n.inputs[6], a), (n.inputs[7], b)):
            if not isinstance(v, bpy.types.NodeSocket):
                sock.default_value = (*v, 1)
            else:
                self.link(v, sock)
        return n.outputs[2]

    def noise(self, scale, detail=4):
        n = self.t.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        self.link(self.co, n.inputs["Vector"])
        return n.outputs["Fac"]

    def voronoi(self, scale):
        n = self.t.nodes.new("ShaderNodeTexVoronoi")
        n.inputs["Scale"].default_value = scale
        self.link(self.co, n.inputs["Vector"])
        return n.outputs["Distance"]

    def color(self, c):
        self.link(c, self.p.inputs["Base Color"])

    def bump(self, h, strength):
        b = self.t.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = strength
        self.link(h, b.inputs["Height"])
        self.link(b.outputs["Normal"], self.p.inputs["Normal"])


def sss(m, w=0.3, rad=(0.08, 0.07, 0.05)):
    p = m.node_tree.nodes["Principled BSDF"]
    for k in ("Subsurface Weight", "Subsurface"):
        if k in p.inputs:
            p.inputs[k].default_value = w
            break
    if "Subsurface Radius" in p.inputs:
        p.inputs["Subsurface Radius"].default_value = rad


def mesh_from_sphere(fn, seg=128, rings=64):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=seg, ring_count=rings)
    src = bpy.context.object
    for v in src.data.vertices:
        v.co = Vector(fn(*v.co))
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    return bm


# ---------- 水煮蛋 ----------
def make_egg():
    A, B, ASYM = 0.62, 0.44, 0.10
    xs = np.linspace(-A, A, 400)
    ZC = float(np.max(B * np.sqrt(np.clip(1 - (xs / A) ** 2, 0, 1)) * (1 + ASYM * xs / A)))
    yc, yr = (-0.05, 0.0, ZC), 0.55 * B
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y * (1 + ASYM * u), ZC + B * z * (1 + ASYM * u)))
    out = kit.mat("eggwhite", L([0.97, 0.96, 0.93]), 0.22, coat=0.3)
    sss(out, 0.35)
    n = NT("egg_in", 0.55)
    nz = n.noise(60)
    d = n.math("DIVIDE", n.math("MULTIPLY_ADD", nz, 0.012, n.vec("DISTANCE", n.co, yc)), yr)
    n.color(n.ramp(d, [(0.0, L([0.98, 0.60, 0.08])), (0.93, L([1.0, 0.78, 0.25])), (0.985, L([0.96, 0.95, 0.91])), (1.0, L([0.96, 0.95, 0.91]))]))
    n.bump(nz, 0.15)
    return bm, out, n.m, "水煮蛋", "boiled egg"


# ---------- 西瓜 ----------
def make_watermelon():
    A, B = 0.80, 0.54
    ZC = B * 0.96
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + B * z))
    o = NT("melon_out", 0.35)
    n_ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    w = o.math("SINE", o.math("ADD", o.math("MULTIPLY", n_ang, 8.0), o.math("MULTIPLY", o.noise(4, 6), 3.0)))
    o.color(o.ramp(w, [(0.0, L([0.05, 0.22, 0.06])), (0.45, L([0.07, 0.28, 0.08])), (0.6, L([0.30, 0.55, 0.20])), (1.0, L([0.36, 0.60, 0.24]))]))
    o.bump(o.noise(40), 0.05)
    n = NT("melon_in", 0.6)
    q = n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (1 / A, 1 / B, 1 / B))
    rn = n.vec("LENGTH", q)
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(25), 0.01, rn),
                   [(0.0, L([0.92, 0.16, 0.20])), (0.84, L([0.95, 0.30, 0.30])), (0.88, L([0.96, 0.90, 0.80])),
                    (0.95, L([0.70, 0.85, 0.55])), (0.965, L([0.07, 0.30, 0.08])), (1.0, L([0.05, 0.22, 0.06]))])
    seed = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(9), 0.07),
                  n.math("MULTIPLY", n.math("GREATER_THAN", rn, 0.42), n.math("LESS_THAN", rn, 0.78)))
    n.color(n.mix(seed, flesh, L([0.04, 0.03, 0.03])))
    n.bump(n.noise(80), 0.2)
    return bm, o.m, n.m, "西瓜", "watermelon"


# ---------- 草莓鮮奶油蛋糕 ----------
def make_cake():
    R, H = 0.62, 0.62
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=H, vertices=160)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, H / 2))   # 網格本身要從 z=0 到 H（物件位置不算進物件座標）
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 1e-4], cuts=8)
    o = NT("frost", 0.45)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(30), 0.1, o.math("DIVIDE", o.z, H)),
                   [(0.0, L([0.98, 0.94, 0.92])), (0.9, L([0.99, 0.95, 0.94])), (0.96, L([0.97, 0.66, 0.74])), (1.0, L([0.97, 0.66, 0.74]))]))
    o.bump(o.noise(20), 0.15)
    sss(o.m, 0.2)
    n = NT("cake_in", 0.75)
    hz = n.math("MULTIPLY_ADD", n.noise(18), 0.012, n.math("DIVIDE", n.z, H))
    sponge, cream, jam = L([0.93, 0.72, 0.38]), L([0.99, 0.97, 0.92]), L([0.85, 0.12, 0.22])
    layers = n.ramp(hz, [(0.0, sponge), (0.24, sponge), (0.245, cream), (0.29, jam), (0.31, cream), (0.35, sponge),
                         (0.58, sponge), (0.585, cream), (0.63, jam), (0.65, cream), (0.69, sponge), (0.91, sponge),
                         (0.915, cream), (1.0, cream)])
    r = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    edge = n.math("GREATER_THAN", r, R - 0.035)
    n.color(n.mix(edge, layers, L([0.99, 0.95, 0.94])))
    n.bump(n.noise(90), 0.25)
    return bm, o.m, n.m, "鮮奶油蛋糕", "layer cake"


# ---------- 共用：形狀 ----------
def ell_rn(n, A, B, C, zc):
    """物件座標到橢球中心的「正規化半徑」：表面＝1、中心＝0。"""
    return n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, zc)), (1 / A, 1 / B, 1 / C)))


def axis_r(n, axis, zc, R):
    """到某條水平軸（x 或 y）的距離 / R。"""
    m = (0, 1, 1) if axis == "x" else (1, 0, 1)
    return n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, zc)), m)), R)


def step(n, x, edge):
    return n.math("GREATER_THAN", x, edge)


def mesh_cylinder(R, H, cuts=8, bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=H, vertices=160)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, H / 2))
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 1e-4], cuts=cuts)
    if bevel:
        bm.normal_update()
        rim = [e for e in bm.edges if len(e.link_faces) == 2 and abs(e.link_faces[0].normal.z - e.link_faces[1].normal.z) > 0.9]
        bmesh.ops.bevel(bm, geom=rim, offset=bevel, segments=6, profile=0.5, affect="EDGES")
    return bm


def superellipsoid(A, B, C, e=0.35, zc=None):
    """圓角方塊：e 越小越方。"""
    zc = C if zc is None else zc

    def sg(v):
        return math.copysign(abs(v) ** e, v)
    return mesh_from_sphere(lambda u, y, z: (A * sg(u), B * sg(y), zc + C * sg(z)))


# ---------- 柳橙 ----------
def make_orange():
    R = 0.50
    ZC = R * 0.94
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * 0.94 * z))
    o = NT("orange_peel", 0.45)
    o.color(o.ramp(o.noise(8, 3), [(0.0, L([0.95, 0.42, 0.04])), (1.0, L([1.0, 0.55, 0.10]))]))
    o.bump(o.math("ADD", o.voronoi(70), o.math("MULTIPLY", o.noise(30), 0.3)), 0.25)
    n = NT("orange_in", 0.35)
    rn = ell_rn(n, R, R, R * 0.94, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 5.0)))      # 10 瓣
    memb = n.math("MAXIMUM", n.math("LESS_THAN", seg, 0.05), n.math("LESS_THAN", rn, 0.10))
    juice = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(28), 0.6, n.math("MULTIPLY", n.noise(12), 0.3)),
                   [(0.0, L([1.0, 0.62, 0.10])), (0.6, L([0.98, 0.48, 0.04])), (1.0, L([0.92, 0.38, 0.02]))])
    flesh = n.mix(memb, juice, L([1.0, 0.92, 0.75]))
    pith = step(n, rn, 0.86)
    peel = step(n, rn, 0.95)
    n.color(n.mix(peel, n.mix(pith, flesh, L([1.0, 0.95, 0.82])), L([0.98, 0.50, 0.06])))
    n.bump(n.voronoi(28), 0.3)
    return bm, o.m, n.m, "柳橙", "orange"


# ---------- 奇異果 ----------
def make_kiwi():
    A, B = 0.58, 0.40
    ZC = B * 0.97
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + B * z))
    o = NT("kiwi_skin", 0.85)
    o.color(o.ramp(o.noise(10, 5), [(0.0, L([0.36, 0.24, 0.12])), (1.0, L([0.50, 0.36, 0.20]))]))
    o.bump(o.noise(220, 2), 0.6)
    n = NT("kiwi_in", 0.3)
    rn = ell_rn(n, A, B, B, ZC)
    ra = axis_r(n, "x", ZC, B)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    rays = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 18.0)))
    flesh = n.ramp(n.math("MULTIPLY_ADD", rays, 0.25, ra),
                   [(0.0, L([0.96, 0.95, 0.80])), (0.22, L([0.90, 0.92, 0.62])), (0.30, L([0.52, 0.80, 0.18])),
                    (0.75, L([0.36, 0.70, 0.10])), (1.0, L([0.30, 0.62, 0.08]))])
    ring = n.math("MULTIPLY", step(n, ra, 0.26), n.math("LESS_THAN", ra, 0.40))
    seeds = n.math("MULTIPLY", ring, n.math("LESS_THAN", n.voronoi(34), 0.12))
    col = n.mix(seeds, flesh, L([0.05, 0.04, 0.03]))
    n.color(n.mix(step(n, rn, 0.96), col, L([0.42, 0.30, 0.16])))
    n.bump(n.noise(70), 0.2)
    return bm, o.m, n.m, "奇異果", "kiwi"


# ---------- 酪梨 ----------
def make_avocado():
    A, B = 0.62, 0.42
    ZC = B * 0.95
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y * (1 - 0.22 * u), ZC + B * z * (1 - 0.22 * u)))
    o = NT("avo_skin", 0.6)
    o.color(o.ramp(o.noise(6, 4), [(0.0, L([0.07, 0.15, 0.05])), (1.0, L([0.16, 0.26, 0.08]))]))
    o.bump(o.voronoi(45), 0.5)
    n = NT("avo_in", 0.45)
    taper = n.math("MULTIPLY_ADD", n.math("DIVIDE", n.x, A), -0.22, 1.0)
    rr = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (0, 1, 1))), n.math("MULTIPLY", taper, B))
    rn = n.math("SQRT", n.math("ADD", n.math("POWER", n.math("DIVIDE", n.x, A), 2.0), n.math("POWER", rr, 2.0)))
    flesh = n.ramp(rn, [(0.0, L([0.93, 0.90, 0.48])), (0.55, L([0.86, 0.88, 0.40])), (0.85, L([0.58, 0.76, 0.22])),
                        (0.95, L([0.36, 0.58, 0.12])), (0.97, L([0.10, 0.18, 0.05])), (1.0, L([0.08, 0.15, 0.05]))])
    pd = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (-0.12, 0, ZC)), (0.85, 1, 1))), 0.25)
    pit = n.ramp(n.math("MULTIPLY_ADD", n.noise(20), 0.05, pd),
                 [(0.0, L([0.85, 0.72, 0.52])), (0.85, L([0.70, 0.52, 0.32])), (0.93, L([0.35, 0.20, 0.10])), (1.0, L([0.35, 0.20, 0.10]))])
    n.color(n.mix(n.math("LESS_THAN", pd, 1.0), flesh, pit))
    n.bump(n.noise(50), 0.15)
    return bm, o.m, n.m, "酪梨", "avocado"


# ---------- 火龍果 ----------
def make_dragonfruit():
    A, B = 0.56, 0.42
    ZC = B * 0.97
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + B * z))
    o = NT("dragon_skin", 0.35)
    v = o.voronoi(4)            # 大片鱗片：大部分洋紅，只有鱗片尖端（離中心最遠處）帶黃綠
    o.color(o.ramp(v, [(0.0, L([0.90, 0.08, 0.42])), (0.75, L([0.80, 0.06, 0.36])), (0.88, L([0.75, 0.55, 0.20])), (1.0, L([0.45, 0.70, 0.15]))]))
    o.bump(v, 0.4)
    n = NT("dragon_in", 0.4)
    rn = ell_rn(n, A, B, B, ZC)
    seeds = n.math("LESS_THAN", n.voronoi(40), 0.09)
    flesh = n.mix(seeds, n.ramp(n.noise(8), [(0.0, L([0.97, 0.96, 0.94])), (1.0, L([0.93, 0.92, 0.90]))]), L([0.04, 0.03, 0.03]))
    n.color(n.mix(step(n, rn, 0.93), flesh, L([0.90, 0.10, 0.42])))
    n.bump(n.noise(80), 0.15)
    return bm, o.m, n.m, "火龍果", "dragon fruit"


# ---------- 起司（紅蠟高達） ----------
def make_cheese():
    R, H = 0.62, 0.42
    bm = mesh_cylinder(R, H, 6, bevel=0.06)
    o = NT("wax", 0.18)
    o.color(o.ramp(o.noise(3, 2), [(0.0, L([0.70, 0.04, 0.04])), (1.0, L([0.82, 0.08, 0.06]))]))
    o.bump(o.noise(15), 0.05)
    n = NT("cheese_in", 0.55)
    r = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    hz = n.math("MINIMUM", n.z, n.math("SUBTRACT", H, n.z))
    rind = n.math("MAXIMUM", step(n, r, 0.965), n.math("LESS_THAN", hz, 0.018))
    holes = n.math("LESS_THAN", n.voronoi(5), 0.06)
    body = n.mix(holes, n.ramp(n.noise(10), [(0.0, L([0.98, 0.86, 0.42])), (1.0, L([0.96, 0.80, 0.34]))]), L([0.80, 0.62, 0.20]))
    n.color(n.mix(rind, body, L([0.78, 0.06, 0.05])))
    n.bump(n.math("ADD", n.math("MULTIPLY", holes, -1.0), n.math("MULTIPLY", n.noise(60), 0.2)), 0.4)
    return bm, o.m, n.m, "起司", "cheese wheel"


# ---------- 吐司麵包 ----------
def make_bread():
    A, B, C = 0.66, 0.40, 0.36
    E = 0.4
    bm = superellipsoid(A, B, C, E)
    o = NT("crust", 0.6)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 4), 0.4, o.math("DIVIDE", o.z, 2 * C)),
                   [(0.0, L([0.62, 0.36, 0.14])), (0.6, L([0.72, 0.42, 0.16])), (1.0, L([0.52, 0.28, 0.10]))]))
    o.bump(o.noise(40), 0.3)
    n = NT("crumb", 0.85)
    k = 2 / E                   # 超橢球的「半徑」：(|x/A|^k + |y/B|^k + |z/C|^k)^(1/k)，表面＝1
    terms = [n.math("POWER", n.math("ABSOLUTE", n.math("DIVIDE", c, d)), k)
             for c, d in ((n.x, A), (n.y, B), (n.math("SUBTRACT", n.z, C), C))]
    rs = n.math("POWER", n.math("ADD", n.math("ADD", terms[0], terms[1]), terms[2]), 1 / k)
    holes = n.math("LESS_THAN", n.voronoi(22), 0.13)
    crumb = n.mix(holes, n.ramp(n.noise(25), [(0.0, L([0.97, 0.91, 0.78])), (1.0, L([0.93, 0.85, 0.68]))]), L([0.80, 0.70, 0.52]))
    n.color(n.mix(step(n, rs, 0.94), crumb, L([0.66, 0.38, 0.15])))
    n.bump(n.math("ADD", n.math("MULTIPLY", holes, -0.6), n.noise(90)), 0.5)
    return bm, o.m, n.m, "吐司", "loaf of bread"


# ---------- 彩虹蛋糕 ----------
def make_rainbow_cake():
    R, H = 0.60, 0.66
    bm = mesh_cylinder(R, H, 8)
    o = NT("rb_frost", 0.4)
    o.color(o.ramp(o.noise(20), [(0.0, L([0.98, 0.97, 0.96])), (1.0, L([0.95, 0.93, 0.95]))]))
    o.bump(o.noise(18), 0.2)
    sss(o.m, 0.2)
    n = NT("rb_in", 0.7)
    hz = n.math("MULTIPLY_ADD", n.noise(14), 0.008, n.math("DIVIDE", n.z, H))
    cream = L([0.99, 0.98, 0.95])
    cols = [L(c) for c in ([0.62, 0.30, 0.85], [0.25, 0.45, 0.95], [0.20, 0.75, 0.45], [0.98, 0.85, 0.20], [0.98, 0.55, 0.15], [0.92, 0.20, 0.25])]
    stops, z = [(0.0, cream)], 0.02
    for c in cols:                   # 每層蛋糕之間夾一條白奶油
        stops += [(z, cream), (z + 0.012, c), (z + 0.14, c)]
        z += 0.155
    stops += [(min(0.99, z + 0.01), cream), (1.0, cream)]
    layers = n.ramp(hz, stops)
    r = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    n.color(n.mix(step(n, r, R - 0.03), layers, L([0.98, 0.97, 0.96])))
    n.bump(n.noise(90), 0.25)
    return bm, o.m, n.m, "彩虹蛋糕", "rainbow cake"


# ---------- 晶洞 ----------
def make_geode():
    R = 0.50
    ZC = R * 0.95

    def rough(u, y, z):
        return 1 + 0.05 * math.sin(5 * u + 3 * y) * math.sin(4 * z + 2 * u) + 0.03 * math.sin(11 * y - 7 * z)
    bm = mesh_from_sphere(lambda u, y, z: (R * u * rough(u, y, z), R * 0.95 * y * rough(u, y, z), ZC + R * 0.9 * z * rough(u, y, z)))
    o = NT("rock", 0.9)
    o.color(o.ramp(o.noise(6, 6), [(0.0, L([0.40, 0.36, 0.32])), (1.0, L([0.60, 0.55, 0.48]))]))
    o.bump(o.noise(25, 8), 0.6)
    n = NT("geode_in", 0.15)
    rn = n.math("MULTIPLY_ADD", n.noise(4, 3), 0.08, ell_rn(n, R, R * 0.95, R * 0.9, ZC))
    bands = n.math("SINE", n.math("MULTIPLY", rn, 90.0))
    agate = n.ramp(n.math("MULTIPLY_ADD", bands, 0.5, 0.5), [(0.0, L([0.30, 0.45, 0.75])), (0.5, L([0.85, 0.88, 0.95])), (1.0, L([0.20, 0.32, 0.62]))])
    crystal = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(18), 0.8, n.math("MULTIPLY", rn, 0.6)),
                     [(0.0, L([0.20, 0.05, 0.35])), (0.4, L([0.55, 0.25, 0.80])), (1.0, L([0.85, 0.70, 0.98]))])
    col = n.mix(step(n, rn, 0.55), crystal, agate)
    n.color(n.mix(step(n, rn, 0.86), col, L([0.55, 0.50, 0.45])))
    n.bump(n.voronoi(18), 0.5)
    return bm, o.m, n.m, "晶洞", "geode"


# ---------- 彩虹蠟燭 ----------
def make_candle():
    R, H = 0.42, 0.78
    bm = mesh_cylinder(R, H, 10)
    o = NT("candle_out", 0.35)
    o.color(o.ramp(o.math("DIVIDE", o.z, H), [(0.0, L([0.92, 0.25, 0.35])), (0.5, L([0.98, 0.70, 0.30])), (1.0, L([0.40, 0.70, 0.95]))]))
    sss(o.m, 0.5, (0.2, 0.12, 0.08))
    n = NT("candle_in", 0.4)
    r = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    rr = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.06, r)
    n.color(n.ramp(rr, [(0.0, L([0.98, 0.97, 0.94])), (0.06, L([0.98, 0.97, 0.94])), (0.08, L([0.55, 0.30, 0.85])),
                        (0.25, L([0.30, 0.55, 0.95])), (0.42, L([0.25, 0.80, 0.55])), (0.58, L([0.98, 0.85, 0.25])),
                        (0.75, L([0.98, 0.55, 0.20])), (0.92, L([0.92, 0.25, 0.35])), (1.0, L([0.92, 0.25, 0.35]))]))
    sss(n.m, 0.5, (0.2, 0.12, 0.08))
    return bm, o.m, n.m, "彩虹蠟燭", "rainbow candle"


# ---------- 手工皂 ----------
def make_soap():
    A, B, C = 0.62, 0.40, 0.26
    bm = superellipsoid(A, B, C, 0.3)

    def swirl(t):
        return t.ramp(t.math("MULTIPLY_ADD", t.math("SINE", t.math("MULTIPLY_ADD", t.noise(2.2, 6), 14.0, t.math("MULTIPLY", t.x, 3.0))), 0.5, 0.5),
                      [(0.0, L([0.62, 0.45, 0.85])), (0.35, L([0.97, 0.95, 0.97])), (0.65, L([0.45, 0.80, 0.80])), (1.0, L([0.98, 0.75, 0.82]))])
    o = NT("soap_out", 0.25)
    o.color(swirl(o))
    sss(o.m, 0.4)
    n = NT("soap_in", 0.35)
    n.color(swirl(n))
    sss(n.m, 0.4)
    return bm, o.m, n.m, "手工皂", "bar of soap"


# ---------- 共用：柑橘類（檸檬、萊姆、葡萄柚） ----------
def citrus(name, A, R, peel, pith, juice_a, juice_b, segs, zh, en, shape=None):
    ZC = R * 0.95
    bm = mesh_from_sphere(shape or (lambda u, y, z: (A * u, R * y, ZC + R * 0.95 * z)))
    o = NT(f"{name}_peel", 0.4)
    o.color(o.ramp(o.noise(8, 3), [(0.0, L(peel[0])), (1.0, L(peel[1]))]))
    o.bump(o.math("ADD", o.voronoi(80), o.math("MULTIPLY", o.noise(30), 0.3)), 0.25)
    n = NT(f"{name}_in", 0.3)
    rn = ell_rn(n, A, R, R * 0.95, ZC)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)          # 柑橘的瓣繞著長軸（x）排
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, segs / 2)))
    ra = axis_r(n, "x", ZC, R)
    memb = n.math("MAXIMUM", n.math("LESS_THAN", seg, 0.05), n.math("LESS_THAN", ra, 0.09))
    juice = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(30), 0.6, n.math("MULTIPLY", n.noise(12), 0.3)),
                   [(0.0, L(juice_a)), (1.0, L(juice_b))])
    flesh = n.mix(memb, juice, L(pith))
    n.color(n.mix(step(n, rn, 0.95), n.mix(step(n, rn, 0.87), flesh, L(pith)), L(peel[1])))
    n.bump(n.voronoi(30), 0.3)
    sss(n.m, 0.15)
    return bm, o.m, n.m, zh, en


def make_lemon():
    A, R = 0.62, 0.44
    ZC = R * 0.95

    def lemon(u, y, z):                    # 兩端尖尖的檸檬
        tip = 1 - 0.55 * abs(u) ** 6
        return (A * u * (1 + 0.1 * abs(u) ** 8), R * y * tip, ZC + R * 0.95 * z * tip)
    return citrus("lemon", A, R, ([0.98, 0.82, 0.10], [1.0, 0.90, 0.20]), [0.99, 0.96, 0.82],
                  [1.0, 0.93, 0.45], [0.96, 0.85, 0.30], 10, "檸檬", "lemon", shape=lemon)


def make_lime():
    return citrus("lime", 0.46, 0.42, ([0.20, 0.50, 0.10], [0.32, 0.62, 0.14]), [0.92, 0.96, 0.78],
                  [0.70, 0.88, 0.40], [0.55, 0.80, 0.28], 10, "萊姆", "lime")


def make_grapefruit():
    return citrus("grapefruit", 0.60, 0.56, ([0.98, 0.62, 0.30], [1.0, 0.72, 0.38]), [1.0, 0.92, 0.84],
                  [0.98, 0.42, 0.42], [0.90, 0.28, 0.32], 12, "葡萄柚", "grapefruit")


# ---------- 番茄 ----------
def make_tomato():
    R = 0.52
    ZC = R * 0.82

    def tom(u, y, z):
        lobe = 1 + 0.04 * math.cos(5 * math.atan2(y, u))
        return (R * u * lobe, R * y * lobe, ZC + R * 0.80 * z)
    bm = mesh_from_sphere(tom)
    o = NT("tomato_skin", 0.15)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.82, 0.08, 0.05])), (1.0, L([0.92, 0.16, 0.08]))]))
    o.bump(o.noise(30), 0.03)
    n = NT("tomato_in", 0.25)
    rn = ell_rn(n, R, R, R * 0.80, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    lob = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 2.5)))           # 5 個子房
    loc = n.math("MULTIPLY", n.math("GREATER_THAN", lob, 0.35), n.math("MULTIPLY", step(n, rn, 0.22), n.math("LESS_THAN", rn, 0.72)))
    seeds = n.math("MULTIPLY", loc, n.math("LESS_THAN", n.voronoi(30), 0.10))
    wall = n.ramp(n.noise(10), [(0.0, L([0.90, 0.14, 0.08])), (1.0, L([0.96, 0.26, 0.12]))])
    gel = n.ramp(n.noise(14), [(0.0, L([0.95, 0.55, 0.20])), (1.0, L([0.98, 0.70, 0.30]))])
    col = n.mix(seeds, n.mix(loc, wall, gel), L([0.95, 0.85, 0.55]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.82, 0.08, 0.05])))
    sss(n.m, 0.2, (0.2, 0.05, 0.03))
    n.bump(n.noise(60), 0.1)
    return bm, o.m, n.m, "番茄", "tomato"


# ---------- 紫洋蔥 ----------
def make_red_onion():
    R = 0.50
    ZC = R * 0.92

    def onion(u, y, z):
        k = 1 - 0.18 * max(0.0, z) ** 2
        return (R * u * k, R * y * k, ZC + R * 0.92 * z * (1 + 0.15 * max(0.0, z) ** 3))
    bm = mesh_from_sphere(onion)
    o = NT("onion_skin", 0.35)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 2), 0.3, o.math("SINE", o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 18.0))),
                   [(0.0, L([0.45, 0.10, 0.22])), (1.0, L([0.62, 0.18, 0.32]))]))
    o.bump(o.noise(50), 0.05)
    n = NT("onion_in", 0.3)
    rn = ell_rn(n, R, R, R * 0.92, ZC)
    rings = n.math("FRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(3, 2), 0.02, rn), 9.0))
    edge = n.math("MAXIMUM", n.math("GREATER_THAN", rings, 0.86), n.math("LESS_THAN", rings, 0.05))
    n.color(n.mix(edge, n.ramp(rings, [(0.0, L([0.96, 0.92, 0.95])), (1.0, L([0.92, 0.84, 0.90]))]), L([0.60, 0.16, 0.36])))
    sss(n.m, 0.3, (0.1, 0.08, 0.1))
    n.bump(edge, 0.15)
    return bm, o.m, n.m, "紫洋蔥", "red onion"


# ---------- 瑞士捲 ----------
def make_swiss_roll():
    R, LEN = 0.40, 1.15
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=LEN, vertices=160)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, R))
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 1e-4], cuts=8)
    o = NT("roll_out", 0.7)
    o.color(o.ramp(o.noise(12, 4), [(0.0, L([0.62, 0.36, 0.14])), (1.0, L([0.75, 0.48, 0.20]))]))
    o.bump(o.noise(40), 0.2)
    n = NT("roll_in", 0.7)
    dy, dz = n.y, n.math("SUBTRACT", n.z, R)
    r = axis_r(n, "x", R, R)
    th = n.math("DIVIDE", n.math("ADD", n.math("ARCTAN2", dz, dy), math.pi), 2 * math.pi)
    spiral = n.math("FRACT", n.math("SUBTRACT", n.math("MULTIPLY", r, 4.0), th))    # 4 圈的螺旋
    cream = n.math("LESS_THAN", spiral, 0.28)
    sponge = n.ramp(n.noise(30), [(0.0, L([0.96, 0.78, 0.45])), (1.0, L([0.92, 0.70, 0.36]))])
    col = n.mix(cream, sponge, L([0.99, 0.97, 0.93]))
    n.color(n.mix(step(n, r, 0.96), col, L([0.66, 0.40, 0.16])))
    n.bump(n.math("ADD", n.math("MULTIPLY", cream, 0.3), n.noise(90)), 0.3)
    return bm, o.m, n.m, "瑞士捲", "swiss roll"


# ---------- 壽司捲 ----------
def make_sushi_roll():
    R, LEN = 0.38, 1.15
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=LEN, vertices=160)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, R))
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 1e-4], cuts=8)
    o = NT("nori", 0.5)
    o.color(o.ramp(o.noise(20, 5), [(0.0, L([0.04, 0.08, 0.05])), (1.0, L([0.08, 0.14, 0.08]))]))
    o.bump(o.noise(60), 0.2)
    n = NT("sushi_in", 0.55)
    dy, dz = n.y, n.math("SUBTRACT", n.z, R)
    yz = n.vec("MULTIPLY", n.co, (0, 1, 1))
    r = axis_r(n, "x", R, R)
    rice = n.math("LESS_THAN", n.voronoi(45), 0.85)
    ricec = n.mix(rice, L([0.86, 0.85, 0.80]), L([0.98, 0.97, 0.94]))

    def blob(cy, cz, rad):
        return n.math("LESS_THAN", n.vec("DISTANCE", yz, (0, cy * R, R + cz * R)), rad * R)
    salmon = n.ramp(n.math("SINE", n.math("MULTIPLY", n.math("ADD", dy, dz), 60.0)), [(0.0, L([0.98, 0.45, 0.25])), (1.0, L([1.0, 0.70, 0.55]))])
    col = n.mix(blob(0.12, 0.10, 0.22), ricec, salmon)
    col = n.mix(blob(-0.18, 0.05, 0.14), col, L([0.30, 0.65, 0.20]))        # 小黃瓜
    col = n.mix(blob(0.02, -0.20, 0.13), col, L([1.0, 0.82, 0.25]))         # 玉子燒
    n.color(n.mix(step(n, r, 0.94), col, L([0.05, 0.10, 0.06])))
    n.bump(n.voronoi(45), 0.3)
    return bm, o.m, n.m, "壽司捲", "sushi roll"


# ---------- 桃子 ----------
def make_peach():
    R = 0.50
    ZC = R * 0.95

    def pch(u, y, z):
        crease = 1 - 0.05 * math.exp(-(u / 0.12) ** 2)
        return (R * u * crease, R * y, ZC + R * 0.95 * z * (1 + 0.06 * max(0.0, z)))
    bm = mesh_from_sphere(pch)
    o = NT("peach_skin", 0.8)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 3), 0.5, o.math("DIVIDE", o.y, R)),
                   [(0.0, L([0.98, 0.70, 0.30])), (0.5, L([0.96, 0.50, 0.30])), (1.0, L([0.85, 0.20, 0.25]))]))
    o.bump(o.noise(200, 2), 0.08)
    sss(o.m, 0.2)
    n = NT("peach_in", 0.35)
    rn = ell_rn(n, R, R, R * 0.95, ZC)
    pd = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (1.0, 1.35, 1.0))), 0.30)
    pit = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(12), 0.3, n.math("MULTIPLY", pd, 0.7)),
                 [(0.0, L([0.55, 0.28, 0.16])), (1.0, L([0.40, 0.18, 0.10]))])
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(8), 0.08, rn),
                   [(0.0, L([0.85, 0.30, 0.20])), (0.40, L([0.98, 0.65, 0.25])), (0.9, L([1.0, 0.78, 0.35])), (1.0, L([0.96, 0.55, 0.30]))])
    n.color(n.mix(n.math("LESS_THAN", pd, 1.0), n.mix(step(n, rn, 0.97), flesh, L([0.90, 0.35, 0.28])), pit))
    sss(n.m, 0.25)
    n.bump(n.noise(60), 0.1)
    return bm, o.m, n.m, "桃子", "peach"


# ---------- 小黃瓜 ----------
def make_cucumber():
    A, R = 0.85, 0.24
    ZC = R

    def cuc(u, y, z):
        k = 1 - 0.25 * abs(u) ** 6
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(cuc, seg=160)
    o = NT("cuc_skin", 0.35)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 3), 0.4, o.math("SINE", o.math("MULTIPLY", o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y), 9.0))),
                   [(0.0, L([0.06, 0.20, 0.06])), (1.0, L([0.16, 0.36, 0.10]))]))
    o.bump(o.math("LESS_THAN", o.voronoi(25), 0.05), 0.4)
    n = NT("cuc_in", 0.35)
    ra = axis_r(n, "x", ZC, R)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    tri = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 1.5)))
    core = n.math("LESS_THAN", ra, n.math("MULTIPLY_ADD", tri, 0.12, 0.38))
    seeds = n.math("MULTIPLY", core, n.math("MULTIPLY", n.math("GREATER_THAN", ra, 0.18), n.math("LESS_THAN", n.voronoi(28), 0.10)))
    flesh = n.ramp(ra, [(0.0, L([0.85, 0.92, 0.70])), (0.5, L([0.78, 0.90, 0.60])), (0.85, L([0.60, 0.82, 0.40])), (1.0, L([0.40, 0.70, 0.25]))])
    col = n.mix(seeds, n.mix(core, flesh, L([0.90, 0.95, 0.80])), L([0.95, 0.96, 0.85]))
    n.color(n.mix(step(n, ra, 0.94), col, L([0.10, 0.28, 0.08])))
    sss(n.m, 0.3)
    n.bump(n.noise(60), 0.1)
    return bm, o.m, n.m, "小黃瓜", "cucumber"


# ---------- 石榴 ----------
def make_pomegranate():
    R = 0.52
    ZC = R * 0.95

    def pom(u, y, z):
        hexa = 1 + 0.03 * math.cos(6 * math.atan2(y, u))
        return (R * u * hexa, R * y * hexa, ZC + R * 0.92 * z)
    bm = mesh_from_sphere(pom)
    o = NT("pom_skin", 0.4)
    o.color(o.ramp(o.noise(4, 4), [(0.0, L([0.55, 0.06, 0.08])), (0.7, L([0.72, 0.12, 0.10])), (1.0, L([0.80, 0.42, 0.25]))]))
    o.bump(o.noise(25), 0.1)
    n = NT("pom_in", 0.12)
    rn = ell_rn(n, R, R, R * 0.92, ZC)
    cell = n.voronoi(16)
    aril = n.math("LESS_THAN", cell, 0.36)
    memb = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", n.math("ARCTAN2", n.y, n.x), 3.0))), 0.06)
    jewel = n.ramp(cell, [(0.0, L([1.0, 0.40, 0.45])), (0.25, L([0.86, 0.06, 0.18])), (0.36, L([0.60, 0.02, 0.10])), (1.0, L([0.60, 0.02, 0.10]))])
    pith = L([0.98, 0.88, 0.72])
    col = n.mix(n.math("MAXIMUM", memb, n.math("SUBTRACT", 1.0, aril)), jewel, pith)
    n.color(n.mix(step(n, rn, 0.93), col, L([0.70, 0.10, 0.10])))
    sss(n.m, 0.3, (0.2, 0.03, 0.05))
    n.bump(n.math("MULTIPLY", aril, n.math("SUBTRACT", 0.36, cell)), 0.6)
    return bm, o.m, n.m, "石榴", "pomegranate"


# ---------- 提拉米蘇 ----------
def make_tiramisu():
    A, B, C = 0.62, 0.45, 0.30
    bm = superellipsoid(A, B, C, 0.18)
    o = NT("cocoa", 0.95)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(30, 4), 0.3, o.math("DIVIDE", o.z, 2 * C)),
                   [(0.0, L([0.95, 0.90, 0.80])), (0.85, L([0.93, 0.88, 0.78])), (0.92, L([0.36, 0.20, 0.10])), (1.0, L([0.30, 0.16, 0.08]))]))
    o.bump(o.noise(80), 0.3)
    n = NT("tira_in", 0.7)
    hz = n.math("MULTIPLY_ADD", n.noise(10), 0.015, n.math("DIVIDE", n.z, 2 * C))
    cream, sponge, cocoa = L([0.97, 0.93, 0.82]), L([0.62, 0.40, 0.20]), L([0.30, 0.16, 0.08])
    n.color(n.ramp(hz, [(0.0, sponge), (0.22, sponge), (0.24, cream), (0.46, cream), (0.48, sponge), (0.70, sponge),
                        (0.72, cream), (0.94, cream), (0.955, cocoa), (1.0, cocoa)]))
    n.bump(n.noise(90), 0.3)
    return bm, o.m, n.m, "提拉米蘇", "tiramisu"


# ---------- 大顆硬糖（一層一層的顏色） ----------
def make_jawbreaker():
    R = 0.46
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z))
    o = NT("jaw_out", 0.12)
    o.color(o.ramp(o.noise(3, 2), [(0.0, L([0.98, 0.35, 0.60])), (1.0, L([1.0, 0.50, 0.70]))]))
    n = NT("jaw_in", 0.15)
    rn = ell_rn(n, R, R, R, ZC)
    q = n.math("MULTIPLY_ADD", n.noise(4, 2), 0.015, rn)
    cols = [[0.98, 0.95, 0.90], [0.40, 0.30, 0.90], [0.20, 0.75, 0.95], [0.30, 0.85, 0.40], [0.99, 0.88, 0.20],
            [0.99, 0.55, 0.15], [0.92, 0.20, 0.35], [0.70, 0.30, 0.85], [0.98, 0.35, 0.60]]
    stops, w = [], 1.0 / len(cols)
    for k, c in enumerate(cols):
        stops += [(k * w + 0.004, L(c)), ((k + 1) * w - 0.004, L(c))]
    stops[0] = (0.0, L(cols[0]))
    stops[-1] = (1.0, L(cols[-1]))
    n.color(n.ramp(q, stops))
    sss(n.m, 0.15)
    return bm, o.m, n.m, "彩虹硬糖", "jawbreaker"


# ---------- 楊桃（橫切面是五角星） ----------
def make_starfruit():
    A, R = 0.80, 0.34
    ZC = R

    def star(u, y, z):
        th = math.atan2(z, y)
        k = (0.72 + 0.28 * math.cos(5 * th)) * (1 - 0.35 * abs(u) ** 4)
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(star, seg=160)
    o = NT("star_skin", 0.2)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 3), 0.6, o.math("DIVIDE", o.math("ABSOLUTE", o.x), A)),
                   [(0.0, L([0.98, 0.80, 0.15])), (0.6, L([0.92, 0.78, 0.18])), (1.0, L([0.62, 0.70, 0.15]))]))
    o.bump(o.noise(40), 0.04)
    sss(o.m, 0.2)
    n = NT("star_in", 0.2)
    dz = n.math("SUBTRACT", n.z, ZC)
    ra = axis_r(n, "x", ZC, R)
    th = n.math("ARCTAN2", dz, n.y)
    kk = n.math("MULTIPLY_ADD", n.math("COSINE", n.math("MULTIPLY", th, 5.0)), 0.28, 0.72)
    rs = n.math("DIVIDE", ra, kk)                                   # 表面＝1 的「星形半徑」
    core = n.math("LESS_THAN", rs, 0.22)
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", step(n, rs, 0.28), n.math("LESS_THAN", rs, 0.48)),
                   n.math("GREATER_THAN", n.math("COSINE", n.math("MULTIPLY", th, 5.0)), 0.85))
    seeds = n.math("MULTIPLY", seeds, n.math("LESS_THAN", n.voronoi(9), 0.35))
    vein = n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", th, 2.5))), 0.03), n.math("LESS_THAN", rs, 0.8))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(8), 0.06, rs),
                   [(0.0, L([0.99, 0.96, 0.70])), (0.5, L([0.99, 0.88, 0.40])), (0.9, L([0.97, 0.80, 0.22])), (1.0, L([0.90, 0.75, 0.15]))])
    col = n.mix(core, flesh, L([1.0, 0.97, 0.80]))
    col = n.mix(vein, col, L([1.0, 0.95, 0.75]))
    col = n.mix(seeds, col, L([0.55, 0.36, 0.16]))
    n.color(n.mix(step(n, rs, 0.96), col, L([0.85, 0.72, 0.12])))
    sss(n.m, 0.35, (0.1, 0.09, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.4), n.noise(60)), 0.15)
    return bm, o.m, n.m, "楊桃", "starfruit"


# ---------- 木頭（年輪） ----------
def make_log():
    R, LEN = 0.40, 1.15
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=LEN, vertices=160)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, R))
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 1e-4], cuts=8)
    o = NT("bark", 0.9)
    ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, R), o.y)
    ridge = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 3), 6.0, o.math("MULTIPLY", ang, 14.0))))
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(15, 4), 0.4, ridge), [(0.0, L([0.16, 0.10, 0.06])), (1.0, L([0.40, 0.28, 0.18]))]))
    o.bump(ridge, 0.8)
    n = NT("wood_in", 0.6)
    r = axis_r(n, "x", R, R)
    rw = n.math("MULTIPLY_ADD", n.noise(2.5, 3), 0.06, r)          # 年輪稍微不正圓
    ring = n.math("FRACT", n.math("MULTIPLY", rw, 11.0))
    late = n.math("GREATER_THAN", ring, 0.80)                        # 深色的晚材
    sap = n.ramp(r, [(0.0, L([0.70, 0.46, 0.24])), (0.55, L([0.78, 0.55, 0.30])), (0.80, L([0.92, 0.76, 0.52])), (1.0, L([0.95, 0.82, 0.60]))])
    wood = n.mix(n.math("MULTIPLY", late, 0.75), sap, L([0.46, 0.26, 0.12]))
    crack = n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SINE", n.math("ARCTAN2", n.math("SUBTRACT", n.z, R), n.y))), 0.012),
                   n.math("GREATER_THAN", r, 0.35))
    pith = n.math("LESS_THAN", r, 0.04)
    col = n.mix(n.math("MAXIMUM", crack, pith), wood, L([0.25, 0.14, 0.07]))
    col = n.mix(step(n, r, 0.90), col, L([0.30, 0.20, 0.12]))         # 樹皮那一圈
    n.color(col)
    n.bump(n.math("ADD", n.math("MULTIPLY", late, 0.3), n.math("MULTIPLY", n.noise(120), 0.5)), 0.25)
    return bm, o.m, n.m, "木頭年輪", "log"


# ---------- 棋盤蛋糕（Battenberg：橫切面是粉黃棋盤格） ----------
def make_battenberg():
    A, B, C = 0.72, 0.30, 0.30
    bm = superellipsoid(A, B, C, 0.15)
    o = NT("marzipan", 0.55)
    o.color(o.ramp(o.noise(25, 3), [(0.0, L([0.97, 0.88, 0.60])), (1.0, L([0.99, 0.93, 0.70]))]))
    o.bump(o.noise(90), 0.15)
    sss(o.m, 0.2)
    n = NT("batt_in", 0.75)
    ay = n.math("DIVIDE", n.math("ABSOLUTE", n.y), B)
    az = n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, C)), C)
    box = n.math("MAXIMUM", ay, az)                                   # 表面附近＝1
    chk = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("ADD", n.math("GREATER_THAN", n.y, 0.0), n.math("GREATER_THAN", n.z, C)), 1.0))
    sponge = n.mix(chk, n.ramp(n.noise(14), [(0.0, L([0.98, 0.82, 0.40])), (1.0, L([0.99, 0.88, 0.52]))]),
                   n.ramp(n.noise(14), [(0.0, L([0.94, 0.50, 0.58])), (1.0, L([0.97, 0.60, 0.67]))]))
    jam = n.math("LESS_THAN", n.math("ABSOLUTE", n.y), 0.010)
    jam = n.math("MAXIMUM", jam, n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, C)), 0.010))
    col = n.mix(jam, sponge, L([0.93, 0.58, 0.18]))                    # 杏桃果醬黏著線
    col = n.mix(step(n, box, 0.86), col, L([0.93, 0.58, 0.18]))
    n.color(n.mix(step(n, box, 0.88), col, L([0.98, 0.90, 0.64])))    # 外圈杏仁糖皮
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, step(n, box, 0.86)), n.noise(110)), 0.35)
    return bm, o.m, n.m, "棋盤蛋糕", "Battenberg cake"


# ---------- 玉米（橫切面是放射狀一圈玉米粒） ----------
def make_corn():
    A, R = 0.85, 0.30
    ZC = R * 1.04   # 粗的那端 k 最大約 1.036，避免沉進地板

    def cob(u, y, z):
        # 11/25：原本 x 用 |u|^0.35 把頂點擠到兩端，第 9 輪切到端點有 2 塊沒封閉（rejected.json）。
        # 改成跟小黃瓜一樣 x 線性分布、兩端用 k 收圓，另一端稍細（玉米形）
        k = (1 - 0.25 * abs(u) ** 6) * (1 - 0.08 * u)
        return (A * u, R * y * k, ZC + R * z * k)
    # 11/26：照 11/25 改法重算第 9 輪還是有 2 塊沒封閉（同一輪、同一變體），推測是刀面剛好貼到 160 段網格的頂點列。
    # 改用預設 128 段＋63 圈（奇數圈，赤道沒有頂點列），讓頂點位置跟刀面錯開
    bm = mesh_from_sphere(cob, seg=128, rings=63)

    def kernels(t, ang):
        rows = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SINE", t.math("MULTIPLY", ang, 9.0))), 0.08)       # 18 排
        cols = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SINE", t.math("MULTIPLY_ADD", t.noise(3, 2), 0.6, t.math("MULTIPLY", t.x, 30.0)))), 0.10)
        return t.math("MAXIMUM", rows, cols)
    o = NT("corn_skin", 0.25)
    gap_o = kernels(o, o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y))
    o.color(o.mix(gap_o, o.ramp(o.noise(6, 3), [(0.0, L([0.98, 0.76, 0.12])), (1.0, L([1.0, 0.84, 0.25]))]), L([0.80, 0.58, 0.12])))
    o.bump(o.math("SUBTRACT", 1.0, gap_o), 0.6)
    sss(o.m, 0.25, (0.1, 0.08, 0.03))
    n = NT("corn_in", 0.35)
    ra = axis_r(n, "x", ZC, R)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    gap = n.math("MULTIPLY", kernels(n, ang), step(n, ra, 0.42))
    kern = n.ramp(ra, [(0.0, L([0.90, 0.84, 0.70])), (0.12, L([0.90, 0.84, 0.70])), (0.15, L([0.97, 0.93, 0.82])),
                       (0.40, L([0.95, 0.90, 0.76])), (0.43, L([0.99, 0.95, 0.72])), (0.70, L([0.99, 0.86, 0.40])),
                       (1.0, L([0.98, 0.76, 0.12]))])
    n.color(n.mix(gap, kern, L([0.86, 0.66, 0.22])))
    sss(n.m, 0.3, (0.1, 0.08, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", gap, -0.5), n.noise(70)), 0.2)
    return bm, o.m, n.m, "玉米", "corn on the cob"


# ---------- 紫高麗菜（橫切面是彎彎曲曲的白色葉脈層） ----------
def make_red_cabbage():
    R = 0.50
    ZC = R * 0.92
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * 0.92 * z))
    o = NT("cabbage_leaf", 0.35)
    ang = o.math("ARCTAN2", o.y, o.x)
    vein = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 2), 2.0, o.math("MULTIPLY", ang, 7.0)))), 0.06)
    o.color(o.mix(vein, o.ramp(o.noise(5, 3), [(0.0, L([0.30, 0.12, 0.38])), (1.0, L([0.45, 0.22, 0.52]))]), L([0.78, 0.70, 0.86])))
    o.bump(o.math("ADD", o.math("MULTIPLY", vein, 0.5), o.noise(25)), 0.2)
    n = NT("cabbage_in", 0.4)
    rn = ell_rn(n, R, R, R * 0.92, ZC)
    wob = n.math("MULTIPLY_ADD", n.noise(2.2, 3), 0.30, rn)          # 葉子層層皺褶，不是正圓
    wob = n.math("MULTIPLY_ADD", n.noise(6.0, 4), 0.12, wob)
    layer = n.math("FRACT", n.math("MULTIPLY", wob, 11.0))
    white = n.math("LESS_THAN", layer, 0.30)
    purple = n.ramp(n.math("MULTIPLY_ADD", n.noise(9), 0.2, rn), [(0.0, L([0.40, 0.14, 0.45])), (1.0, L([0.55, 0.20, 0.55]))])
    col = n.mix(white, purple, L([0.93, 0.90, 0.95]))
    rxy = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    core = n.math("MULTIPLY", n.math("LESS_THAN", rxy, n.math("MULTIPLY_ADD", n.math("SUBTRACT", ZC + 0.15, n.z), 0.25, 0.03)),
                  n.math("LESS_THAN", n.z, ZC + 0.15))                  # 下面粗上面細的白色菜心
    col = n.mix(core, col, L([0.94, 0.95, 0.88]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.35, 0.14, 0.42])))
    sss(n.m, 0.2, (0.08, 0.05, 0.1))
    n.bump(n.math("ADD", n.math("MULTIPLY", white, 0.3), n.noise(80)), 0.15)
    return bm, o.m, n.m, "紫高麗菜", "red cabbage"


# ---------- 鳳梨（橫切面是放射狀纖維＋中心硬芯＋外圈果眼） ----------
def make_pineapple():
    A, R = 0.36, 0.36
    H = 0.62

    def body(u, y, z):
        k = 1 - 0.18 * abs(z) ** 3
        return (A * u * k, R * y * k, H + H * 0.95 * z)
    bm = mesh_from_sphere(body, seg=160)
    o = NT("pine_skin", 0.6)
    eyes = o.voronoi(16)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(6, 3), 0.4, eyes),
                   [(0.0, L([0.35, 0.22, 0.06])), (0.4, L([0.70, 0.48, 0.12])), (1.0, L([0.85, 0.66, 0.20]))]))
    o.bump(eyes, 0.8)
    n = NT("pine_in", 0.3)
    dz = n.math("SUBTRACT", n.z, H)
    rz = n.math("DIVIDE", n.math("ABSOLUTE", dz), H * 0.95)
    kz = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", n.math("MULTIPLY", rz, n.math("MULTIPLY", rz, rz)), 0.18))   # 不用 POWER
    ra = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), n.math("MULTIPLY", kz, R))
    ang = n.math("ARCTAN2", n.y, n.x)
    fiber = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(4, 2), 1.5, n.math("MULTIPLY", ang, 40.0))))
    flesh = n.ramp(n.math("MULTIPLY_ADD", fiber, 0.15, ra),
                   [(0.0, L([0.99, 0.95, 0.70])), (0.35, L([0.99, 0.88, 0.40])), (0.8, L([0.98, 0.80, 0.22])), (1.0, L([0.96, 0.74, 0.16]))])
    core = n.math("LESS_THAN", ra, 0.20)
    col = n.mix(core, flesh, L([0.99, 0.96, 0.78]))
    ring_eye = n.math("MULTIPLY", step(n, ra, 0.86), n.math("LESS_THAN", n.voronoi(16), 0.38))
    col = n.mix(ring_eye, col, L([0.40, 0.26, 0.10]))
    n.color(n.mix(step(n, ra, 0.95), col, L([0.62, 0.44, 0.12])))
    sss(n.m, 0.3, (0.1, 0.09, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", fiber, 0.3), n.noise(90)), 0.15)
    return bm, o.m, n.m, "鳳梨", "pineapple"


# ---------- 蓮藕（橫切面是一圈大孔＋中心小孔） ----------
def make_lotus_root():
    A, R = 0.85, 0.27
    ZC = R

    def root(u, y, z):
        k = 1 - 0.15 * abs(u) ** 6
        return (A * math.copysign(abs(u) ** 0.5, u), R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(root, seg=160)
    o = NT("lotus_skin", 0.6)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 4), 0.5, o.math("MULTIPLY", o.noise(40), 0.3)),
                   [(0.0, L([0.66, 0.50, 0.32])), (0.6, L([0.80, 0.66, 0.46])), (1.0, L([0.86, 0.74, 0.56]))]))
    o.bump(o.noise(40), 0.15)
    n = NT("lotus_in", 0.45)
    ra = axis_r(n, "x", ZC, R)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    sec = n.math("SUBTRACT", n.math("FRACT", n.math("MULTIPLY_ADD", ang, 9.0 / (2 * math.pi), 0.5)), 0.5)   # 9 個大孔
    dt = n.math("MULTIPLY", n.math("MULTIPLY", sec, 2 * math.pi / 9.0), ra)
    dr = n.math("SUBTRACT", ra, 0.60)
    dh = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", dt, dt), n.math("MULTIPLY", dr, dr)))
    hole_big = n.math("LESS_THAN", dh, 0.16)
    rim_big = n.math("LESS_THAN", dh, 0.19)
    hole_mid = n.math("LESS_THAN", ra, 0.13)
    rim_mid = n.math("LESS_THAN", ra, 0.16)
    hole = n.math("MAXIMUM", hole_big, hole_mid)
    rim = n.math("MAXIMUM", rim_big, rim_mid)
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(25), 0.2, ra),
                   [(0.0, L([0.97, 0.94, 0.86])), (0.7, L([0.95, 0.91, 0.80])), (1.0, L([0.90, 0.84, 0.70]))])
    col = n.mix(rim, flesh, L([0.88, 0.80, 0.64]))
    col = n.mix(hole, col, L([0.42, 0.32, 0.22]))
    n.color(n.mix(step(n, ra, 0.95), col, L([0.74, 0.58, 0.38])))
    sss(n.m, 0.2, (0.08, 0.07, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", hole, -0.8), n.math("MULTIPLY", n.noise(90), 0.3)), 0.4)
    return bm, o.m, n.m, "蓮藕", "lotus root"


# ---------- 蘇格蘭蛋（蛋黃 → 蛋白 → 肉 → 麵包粉，同心四層） ----------
def make_scotch_egg():
    A, B = 0.50, 0.44
    ZC = B * 0.97
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + B * 0.97 * z))
    o = NT("crumb_out", 0.85)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.voronoi(40), 0.6, o.math("MULTIPLY", o.noise(8, 3), 0.4)),
                   [(0.0, L([0.62, 0.34, 0.10])), (0.5, L([0.80, 0.52, 0.18])), (1.0, L([0.92, 0.70, 0.32]))]))
    o.bump(o.math("ADD", o.voronoi(40), o.noise(80)), 0.6)
    n = NT("scotch_in", 0.5)
    rn = ell_rn(n, A, B, B * 0.97, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.03, rn)
    meat = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(35), 0.7, n.math("MULTIPLY", n.noise(15), 0.3)),
                  [(0.0, L([0.90, 0.72, 0.58])), (0.35, L([0.72, 0.46, 0.34])), (1.0, L([0.60, 0.36, 0.26]))])
    crumb = n.ramp(n.noise(60), [(0.0, L([0.70, 0.42, 0.14])), (1.0, L([0.88, 0.62, 0.26]))])
    yolk = n.ramp(n.math("DIVIDE", rw, 0.30), [(0.0, L([1.0, 0.62, 0.10])), (1.0, L([1.0, 0.76, 0.24]))])
    col = n.mix(step(n, rw, 0.30), yolk, L([0.97, 0.96, 0.92]))
    col = n.mix(step(n, rw, 0.56), col, meat)
    col = n.mix(step(n, rw, 0.90), col, crumb)
    n.color(col)
    sss(n.m, 0.2)
    n.bump(n.math("ADD", n.math("MULTIPLY", step(n, rw, 0.56), n.voronoi(35)), n.noise(90)), 0.25)
    return bm, o.m, n.m, "蘇格蘭蛋", "Scotch egg"


# ---------- 無花果（水滴形；切面是白色果肉外圈＋放射狀紅色小花＋中心一圈種子） ----------
def make_fig():
    R = 0.40
    ZC = R * 0.9

    def fig(u, y, z):
        k = 1 - 0.38 * max(0.0, z) ** 1.6          # 上面收尖成水滴
        return (R * u * k, R * y * k, ZC + R * 0.9 * z * (1 + 0.25 * max(0.0, z)))
    bm = mesh_from_sphere(fig)
    o = NT("fig_skin", 0.55)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 3), 0.35, o.math("DIVIDE", o.math("SUBTRACT", o.z, 0.1), R * 2.2)),
                   [(0.0, L([0.28, 0.12, 0.22])), (0.55, L([0.42, 0.20, 0.32])), (0.85, L([0.50, 0.42, 0.30])), (1.0, L([0.55, 0.58, 0.30]))]))
    o.bump(o.noise(120, 2), 0.06)
    sss(o.m, 0.15)
    n = NT("fig_in", 0.35)
    rn = ell_rn(n, R, R, R * 1.05, ZC + 0.04)
    ang = n.math("ARCTAN2", n.y, n.x)
    fiber = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(5, 2), 2.0, n.math("MULTIPLY", ang, 34.0))))
    rf = n.math("MULTIPLY_ADD", fiber, 0.10, n.math("MULTIPLY_ADD", n.noise(7, 3), 0.06, rn))
    flesh = n.ramp(rf, [(0.0, L([0.62, 0.10, 0.16])), (0.35, L([0.80, 0.18, 0.22])), (0.62, L([0.92, 0.42, 0.40])),
                        (0.72, L([0.97, 0.90, 0.80])), (0.92, L([0.94, 0.92, 0.78])), (1.0, L([0.60, 0.35, 0.40]))])
    seeds = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(45), 0.16),
                   n.math("MULTIPLY", step(n, rn, 0.22), n.math("LESS_THAN", rn, 0.62)))
    col = n.mix(seeds, flesh, L([0.92, 0.80, 0.55]))
    hollow = n.math("LESS_THAN", rf, 0.10)
    n.color(n.mix(hollow, col, L([0.98, 0.86, 0.82])))
    sss(n.m, 0.3, (0.12, 0.05, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.6), n.math("MULTIPLY", fiber, 0.2)), 0.3)
    return bm, o.m, n.m, "無花果", "fig"


# ---------- 玻璃碎片果凍（白色牛奶凍裡包滿彩色果凍丁，每刀都是不同的馬賽克） ----------
def make_mosaic_jelly():
    A, B, C = 0.55, 0.42, 0.30
    bm = superellipsoid(A, B, C, 0.25)

    def mosaic(t):
        vn = t.t.nodes.new("ShaderNodeTexVoronoi")
        vn.inputs["Scale"].default_value = 7.0
        t.link(t.co, vn.inputs["Vector"])
        sep = t.t.nodes.new("ShaderNodeSeparateColor")
        t.link(vn.outputs["Color"], sep.inputs[0])
        r, g, _ = sep.outputs
        chunk = t.math("MULTIPLY", t.math("LESS_THAN", r, 0.62), t.math("LESS_THAN", vn.outputs["Distance"], 0.42))
        cube = t.ramp(g, [(0.0, L([0.95, 0.25, 0.35])), (0.25, L([0.98, 0.62, 0.15])), (0.45, L([0.98, 0.88, 0.25])),
                          (0.65, L([0.35, 0.80, 0.45])), (0.82, L([0.30, 0.55, 0.95])), (1.0, L([0.62, 0.35, 0.85]))])
        return t.mix(chunk, L([0.97, 0.95, 0.92]), cube), chunk
    o = NT("mosaic_out", 0.08)
    col, _ = mosaic(o)
    o.color(col)
    sss(o.m, 0.6, (0.25, 0.2, 0.18))
    n = NT("mosaic_in", 0.12)
    col, chunk = mosaic(n)
    n.color(col)
    sss(n.m, 0.6, (0.25, 0.2, 0.18))
    n.bump(n.math("MULTIPLY", chunk, 0.3), 0.15)
    return bm, o.m, n.m, "馬賽克果凍", "mosaic jelly"


# ---------- 木瓜（長形；切面是橘紅果肉＋中間五角星形的空腔，貼著腔壁一圈黑色種子） ----------
def make_papaya():
    A, R = 0.80, 0.33
    ZC = R

    def pap(u, y, z):
        k = (1 - 0.30 * abs(u) ** 4) * (1 + 0.12 * u)          # 一頭稍胖、兩端收圓
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(pap, seg=160)
    o = NT("papaya_skin", 0.35)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 4), 0.5, o.math("MULTIPLY_ADD", o.x, 0.5 / A, 0.25)),
                   [(0.0, L([0.20, 0.42, 0.12])), (0.45, L([0.55, 0.62, 0.15])), (0.75, L([0.95, 0.68, 0.15])), (1.0, L([0.98, 0.55, 0.12]))]))
    o.bump(o.noise(60, 3), 0.08)
    n = NT("papaya_in", 0.3)
    ra = axis_r(n, "x", ZC, R)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    xx = n.math("DIVIDE", n.x, A)
    taper = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", xx, xx))                # 兩端空腔變小
    lobe = n.math("MULTIPLY_ADD", n.math("COSINE", n.math("MULTIPLY", ang, 5.0)), 0.08, 0.34)
    edge = n.math("MULTIPLY", lobe, taper)
    cav = n.math("LESS_THAN", ra, edge)
    near = n.math("MULTIPLY", cav, n.math("GREATER_THAN", ra, n.math("MULTIPLY", edge, 0.55)))
    seeds = n.math("MULTIPLY", near, n.math("LESS_THAN", n.voronoi(38), 0.30))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(12), 0.06, ra),
                   [(0.0, L([0.96, 0.30, 0.18])), (0.55, L([0.98, 0.45, 0.20])), (0.85, L([0.99, 0.60, 0.28])), (1.0, L([0.85, 0.70, 0.30]))])
    col = n.mix(cav, flesh, L([0.98, 0.70, 0.55]))
    col = n.mix(seeds, col, L([0.05, 0.04, 0.04]))
    n.color(n.mix(step(n, ra, 0.96), col, L([0.40, 0.55, 0.15])))
    sss(n.m, 0.3, (0.15, 0.06, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.8), n.math("MULTIPLY", n.noise(70), 0.2)), 0.35)
    return bm, o.m, n.m, "木瓜", "papaya"


# ---------- 波浪砂岩（圓角石塊；裡面是起伏的紅橘白條紋地層，每刀的波紋都不一樣） ----------
def make_sandstone():
    A, B, C = 0.58, 0.44, 0.32
    bm = superellipsoid(A, B, C, 0.45)

    def strata(t):
        wave = t.math("MULTIPLY", t.math("SINE", t.math("MULTIPLY_ADD", t.noise(1.5, 3), 3.0, t.math("MULTIPLY", t.x, 4.0))), 0.10)
        h = t.math("ADD", t.math("ADD", t.z, wave), t.math("MULTIPLY", t.y, 0.25))
        band = t.math("FRACT", t.math("MULTIPLY_ADD", t.noise(9, 3), 0.05, t.math("MULTIPLY", h, 6.0)))
        return t.ramp(band, [(0.0, L([0.80, 0.36, 0.20])), (0.18, L([0.92, 0.55, 0.30])), (0.32, L([0.97, 0.85, 0.68])),
                             (0.45, L([0.88, 0.48, 0.25])), (0.62, L([0.70, 0.28, 0.16])), (0.78, L([0.95, 0.70, 0.45])),
                             (1.0, L([0.80, 0.36, 0.20]))])
    o = NT("sand_out", 0.85)
    o.color(strata(o))
    o.bump(o.noise(50, 5), 0.35)
    n = NT("sand_in", 0.75)
    n.color(strata(n))
    n.bump(n.math("ADD", n.noise(120, 2), n.math("MULTIPLY", n.voronoi(60), 0.3)), 0.3)
    return bm, o.m, n.m, "波浪砂岩", "wave sandstone"


# ---------- 瑪瑙（圓潤石塊；切面是一圈圈藍白灰同心條紋，中心是透明結晶） ----------
def make_agate():
    A, B, C = 0.52, 0.42, 0.34
    bm = superellipsoid(A, B, C, 0.6)
    o = NT("agate_out", 0.8)
    o.color(o.ramp(o.noise(6, 5), [(0.0, L([0.45, 0.40, 0.38])), (0.6, L([0.58, 0.52, 0.48])), (1.0, L([0.70, 0.66, 0.60]))]))
    o.bump(o.noise(70, 4), 0.4)
    n = NT("agate_in", 0.15)
    rn = ell_rn(n, A, B, C, C)
    rw = n.math("MULTIPLY_ADD", n.noise(2.5, 4), 0.12, rn)
    band = n.math("FRACT", n.math("MULTIPLY", rw, 9.0))
    col = n.ramp(band, [(0.0, L([0.12, 0.25, 0.55])), (0.25, L([0.35, 0.55, 0.85])), (0.45, L([0.92, 0.94, 0.97])),
                        (0.62, L([0.55, 0.62, 0.72])), (0.80, L([0.20, 0.38, 0.70])), (1.0, L([0.12, 0.25, 0.55]))])
    core = n.math("LESS_THAN", rw, 0.22)
    crystal = n.ramp(n.voronoi(40), [(0.0, L([0.96, 0.97, 1.0])), (1.0, L([0.70, 0.78, 0.90]))])
    col = n.mix(core, col, crystal)
    n.color(n.mix(step(n, rn, 0.93), col, L([0.55, 0.50, 0.46])))
    sss(n.m, 0.2, (0.06, 0.06, 0.08))
    n.bump(n.math("ADD", n.math("MULTIPLY", core, n.voronoi(40)), n.math("MULTIPLY", band, 0.15)), 0.3)
    return bm, o.m, n.m, "瑪瑙", "agate"


# ---------- 拿坡里冰淇淋磚（粉紅／白／巧克力三層，草莓層有果粒、香草層有籽點） ----------
def make_neapolitan():
    A, B, C = 0.60, 0.36, 0.30
    bm = superellipsoid(A, B, C, 0.22)

    def layers(t):
        h = t.math("MULTIPLY_ADD", t.noise(3, 3), 0.04, t.math("DIVIDE", t.z, 2 * C))
        straw = t.math("LESS_THAN", h, 0.34)
        choc = t.math("GREATER_THAN", h, 0.67)
        col = t.mix(straw, L([0.98, 0.95, 0.84]), L([0.97, 0.62, 0.70]))
        col = t.mix(choc, col, L([0.42, 0.24, 0.14]))
        bits = t.math("MULTIPLY", straw, t.math("LESS_THAN", t.voronoi(18), 0.10))
        specks = t.math("MULTIPLY", t.math("MULTIPLY", t.math("GREATER_THAN", h, 0.34), t.math("LESS_THAN", h, 0.67)),
                        t.math("LESS_THAN", t.voronoi(90), 0.05))
        col = t.mix(bits, col, L([0.80, 0.15, 0.25]))
        col = t.mix(specks, col, L([0.18, 0.12, 0.10]))
        return col, t.math("ADD", bits, specks)
    o = NT("neapolitan_out", 0.45)
    col, _ = layers(o)
    o.color(col)
    o.bump(o.noise(40, 3), 0.15)
    sss(o.m, 0.3, (0.1, 0.08, 0.06))
    n = NT("neapolitan_in", 0.55)
    col, bits = layers(n)
    n.color(col)
    sss(n.m, 0.3, (0.1, 0.08, 0.06))
    n.bump(n.math("ADD", n.math("MULTIPLY", bits, 0.5), n.math("MULTIPLY", n.noise(60, 3), 0.3)), 0.25)
    return bm, o.m, n.m, "拿坡里冰淇淋", "neapolitan ice cream"


# ---------- 星空樹脂（深藍紫透明樹脂塊；切面是星雲漩渦＋閃亮星點） ----------
def make_galaxy_resin():
    A, B, C = 0.50, 0.50, 0.30
    bm = superellipsoid(A, B, C, 0.3)

    def galaxy(t):
        neb = t.math("MULTIPLY_ADD", t.math("SINE", t.math("MULTIPLY_ADD", t.noise(1.8, 6), 9.0, t.math("MULTIPLY", t.x, 2.5))), 0.5, 0.5)
        col = t.ramp(neb, [(0.0, L([0.02, 0.02, 0.08])), (0.35, L([0.10, 0.06, 0.30])), (0.60, L([0.45, 0.15, 0.55])),
                           (0.80, L([0.20, 0.45, 0.80])), (1.0, L([0.85, 0.55, 0.90]))])
        stars = t.math("LESS_THAN", t.voronoi(70), 0.04)
        return t.mix(stars, col, L([1.0, 0.98, 0.92])), stars
    o = NT("galaxy_out", 0.05)
    col, _ = galaxy(o)
    o.color(col)
    sss(o.m, 0.2, (0.05, 0.05, 0.1))
    n = NT("galaxy_in", 0.25)
    col, stars = galaxy(n)
    n.color(col)
    sss(n.m, 0.2, (0.05, 0.05, 0.1))
    n.bump(n.math("ADD", n.math("MULTIPLY", stars, 0.4), n.math("MULTIPLY", n.noise(90, 2), 0.1)), 0.15)
    return bm, o.m, n.m, "星空樹脂", "galaxy resin"


# ---------- 蜂巢太妃糖（金黃糖塊；切面是密密麻麻的氣泡孔，越往中心氣泡越大） ----------
def make_honeycomb_toffee():
    A, B, C = 0.56, 0.42, 0.30
    bm = superellipsoid(A, B, C, 0.5)

    def toffee(t, scale):
        base = t.ramp(t.noise(3, 4), [(0.0, L([0.85, 0.52, 0.12])), (0.5, L([0.95, 0.68, 0.20])), (1.0, L([0.98, 0.80, 0.35]))])
        holes = t.math("LESS_THAN", t.voronoi(scale), 0.18)
        return t.mix(holes, base, L([0.62, 0.32, 0.06])), holes
    o = NT("toffee_out", 0.3)
    col, _ = toffee(o, 30)
    o.color(col)
    o.bump(o.noise(45, 4), 0.3)
    sss(o.m, 0.3, (0.12, 0.08, 0.03))
    n = NT("toffee_in", 0.2)
    rn = ell_rn(n, A, B, C, C)
    col, holes = toffee(n, 14)
    crust = step(n, rn, 0.92)
    n.color(n.mix(crust, col, L([0.80, 0.48, 0.12])))
    sss(n.m, 0.3, (0.12, 0.08, 0.03))
    n.bump(n.math("MULTIPLY", holes, -1.0), 0.6)
    return bm, o.m, n.m, "蜂巢太妃糖", "honeycomb toffee"


# ---------- 抹茶千層蛋糕（圓柱；切面是 18 層薄餅＋奶油細條紋，頂面撒抹茶粉） ----------
def make_mille_crepe():
    R, H = 0.48, 0.52
    bm = mesh_cylinder(R, H, 12, bevel=0.02)

    def layers(t):
        h = t.math("MULTIPLY_ADD", t.noise(4, 3), 0.015, t.math("DIVIDE", t.z, H))
        band = t.math("FRACT", t.math("MULTIPLY", h, 18.0))
        col = t.ramp(band, [(0.0, L([0.62, 0.72, 0.30])), (0.62, L([0.70, 0.80, 0.38])), (0.70, L([0.99, 0.97, 0.90])),
                            (0.95, L([0.99, 0.97, 0.90])), (1.0, L([0.62, 0.72, 0.30]))])
        top = t.math("GREATER_THAN", h, 0.97)
        return t.mix(top, col, L([0.40, 0.55, 0.18]))
    o = NT("crepe_out", 0.6)
    o.color(layers(o))
    o.bump(o.noise(80, 3), 0.25)
    sss(o.m, 0.3, (0.1, 0.1, 0.06))
    n = NT("crepe_in", 0.55)
    n.color(layers(n))
    sss(n.m, 0.3, (0.1, 0.1, 0.06))
    n.bump(n.noise(70, 2), 0.15)
    return bm, o.m, n.m, "抹茶千層蛋糕", "matcha mille crepe"

# ---------- 糖果甜菜（Chioggia beet；外皮深紅，切面是粉紅／白相間的同心圓環） ----------
def make_chioggia_beet():
    R = 0.46
    ZC = R * 0.95

    def beet(u, y, z):
        k = 1 - 0.30 * max(0.0, -z) ** 2
        return (R * u * k, R * y * k, ZC + R * 0.95 * z * (1 + 0.25 * max(0.0, -z) ** 2))
    bm = mesh_from_sphere(beet)
    o = NT("beet_skin", 0.45)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.38, 0.06, 0.14])), (1.0, L([0.55, 0.12, 0.22]))]))
    o.bump(o.noise(35, 4), 0.25)
    n = NT("beet_in", 0.3)
    rn = ell_rn(n, R, R, R * 0.95, ZC)
    rings = n.math("FRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(2.5, 2), 0.03, rn), 7.0))
    col = n.ramp(rings, [(0.0, L([0.98, 0.94, 0.95])), (0.40, L([0.98, 0.90, 0.92])), (0.50, L([0.90, 0.30, 0.50])),
                         (0.92, L([0.85, 0.22, 0.44])), (1.0, L([0.98, 0.94, 0.95]))])
    skin = step(n, rn, 0.95)
    n.color(n.mix(skin, col, L([0.50, 0.10, 0.20])))
    sss(n.m, 0.3, (0.1, 0.06, 0.08))
    n.bump(n.noise(80, 2), 0.12)
    return bm, o.m, n.m, "糖果甜菜", "candy stripe beet"


# ---------- 泡澡球（粉彩球；切面是細白粉粒＋中心藏一顆彩虹漩渦核心） ----------
def make_bath_bomb():
    R = 0.45
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z))

    def powder(t):
        base = t.ramp(t.noise(6, 3), [(0.0, L([0.62, 0.84, 0.92])), (1.0, L([0.75, 0.90, 0.96]))])
        grains = t.math("LESS_THAN", t.voronoi(120), 0.08)
        return t.mix(grains, base, L([0.97, 0.97, 0.98])), grains
    o = NT("bomb_out", 0.85)
    col, _ = powder(o)
    o.color(col)
    o.bump(o.noise(90, 4), 0.35)
    n = NT("bomb_in", 0.9)
    rn = ell_rn(n, R, R, R, ZC)
    col, grains = powder(n)
    sw = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(2.0, 4), 1.5, n.math("MULTIPLY", n.math("ARCTAN2", n.y, n.x), 0.32)))
    core = n.ramp(sw, [(0.0, L([0.95, 0.40, 0.65])), (0.33, L([0.98, 0.85, 0.30])), (0.66, L([0.55, 0.40, 0.90])),
                       (1.0, L([0.95, 0.40, 0.65]))])
    inner = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(5, 2), 0.06, rn), 0.45)
    n.color(n.mix(inner, col, core))
    n.bump(n.math("ADD", n.math("MULTIPLY", grains, 0.4), n.math("MULTIPLY", n.noise(100, 3), 0.4)), 0.3)
    return bm, o.m, n.m, "泡澡球", "bath bomb"


# ---------- 大理石磅蛋糕（長條吐司形；切面是香草／巧克力大理石漩渦，外圈金褐色烤皮） ----------
def make_marble_cake():
    A, B, C = 0.62, 0.34, 0.30
    bm = superellipsoid(A, B, C, 0.35)
    o = NT("marble_crust", 0.7)
    o.color(o.ramp(o.noise(4, 4), [(0.0, L([0.55, 0.32, 0.14])), (0.6, L([0.70, 0.44, 0.20])), (1.0, L([0.80, 0.56, 0.28]))]))
    o.bump(o.noise(60, 4), 0.35)
    n = NT("marble_in", 0.75)
    rn = ell_rn(n, A, B, C, C)
    sw = n.math("SINE", n.math("MULTIPLY_ADD", n.noise(1.6, 5), 8.0, n.math("MULTIPLY", n.x, 5.0)))
    choc = n.math("GREATER_THAN", n.math("MULTIPLY_ADD", n.noise(7, 2), 0.25, sw), 0.35)
    col = n.mix(choc, L([0.97, 0.86, 0.58]), L([0.36, 0.20, 0.10]))
    crumb = n.math("LESS_THAN", n.voronoi(80), 0.10)
    col = n.mix(n.math("MULTIPLY", crumb, 0.35), col, L([0.60, 0.42, 0.22]))
    crust = step(n, rn, 0.93)
    n.color(n.mix(crust, col, L([0.62, 0.38, 0.16])))
    n.bump(n.math("ADD", n.math("MULTIPLY", crumb, -0.5), n.math("MULTIPLY", n.noise(90, 3), 0.4)), 0.35)
    return bm, o.m, n.m, "大理石磅蛋糕", "marble pound cake"


# ---------- 紫薯（兩頭尖的長橢圓；外皮褐紫，切面是深紫果肉＋放射狀淺紫紋＋近皮一圈白環） ----------
def make_purple_yam():
    R = 0.30
    ZC = R * 0.9

    def yam(u, y, z):
        taper = 1 - 0.35 * u * u
        return (0.62 * u, R * y * taper, ZC + R * 0.9 * z * taper)
    bm = mesh_from_sphere(yam)
    o = NT("yam_skin", 0.7)
    o.color(o.ramp(o.noise(5, 4), [(0.0, L([0.32, 0.18, 0.20])), (0.6, L([0.45, 0.26, 0.28])), (1.0, L([0.55, 0.36, 0.34]))]))
    o.bump(o.math("ADD", o.noise(40, 5), o.math("MULTIPLY", o.voronoi(12), 0.4)), 0.45)
    n = NT("yam_in", 0.45)
    taper = n.math("MULTIPLY_ADD", n.math("MULTIPLY", n.x, n.x), -0.35 / (0.62 * 0.62), 1.0)
    rr = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (0.0, 1.0 / R, 1.0 / (R * 0.9)))),
                n.math("MAXIMUM", taper, 0.05))
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    rays = n.math("MULTIPLY_ADD", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(3, 3), 2.0, n.math("MULTIPLY", ang, 14.0))), 0.5, 0.5)
    col = n.ramp(rays, [(0.0, L([0.32, 0.08, 0.42])), (0.7, L([0.45, 0.14, 0.58])), (1.0, L([0.70, 0.45, 0.82]))])
    flecks = n.math("LESS_THAN", n.voronoi(70), 0.06)
    col = n.mix(flecks, col, L([0.85, 0.70, 0.90]))
    ring = n.math("MULTIPLY", step(n, rr, 0.84), n.math("LESS_THAN", rr, 0.93))
    col = n.mix(ring, col, L([0.93, 0.88, 0.94]))
    n.color(n.mix(step(n, rr, 0.93), col, L([0.40, 0.22, 0.26])))
    sss(n.m, 0.2, (0.08, 0.04, 0.1))
    n.bump(n.math("ADD", n.math("MULTIPLY", rays, 0.2), n.math("MULTIPLY", n.noise(100, 3), 0.3)), 0.2)
    return bm, o.m, n.m, "紫薯", "purple sweet potato"


# ---------- 草莓（橫躺、蒂頭那端寬、尾端尖；外皮紅色＋黃色籽點，切面是白芯＋往外放射的白紋＋外圈深紅） ----------
def make_strawberry():
    # 2026-12-01：兩次都在第 9 輪有塊沒封閉。原本 t**0.8 在尖端斜率無限大、加上 150×70 的密網格，
    # 尖端擠出一堆細長三角形 → 改成跟無花果一樣平滑收尖（尖端斜率 0）、用預設網格密度。
    HL, R = 0.547, 0.371
    ZC = R

    def shape(u):
        return 1 - 0.40 * max(0.0, -u) ** 1.6

    def berry(u, y, z):
        k = shape(u)
        return (HL * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(berry)
    o = NT("berry_skin", 0.25)
    seeds = o.math("LESS_THAN", o.voronoi(28), 0.07)
    red = o.ramp(o.noise(5, 3), [(0.0, L([0.70, 0.04, 0.06])), (1.0, L([0.85, 0.10, 0.10]))])
    o.color(o.mix(seeds, red, L([0.95, 0.80, 0.30])))
    o.bump(o.math("SUBTRACT", o.math("MULTIPLY", seeds, 0.6), o.math("MULTIPLY", o.math("LESS_THAN", o.voronoi(28), 0.14), 0.5)), 0.4)
    sss(o.m, 0.2, (0.12, 0.03, 0.03))
    n = NT("berry_in", 0.35)
    u = n.math("DIVIDE", n.x, HL)
    t = n.math("MAXIMUM", n.math("MULTIPLY", u, -1.0), 0.0001)
    k = n.math("MULTIPLY_ADD", n.math("POWER", t, 1.6), -0.40, 1.0)
    s = n.math("MULTIPLY", k, n.math("SQRT", n.math("MAXIMUM", n.math("SUBTRACT", 1.0, n.math("MULTIPLY", u, u)), 0.0)))
    rad = n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (0.0, 1.0, 1.0)))
    d = n.math("DIVIDE", rad, n.math("MULTIPLY", n.math("MAXIMUM", s, 0.05), R))
    dn = n.math("MULTIPLY_ADD", n.noise(3, 3), 0.06, d)
    flesh = n.ramp(dn, [(0.0, L([0.98, 0.88, 0.86])), (0.30, L([0.96, 0.62, 0.62])), (0.55, L([0.90, 0.25, 0.28])),
                        (0.85, L([0.78, 0.06, 0.10])), (1.0, L([0.65, 0.02, 0.06]))])
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    ray = n.math("GREATER_THAN", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(2.5, 3), 1.5, n.math("MULTIPLY", ang, 9.0))), 0.86)
    band = n.math("MULTIPLY", ray, n.math("MULTIPLY", step(n, dn, 0.28), n.math("LESS_THAN", dn, 0.80)))
    col = n.mix(n.math("MULTIPLY", band, 0.75), flesh, L([0.99, 0.86, 0.84]))
    n.color(n.mix(step(n, d, 0.96), col, L([0.72, 0.04, 0.07])))
    sss(n.m, 0.35, (0.14, 0.04, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", band, 0.2), n.math("MULTIPLY", n.noise(110, 3), 0.3)), 0.2)
    return bm, o.m, n.m, "草莓", "strawberry"


# ---------- 河流桌木塊（胡桃木方塊中間流過一條藍色環氧樹脂河；切面是木紋＋彎曲的藍綠樹脂帶＋小氣泡） ----------
def make_river_resin():
    A, B, C = 0.60, 0.38, 0.30
    bm = superellipsoid(A, B, C, 0.18)

    def river(t, rough_wood):
        grain = t.math("FRACT", t.math("MULTIPLY_ADD", t.noise(2.2, 4), 0.35, t.math("MULTIPLY", t.math("ADD", t.y, t.math("MULTIPLY", t.z, 0.3)), 14.0)))
        wood = t.ramp(grain, [(0.0, L([0.36, 0.20, 0.10])), (0.45, L([0.52, 0.32, 0.17])), (0.70, L([0.62, 0.40, 0.22])),
                              (0.85, L([0.40, 0.23, 0.12])), (1.0, L([0.36, 0.20, 0.10]))])
        center = t.math("ADD", t.math("MULTIPLY", t.math("SINE", t.math("MULTIPLY", t.x, 5.0)), 0.09),
                        t.math("MULTIPLY", t.noise(1.5, 3), 0.06))
        off = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("SUBTRACT", t.y, center), -0.03))
        width = t.math("MULTIPLY_ADD", t.noise(2.0, 2), 0.05, 0.08)
        inr = t.math("LESS_THAN", off, width)
        depth = t.math("DIVIDE", off, width)
        resin = t.ramp(depth, [(0.0, L([0.02, 0.16, 0.42])), (0.55, L([0.05, 0.40, 0.65])), (1.0, L([0.35, 0.80, 0.85]))])
        bubbles = t.math("MULTIPLY", inr, t.math("LESS_THAN", t.voronoi(55), 0.035))
        resin = t.mix(bubbles, resin, L([0.85, 0.95, 0.98]))
        return t.mix(inr, wood, resin), inr, grain
    o = NT("river_out", 0.45)
    col, inr, grain = river(o, 0.45)
    o.color(col)
    o.link(o.math("MULTIPLY_ADD", inr, -0.38, 0.45), o.p.inputs["Roughness"])
    o.bump(o.math("MULTIPLY", o.math("SUBTRACT", 1.0, inr), o.noise(60, 4)), 0.25)
    n = NT("river_in", 0.5)
    col, inr, grain = river(n, 0.5)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", inr, -0.45, 0.55), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, inr), n.math("ADD", n.math("MULTIPLY", grain, 0.3), n.noise(90, 3))), 0.25)
    return bm, o.m, n.m, "河流樹脂木塊", "river resin wood block"


# ---------- 融化蠟筆磚（各色蠟筆融在一起的方塊；切面是斜向波浪的彩色條紋＋蠟的細紋） ----------
def make_melted_crayon():
    A, B, C = 0.56, 0.40, 0.30
    bm = superellipsoid(A, B, C, 0.22)

    def bands(t):
        wave = t.math("MULTIPLY_ADD", t.math("SINE", t.math("MULTIPLY", t.y, 7.0)), 0.06, t.math("ADD", t.x, t.math("MULTIPLY", t.z, 0.8)))
        f = t.math("FRACT", t.math("MULTIPLY_ADD", t.noise(1.8, 3), 0.25, t.math("MULTIPLY", wave, 2.2)))
        col = t.ramp(f, [(0.0, L([0.85, 0.08, 0.10])), (0.14, L([0.85, 0.08, 0.10])), (0.15, L([0.98, 0.50, 0.08])),
                         (0.28, L([0.98, 0.50, 0.08])), (0.29, L([0.98, 0.85, 0.12])), (0.42, L([0.98, 0.85, 0.12])),
                         (0.43, L([0.20, 0.65, 0.25])), (0.57, L([0.20, 0.65, 0.25])), (0.58, L([0.10, 0.45, 0.85])),
                         (0.71, L([0.10, 0.45, 0.85])), (0.72, L([0.45, 0.20, 0.70])), (0.85, L([0.45, 0.20, 0.70])),
                         (0.86, L([0.95, 0.45, 0.65])), (1.0, L([0.95, 0.45, 0.65]))])
        return col, f
    o = NT("crayon_out", 0.55)
    col, f = bands(o)
    o.color(col)
    o.bump(o.noise(70, 3), 0.12)
    sss(o.m, 0.15, (0.05, 0.05, 0.05))
    n = NT("crayon_in", 0.6)
    col, f = bands(n)
    n.color(n.mix(n.math("MULTIPLY", n.noise(140, 2), 0.25), col, L([0.98, 0.96, 0.92])))
    sss(n.m, 0.2, (0.05, 0.05, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("MULTIPLY", f, 7.0)), 0.5)), 0.04), 0.3),
                  n.math("MULTIPLY", n.noise(120, 3), 0.3)), 0.15)
    return bm, o.m, n.m, "融化蠟筆磚", "melted crayon block"


# ---------- 核桃布朗尼（上面有亮面脆皮；切面是濕潤深咖啡色＋大塊核桃和巧克力塊） ----------
def make_brownie():
    A, B, C = 0.55, 0.55, 0.22
    bm = superellipsoid(A, B, C, 0.15)
    o = NT("brownie_out", 0.5)
    crackle = o.math("LESS_THAN", o.voronoi(9), 0.06)
    top = step(o, o.z, 2 * C - 0.04)
    base = o.ramp(o.noise(6, 4), [(0.0, L([0.12, 0.06, 0.03])), (1.0, L([0.22, 0.12, 0.06]))])
    o.color(o.mix(o.math("MULTIPLY", top, crackle), base, L([0.30, 0.18, 0.10])))
    o.link(o.math("MULTIPLY_ADD", top, -0.28, 0.6), o.p.inputs["Roughness"])
    o.bump(o.math("ADD", o.math("MULTIPLY", crackle, 0.5), o.math("MULTIPLY", o.noise(50, 4), 0.4)), 0.35)
    n = NT("brownie_in", 0.65)
    crumb = n.ramp(n.math("MULTIPLY_ADD", n.noise(25, 4), 0.6, n.math("MULTIPLY", n.noise(4, 2), 0.4)),
                   [(0.0, L([0.10, 0.05, 0.025])), (0.6, L([0.17, 0.09, 0.045])), (1.0, L([0.24, 0.13, 0.07]))])
    walnut = n.math("LESS_THAN", n.voronoi(6), 0.13)
    wcol = n.ramp(n.noise(40, 3), [(0.0, L([0.55, 0.38, 0.20])), (1.0, L([0.78, 0.60, 0.38]))])
    choc = n.math("LESS_THAN", n.voronoi(11), 0.07)
    col = n.mix(walnut, crumb, wcol)
    col = n.mix(n.math("MULTIPLY", choc, n.math("SUBTRACT", 1.0, walnut)), col, L([0.06, 0.03, 0.015]))
    top = step(n, n.z, 2 * C - 0.025)
    n.color(n.mix(top, col, L([0.28, 0.16, 0.09])))
    n.link(n.math("MULTIPLY_ADD", choc, -0.4, 0.65), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", walnut, 0.4), n.math("MULTIPLY", n.noise(90, 4), 0.5)), 0.3)
    return bm, o.m, n.m, "核桃布朗尼", "walnut brownie"


# ---------- 南瓜（10 道深瓣的扁圓南瓜；切面是厚橘色果肉＋中間纖維絲和一圈奶油色扁種子） ----------
def make_pumpkin():
    R, C = 0.50, 0.34

    def pk(u, y, z):
        phi = math.atan2(y, u)
        rib = 1 + 0.07 * math.cos(10 * phi) * (1 - z * z)       # 瓣在上下兩極收掉
        top = 1 - 0.12 * z ** 4                                 # 上下兩端稍微收圓
        return (R * u * rib * top, R * y * rib * top, C + C * z)
    bm = mesh_from_sphere(pk, seg=160)
    o = NT("pumpkin_skin", 0.45)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 4), 0.35, o.math("MULTIPLY", o.noise(30, 2), 0.3)),
                   [(0.0, L([0.82, 0.36, 0.06])), (0.5, L([0.93, 0.48, 0.10])), (1.0, L([0.98, 0.60, 0.18]))]))
    o.bump(o.noise(55, 3), 0.12)
    n = NT("pumpkin_in", 0.45)
    rn = ell_rn(n, R, R, C, C)
    rw = n.math("MULTIPLY_ADD", n.noise(3, 3), 0.06, rn)
    cav = n.math("LESS_THAN", rw, 0.48)
    ring = n.math("MULTIPLY", cav, n.math("GREATER_THAN", rw, 0.30))
    seeds = n.math("MULTIPLY", ring, n.math("LESS_THAN", n.voronoi(16), 0.22))
    fibre = n.ramp(n.math("MULTIPLY_ADD", n.noise(45, 6), 0.7, n.math("MULTIPLY", rw, 0.4)),
                   [(0.0, L([0.85, 0.42, 0.06])), (0.5, L([0.96, 0.62, 0.15])), (1.0, L([0.99, 0.78, 0.40]))])
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(14, 3), 0.05, rw),
                   [(0.45, L([0.99, 0.62, 0.12])), (0.8, L([0.98, 0.52, 0.08])), (1.0, L([0.92, 0.45, 0.06]))])
    col = n.mix(cav, flesh, fibre)
    col = n.mix(seeds, col, L([0.97, 0.92, 0.75]))
    n.color(n.mix(step(n, rn, 0.95), col, L([0.80, 0.35, 0.05])))
    sss(n.m, 0.25, (0.12, 0.06, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.7), n.math("MULTIPLY", n.math("MULTIPLY", cav, n.noise(45, 6)), 0.5)), 0.35)
    return bm, o.m, n.m, "南瓜", "pumpkin"


# ---------- 千層麵（圓角方塊；切面是黃色麵皮／紅色肉醬／白醬一層層交錯，上面是烤焦的起司） ----------
def make_lasagna():
    A, B, C = 0.55, 0.42, 0.26
    bm = superellipsoid(A, B, C, 0.18)
    H = 2 * C

    def layers(t):
        z = t.math("DIVIDE", t.math("MULTIPLY_ADD", t.noise(5, 3), 0.025, t.z), H)
        f = t.math("FRACT", t.math("MULTIPLY", z, 5.0))
        col = t.ramp(f, [(0.0, L([0.96, 0.82, 0.45])), (0.16, L([0.96, 0.82, 0.45])), (0.20, L([0.62, 0.12, 0.05])),
                         (0.52, L([0.70, 0.18, 0.07])), (0.56, L([0.97, 0.94, 0.86])), (0.80, L([0.95, 0.90, 0.80])),
                         (0.84, L([0.96, 0.82, 0.45])), (1.0, L([0.96, 0.82, 0.45]))])
        meat = t.math("MULTIPLY", t.math("GREATER_THAN", f, 0.2), t.math("LESS_THAN", f, 0.52))
        bits = t.math("MULTIPLY", meat, t.math("LESS_THAN", t.voronoi(30), 0.25))
        col = t.mix(bits, col, L([0.38, 0.12, 0.06]))
        crust = step(t, t.z, H - 0.05)
        brown = t.ramp(t.noise(18, 4), [(0.0, L([0.55, 0.28, 0.08])), (0.5, L([0.90, 0.68, 0.30])), (1.0, L([0.98, 0.86, 0.50]))])
        return t.mix(crust, col, brown), f, bits
    o = NT("lasagna_out", 0.5)
    col, f, bits = layers(o)
    o.color(col)
    o.bump(o.math("ADD", o.math("MULTIPLY", o.noise(25, 4), 0.6), o.math("MULTIPLY", bits, 0.4)), 0.3)
    n = NT("lasagna_in", 0.45)
    col, f, bits = layers(n)
    n.color(col)
    sss(n.m, 0.15, (0.08, 0.05, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", bits, 0.6), n.math("MULTIPLY", n.noise(80, 4), 0.35)), 0.3)
    return bm, o.m, n.m, "千層麵", "lasagna"


# ---------- 蛋黃月餅（扁圓、邊緣有花瓣浮雕；切面是薄金黃餅皮＋深色蓮蓉＋中間一顆鹹蛋黃） ----------
def make_mooncake():
    R, C = 0.52, 0.22

    def mc(u, y, z):
        rxy = math.hypot(u, y)
        phi = math.atan2(y, u)
        k = (rxy ** 0.35) / rxy if rxy > 1e-6 else 0.0
        petal = 1 + 0.035 * math.cos(12 * phi)
        zz = math.copysign(abs(z) ** 0.35, z)
        return (R * u * k * petal, R * y * k * petal, C + C * zz)
    bm = mesh_from_sphere(mc, seg=192)
    o = NT("mooncake_out", 0.45)
    ang = o.math("ARCTAN2", o.y, o.x)
    rr = o.vec("LENGTH", o.vec("MULTIPLY", o.co, (1, 1, 0)))
    emboss = o.math("MULTIPLY", step(o, o.z, 2 * C - 0.03),
                    o.math("MULTIPLY", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", ang, 6.0))),
                           o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SUBTRACT", o.math("FRACT", o.math("MULTIPLY", rr, 9.0)), 0.5)), 0.18)))
    base = o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 4), 0.5, o.math("MULTIPLY", emboss, 0.5)),
                  [(0.0, L([0.55, 0.30, 0.10])), (0.5, L([0.75, 0.47, 0.18])), (1.0, L([0.92, 0.66, 0.30]))])
    o.color(base)
    o.bump(o.math("ADD", o.math("MULTIPLY", emboss, 0.7), o.math("MULTIPLY", o.noise(60, 3), 0.2)), 0.45)
    n = NT("mooncake_in", 0.55)
    rn = ell_rn(n, R, R, C, C)
    d = n.vec("LENGTH", n.vec("SUBTRACT", n.co, (0, 0, C)))
    paste = n.ramp(n.math("MULTIPLY_ADD", n.noise(20, 4), 0.6, n.math("MULTIPLY", n.noise(3, 2), 0.4)),
                   [(0.0, L([0.22, 0.10, 0.05])), (0.6, L([0.32, 0.16, 0.08])), (1.0, L([0.42, 0.22, 0.10]))])
    yolk = n.ramp(n.math("DIVIDE", d, 0.13), [(0.0, L([0.95, 0.45, 0.05])), (0.8, L([0.98, 0.58, 0.12])), (1.0, L([0.85, 0.40, 0.06]))])
    col = n.mix(n.math("LESS_THAN", d, 0.13), paste, yolk)
    col = n.mix(step(n, rn, 0.93), col, L([0.85, 0.58, 0.25]))
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", n.math("LESS_THAN", d, 0.13), -0.25, 0.55), n.p.inputs["Roughness"])
    sss(n.m, 0.12, (0.06, 0.04, 0.02))
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("LESS_THAN", d, 0.13), n.noise(70, 3)), n.math("MULTIPLY", n.noise(110, 3), 0.25)), 0.25)
    return bm, o.m, n.m, "蛋黃月餅", "mooncake"


# ---------- 椰子（帶纖維殼的椰子；切面是棕色纖維外層＋深色硬殼＋白色椰肉＋中間半透明椰子水） ----------
def make_coconut():
    A, B, C = 0.47, 0.44, 0.43
    bm = mesh_from_sphere(lambda u, y, z: (A * u * (1 + 0.04 * z), B * y * (1 + 0.04 * z), C + C * z))
    o = NT("coconut_out", 0.85)
    fib = o.math("FRACT", o.math("MULTIPLY_ADD", o.noise(3, 3), 3.0, o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 40.0)))
    o.color(o.ramp(o.math("MULTIPLY_ADD", fib, 0.5, o.math("MULTIPLY", o.noise(12, 4), 0.5)),
                   [(0.0, L([0.30, 0.18, 0.08])), (0.5, L([0.48, 0.32, 0.16])), (1.0, L([0.66, 0.50, 0.30]))]))
    o.bump(o.math("ADD", fib, o.noise(90, 3)), 0.5)
    n = NT("coconut_in", 0.5)
    rn = ell_rn(n, A, B, C, C)
    rw = n.math("MULTIPLY_ADD", n.noise(4, 3), 0.02, rn)
    husk = n.ramp(n.math("MULTIPLY_ADD", n.noise(60, 5), 0.7, n.math("MULTIPLY", rw, 0.3)),
                  [(0.0, L([0.50, 0.33, 0.16])), (0.5, L([0.70, 0.52, 0.30])), (1.0, L([0.82, 0.66, 0.42]))])
    shell = L([0.16, 0.09, 0.04])
    meat = n.ramp(n.noise(40, 2), [(0.0, L([0.96, 0.95, 0.92])), (1.0, L([0.99, 0.99, 0.97]))])
    water = L([0.86, 0.88, 0.86])
    inner = n.math("LESS_THAN", rw, 0.62)
    col = n.mix(step(n, rw, 0.62), water, meat)
    col = n.mix(step(n, rw, 0.78), col, shell)
    col = n.mix(step(n, rw, 0.83), col, husk)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", inner, -0.45, 0.55), n.p.inputs["Roughness"])
    sss(n.m, 0.2, (0.06, 0.06, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", step(n, rw, 0.83), n.noise(60, 5)), n.math("MULTIPLY", n.noise(100, 2), 0.1)), 0.35)
    return bm, o.m, n.m, "椰子", "coconut"


# ---------- 甜柿（扁圓、上面有四片綠色果蒂；切面是橘色果肉＋中心 8 瓣淡色星形紋＋幾顆深褐色種子） ----------
def make_persimmon():
    R, C = 0.50, 0.33

    def ps(u, y, z):
        phi = math.atan2(y, u)
        sq = 1 + 0.04 * math.cos(4 * phi) * (1 - z * z)          # 柿子有點方
        dent = 1 - 0.10 * max(z, 0.0) ** 6                       # 頂部微凹
        return (R * u * sq, R * y * sq, C + C * z * dent)
    bm = mesh_from_sphere(ps, seg=160)
    o = NT("persimmon_skin", 0.25)
    top = step(o, o.z, 2 * C - 0.05)
    calyx = o.math("MULTIPLY", top, o.math("LESS_THAN", o.vec("LENGTH", o.vec("MULTIPLY", o.co, (1, 1, 0))),
                                            o.math("MULTIPLY_ADD", o.math("ABSOLUTE", o.math("COSINE", o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 2.0))), 0.10, 0.06)))
    skin = o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 3), 0.6, o.math("MULTIPLY", o.noise(40, 2), 0.2)),
                  [(0.0, L([0.88, 0.36, 0.05])), (0.5, L([0.95, 0.47, 0.08])), (1.0, L([0.99, 0.58, 0.15]))])
    o.color(o.mix(calyx, skin, L([0.30, 0.38, 0.14])))
    o.bump(o.math("ADD", o.math("MULTIPLY", calyx, 0.6), o.math("MULTIPLY", o.noise(70, 2), 0.1)), 0.2)
    n = NT("persimmon_in", 0.4)
    rn = ell_rn(n, R, R, C, C)
    rr = n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, C)), (1 / R, 1 / R, 0)))
    ang = n.math("ARCTAN2", n.y, n.x)
    petal = n.math("MULTIPLY_ADD", n.math("ABSOLUTE", n.math("COSINE", n.math("MULTIPLY", ang, 4.0))), 0.25, 0.12)
    star = n.math("LESS_THAN", rr, petal)
    core = n.math("LESS_THAN", rr, 0.06)
    seed = n.math("MULTIPLY", n.math("MULTIPLY", step(n, rr, 0.24), n.math("LESS_THAN", rr, 0.34)),
                  n.math("GREATER_THAN", n.math("COSINE", n.math("MULTIPLY", ang, 4.0)), 0.93))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(12, 3), 0.08, rn),
                   [(0.0, L([0.99, 0.66, 0.22])), (0.7, L([0.98, 0.55, 0.12])), (1.0, L([0.93, 0.44, 0.06]))])
    col = n.mix(star, flesh, L([0.99, 0.80, 0.50]))
    col = n.mix(core, col, L([0.97, 0.86, 0.62]))
    col = n.mix(seed, col, L([0.30, 0.17, 0.08]))
    col = n.mix(step(n, rn, 0.97), col, L([0.90, 0.40, 0.05]))
    n.color(col)
    sss(n.m, 0.3, (0.12, 0.06, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", seed, 0.5), n.math("MULTIPLY", n.noise(90, 3), 0.15)), 0.25)
    return bm, o.m, n.m, "甜柿", "persimmon"


# ---------- 開心果牛軋糖（圓角長方塊；切面是奶白色糖體裡散著綠色開心果和紅色蔓越莓，上下各一層薄糯米紙） ----------
def make_nougat():
    A, B, C = 0.58, 0.30, 0.24
    bm = superellipsoid(A, B, C, 0.22)
    H = 2 * C

    def body(t):
        base = t.ramp(t.noise(6, 3), [(0.0, L([0.95, 0.92, 0.84])), (1.0, L([0.99, 0.97, 0.91]))])
        nut = t.math("LESS_THAN", t.voronoi(7), 0.20)
        berry_v = t.t.nodes.new("ShaderNodeTexVoronoi")
        berry_v.inputs["Scale"].default_value = 9.0
        t.link(t.vec("ADD", t.co, (3.1, 1.7, 2.3)), berry_v.inputs["Vector"])
        berry = t.math("MULTIPLY", t.math("LESS_THAN", berry_v.outputs["Distance"], 0.13), t.math("SUBTRACT", 1.0, nut))
        nutc = t.ramp(t.noise(30, 3), [(0.0, L([0.45, 0.60, 0.18])), (1.0, L([0.66, 0.76, 0.30]))])
        col = t.mix(nut, base, nutc)
        col = t.mix(berry, col, L([0.62, 0.08, 0.10]))
        paper = t.math("ADD", step(t, t.z, H - 0.015), t.math("LESS_THAN", t.z, 0.015))
        col = t.mix(paper, col, L([0.98, 0.98, 0.96]))
        return col, nut, berry
    o = NT("nougat_out", 0.45)
    col, nut, berry = body(o)
    o.color(col)
    o.bump(o.math("ADD", o.math("MULTIPLY", nut, 0.5), o.math("MULTIPLY", o.noise(50, 3), 0.2)), 0.25)
    n = NT("nougat_in", 0.35)
    col, nut, berry = body(n)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", berry, -0.2, 0.35), n.p.inputs["Roughness"])
    sss(n.m, 0.2, (0.08, 0.07, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("ADD", nut, berry), 0.5), n.math("MULTIPLY", n.noise(100, 3), 0.15)), 0.3)
    return bm, o.m, n.m, "開心果牛軋糖", "nougat"


# ---------- 義式臘腸（橫躺、兩端收圓；切面是深紅肉色裡散著大小不一的白色脂肪丁＋黑胡椒粒，外圈一層白色腸衣霜） ----------
def make_salami():
    A, R = 0.80, 0.26
    ZC = R

    def sal(u, y, z):
        k = 1 - 0.30 * abs(u) ** 8
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(sal, seg=160)
    o = NT("salami_skin", 0.75)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 4), 0.7, o.math("MULTIPLY", o.noise(40, 3), 0.3)),
                   [(0.0, L([0.62, 0.52, 0.46])), (0.5, L([0.86, 0.82, 0.76])), (1.0, L([0.95, 0.93, 0.89]))]))
    o.bump(o.math("ADD", o.math("LESS_THAN", o.voronoi(9), 0.03), o.math("MULTIPLY", o.noise(80, 3), 0.3)), 0.35)
    n = NT("salami_in", 0.45)
    ra = axis_r(n, "x", ZC, R)
    fat_big = n.math("LESS_THAN", n.voronoi(18), 0.16)
    v2 = n.t.nodes.new("ShaderNodeTexVoronoi")
    v2.inputs["Scale"].default_value = 40.0
    n.link(n.vec("ADD", n.co, (1.3, 2.9, 0.7)), v2.inputs["Vector"])
    fat_small = n.math("LESS_THAN", v2.outputs["Distance"], 0.14)
    fat = n.math("MINIMUM", n.math("ADD", fat_big, fat_small), 1.0)
    v3 = n.t.nodes.new("ShaderNodeTexVoronoi")
    v3.inputs["Scale"].default_value = 55.0
    n.link(n.vec("ADD", n.co, (4.1, 0.3, 2.2)), v3.inputs["Vector"])
    pepper = n.math("MULTIPLY", n.math("LESS_THAN", v3.outputs["Distance"], 0.07), n.math("SUBTRACT", 1.0, fat))
    meat = n.ramp(n.math("MULTIPLY_ADD", n.noise(14, 4), 0.7, n.math("MULTIPLY", ra, 0.3)),
                  [(0.0, L([0.45, 0.06, 0.08])), (0.5, L([0.60, 0.10, 0.12])), (1.0, L([0.70, 0.18, 0.17]))])
    col = n.mix(fat, meat, L([0.97, 0.90, 0.86]))
    col = n.mix(pepper, col, L([0.08, 0.06, 0.05]))
    col = n.mix(step(n, ra, 0.96), col, L([0.85, 0.80, 0.74]))
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", fat, -0.2, 0.45), n.p.inputs["Roughness"])
    sss(n.m, 0.2, (0.10, 0.04, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("ADD", fat, pepper), 0.4), n.math("MULTIPLY", n.noise(90, 3), 0.15)), 0.3)
    return bm, o.m, n.m, "義式臘腸", "salami"


# ---------- 西洋梨（下胖上細的梨形；切面是乳白果肉、中心縱向果核線、下半部五角星形果芯＋黑褐色種子） ----------
def make_pear():
    R, C = 0.42, 0.46

    def pe(u, y, z):
        t = (z + 1) / 2                                   # 0 底 → 1 頂
        w = 1.0 - 0.52 * max(t - 0.35, 0.0) ** 1.3 / 0.65 ** 1.3
        return (R * u * w, R * y * w, C + C * z)
    bm = mesh_from_sphere(pe, seg=160)
    o = NT("pear_skin", 0.35)
    blush = o.math("MULTIPLY", o.math("MULTIPLY_ADD", o.x, 1.2, 0.3), o.noise(2, 2))
    skin = o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 3), 0.5, o.math("MULTIPLY", o.z, 0.3)),
                  [(0.0, L([0.62, 0.70, 0.18])), (0.6, L([0.78, 0.80, 0.26])), (1.0, L([0.86, 0.82, 0.34]))])
    col = o.mix(o.math("MINIMUM", o.math("MAXIMUM", blush, 0.0), 0.6), skin, L([0.80, 0.36, 0.14]))
    dots = o.math("LESS_THAN", o.voronoi(60), 0.05)
    o.color(o.mix(dots, col, L([0.50, 0.40, 0.18])))
    o.bump(o.math("ADD", o.math("MULTIPLY", dots, 0.4), o.math("MULTIPLY", o.noise(70, 2), 0.1)), 0.2)
    n = NT("pear_in", 0.4)
    zt = n.math("DIVIDE", n.z, 2 * C)                                         # 0 底 → 1 頂
    rr = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    ang = n.math("ARCTAN2", n.y, n.x)
    lower = n.math("MULTIPLY", step(n, zt, 0.12), n.math("LESS_THAN", zt, 0.52))
    petal = n.math("MULTIPLY_ADD", n.math("ABSOLUTE", n.math("COSINE", n.math("MULTIPLY", ang, 2.5))), 0.16, 0.10)
    core = n.math("MULTIPLY", lower, n.math("LESS_THAN", rr, petal))
    seed = n.math("MULTIPLY", n.math("MULTIPLY", lower, n.math("GREATER_THAN", n.math("COSINE", n.math("MULTIPLY", ang, 5.0)), 0.90)),
                  n.math("MULTIPLY", step(n, rr, 0.10), n.math("LESS_THAN", rr, 0.20)))
    stalk = n.math("MULTIPLY", n.math("LESS_THAN", rr, 0.025), step(n, zt, 0.45))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(18, 3), 0.15, n.math("MULTIPLY", rr, 0.6)),
                   [(0.0, L([0.98, 0.96, 0.86])), (0.7, L([0.96, 0.94, 0.80])), (1.0, L([0.92, 0.92, 0.70]))])
    col = n.mix(core, flesh, L([0.95, 0.90, 0.74]))
    col = n.mix(stalk, col, L([0.88, 0.84, 0.66]))
    col = n.mix(seed, col, L([0.22, 0.12, 0.06]))
    n.color(col)
    sss(n.m, 0.3, (0.08, 0.08, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", seed, 0.5), n.math("MULTIPLY", n.noise(100, 3), 0.12)), 0.25)
    return bm, o.m, n.m, "西洋梨", "pear"


# ---------- 茄子（橫躺、一頭粗一頭細；外皮深紫亮面，切面是乳白偏綠的海綿狀果肉，中間一圈放射狀排列的淺褐色小種子） ----------
def make_eggplant():
    A, R = 0.78, 0.27
    ZC = R

    def ep(u, y, z):
        t = (u + 1) / 2                                  # 0 細頭 → 1 粗頭
        k = (0.55 + 0.45 * t ** 0.9) * (1 - 0.25 * abs(u) ** 10)
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(ep, seg=160)
    o = NT("eggplant_skin", 0.12)
    o.color(o.ramp(o.noise(4, 3), [(0.0, L([0.13, 0.04, 0.16])), (0.6, L([0.22, 0.07, 0.26])), (1.0, L([0.30, 0.10, 0.34]))]))
    o.bump(o.math("MULTIPLY", o.noise(30, 2), 0.2), 0.1)
    n = NT("eggplant_in", 0.6)
    t = n.math("MAXIMUM", n.math("MINIMUM", n.math("MULTIPLY_ADD", n.math("DIVIDE", n.x, A), 0.5, 0.5), 1.0), 0.0001)
    k = n.math("MULTIPLY_ADD", n.math("POWER", t, 0.9), 0.45, 0.55)
    ra = n.math("DIVIDE", axis_r(n, "x", ZC, R), k)                         # 0 中心 → 1 外皮
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    ring = n.math("MULTIPLY", step(n, ra, 0.28), n.math("LESS_THAN", ra, 0.62))
    spoke = n.math("GREATER_THAN", n.math("COSINE", n.math("MULTIPLY_ADD", n.noise(2, 2), 1.2, n.math("MULTIPLY", ang, 6.0))), 0.2)
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", ring, spoke), n.math("LESS_THAN", n.voronoi(45), 0.11))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(25, 4), 0.25, n.math("MULTIPLY", ra, 0.6)),
                   [(0.0, L([0.92, 0.90, 0.76])), (0.6, L([0.95, 0.93, 0.80])), (1.0, L([0.86, 0.88, 0.66]))])
    col = n.mix(n.math("MULTIPLY", ring, 0.25), flesh, L([0.84, 0.80, 0.58]))
    col = n.mix(seeds, col, L([0.55, 0.40, 0.20]))
    col = n.mix(step(n, ra, 0.965), col, L([0.20, 0.06, 0.24]))
    n.color(col)
    sss(n.m, 0.25, (0.08, 0.08, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.4), n.math("MULTIPLY", n.voronoi(80), 0.25)), 0.3)
    return bm, o.m, n.m, "茄子", "eggplant"


# ---------- 水磨石磚（灰白水泥圓角方塊；切面是大小不一的彩色石片：赭紅、墨綠、黑、白、芥末黃，表面拋光） ----------
def make_terrazzo():
    A, B, C = 0.55, 0.42, 0.28
    bm = superellipsoid(A, B, C, 0.16)

    def chips(t):
        base = t.ramp(t.noise(20, 3), [(0.0, L([0.80, 0.79, 0.76])), (1.0, L([0.90, 0.89, 0.86]))])
        col = base
        mask_all = None
        layers = [(6.0, 0.16, (0.0, 0.0, 0.0), [(0.0, L([0.72, 0.30, 0.18])), (0.5, L([0.80, 0.42, 0.26])), (1.0, L([0.62, 0.22, 0.14]))]),
                  (9.0, 0.14, (2.3, 1.1, 0.7), [(0.0, L([0.12, 0.30, 0.22])), (1.0, L([0.20, 0.42, 0.30]))]),
                  (13.0, 0.13, (0.9, 3.7, 1.9), [(0.0, L([0.08, 0.08, 0.09])), (1.0, L([0.18, 0.18, 0.20]))]),
                  (16.0, 0.12, (4.2, 0.6, 2.8), [(0.0, L([0.85, 0.66, 0.18])), (1.0, L([0.92, 0.76, 0.30]))]),
                  (24.0, 0.12, (1.7, 2.2, 3.3), [(0.0, L([0.97, 0.97, 0.95])), (1.0, L([1.0, 1.0, 0.98]))])]
        for sc, th, off, stops in layers:
            v = t.t.nodes.new("ShaderNodeTexVoronoi")
            v.inputs["Scale"].default_value = sc
            t.link(t.vec("ADD", t.co, off), v.inputs["Vector"])
            m = t.math("LESS_THAN", v.outputs["Distance"], th)
            col = t.mix(m, col, t.ramp(t.noise(sc * 2.5, 2), stops))
            mask_all = m if mask_all is None else t.math("MINIMUM", t.math("ADD", mask_all, m), 1.0)
        return col, mask_all
    o = NT("terrazzo_out", 0.25)
    col, m = chips(o)
    o.color(col)
    o.bump(o.math("MULTIPLY", o.noise(90, 2), 0.1), 0.05)
    n = NT("terrazzo_in", 0.55)
    col, m = chips(n)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", m, -0.3, 0.6), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", m, 0.3), n.math("MULTIPLY", n.noise(120, 3), 0.25)), 0.3)
    return bm, o.m, n.m, "水磨石磚", "terrazzo block"


# ---------- 松露巧克力（深色亮面球、表面撒可可粉；切面：薄黑巧克力殼 → 牛奶甘納許 → 金色流心焦糖 → 中心一顆榛果） ----------
def make_truffle():
    R = 0.40
    ZC = R * 0.92

    def tr(u, y, z):
        k = 1.0 - 0.10 * max(-z, 0.0) ** 3              # 底部稍微壓平
        return (R * u, R * y, ZC + R * z * k)
    bm = mesh_from_sphere(tr, seg=160)
    o = NT("truffle_out", 0.3)
    dust = o.math("GREATER_THAN", o.noise(14, 4), 0.58)
    o.color(o.mix(dust, o.ramp(o.noise(6, 3), [(0.0, L([0.10, 0.05, 0.03])), (1.0, L([0.17, 0.09, 0.05]))]), L([0.36, 0.22, 0.14])))
    o.bump(o.math("ADD", o.math("MULTIPLY", dust, 0.3), o.math("MULTIPLY", o.noise(120, 2), 0.15)), 0.15)
    n = NT("truffle_in", 0.45)
    rn = n.math("MULTIPLY_ADD", n.noise(8, 3), 0.04, ell_rn(n, R, R, R, ZC))
    nut = n.ramp(n.voronoi(30), [(0.0, L([0.62, 0.44, 0.24])), (0.5, L([0.72, 0.54, 0.32])), (1.0, L([0.55, 0.36, 0.18]))])
    caramel = n.ramp(n.noise(10, 3), [(0.0, L([0.85, 0.52, 0.12])), (1.0, L([0.95, 0.66, 0.20]))])
    ganache = n.ramp(n.noise(40, 4), [(0.0, L([0.32, 0.18, 0.10])), (1.0, L([0.40, 0.24, 0.13]))])
    shell = L([0.09, 0.045, 0.025])
    col = n.mix(step(n, rn, 0.24), nut, caramel)
    col = n.mix(step(n, rn, 0.27), col, L([0.98, 0.80, 0.40]))
    col = n.mix(step(n, rn, 0.30), col, caramel)
    col = n.mix(step(n, rn, 0.56), col, ganache)
    col = n.mix(step(n, rn, 0.90), col, shell)
    n.color(col)
    gl = n.math("MULTIPLY", step(n, rn, 0.24), n.math("LESS_THAN", rn, 0.56))
    n.link(n.math("MULTIPLY_ADD", gl, -0.35, 0.5), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("LESS_THAN", rn, 0.24), n.voronoi(30)), n.math("MULTIPLY", n.noise(90, 3), 0.15)), 0.25)
    return bm, o.m, n.m, "松露巧克力", "chocolate truffle"


# ---------- 橡皮筋球（彩色橡皮筋纏成的球；切面是一圈圈薄薄的彩色同心層，每層顏色隨機、略微波動） ----------
def make_rubber_band_ball():
    R = 0.44
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    pal = [(0.0, L([0.90, 0.15, 0.18])), (0.16, L([0.98, 0.55, 0.10])), (0.32, L([0.98, 0.85, 0.15])),
           (0.48, L([0.20, 0.70, 0.30])), (0.64, L([0.15, 0.45, 0.90])), (0.80, L([0.55, 0.25, 0.80])), (1.0, L([0.95, 0.40, 0.65]))]
    o = NT("rubber_out", 0.45)
    ang = o.math("ARCTAN2", o.y, o.x)
    band = o.math("SINE", o.math("ADD", o.math("MULTIPLY", o.math("SUBTRACT", o.z, ZC), 40.0), o.math("MULTIPLY", o.noise(3, 3), 12.0)))
    hue = o.math("FRACT", o.math("MULTIPLY", o.math("FLOOR", o.math("MULTIPLY_ADD", o.noise(2, 2), 6.0, o.math("MULTIPLY", ang, 1.3))), 0.618))
    o.color(o.mix(o.math("MULTIPLY", o.math("GREATER_THAN", band, 0.85), 0.3), o.ramp(hue, pal), L([0.05, 0.05, 0.05])))
    o.bump(band, 0.2)
    n = NT("rubber_in", 0.5)
    rn = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.05, ell_rn(n, R, R, R, ZC))
    idx = n.math("FLOOR", n.math("MULTIPLY", rn, 26.0))
    hue = n.math("FRACT", n.math("MULTIPLY", idx, 0.618))
    gap = n.math("GREATER_THAN", n.math("FRACT", n.math("MULTIPLY", rn, 26.0)), 0.9)
    core = n.math("LESS_THAN", rn, 0.10)
    col = n.mix(n.math("MULTIPLY", gap, 0.35), n.ramp(hue, pal), L([0.05, 0.05, 0.05]))
    col = n.mix(core, col, L([0.85, 0.80, 0.70]))
    n.color(col)
    n.bump(n.math("ADD", n.math("MULTIPLY", gap, 0.4), n.math("MULTIPLY", n.noise(100, 2), 0.1)), 0.2)
    return bm, o.m, n.m, "橡皮筋球", "rubber band ball"


# ---------- 甘草什錦糖（方形夾心軟糖：黑色甘草和粉紅／黃色／白色糖霜層層相疊；切面看得到每層的厚度與光澤差） ----------
def make_licorice_allsort():
    A, B, C = 0.42, 0.42, 0.30
    bm = superellipsoid(A, B, C, 0.12)
    H = 2 * C

    def layers(t):
        zn = t.math("DIVIDE", t.math("MULTIPLY_ADD", t.noise(4, 2), 0.02, t.z), H)       # 0 底 → 1 頂
        black = t.ramp(t.noise(30, 3), [(0.0, L([0.03, 0.03, 0.035])), (1.0, L([0.08, 0.07, 0.07]))])
        pink = t.ramp(t.noise(20, 3), [(0.0, L([0.96, 0.55, 0.70])), (1.0, L([0.99, 0.66, 0.78]))])
        yellow = t.ramp(t.noise(20, 3), [(0.0, L([0.98, 0.84, 0.20])), (1.0, L([1.0, 0.90, 0.36]))])
        white = L([0.97, 0.96, 0.93])
        col = black                                                              # 0.00–0.18 黑
        col = t.mix(step(t, zn, 0.18), col, pink)                                # 0.18–0.38 粉紅
        col = t.mix(step(t, zn, 0.38), col, black)                               # 0.38–0.52 黑
        col = t.mix(step(t, zn, 0.52), col, yellow)                              # 0.52–0.70 黃
        col = t.mix(step(t, zn, 0.70), col, black)                               # 0.70–0.84 黑
        col = t.mix(step(t, zn, 0.84), col, white)                               # 0.84–1.00 白
        lic = t.math("ADD", t.math("ADD", t.math("LESS_THAN", zn, 0.18),
                                   t.math("MULTIPLY", step(t, zn, 0.38), t.math("LESS_THAN", zn, 0.52))),
                     t.math("MULTIPLY", step(t, zn, 0.70), t.math("LESS_THAN", zn, 0.84)))
        return col, lic
    o = NT("allsort_out", 0.5)
    col, lic = layers(o)
    o.color(col)
    o.link(o.math("MULTIPLY_ADD", lic, -0.25, 0.55), o.p.inputs["Roughness"])
    o.bump(o.math("MULTIPLY", o.noise(80, 3), 0.2), 0.1)
    n = NT("allsort_in", 0.5)
    col, lic = layers(n)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", lic, -0.35, 0.6), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", 1.0, lic), n.noise(140, 3)), n.math("MULTIPLY", lic, n.math("MULTIPLY", n.noise(25, 2), 0.3))), 0.2)
    return bm, o.m, n.m, "甘草什錦糖", "licorice allsort"


# ---------- 高爾夫球（白色凹洞外殼；切面：薄白殼 → 藍色中間層 → 鮮橘色橡膠核，核心往外由深到淺） ----------
def make_golf_ball():
    R = 0.36
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("golf_out", 0.3)
    o.color(o.ramp(o.noise(8, 2), [(0.0, L([0.94, 0.94, 0.93])), (1.0, L([0.99, 0.99, 0.98]))]))
    dimple = o.math("SUBTRACT", 1.0, o.math("MINIMUM", o.math("DIVIDE", o.voronoi(22), 0.42), 1.0))
    o.bump(o.math("MULTIPLY", dimple, -1.0), 0.5)
    n = NT("golf_in", 0.45)
    rn = n.math("MULTIPLY_ADD", n.noise(6, 2), 0.01, ell_rn(n, R, R, R, ZC))
    core = n.ramp(n.math("MULTIPLY_ADD", n.noise(30, 3), 0.08, rn),
                  [(0.0, L([0.90, 0.30, 0.04])), (0.5, L([0.98, 0.45, 0.08])), (0.85, L([1.0, 0.58, 0.16]))])
    mantle = n.ramp(n.noise(40, 3), [(0.0, L([0.10, 0.30, 0.78])), (1.0, L([0.16, 0.40, 0.88]))])
    col = n.mix(step(n, rn, 0.76), core, L([0.95, 0.88, 0.70]))               # 核心外一圈淺色交界
    col = n.mix(step(n, rn, 0.78), col, mantle)
    col = n.mix(step(n, rn, 0.92), col, L([0.97, 0.97, 0.96]))
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", step(n, rn, 0.78), -0.2, 0.55), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("LESS_THAN", rn, 0.76), n.noise(120, 3)), n.math("MULTIPLY", n.noise(60, 2), 0.1)), 0.25)
    return bm, o.m, n.m, "高爾夫球", "golf ball"


# ---------- 荔枝（2026-12-01 15:00 加：凹凸紅殼 → 薄粉膜 → 半透明白果肉（放射紋） → 深褐亮面籽） ----------
def make_lychee():
    A, B, C = 0.40, 0.37, 0.41
    ZC = C * 1.06
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z * (1 + 0.06 * max(0.0, -z))))
    o = NT("lychee_skin", 0.6)
    cells = o.voronoi(16)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 3), 0.4, cells),
                   [(0.0, L([0.55, 0.05, 0.10])), (0.45, L([0.75, 0.12, 0.16])), (0.8, L([0.85, 0.35, 0.25])), (1.0, L([0.45, 0.20, 0.12]))]))
    o.bump(o.math("SUBTRACT", 1.0, o.math("MINIMUM", o.math("DIVIDE", cells, 0.5), 1.0)), 0.6)
    n = NT("lychee_in", 0.2)
    rn = ell_rn(n, A, B, C, ZC)
    seed = ell_rn(n, 0.19, 0.12, 0.13, ZC)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    streak = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(3, 2), 2.0, n.math("MULTIPLY", ang, 22.0))))
    flesh = n.ramp(n.math("MULTIPLY_ADD", streak, 0.12, rn),
                   [(0.0, L([0.90, 0.88, 0.82])), (0.6, L([0.96, 0.95, 0.91])), (1.0, L([0.98, 0.97, 0.94]))])
    seedcol = n.ramp(n.math("MULTIPLY_ADD", n.noise(12, 3), 0.3, n.math("DIVIDE", n.math("ADD", n.x, 0.19), 0.38)),
                     [(0.0, L([0.20, 0.09, 0.04])), (0.7, L([0.32, 0.15, 0.06])), (0.9, L([0.70, 0.55, 0.35])), (1.0, L([0.85, 0.75, 0.55]))])
    col = n.mix(n.math("LESS_THAN", seed, 1.0), flesh, seedcol)
    col = n.mix(step(n, rn, 0.93), col, L([0.95, 0.70, 0.68]))                    # 殼內薄粉膜
    n.color(n.mix(step(n, rn, 0.97), col, L([0.60, 0.08, 0.12])))
    n.link(n.math("MULTIPLY_ADD", n.math("LESS_THAN", seed, 1.0), -0.12, 0.2), n.p.inputs["Roughness"])
    sss(n.m, 0.45, (0.12, 0.12, 0.10))
    n.bump(n.math("ADD", n.math("MULTIPLY", streak, 0.15), n.math("MULTIPLY", n.noise(90, 3), 0.2)), 0.2)
    return bm, o.m, n.m, "荔枝", "lychee"


# ---------- 彩虹漩渦棒棒糖（2026-12-01 15:00 加：扁圓糖餅，上面和切面都是 5 色螺旋，玻璃糖亮面） ----------
def make_swirl_lollipop():
    R, C = 0.46, 0.12
    ZC = C

    def sg(v):
        return math.copysign(abs(v) ** 0.4, v)
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + C * sg(z)))

    def swirl(t):
        r = t.math("DIVIDE", t.vec("LENGTH", t.vec("MULTIPLY", t.co, (1, 1, 0))), R)
        ang = t.math("DIVIDE", t.math("ARCTAN2", t.y, t.x), 6.2832)
        band = t.math("FRACT", t.math("MULTIPLY_ADD", t.noise(3, 2), 0.05, t.math("ADD", t.math("MULTIPLY", r, 4.0), ang)))
        return t.ramp(band, [(0.0, L([0.95, 0.15, 0.30])), (0.19, L([0.95, 0.15, 0.30])), (0.2, L([0.99, 0.97, 0.95])),
                             (0.27, L([0.99, 0.97, 0.95])), (0.28, L([1.0, 0.70, 0.10])), (0.47, L([1.0, 0.70, 0.10])),
                             (0.48, L([0.20, 0.75, 0.45])), (0.67, L([0.20, 0.75, 0.45])), (0.68, L([0.99, 0.97, 0.95])),
                             (0.75, L([0.99, 0.97, 0.95])), (0.76, L([0.20, 0.45, 0.95])), (1.0, L([0.20, 0.45, 0.95]))])
    o = NT("lolly_out", 0.08)
    o.color(swirl(o))
    o.bump(o.noise(40, 2), 0.03)
    n = NT("lolly_in", 0.3)
    n.color(swirl(n))
    sss(n.m, 0.25, (0.1, 0.06, 0.06))
    n.bump(n.math("MULTIPLY", n.noise(150, 3), 0.3), 0.15)
    return bm, o.m, n.m, "彩虹棒棒糖", "swirl lollipop"


# ---------- 芒果（2026-12-01 21:00 加：綠→黃→紅的外皮，橘黃果肉有纖維，中間一片扁扁的白色果核） ----------
def make_mango():
    A, B, C = 0.56, 0.34, 0.40
    ZC = C * 1.02
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y * (1 - 0.10 * u), ZC + C * z * (1 - 0.08 * u) + 0.05 * u * u))
    o = NT("mango_skin", 0.35)
    fx = o.math("MULTIPLY_ADD", o.noise(2.5, 3), 0.35, o.math("MULTIPLY_ADD", o.x, 1.0 / (2 * A), 0.5))
    skin = o.ramp(fx, [(0.0, L([0.30, 0.55, 0.12])), (0.40, L([0.70, 0.72, 0.15])), (0.65, L([0.98, 0.62, 0.10])),
                       (0.90, L([0.90, 0.22, 0.10])), (1.0, L([0.75, 0.12, 0.10]))])
    dots = o.math("LESS_THAN", o.voronoi(60), 0.05)
    o.color(o.mix(o.math("MULTIPLY", dots, 0.6), skin, L([0.95, 0.90, 0.55])))
    o.bump(o.noise(35, 3), 0.15)
    n = NT("mango_in", 0.3)
    rn = ell_rn(n, A, B, C, ZC)
    sd = ell_rn(n, 0.40, 0.07, 0.25, ZC)
    fiber = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(4, 2), 3.0, n.math("MULTIPLY", n.y, 90.0))))
    flesh = n.ramp(n.math("MULTIPLY_ADD", fiber, 0.08, rn),
                   [(0.0, L([0.98, 0.50, 0.04])), (0.45, L([1.0, 0.58, 0.06])), (0.85, L([1.0, 0.70, 0.12])), (1.0, L([1.0, 0.76, 0.20]))])
    husk = n.ramp(n.math("MULTIPLY_ADD", fiber, 0.15, sd),
                  [(0.0, L([0.78, 0.66, 0.45])), (0.55, L([0.85, 0.75, 0.55])), (0.75, L([0.95, 0.90, 0.78])), (1.0, L([0.97, 0.93, 0.80]))])
    col = n.mix(n.math("LESS_THAN", sd, 1.0), flesh, husk)
    col = n.mix(n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", sd, 1.0)), 0.06), 0.5), col, L([0.95, 0.60, 0.15]))  # 果核外的纖維毛邊
    n.color(n.mix(step(n, rn, 0.965), col, L([0.55, 0.55, 0.12])))
    sss(n.m, 0.35, (0.12, 0.08, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", fiber, 0.2), n.math("MULTIPLY", n.noise(100, 3), 0.2)), 0.2)
    return bm, o.m, n.m, "芒果", "mango"


# ---------- 千花黏土棒（2026-12-01 21:00 加：橫放的圓柱，每個切面都是同一朵花：黃花心、6 片粉紅花瓣、白描邊、深藍底、綠外圈；越往右邊稍微扭轉） ----------
def make_millefiori():
    R, LEN = 0.38, 1.10
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=LEN, vertices=160)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, R))
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 1e-4], cuts=8)

    def flower(t):
        r = t.math("MULTIPLY_ADD", t.noise(6, 2), 0.03, axis_r(t, "x", R, R))
        th = t.math("ADD", t.math("ARCTAN2", t.math("SUBTRACT", t.z, R), t.y), t.math("MULTIPLY", t.x, 1.2))
        edge = t.math("MULTIPLY_ADD", t.math("ABSOLUTE", t.math("COSINE", t.math("MULTIPLY", th, 3.0))), 0.52, 0.22)
        vein = t.math("ABSOLUTE", t.math("SINE", t.math("MULTIPLY", th, 3.0)))
        petal = t.ramp(t.math("DIVIDE", r, t.math("MAXIMUM", edge, 0.01)),
                       [(0.0, L([0.98, 0.45, 0.65])), (0.7, L([0.95, 0.30, 0.55])), (1.0, L([0.80, 0.12, 0.40]))])
        petal = t.mix(t.math("MULTIPLY", t.math("LESS_THAN", vein, 0.06), 0.5), petal, L([0.99, 0.80, 0.88]))
        col = t.mix(t.math("LESS_THAN", r, t.math("ADD", edge, 0.045)), L([0.08, 0.12, 0.42]), L([0.98, 0.97, 0.95]))
        col = t.mix(t.math("LESS_THAN", r, edge), col, petal)
        dots = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SINE", t.math("MULTIPLY", th, 20.0))), 0.35)
        center = t.mix(t.math("MULTIPLY", dots, t.math("GREATER_THAN", r, 0.12)), L([1.0, 0.80, 0.10]), L([0.95, 0.55, 0.05]))
        col = t.mix(t.math("LESS_THAN", r, 0.17), col, center)
        col = t.mix(step(t, r, 0.86), col, L([0.20, 0.62, 0.30]))
        return t.mix(step(t, r, 0.94), col, L([0.98, 0.97, 0.95]))
    o = NT("cane_out", 0.45)
    o.color(flower(o))
    o.bump(o.noise(40, 3), 0.1)
    n = NT("cane_in", 0.55)
    n.color(flower(n))
    n.bump(n.math("MULTIPLY", n.noise(120, 3), 0.3), 0.15)
    return bm, o.m, n.m, "千花黏土", "millefiori clay cane"


# ---------- 菊石化石（2026-12-02 09:00 加：扁圓盤，外殼有放射狀肋紋；切面是對數螺旋的殼壁＋一格一格的隔間，裡面填琥珀色方解石、外圈填灰色岩石） ----------
def make_ammonite():
    A, B, C = 0.52, 0.20, 0.52
    ZC = C

    def am(u, y, z):
        rr = math.hypot(u, z)
        return (A * u, B * y * (0.55 + 0.45 * rr), ZC + C * z)
    bm = mesh_from_sphere(am, seg=160, rings=80)

    def polar(t):
        dz = t.math("SUBTRACT", t.z, ZC)
        r = t.math("MAXIMUM", t.math("DIVIDE", t.vec("LENGTH", t.vec("MULTIPLY", t.vec("SUBTRACT", t.co, (0, 0, ZC)), (1, 0, 1))), A), 0.02)
        ang = t.math("DIVIDE", t.math("ARCTAN2", dz, t.x), 6.2832)
        return r, ang
    o = NT("ammonite_out", 0.55)
    r, ang = polar(o)
    rib = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", ang, 6.2832 * 36)))
    stone = o.ramp(o.math("MULTIPLY_ADD", o.noise(6, 4), 0.7, o.math("MULTIPLY", rib, 0.25)),
                   [(0.0, L([0.45, 0.36, 0.26])), (0.5, L([0.66, 0.55, 0.40])), (1.0, L([0.82, 0.73, 0.58]))])
    o.color(stone)
    o.bump(o.math("ADD", o.math("MULTIPLY", rib, 0.6), o.math("MULTIPLY", o.noise(60, 3), 0.2)), 0.35)
    n = NT("ammonite_in", 0.35)
    r, ang = polar(n)
    s = n.math("SUBTRACT", n.math("LOGARITHM", r, 2.0), ang)          # 對數螺旋：每轉一圈半徑 ×2
    whorl = n.math("FRACT", s)
    wall = n.math("LESS_THAN", whorl, 0.07)
    sept = n.math("LESS_THAN", n.math("FRACT", n.math("MULTIPLY", n.math("ADD", ang, n.math("MULTIPLY", whorl, 0.08)), 14.0)), 0.06)
    calcite = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(18), 0.8, n.math("MULTIPLY", n.noise(8, 3), 0.4)),
                     [(0.0, L([0.62, 0.30, 0.08])), (0.4, L([0.85, 0.52, 0.16])), (0.75, L([0.96, 0.72, 0.32])), (1.0, L([0.99, 0.88, 0.60]))])
    matrix = n.ramp(n.noise(14, 4), [(0.0, L([0.38, 0.36, 0.33])), (1.0, L([0.58, 0.55, 0.50]))])
    outer = step(n, n.math("MULTIPLY_ADD", n.noise(3, 2), 0.06, r), 0.62)   # 最外圈的隔間被灰色岩石填滿
    col = n.mix(outer, calcite, matrix)
    col = n.mix(n.math("MINIMUM", n.math("ADD", wall, sept), 1.0), col, L([0.96, 0.93, 0.86]))
    col = n.mix(step(n, r, 0.97), col, L([0.60, 0.50, 0.37]))
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", outer, 0.4, 0.25), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", wall, 0.4), n.math("MULTIPLY", n.voronoi(40), 0.3)), 0.3)
    return bm, o.m, n.m, "菊石化石", "ammonite fossil"


# ---------- 心裡美蘿蔔（2026-12-02 09:00 加：外皮淡綠到奶白、底部有細根；切面是白色外圈、淡綠邊，中間一大團桃紅色、邊緣像放射狀暈開） ----------
def make_watermelon_radish():
    R, C = 0.46, 0.42
    ZC = C * 1.12                                                         # 底部拉長 12%，讓底部剛好碰地

    def rs(u, y, z):
        k = 1 - 0.18 * max(-z, 0.0) ** 3                                # 底部收尖
        return (R * u * k, R * y * k, ZC + C * z * (1 + 0.12 * max(-z, 0.0) ** 4))
    bm = mesh_from_sphere(rs, seg=160)
    o = NT("radish_skin", 0.4)
    h = o.math("MULTIPLY_ADD", o.noise(3, 3), 0.25, o.math("DIVIDE", o.z, 2 * C))
    o.color(o.ramp(h, [(0.0, L([0.92, 0.90, 0.80])), (0.45, L([0.85, 0.88, 0.70])), (0.8, L([0.62, 0.75, 0.42])), (1.0, L([0.48, 0.64, 0.30]))]))
    o.bump(o.math("ADD", o.math("MULTIPLY", o.math("LESS_THAN", o.voronoi(45), 0.04), 0.5), o.math("MULTIPLY", o.noise(80, 2), 0.15)), 0.2)
    n = NT("radish_in", 0.45)
    rn = ell_rn(n, R, R, C, ZC)
    edge = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.16, 0.50)
    streak = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", n.noise(2.5, 2), 60.0)))
    pink = n.ramp(n.math("MULTIPLY_ADD", streak, 0.35, n.math("DIVIDE", rn, n.math("MAXIMUM", edge, 0.05))),
                  [(0.0, L([0.90, 0.10, 0.42])), (0.6, L([0.95, 0.18, 0.50])), (1.0, L([0.99, 0.55, 0.72]))])
    white = n.ramp(n.math("MULTIPLY_ADD", n.noise(20, 2), 0.05, rn),
                   [(0.0, L([0.99, 0.90, 0.92])), (0.7, L([0.98, 0.97, 0.94])), (0.9, L([0.88, 0.95, 0.80])), (1.0, L([0.60, 0.80, 0.45]))])
    blend = n.math("MULTIPLY_ADD", streak, -0.08, n.math("SUBTRACT", rn, edge))
    col = n.mix(n.math("LESS_THAN", blend, 0.0), white, pink)
    n.color(n.mix(step(n, rn, 0.975), col, L([0.55, 0.72, 0.38])))
    sss(n.m, 0.3, (0.1, 0.05, 0.06))
    n.bump(n.math("ADD", n.math("MULTIPLY", streak, 0.1), n.math("MULTIPLY", n.noise(110, 3), 0.25)), 0.2)
    return bm, o.m, n.m, "心裡美蘿蔔", "watermelon radish"


# ---------- 開心果馬卡龍（2026-12-02 15:00 加：兩片淡綠色殼夾一層開心果甘納許，殼的裙邊有皺褶；切面上下是有氣孔的淡綠殼、中間是奶綠色內餡夾深綠開心果碎） ----------
def make_macaron():
    R, H = 0.44, 0.22
    ZC = H

    def mac(u, y, z):
        az = abs(z)
        k = 1.0
        if az < 0.22:                                                   # 中間內餡稍微內縮
            k = 0.90 + 0.04 * (az / 0.22)
        elif az < 0.42:                                                 # 殼的裙邊（feet）微微外凸
            k = 0.97 + 0.05 * math.sin((az - 0.22) / 0.20 * math.pi)
        top = 1 - 0.10 * max(az - 0.6, 0.0) / 0.4                       # 殼頂圓弧
        e = 0.55                                                        # 偏扁平的圓盤
        sz = math.copysign(az ** e, z)
        return (R * u * k * top, R * y * k * top, ZC + H * sz)
    bm = mesh_from_sphere(mac, seg=160, rings=80)

    def zn(t):
        return t.math("DIVIDE", t.math("ABSOLUTE", t.math("SUBTRACT", t.z, ZC)), H)
    o = NT("macaron_out", 0.5)
    zo = zn(o)
    shell = o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 3), 0.3, zo),
                   [(0.0, L([0.86, 0.90, 0.66])), (0.5, L([0.72, 0.84, 0.52])), (1.0, L([0.66, 0.80, 0.46]))])
    fill = o.ramp(o.noise(30, 3), [(0.0, L([0.80, 0.86, 0.58])), (1.0, L([0.90, 0.93, 0.74]))])
    o.color(o.mix(o.math("LESS_THAN", zo, 0.50), shell, fill))
    feet = o.math("MULTIPLY", o.math("GREATER_THAN", zo, 0.50), o.math("LESS_THAN", zo, 0.72))
    o.bump(o.math("ADD", o.math("MULTIPLY", feet, o.voronoi(70)), o.math("MULTIPLY", o.noise(90, 2), 0.1)), 0.3)
    n = NT("macaron_in", 0.6)
    zi = zn(n)
    holes = n.math("LESS_THAN", n.voronoi(26), n.math("MULTIPLY_ADD", zi, 0.10, 0.02))   # 越靠殼頂氣孔越大
    shell_in = n.ramp(n.math("MULTIPLY_ADD", n.noise(12, 3), 0.4, zi),
                      [(0.0, L([0.90, 0.93, 0.74])), (0.6, L([0.82, 0.89, 0.62])), (1.0, L([0.72, 0.84, 0.52]))])
    shell_in = n.mix(n.math("MULTIPLY", holes, 0.7), shell_in, L([0.62, 0.70, 0.40]))
    crust = n.math("GREATER_THAN", zi, 0.93)
    shell_in = n.mix(crust, shell_in, L([0.66, 0.80, 0.46]))
    nuts = n.math("LESS_THAN", n.voronoi(34), 0.08)
    ganache = n.ramp(n.math("MULTIPLY", n.noise(18, 3), 1.0),
                     [(0.0, L([0.84, 0.88, 0.62])), (1.0, L([0.93, 0.94, 0.78]))])
    ganache = n.mix(nuts, ganache, L([0.30, 0.52, 0.12]))
    col = n.mix(n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(8, 2), 0.04, zi), 0.50), shell_in, ganache)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", n.math("LESS_THAN", zi, 0.5), -0.25, 0.65), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", holes, 0.5), n.math("MULTIPLY", n.noise(100, 3), 0.2)), 0.3)
    return bm, o.m, n.m, "開心果馬卡龍", "pistachio macaron"


# ---------- 香蕉（2026-12-02 15:00 加：橫放、五角稜線的黃色果皮帶褐色小斑點、兩端青褐；切面是奶油色果肉、中間三瓣星形淡色芯和一圈褐色小籽、外圈一層薄果皮） ----------
def make_banana():
    A, R = 0.90, 0.20
    ZC = R

    def ban(u, y, z):
        th = math.atan2(z, y)
        k = (1 - 0.55 * abs(u) ** 4) * (1 + 0.05 * math.cos(5 * th))  # 兩端收細、五角稜線
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(ban, seg=160)
    o = NT("banana_peel", 0.4)
    ux = o.math("ABSOLUTE", o.math("DIVIDE", o.x, A))
    peel = o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 3), 0.15, ux),
                  [(0.0, L([0.98, 0.82, 0.18])), (0.7, L([0.96, 0.78, 0.15])), (0.86, L([0.70, 0.72, 0.20])), (1.0, L([0.32, 0.25, 0.10]))])
    spots = o.math("LESS_THAN", o.voronoi(30), 0.06)
    o.color(o.mix(o.math("MULTIPLY", spots, 0.8), peel, L([0.42, 0.26, 0.08])))
    ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    o.bump(o.math("ADD", o.math("MULTIPLY", o.math("ABSOLUTE", o.math("COSINE", o.math("MULTIPLY", ang, 2.5))), 0.5), o.math("MULTIPLY", o.noise(70, 2), 0.1)), 0.25)
    n = NT("banana_in", 0.45)
    ra = axis_r(n, "x", ZC, R)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    tri = n.math("ABSOLUTE", n.math("COSINE", n.math("MULTIPLY", ang, 1.5)))          # 三瓣
    core = n.math("LESS_THAN", ra, n.math("MULTIPLY_ADD", tri, 0.16, 0.10))
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", n.math("GREATER_THAN", ra, 0.16), n.math("LESS_THAN", ra, 0.30)),
                   n.math("LESS_THAN", n.voronoi(60), 0.07))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(10, 3), 0.08, ra),
                   [(0.0, L([0.99, 0.95, 0.78])), (0.6, L([0.98, 0.92, 0.70])), (0.9, L([0.96, 0.88, 0.62])), (1.0, L([0.92, 0.84, 0.55]))])
    col = n.mix(core, flesh, L([1.0, 0.97, 0.86]))
    col = n.mix(seeds, col, L([0.45, 0.30, 0.15]))
    col = n.mix(step(n, ra, 0.90), col, L([0.96, 0.93, 0.80]))                       # 果皮內側白色
    n.color(n.mix(step(n, ra, 0.96), col, L([0.95, 0.78, 0.18])))
    sss(n.m, 0.3, (0.1, 0.08, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", core, 0.1), n.math("MULTIPLY", n.noise(90, 3), 0.2)), 0.15)
    return bm, o.m, n.m, "香蕉", "banana"


# ---------- 百香果（2026-12-02 21:00 加：深紫色外皮帶淡色小斑點、表面微皺；切面是一圈薄紫皮＋厚白色海綿層，中間空腔塞滿亮橘黃果汁囊、每顆包一粒黑籽） ----------
def make_passion_fruit():
    A, B, C = 0.42, 0.42, 0.45
    ZC = C

    def pf(u, y, z):
        k = 1 + 0.03 * max(z, 0.0) ** 3                                 # 頂部稍微尖一點
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(pf, seg=160)
    o = NT("passion_skin", 0.35)
    base = o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 4), 0.6, o.math("MULTIPLY", o.noise(12, 3), 0.4)),
                  [(0.0, L([0.20, 0.05, 0.12])), (0.5, L([0.32, 0.08, 0.20])), (1.0, L([0.45, 0.14, 0.28]))])
    dots = o.math("LESS_THAN", o.voronoi(55), 0.05)
    o.color(o.mix(o.math("MULTIPLY", dots, 0.7), base, L([0.78, 0.66, 0.72])))
    o.bump(o.math("ADD", o.math("MULTIPLY", o.noise(9, 5), 0.6), o.math("MULTIPLY", dots, 0.2)), 0.35)
    n = NT("passion_in", 0.5)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, rn)
    cav = n.math("LESS_THAN", rw, 0.66)
    cell = n.voronoi(16)
    seed = n.math("LESS_THAN", cell, 0.10)
    pulp = n.ramp(n.math("MULTIPLY_ADD", cell, 1.6, n.math("MULTIPLY", n.noise(20, 2), 0.2)),
                  [(0.0, L([0.98, 0.62, 0.05])), (0.4, L([0.99, 0.76, 0.12])), (0.8, L([0.96, 0.86, 0.35])), (1.0, L([0.90, 0.80, 0.45]))])
    pulp = n.mix(seed, pulp, L([0.05, 0.03, 0.02]))
    pith = n.ramp(n.math("MULTIPLY_ADD", n.noise(40, 4), 0.25, n.math("SUBTRACT", rw, 0.66)),
                  [(0.0, L([0.96, 0.88, 0.80])), (0.2, L([0.99, 0.96, 0.92])), (0.32, L([0.95, 0.84, 0.88]))])
    col = n.mix(cav, pith, pulp)
    n.color(n.mix(step(n, rw, 0.95), col, L([0.30, 0.07, 0.18])))
    n.link(n.math("MULTIPLY_ADD", cav, -0.40, 0.55), n.p.inputs["Roughness"])     # 果汁囊亮亮的
    sss(n.m, 0.25, (0.10, 0.07, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", cav, n.math("MULTIPLY", cell, 0.8)), n.math("MULTIPLY", n.noise(90, 3), 0.15)), 0.3)
    return bm, o.m, n.m, "百香果", "passion fruit"


# ---------- 鮭魚飯糰（2026-12-02 21:00 加：立起來的三角形白飯糰、下半部前後包一片海苔；切面是一粒粒白米、正中間一團橘粉色鮭魚鬆，邊上撒黑芝麻） ----------
def make_onigiri():
    W, D, H = 0.50, 0.24, 0.42
    ZC = H

    def oni(u, y, z):
        t = (z + 1) / 2
        k = 1 - 0.55 * t                                                # 越往上越窄 → 三角形
        return (W * u * k, D * y * (1 - 0.15 * t), ZC + H * z)
    bm = mesh_from_sphere(oni, seg=160)
    o = NT("onigiri_out", 0.6)
    grain = o.voronoi(70)
    rice = o.ramp(o.math("MULTIPLY_ADD", grain, 1.2, o.math("MULTIPLY", o.noise(30, 2), 0.2)),
                  [(0.0, L([0.86, 0.85, 0.80])), (0.5, L([0.97, 0.96, 0.93])), (1.0, L([1.0, 0.99, 0.97]))])
    nori = o.math("MULTIPLY", o.math("LESS_THAN", o.z, 0.40), o.math("LESS_THAN", o.math("ABSOLUTE", o.x), 0.20))
    sheet = o.ramp(o.noise(25, 5), [(0.0, L([0.03, 0.06, 0.04])), (1.0, L([0.10, 0.15, 0.08]))])
    o.color(o.mix(nori, rice, sheet))
    o.link(o.math("MULTIPLY_ADD", nori, -0.25, 0.6), o.p.inputs["Roughness"])
    o.bump(o.math("ADD", o.math("MULTIPLY", grain, o.math("SUBTRACT", 1.0, nori)), o.math("MULTIPLY", o.noise(60, 4), 0.2)), 0.4)
    n = NT("onigiri_in", 0.55)
    grain = n.voronoi(60)
    rice = n.ramp(n.math("MULTIPLY_ADD", grain, 1.2, n.math("MULTIPLY", n.noise(30, 2), 0.2)),
                  [(0.0, L([0.84, 0.83, 0.78])), (0.5, L([0.97, 0.96, 0.93])), (1.0, L([1.0, 0.99, 0.97]))])
    fr = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.25, ell_rn(n, 0.17, 0.11, 0.15, 0.36))
    fill = n.math("LESS_THAN", fr, 1.0)
    flake = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", n.noise(4, 3), 40.0)))
    salmon = n.ramp(n.math("MULTIPLY_ADD", flake, 0.6, n.math("MULTIPLY", n.noise(35, 3), 0.4)),
                    [(0.0, L([0.92, 0.42, 0.25])), (0.5, L([0.98, 0.58, 0.38])), (1.0, L([1.0, 0.78, 0.62]))])
    sesame = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(45), 0.035), n.math("LESS_THAN", fr, 1.6))
    col = n.mix(fill, rice, salmon)
    n.color(n.mix(n.math("MULTIPLY", sesame, n.math("SUBTRACT", 1.0, fill)), col, L([0.06, 0.05, 0.04])))
    sss(n.m, 0.15, (0.06, 0.06, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", grain, 0.6), n.math("MULTIPLY", flake, n.math("MULTIPLY", fill, 0.4))), 0.35)
    return bm, o.m, n.m, "鮭魚飯糰", "salmon onigiri"


# ---------- 芭樂（2026-12-03 09:00 加：略呈梨形的黃綠色果皮、表面細小凹點；切面是一圈薄綠皮＋淡黃白外層果肉，往內轉成桃紅色，正中間一團粉紅果漿裡散著許多奶油色小硬籽） ----------
def make_guava():
    A, B, C = 0.42, 0.42, 0.46
    ZC = C

    def gv(u, y, z):
        k = 1 - 0.12 * max(z, 0.0) ** 2                                 # 上半部收一點 → 微梨形
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(gv, seg=160)
    o = NT("guava_skin", 0.45)
    skin = o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 4), 0.7, o.math("MULTIPLY", o.noise(14, 3), 0.3)),
                  [(0.0, L([0.45, 0.62, 0.18])), (0.5, L([0.62, 0.72, 0.24])), (1.0, L([0.82, 0.80, 0.34]))])
    pits = o.math("LESS_THAN", o.voronoi(60), 0.05)
    o.color(o.mix(o.math("MULTIPLY", pits, 0.5), skin, L([0.36, 0.44, 0.14])))
    o.bump(o.math("ADD", o.math("MULTIPLY", pits, -0.5), o.math("MULTIPLY", o.noise(40, 3), 0.2)), 0.3)
    n = NT("guava_in", 0.5)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.05, rn)
    flesh = n.ramp(rw, [(0.0, L([0.96, 0.46, 0.50])), (0.45, L([0.97, 0.52, 0.54])), (0.62, L([0.98, 0.66, 0.62])),
                        (0.80, L([0.99, 0.88, 0.78])), (0.93, L([0.97, 0.94, 0.80])), (1.0, L([0.92, 0.92, 0.70]))])
    pulp = n.math("LESS_THAN", rw, 0.48)
    seeds = n.math("MULTIPLY", pulp, n.math("LESS_THAN", n.voronoi(34), 0.09))
    col = n.mix(seeds, flesh, L([0.96, 0.90, 0.72]))
    n.color(n.mix(step(n, rw, 0.96), col, L([0.48, 0.64, 0.20])))
    n.link(n.math("MULTIPLY_ADD", pulp, -0.20, 0.55), n.p.inputs["Roughness"])
    sss(n.m, 0.25, (0.10, 0.06, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.6), n.math("MULTIPLY", n.noise(80, 3), 0.15)), 0.3)
    return bm, o.m, n.m, "芭樂", "guava"


# ---------- 彩沙（2026-12-03 09:00 加：圓頂柱狀的彩色沙塊，外面是一層層起伏的彩色沙紋；切面每一刀都是不同高度的波浪色層：珊瑚紅、橘、芥末黃、薄荷、湖水藍、紫，層與層之間夾一條白沙細線） ----------
def make_sand_art():
    R, H = 0.36, 0.55
    ZC = H

    def sa(u, y, z):
        k = 1.0 if z < 0.55 else max(1 - ((z - 0.55) / 0.45) ** 2, 0.0) ** 0.3   # 圓頂
        return (R * u * k, R * y * k, ZC + H * z)
    bm = mesh_from_sphere(sa, seg=160)

    def bands(t):
        wav = t.math("MULTIPLY_ADD", t.noise(2.5, 3), 0.35, t.math("MULTIPLY", t.math("SINE", t.math("MULTIPLY", t.x, 9.0)), 0.04))
        h = t.math("FRACT", t.math("MULTIPLY", t.math("ADD", t.z, wav), 3.2))
        col = t.ramp(h, [(0.0, L([0.95, 0.40, 0.36])), (0.15, L([0.97, 0.58, 0.22])), (0.32, L([0.95, 0.80, 0.20])),
                         (0.50, L([0.45, 0.82, 0.62])), (0.68, L([0.22, 0.62, 0.86])), (0.85, L([0.55, 0.38, 0.80])),
                         (1.0, L([0.95, 0.40, 0.36]))])
        line = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("MULTIPLY", h, 6.0)), 0.5)), 0.04)
        grain = t.math("LESS_THAN", t.voronoi(140), 0.12)
        col = t.mix(t.math("MULTIPLY", grain, 0.25), col, L([1.0, 1.0, 1.0]))
        return t.mix(line, col, L([0.97, 0.95, 0.90])), grain
    o = NT("sandart_out", 0.85)
    c, g = bands(o)
    o.color(c)
    o.bump(o.math("ADD", o.math("MULTIPLY", g, 0.5), o.math("MULTIPLY", o.noise(120, 2), 0.3)), 0.3)
    n = NT("sandart_in", 0.9)
    c, g = bands(n)
    n.color(c)
    n.bump(n.math("ADD", n.math("MULTIPLY", g, 0.6), n.math("MULTIPLY", n.noise(150, 2), 0.3)), 0.35)
    return bm, o.m, n.m, "彩沙", "rainbow sand art"


# ---------- 哈密瓜（2026-12-03 15:00 加：灰綠底色上布滿米白色凸起網紋的圓瓜；切面是一圈深綠薄皮＋淡綠過渡層，往內是厚厚的橘色果肉，正中間是淡橘色纖維狀果瓤、夾著一顆顆奶油色扁籽） ----------
def make_cantaloupe():
    A, B, C = 0.44, 0.44, 0.40
    ZC = C

    def ml(u, y, z):
        return (A * u, B * y, ZC + C * z)
    bm = mesh_from_sphere(ml, seg=160)
    o = NT("cantaloupe_skin", 0.7)
    base = o.ramp(o.noise(4, 3), [(0.0, L([0.42, 0.50, 0.30])), (1.0, L([0.62, 0.62, 0.40]))])
    net = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", o.noise(9, 4), 30.0))), 0.22)
    o.color(o.mix(net, base, L([0.86, 0.80, 0.62])))
    o.bump(o.math("ADD", o.math("MULTIPLY", net, 0.7), o.math("MULTIPLY", o.noise(50, 3), 0.15)), 0.5)
    n = NT("cantaloupe_in", 0.5)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, rn)
    flesh = n.ramp(rw, [(0.0, L([0.98, 0.72, 0.42])), (0.36, L([0.98, 0.68, 0.36])), (0.42, L([0.97, 0.55, 0.20])),
                        (0.80, L([0.98, 0.62, 0.26])), (0.88, L([0.88, 0.80, 0.45])), (0.95, L([0.62, 0.78, 0.42])),
                        (1.0, L([0.30, 0.42, 0.20]))])
    core = n.math("LESS_THAN", rw, 0.40)
    fib = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", n.noise(7, 3), 25.0)))
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", core, n.math("GREATER_THAN", rw, 0.12)),
                   n.math("LESS_THAN", n.voronoi(16), 0.10))
    col = n.mix(n.math("MULTIPLY", core, n.math("MULTIPLY", fib, 0.35)), flesh, L([0.99, 0.84, 0.62]))
    n.color(n.mix(seeds, col, L([0.96, 0.92, 0.78])))
    n.link(n.math("MULTIPLY_ADD", core, 0.15, 0.45), n.p.inputs["Roughness"])
    sss(n.m, 0.3, (0.12, 0.07, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.6), n.math("MULTIPLY", fib, n.math("MULTIPLY", core, 0.3))), 0.3)
    return bm, o.m, n.m, "哈密瓜", "cantaloupe"


# ---------- 孔雀石（2026-12-03 15:00 加：表面拋光、略扁的圓石；切面是一圈圈起伏的同心綠色帶，深墨綠、翡翠綠、淺薄荷綠交錯，帶與帶之間有很細的黑綠線，中心偏一邊像眼睛） ----------
def make_malachite():
    A, B, C = 0.46, 0.38, 0.34
    ZC = C

    def mc(u, y, z):
        k = 1 + 0.06 * u * z                                            # 一點點不對稱，像天然石頭
        return (A * u * k, B * y, ZC + C * z)
    bm = mesh_from_sphere(mc, seg=160)

    def bands(t):
        d = t.vec("LENGTH", t.vec("MULTIPLY", t.vec("SUBTRACT", t.co, (0.10, 0.04, ZC + 0.05)), (1 / A, 1 / B, 1 / C)))
        w = t.math("MULTIPLY_ADD", t.noise(3, 4), 0.18, d)
        h = t.math("FRACT", t.math("MULTIPLY", w, 7.0))
        col = t.ramp(h, [(0.0, L([0.02, 0.18, 0.10])), (0.12, L([0.04, 0.36, 0.20])), (0.40, L([0.10, 0.58, 0.34])),
                         (0.62, L([0.42, 0.82, 0.60])), (0.80, L([0.12, 0.52, 0.30])), (1.0, L([0.02, 0.18, 0.10]))])
        line = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("MULTIPLY", w, 21.0)), 0.5)), 0.05)
        return t.mix(t.math("MULTIPLY", line, 0.6), col, L([0.01, 0.10, 0.05])), h
    o = NT("malachite_out", 0.12)
    c, h = bands(o)
    o.color(c)
    o.bump(o.math("MULTIPLY", o.noise(60, 2), 0.1), 0.1)
    n = NT("malachite_in", 0.18)
    c, h = bands(n)
    n.color(c)
    n.bump(n.math("MULTIPLY", h, 0.1), 0.1)
    return bm, o.m, n.m, "孔雀石", "malachite"


# ---------- 草莓大福（2026-12-03 21:00 加：撒了白色太白粉的扁圓麻糬；切面最外是一圈雪白麻糬，往內一層抹茶綠餡，再往內是深紅褐色紅豆沙（帶淺色豆皮點），正中間一顆紅草莓、外圈白、中心淡粉） ----------
def make_daifuku():
    A, B, C = 0.42, 0.42, 0.30
    ZC = C

    def df(u, y, z):
        k = 1 + 0.06 * (1 - z * z)                                      # 側面略鼓，像軟麻糬
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(df, seg=160)
    o = NT("daifuku_out", 0.85)
    dust = o.math("LESS_THAN", o.voronoi(90), 0.10)
    base = o.ramp(o.noise(6, 3), [(0.0, L([0.93, 0.92, 0.89])), (1.0, L([0.99, 0.98, 0.96]))])
    o.color(o.mix(o.math("MULTIPLY", dust, 0.6), base, L([1.0, 1.0, 1.0])))
    sss(o.m, 0.3, (0.08, 0.08, 0.07))
    o.bump(o.math("ADD", o.math("MULTIPLY", dust, 0.4), o.math("MULTIPLY", o.noise(25, 3), 0.3)), 0.2)
    n = NT("daifuku_in", 0.5)
    rn = ell_rn(n, A * 1.06, B * 1.06, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(4, 3), 0.05, rn)
    beans = n.math("LESS_THAN", n.voronoi(40), 0.12)
    paste = n.ramp(n.math("MULTIPLY_ADD", n.noise(20, 3), 0.6, n.math("MULTIPLY", beans, 0.5)),
                   [(0.0, L([0.26, 0.07, 0.08])), (0.6, L([0.36, 0.12, 0.12])), (1.0, L([0.52, 0.26, 0.22]))])
    berry = n.ramp(rw, [(0.0, L([0.98, 0.78, 0.80])), (0.14, L([0.96, 0.52, 0.56])), (0.24, L([0.86, 0.10, 0.14])),
                        (1.0, L([0.80, 0.06, 0.10]))])
    col = n.mix(step(n, rw, 0.28), berry, paste)
    col = n.mix(step(n, rw, 0.58), col, L([0.48, 0.64, 0.24]))
    col = n.mix(step(n, rw, 0.74), col, L([0.97, 0.96, 0.93]))
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", step(n, rw, 0.74), 0.15, 0.45), n.p.inputs["Roughness"])
    sss(n.m, 0.25, (0.08, 0.06, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", beans, n.math("MULTIPLY", step(n, rw, 0.28), 0.4)),
                  n.math("MULTIPLY", n.noise(60, 3), 0.15)), 0.3)
    return bm, o.m, n.m, "草莓大福", "strawberry daifuku"


# ---------- 蛋白石（2026-12-03 21:00 加：拋光、略扁的蛋形石頭，奶白底色上浮著彩虹色斑；切面外緣一圈薄薄的褐色鐵石母岩，裡面是半透明奶藍底，散滿一片片會變色的彩虹火彩：紅、橘、綠、藍、紫） ----------
def make_opal():
    A, B, C = 0.44, 0.34, 0.30
    ZC = C

    def op(u, y, z):
        k = 1 + 0.10 * u                                                # 一頭大一頭小，像蛋形
        return (A * u, B * y * k, ZC + C * z * k)
    bm = mesh_from_sphere(op, seg=160)

    def fire(t, scale, thr):
        hue = t.math("FRACT", t.math("MULTIPLY", t.noise(scale * 0.4, 2), 3.0))
        rb = t.ramp(hue, [(0.0, L([0.95, 0.22, 0.20])), (0.18, L([0.98, 0.58, 0.12])), (0.36, L([0.40, 0.88, 0.30])),
                          (0.56, L([0.16, 0.70, 0.95])), (0.76, L([0.42, 0.28, 0.92])), (1.0, L([0.95, 0.22, 0.20]))])
        fl = t.math("LESS_THAN", t.voronoi(scale), thr)
        base = t.ramp(t.noise(5, 3), [(0.0, L([0.78, 0.84, 0.90])), (1.0, L([0.94, 0.95, 0.96]))])
        return t.mix(fl, base, rb), fl
    o = NT("opal_out", 0.06)
    c, f = fire(o, 14, 0.22)
    o.color(c)
    o.bump(o.math("MULTIPLY", o.noise(40, 2), 0.05), 0.05)
    n = NT("opal_in", 0.10)
    rn = ell_rn(n, A, B * 1.1, C * 1.1, ZC)
    c, f = fire(n, 18, 0.30)
    rind = n.ramp(n.noise(12, 4), [(0.0, L([0.30, 0.18, 0.10])), (1.0, L([0.52, 0.34, 0.18]))])
    n.color(n.mix(step(n, n.math("MULTIPLY_ADD", n.noise(6, 3), 0.04, rn), 0.90), c, rind))
    sss(n.m, 0.2, (0.10, 0.10, 0.12))
    n.bump(n.math("MULTIPLY", f, 0.08), 0.08)
    return bm, o.m, n.m, "蛋白石", "opal"


# ---------- 虎眼石（2026-12-04 09:00 加：拋光、略扁的卵石；外表金褐色帶絲絹光澤的波浪條紋；切面是一層層平行、會彎曲的金黃／蜂蜜色／深咖啡色纖維條帶，細細的絲狀紋理） ----------
def make_tiger_eye():
    A, B, C = 0.46, 0.36, 0.30
    ZC = C

    def te(u, y, z):
        k = 1 + 0.05 * u * y                                            # 一點點不對稱，像河邊撿的卵石
        return (A * u, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(te, seg=160)

    def stripes(t, fine):
        w = t.math("ADD", t.math("MULTIPLY", t.y, 7.0), t.math("MULTIPLY", t.math("SINE", t.math("MULTIPLY", t.x, 5.0)), 0.9))
        w = t.math("MULTIPLY_ADD", t.noise(2.5, 3), 0.8, w)
        h = t.math("FRACT", w)
        col = t.ramp(h, [(0.0, L([0.20, 0.10, 0.03])), (0.18, L([0.48, 0.26, 0.06])), (0.40, L([0.86, 0.58, 0.16])),
                         (0.55, L([0.96, 0.76, 0.30])), (0.72, L([0.62, 0.36, 0.08])), (0.88, L([0.30, 0.16, 0.04])),
                         (1.0, L([0.20, 0.10, 0.03]))])
        silk = t.math("FRACT", t.math("MULTIPLY", w, fine))
        sheen = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", silk, 0.5)), 0.12)
        return t.mix(t.math("MULTIPLY", sheen, 0.35), col, L([1.0, 0.86, 0.48])), h
    o = NT("tiger_eye_out", 0.10)
    c, h = stripes(o, 18.0)
    o.color(c)
    o.bump(o.math("MULTIPLY", o.noise(50, 2), 0.06), 0.06)
    n = NT("tiger_eye_in", 0.16)
    c, h = stripes(n, 26.0)
    n.color(c)
    n.bump(n.math("MULTIPLY", h, 0.12), 0.12)
    return bm, o.m, n.m, "虎眼石", "tiger's eye"


# ---------- 藍莓乳酪蛋糕（2026-12-04 09:00 加：圓角厚圓餅；最底一層咖啡色餅乾底（碎屑顆粒），中間厚厚一層奶黃色乳酪、裡面捲著紫色藍莓醬漩渦，最上面一層亮晶晶的深紫藍莓果醬） ----------
def make_cheesecake():
    A, B, C = 0.48, 0.48, 0.26
    bm = superellipsoid(A, B, C, 0.22)
    crust, cream, jam = L([0.50, 0.32, 0.16]), L([0.98, 0.92, 0.74]), L([0.26, 0.06, 0.30])
    o = NT("cheesecake_out", 0.6)
    hz = o.math("MULTIPLY_ADD", o.noise(12, 3), 0.02, o.math("DIVIDE", o.z, 2 * C))
    o.color(o.ramp(hz, [(0.0, crust), (0.20, crust), (0.23, cream), (0.80, cream), (0.83, jam), (1.0, jam)]))
    o.link(o.math("MULTIPLY_ADD", step(o, hz, 0.82), -0.5, 0.6), o.p.inputs["Roughness"])
    o.bump(o.math("MULTIPLY", o.noise(70, 3), o.math("SUBTRACT", 1.0, step(o, hz, 0.22))), 0.4)
    n = NT("cheesecake_in", 0.55)
    hz = n.math("MULTIPLY_ADD", n.noise(12, 3), 0.02, n.math("DIVIDE", n.z, 2 * C))
    crumbs = n.ramp(n.voronoi(70), [(0.0, L([0.38, 0.22, 0.10])), (0.5, L([0.56, 0.36, 0.18])), (1.0, L([0.66, 0.46, 0.24]))])
    swirl = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(3, 4), 4.0, n.math("MULTIPLY", n.x, 3.0)))
    berry = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", swirl, 0.5)), 0.07)
    body = n.mix(berry, n.ramp(n.noise(8, 2), [(0.0, L([0.96, 0.88, 0.68])), (1.0, cream)]), L([0.42, 0.12, 0.42]))
    col = n.mix(step(n, hz, 0.21), crumbs, body)
    col = n.mix(step(n, hz, 0.82), col, jam)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", step(n, hz, 0.82), -0.45, 0.55), n.p.inputs["Roughness"])
    sss(n.m, 0.2, (0.06, 0.05, 0.04))
    n.bump(n.math("MULTIPLY", n.voronoi(70), n.math("SUBTRACT", 1.0, step(n, hz, 0.21))), 0.3)
    return bm, o.m, n.m, "藍莓乳酪蛋糕", "blueberry cheesecake"


# ---------- 地球模型（2026-12-04 15:00 加：正圓球；外表藍色海洋＋綠／黃褐色陸塊、兩極白色冰帽；切面像地科課本的剖面圖：最外一圈薄薄的褐色地殼、厚厚的橘紅地函（越往裡越亮）、黃橘色外核、正中間亮黃白色內核） ----------
def make_earth():
    R = 0.46
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("earth_out", 0.35)
    land = step(o, o.math("MULTIPLY_ADD", o.noise(6, 4), 0.6, o.math("MULTIPLY", o.noise(2.2, 3), 0.5)), 0.56)
    sea = o.ramp(o.noise(10, 2), [(0.0, L([0.04, 0.16, 0.42])), (1.0, L([0.08, 0.32, 0.62]))])
    ground = o.ramp(o.noise(14, 4), [(0.0, L([0.16, 0.38, 0.12])), (0.6, L([0.32, 0.48, 0.16])), (1.0, L([0.62, 0.50, 0.28]))])
    col = o.mix(land, sea, ground)
    pole = step(o, o.math("ABSOLUTE", o.math("MULTIPLY_ADD", o.noise(8, 3), 0.06, o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), R))), 0.84)
    o.color(o.mix(pole, col, L([0.94, 0.96, 0.98])))
    o.link(o.math("MULTIPLY_ADD", land, 0.45, 0.2), o.p.inputs["Roughness"])          # 海面亮、陸地霧
    o.bump(o.math("MULTIPLY", land, o.noise(30, 4)), 0.25)
    n = NT("earth_in", 0.45)
    rn = ell_rn(n, R, R, R, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(7, 3), 0.015, rn)
    col = n.ramp(rw, [(0.0, L([1.0, 0.96, 0.70])), (0.20, L([0.99, 0.88, 0.40])), (0.215, L([0.98, 0.62, 0.10])),
                      (0.52, L([0.92, 0.46, 0.06])), (0.535, L([0.88, 0.24, 0.06])), (0.92, L([0.56, 0.10, 0.04])),
                      (0.935, L([0.40, 0.26, 0.14])), (1.0, L([0.30, 0.20, 0.12]))])
    flow = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, step(n, rw, 0.92)), step(n, rw, 0.53))
    swirl = n.math("MULTIPLY", n.noise(9, 5), flow)                                   # 地函裡淡淡的對流紋
    n.color(n.mix(n.math("MULTIPLY", swirl, 0.35), col, L([0.98, 0.52, 0.14])))
    n.bump(n.math("MULTIPLY", n.noise(40, 3), 0.15), 0.15)
    return bm, o.m, n.m, "地球模型", "planet earth model"


# ---------- 角瓜（火參果）（2026-12-04 15:00 加：橢圓果、橘黃外皮上長滿一顆顆小尖角；切面外圈一層薄薄的淡黃果皮，裡面整片透亮的翠綠果凍，包著一排排扁平的白色種子） ----------
def make_kiwano():
    A, B, C = 0.34, 0.34, 0.50
    ZC = C

    def kw(u, y, z):
        th = math.atan2(y, u)
        ph = math.acos(max(-1.0, min(1.0, z)))
        h = abs(math.cos(7 * th + 2 * ph) * math.cos(9 * ph)) ** 6                # 一顆顆分散的小尖角
        k = 1 + 0.07 * h * math.sin(ph)
        return (A * u * k, B * y * k, ZC + C * z * k)
    bm = mesh_from_sphere(kw, seg=160)
    o = NT("kiwano_skin", 0.3)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 3), 0.7, o.math("MULTIPLY", o.noise(18, 2), 0.3)),
                   [(0.0, L([0.86, 0.42, 0.04])), (0.5, L([0.95, 0.58, 0.08])), (1.0, L([0.98, 0.76, 0.22]))]))
    o.bump(o.math("MULTIPLY", o.noise(25, 3), 0.3), 0.2)
    n = NT("kiwano_in", 0.15)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.03, rn)
    cell = n.voronoi(9)
    seed = n.math("MULTIPLY", n.math("LESS_THAN", cell, 0.14), n.math("LESS_THAN", rw, 0.80))
    jelly = n.ramp(n.math("MULTIPLY_ADD", cell, 1.2, n.math("MULTIPLY", n.noise(15, 2), 0.3)),
                   [(0.0, L([0.30, 0.62, 0.10])), (0.5, L([0.42, 0.74, 0.16])), (1.0, L([0.58, 0.82, 0.28]))])
    jelly = n.mix(seed, jelly, L([0.94, 0.94, 0.84]))
    rind = n.ramp(n.math("SUBTRACT", rw, 0.86), [(0.0, L([0.86, 0.90, 0.56])), (0.10, L([0.96, 0.84, 0.44])), (0.14, L([0.92, 0.52, 0.08]))])
    n.color(n.mix(step(n, rw, 0.86), jelly, rind))
    n.link(n.math("MULTIPLY_ADD", step(n, rw, 0.86), 0.35, 0.10), n.p.inputs["Roughness"])   # 果凍亮亮的
    sss(n.m, 0.35, (0.06, 0.10, 0.03))
    n.bump(n.math("MULTIPLY", n.math("ADD", seed, n.math("MULTIPLY", cell, 0.4)), n.math("LESS_THAN", rw, 0.86)), 0.3)
    return bm, o.m, n.m, "角瓜", "kiwano melon"


# ---------- 山竹（2026-12-04 21:00 加：扁圓果、深紫紅亮皮、頂上綠色蒂；切面外圈一層厚厚的紫紅果皮（外深內亮），中間 6 瓣雪白果肉繞著中心排成一朵花，瓣與瓣之間有淡乳色的膜） ----------
def make_mangosteen():
    A, C = 0.44, 0.38
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, A * y, ZC + C * z), seg=160)
    o = NT("mangosteen_skin", 0.3)
    nz = o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), C)
    skin = o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 3), 0.7, o.math("MULTIPLY", o.noise(20, 2), 0.3)),
                  [(0.0, L([0.16, 0.03, 0.10])), (0.6, L([0.30, 0.06, 0.18])), (1.0, L([0.42, 0.10, 0.24]))])
    oang = o.math("ARCTAN2", o.y, o.x)
    leaf = o.math("MULTIPLY_ADD", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", oang, 2.0))), 0.10, 0.80)
    cap = step(o, o.math("MULTIPLY_ADD", o.noise(12, 2), 0.03, nz), leaf)          # 頂上 4 片綠萼
    o.color(o.mix(cap, skin, o.ramp(o.noise(15, 3), [(0.0, L([0.20, 0.32, 0.10])), (1.0, L([0.34, 0.46, 0.16]))])))
    o.link(o.math("MULTIPLY_ADD", cap, 0.45, 0.22), o.p.inputs["Roughness"])
    o.bump(o.math("MULTIPLY", o.noise(40, 3), 0.4), 0.2)
    n = NT("mangosteen_in", 0.4)
    rn = ell_rn(n, A, A, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.02, rn)
    ang = n.math("ARCTAN2", n.y, n.x)
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 3.0)))          # 6 瓣
    memb = n.math("MAXIMUM", n.math("LESS_THAN", seg, 0.06), n.math("LESS_THAN", rw, 0.07))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(18, 3), 0.6, n.math("MULTIPLY", rw, 0.4)),
                   [(0.0, L([0.99, 0.98, 0.95])), (1.0, L([0.94, 0.92, 0.88]))])
    flesh = n.mix(memb, flesh, L([0.96, 0.88, 0.76]))
    rind = n.ramp(n.math("SUBTRACT", rw, 0.62),
                  [(0.0, L([0.86, 0.36, 0.52])), (0.12, L([0.66, 0.14, 0.34])), (0.30, L([0.40, 0.06, 0.20])), (0.38, L([0.18, 0.03, 0.10]))])
    inner = step(n, rw, 0.62)
    n.color(n.mix(inner, flesh, rind))
    n.link(n.math("MULTIPLY_ADD", inner, 0.25, 0.30), n.p.inputs["Roughness"])
    sss(n.m, 0.25, (0.08, 0.06, 0.06))
    n.bump(n.math("MULTIPLY", n.noise(30, 3), n.math("SUBTRACT", 1.0, inner)), 0.25)
    return bm, o.m, n.m, "山竹", "mangosteen"


# ---------- 棒球（2026-12-04 21:00 加：白色皮面＋一條馬鞍形紅色縫線；切面由外往內：白皮 → 薄薄一層白棉線 → 厚厚一圈灰白毛線纏繞層（細細的線紋） → 紅色橡膠層 → 黑色橡膠層 → 正中間褐色斑點軟木核） ----------
def make_baseball():
    R = 0.37
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("baseball_out", 0.55)
    nz = o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), R)
    th = o.math("ARCTAN2", o.y, o.x)
    f = o.math("ABSOLUTE", o.math("SUBTRACT", nz, o.math("MULTIPLY", o.math("COSINE", o.math("MULTIPLY", th, 2.0)), 0.55)))
    band = o.math("MULTIPLY", o.math("LESS_THAN", f, 0.07), o.math("GREATER_THAN", f, 0.025))
    dash = step(o, o.math("SINE", o.math("MULTIPLY_ADD", th, 70.0, o.math("MULTIPLY", f, 40.0))), 0.1)
    stitch = o.math("MULTIPLY", band, dash)
    leather = o.ramp(o.noise(10, 3), [(0.0, L([0.90, 0.88, 0.82])), (1.0, L([0.97, 0.96, 0.92]))])
    o.color(o.mix(stitch, leather, L([0.78, 0.08, 0.08])))
    o.bump(o.math("ADD", o.math("MULTIPLY", stitch, 1.0), o.math("MULTIPLY", o.noise(90, 3), 0.15)), 0.35)
    n = NT("baseball_in", 0.7)
    rn = ell_rn(n, R, R, R, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(8, 2), 0.01, rn)
    fib = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(3, 5), 22.0, n.math("MULTIPLY", rn, 30.0)))   # 毛線一圈圈的細紋
    yarn = n.ramp(n.math("MULTIPLY_ADD", fib, 0.7, n.math("MULTIPLY", n.noise(25, 2), 0.3)),
                  [(0.0, L([0.62, 0.60, 0.56])), (0.5, L([0.80, 0.78, 0.74])), (1.0, L([0.92, 0.90, 0.86]))])
    cork = n.ramp(n.voronoi(60), [(0.0, L([0.30, 0.18, 0.08])), (0.4, L([0.56, 0.38, 0.20])), (1.0, L([0.70, 0.52, 0.30]))])
    col = n.mix(step(n, rw, 0.20), cork, L([0.06, 0.06, 0.06]))                     # 黑橡膠
    col = n.mix(step(n, rw, 0.26), col, L([0.72, 0.10, 0.08]))                      # 紅橡膠
    col = n.mix(step(n, rw, 0.31), col, yarn)
    col = n.mix(step(n, rw, 0.93), col, L([0.98, 0.97, 0.94]))                      # 白棉線
    col = n.mix(step(n, rw, 0.975), col, L([0.92, 0.90, 0.84]))                     # 皮
    n.color(col)
    rubber = n.math("MULTIPLY", step(n, rw, 0.20), n.math("LESS_THAN", rw, 0.31))
    n.link(n.math("MULTIPLY_ADD", rubber, -0.4, 0.75), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.math("ADD", fib, n.math("MULTIPLY", n.math("LESS_THAN", rw, 0.20), n.voronoi(60))), n.math("SUBTRACT", 1.0, rubber)), 0.3)
    return bm, o.m, n.m, "棒球", "baseball"


# ---------- 鏡面淋面慕斯（2026-12-05 09:00 加：扁平底的圓頂法式甜點，外面一層亮到會反光的粉紅鏡面淋面＋幾點金箔；切面由下往上：可可海綿底 → 一層脆片 → 粉色莓果慕斯，正中間包著一顆芒果果凍內餡（外圈一層白色鮮奶油），最外面一層薄薄的粉紅淋面） ----------
def make_mousse_dome():
    A, CT, CB = 0.46, 0.48, 0.06
    ZC = CB

    def md(u, y, z):
        return (A * u, A * y, ZC + (CT if z >= 0 else CB) * z)
    bm = mesh_from_sphere(md, seg=160)
    o = NT("mousse_glaze", 0.06)
    glaze = o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 3), 0.4, o.math("DIVIDE", o.z, ZC + CT)),
                   [(0.0, L([0.66, 0.08, 0.22])), (0.6, L([0.86, 0.22, 0.38])), (1.0, L([0.96, 0.42, 0.54]))])
    gold = o.math("LESS_THAN", o.voronoi(14), 0.05)
    base = o.math("LESS_THAN", o.z, 0.035)
    col = o.mix(gold, glaze, L([0.95, 0.72, 0.28]))
    o.color(o.mix(base, col, L([0.22, 0.11, 0.06])))
    o.link(o.math("MULTIPLY_ADD", base, 0.6, o.math("MULTIPLY_ADD", gold, 0.15, 0.05)), o.p.inputs["Roughness"])
    o.link(o.math("MULTIPLY", gold, 1.0), o.p.inputs["Metallic"])
    o.bump(o.math("MULTIPLY", o.noise(6, 2), 0.1), 0.05)
    n = NT("mousse_in", 0.6)
    rn = ell_rn(n, A, A, CT, ZC)
    hz = n.math("MULTIPLY_ADD", n.noise(20, 3), 0.006, n.z)
    di = n.math("MULTIPLY_ADD", n.noise(12, 2), 0.01, n.vec("DISTANCE", n.co, (0, 0, 0.27)))
    mousse = n.ramp(n.math("MULTIPLY_ADD", n.noise(30, 3), 0.3, n.math("MULTIPLY", rn, 0.4)),
                    [(0.0, L([0.97, 0.74, 0.78])), (1.0, L([0.93, 0.62, 0.68]))])
    jelly = n.ramp(n.math("DIVIDE", di, 0.13), [(0.0, L([1.0, 0.70, 0.12])), (1.0, L([0.98, 0.56, 0.08]))])
    sponge = n.ramp(n.math("LESS_THAN", n.voronoi(70), 0.15), [(0.0, L([0.30, 0.16, 0.08])), (1.0, L([0.16, 0.08, 0.04]))])
    crisp = n.ramp(n.noise(80, 3), [(0.0, L([0.50, 0.30, 0.12])), (1.0, L([0.78, 0.56, 0.28]))])
    col = n.mix(n.math("LESS_THAN", di, 0.17), mousse, L([0.99, 0.97, 0.93]))        # 白鮮奶油圈
    col = n.mix(n.math("LESS_THAN", di, 0.13), col, jelly)                            # 芒果果凍
    col = n.mix(n.math("LESS_THAN", hz, 0.13), col, crisp)
    col = n.mix(n.math("LESS_THAN", hz, 0.10), col, sponge)
    glz = n.math("MULTIPLY", step(n, rn, 0.96), step(n, hz, 0.10))
    col = n.mix(glz, col, L([0.82, 0.18, 0.34]))
    n.color(col)
    jel = n.math("LESS_THAN", di, 0.13)
    n.link(n.math("MULTIPLY_ADD", n.math("MAXIMUM", jel, glz), -0.5, 0.65), n.p.inputs["Roughness"])
    sss(n.m, 0.2, (0.08, 0.06, 0.05))
    n.bump(n.math("MULTIPLY", n.math("ADD", n.math("MULTIPLY", n.math("LESS_THAN", hz, 0.13), n.noise(80, 3)),
                                     n.math("MULTIPLY", n.noise(40, 2), 0.2)), n.math("SUBTRACT", 1.0, jel)), 0.25)
    return bm, o.m, n.m, "鏡面慕斯", "mirror glaze mousse"


# ---------- 西瓜碧璽（2026-12-05 09:00 加：拋光成長條鵝卵石的電氣石，橫躺、截面略帶三角形；外面是透亮的深綠色，帶順著長軸的細紋；切面像西瓜：中心粉紅（越中心越深）→ 一圈白色過渡帶 → 由淺到深的綠色外圈，邊緣有三角形的生長環紋和細小冰裂） ----------
def make_tourmaline():
    A, B, C = 0.62, 0.34, 0.33
    ZC = C

    def tm(u, y, z):
        k = 1 + 0.07 * math.cos(3 * math.atan2(z, y))                              # 三角形截面
        return (A * u, B * y * k, ZC + C * z * k)
    bm = mesh_from_sphere(tm, seg=160)
    o = NT("tourmaline_out", 0.10)
    streak = o.noise(6, 4)
    o.color(o.ramp(o.math("MULTIPLY_ADD", streak, 0.8, o.math("MULTIPLY", o.noise(22, 2), 0.2)),
                   [(0.0, L([0.03, 0.18, 0.08])), (0.5, L([0.06, 0.30, 0.12])), (1.0, L([0.16, 0.44, 0.20]))]))
    for k in ("Coat Weight", "Clearcoat"):                                         # 拋光亮面
        if k in o.p.inputs:
            o.p.inputs[k].default_value = 0.8
            break
    o.bump(o.math("MULTIPLY", o.noise(30, 3), 0.2), 0.08)
    n = NT("tourmaline_in", 0.15)
    th = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    rn = axis_r(n, "x", ZC, B)
    rt = n.math("DIVIDE", rn, n.math("MULTIPLY_ADD", n.math("COSINE", n.math("MULTIPLY", th, 3.0)), 0.07, 1.0))
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.03, rt)
    zone = n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", rw, 70.0)), 0.5)      # 生長環紋
    pink = n.ramp(rw, [(0.0, L([0.72, 0.06, 0.24])), (0.30, L([0.88, 0.22, 0.42])), (0.44, L([0.96, 0.58, 0.66]))])
    green = n.ramp(n.math("MULTIPLY_ADD", zone, 0.05, rw),
                   [(0.50, L([0.70, 0.88, 0.62])), (0.70, L([0.22, 0.62, 0.30])), (0.95, L([0.04, 0.28, 0.10]))])
    col = n.mix(step(n, rw, 0.44), pink, L([0.96, 0.95, 0.88]))                     # 白色過渡帶
    col = n.mix(step(n, rw, 0.50), col, green)
    crack = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(7), 0.025), 0.6)
    n.color(n.mix(crack, col, L([0.98, 0.98, 0.96])))
    sss(n.m, 0.3, (0.06, 0.08, 0.06))
    n.bump(n.math("ADD", n.math("MULTIPLY", zone, 0.08), crack), 0.15)
    return bm, o.m, n.m, "西瓜碧璽", "watermelon tourmaline"


# ---------- 紅肉李（2026-12-05 15:00 加：深紫紅外皮帶一層霧白果粉、一側有淺淺的縫合線凹痕；切面由外到內：薄紫皮 → 靠皮一圈血紅 → 往內漸變成琥珀黃果肉，帶放射狀的細纖維 → 中間一顆扁橢圓的木質果核，核外一圈較深的纖維帶） ----------
def make_plum():
    A, B, C = 0.36, 0.34, 0.37
    ZC = C

    def pl(u, y, z):
        k = 1 - 0.035 * math.exp(-(y / 0.18) ** 2) * max(u, 0.0)                  # 縫合線凹痕
        return (A * u * k, B * y, ZC + C * z)
    bm = mesh_from_sphere(pl, seg=160)
    o = NT("plum_skin", 0.45)
    skin = o.ramp(o.noise(5, 4), [(0.0, L([0.20, 0.03, 0.10])), (0.5, L([0.36, 0.06, 0.16])), (1.0, L([0.55, 0.10, 0.18]))])
    bloom = o.math("MULTIPLY", o.math("GREATER_THAN", o.noise(18, 3), 0.55), 0.55)    # 霧白果粉
    o.color(o.mix(bloom, skin, L([0.56, 0.50, 0.62])))
    o.link(o.math("MULTIPLY_ADD", bloom, 0.35, 0.3), o.p.inputs["Roughness"])
    o.bump(o.math("MULTIPLY", o.noise(60, 2), 0.2), 0.08)
    n = NT("plum_in", 0.35)
    rn = n.math("MULTIPLY_ADD", n.noise(9, 2), 0.02, ell_rn(n, A, B, C, ZC))
    rs = n.math("MULTIPLY_ADD", n.noise(14, 3), 0.04, ell_rn(n, 0.10, 0.075, 0.15, ZC))
    fiber = n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", n.math("ARCTAN2", n.y, n.x), 90.0)), 0.5)
    flesh = n.ramp(n.math("MULTIPLY_ADD", fiber, 0.02, rn),
                   [(0.0, L([0.96, 0.74, 0.22])), (0.55, L([0.96, 0.58, 0.16])), (0.82, L([0.86, 0.22, 0.14])), (0.95, L([0.62, 0.05, 0.10]))])
    stone = n.ramp(n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(6, 4), 6.0, n.math("MULTIPLY", rs, 8.0))),
                   [(0.0, L([0.42, 0.26, 0.14])), (0.5, L([0.60, 0.42, 0.24])), (1.0, L([0.48, 0.30, 0.16]))])
    col = n.mix(n.math("LESS_THAN", rs, 1.35), flesh, L([0.80, 0.46, 0.12]))         # 核外纖維帶
    col = n.mix(n.math("LESS_THAN", rs, 1.0), col, stone)
    col = n.mix(step(n, rn, 0.975), col, L([0.24, 0.03, 0.10]))                     # 皮
    n.color(col)
    st = n.math("LESS_THAN", rs, 1.0)
    n.link(n.math("MULTIPLY_ADD", st, 0.45, 0.3), n.p.inputs["Roughness"])
    sss(n.m, 0.25, (0.08, 0.05, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", fiber, 0.05), n.math("MULTIPLY", st, n.noise(40, 3))), 0.25)
    return bm, o.m, n.m, "紅肉李", "plum"


# ---------- 保齡球（2026-12-05 15:00 加：亮面樹脂外殼，紫色＋青綠色大理石紋，三個黑色指孔；切面：外圈一層同色樹脂殼 → 灰白帶黑點的填充層 → 正中間一顆亮橘色「燈泡形」配重塊（上面圓球＋下面圓柱），外面描一圈黑邊） ----------
def make_bowling_ball():
    R = 0.40
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("bowling_out", 0.08)
    swirl = o.math("FRACT", o.math("MULTIPLY_ADD", o.noise(2.5, 6), 4.0, o.math("MULTIPLY", o.z, 1.5)))
    shell = o.ramp(swirl, [(0.0, L([0.32, 0.10, 0.56])), (0.35, L([0.14, 0.62, 0.66])), (0.55, L([0.92, 0.90, 0.96])),
                           (0.7, L([0.45, 0.16, 0.70])), (1.0, L([0.32, 0.10, 0.56]))])
    holes = 0.0
    for hx, hy in ((0.0, 0.10), (-0.07, -0.07), (0.07, -0.07)):                   # 頂端三個指孔（只是顏色）
        d = o.vec("DISTANCE", o.co, (hx, hy, ZC + R))
        h = o.math("LESS_THAN", d, 0.045)
        holes = h if isinstance(holes, float) else o.math("MAXIMUM", holes, h)
    o.color(o.mix(holes, shell, L([0.03, 0.03, 0.04])))
    for k in ("Coat Weight", "Clearcoat"):
        if k in o.p.inputs:
            o.p.inputs[k].default_value = 1.0
            break
    o.bump(o.math("MULTIPLY", holes, -1.0), 0.3)
    n = NT("bowling_in", 0.45)
    rn = n.math("DIVIDE", n.vec("DISTANCE", n.co, (0, 0, ZC)), R)
    bulb = n.math("DIVIDE", n.vec("DISTANCE", n.co, (0, 0, ZC + 0.07)), 0.15)      # 配重塊上半：圓球
    rc = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), 0.075)
    zin = n.math("MULTIPLY", n.math("GREATER_THAN", n.z, ZC - 0.22), n.math("LESS_THAN", n.z, ZC + 0.07))
    cyl = n.math("MAXIMUM", rc, n.math("SUBTRACT", 2.0, n.math("MULTIPLY", zin, 2.0)))  # 圓柱裡面 <1
    core = n.math("MINIMUM", bulb, cyl)
    filler = n.ramp(n.math("LESS_THAN", n.voronoi(90), 0.06), [(0.0, L([0.80, 0.80, 0.78])), (1.0, L([0.20, 0.20, 0.22]))])
    swirl = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(2.5, 6), 4.0, n.math("MULTIPLY", n.z, 1.5)))
    shell = n.ramp(swirl, [(0.0, L([0.32, 0.10, 0.56])), (0.35, L([0.14, 0.62, 0.66])), (0.55, L([0.92, 0.90, 0.96])),
                           (0.7, L([0.45, 0.16, 0.70])), (1.0, L([0.32, 0.10, 0.56]))])
    blk = n.ramp(n.noise(20, 3), [(0.0, L([1.0, 0.42, 0.06])), (1.0, L([1.0, 0.56, 0.12]))])
    col = n.mix(n.math("LESS_THAN", core, 1.08), filler, L([0.05, 0.05, 0.06]))      # 黑邊
    col = n.mix(n.math("LESS_THAN", core, 1.0), col, blk)
    col = n.mix(step(n, rn, 0.90), col, shell)
    n.color(col)
    gl = n.math("MAXIMUM", step(n, rn, 0.90), n.math("LESS_THAN", core, 1.0))
    n.link(n.math("MULTIPLY_ADD", gl, -0.3, 0.55), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.noise(70, 2), n.math("SUBTRACT", 1.0, gl)), 0.15)
    return bm, o.m, n.m, "保齡球", "bowling ball"

# ---------- 甜椒（2026-12-05 21:00 加：亮面紅色外皮、四瓣起伏、上寬下窄；切面：一圈厚厚的紅色果肉壁（靠外皮深紅、往內稍淺帶細纖維）→ 裡面淡奶油色的空腔區 → 正中間白色胎座，周圍一圈扁圓的淡黃種子） ----------
def make_bell_pepper():
    A, B, C = 0.36, 0.36, 0.40
    ZC = C

    def bp(u, y, z):
        k = 1 + 0.08 * math.cos(4 * math.atan2(y, u))                              # 四瓣
        t = 1 - 0.12 * max(-z, 0.0)                                               # 下半收窄
        return (A * u * k * t, B * y * k * t, ZC + C * z)
    bm = mesh_from_sphere(bp, seg=160)
    o = NT("pepper_skin", 0.15)
    o.color(o.ramp(o.noise(4, 3), [(0.0, L([0.55, 0.03, 0.02])), (0.6, L([0.78, 0.06, 0.03])), (1.0, L([0.88, 0.12, 0.05]))]))
    for k in ("Coat Weight", "Clearcoat"):
        if k in o.p.inputs:
            o.p.inputs[k].default_value = 0.6
            break
    o.bump(o.math("MULTIPLY", o.noise(25, 2), 0.15), 0.06)
    n = NT("pepper_in", 0.4)
    th = n.math("ARCTAN2", n.y, n.x)
    k = n.math("MULTIPLY_ADD", n.math("COSINE", n.math("MULTIPLY", th, 4.0)), 0.08, 1.0)
    rn = n.math("DIVIDE", n.math("MULTIPLY_ADD", n.noise(8, 2), 0.02, ell_rn(n, A, B, C, ZC)), k)
    fiber = n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", rn, 160.0)), 0.5)
    wall = n.ramp(n.math("MULTIPLY_ADD", fiber, 0.01, rn),
                  [(0.78, L([0.95, 0.30, 0.18])), (0.90, L([0.86, 0.10, 0.05])), (1.0, L([0.62, 0.03, 0.02]))])
    cav = n.ramp(n.noise(6, 3), [(0.0, L([0.92, 0.86, 0.70])), (1.0, L([0.98, 0.94, 0.82]))])
    rc = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC + 0.08)), (1, 1, 0.6))), 0.11)
    seeds = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(45), 0.22),
                   n.math("MULTIPLY", n.math("GREATER_THAN", rc, 0.9), n.math("LESS_THAN", rc, 1.7)))
    col = n.mix(n.math("LESS_THAN", rc, 1.0), cav, L([0.99, 0.98, 0.92]))            # 白色胎座
    col = n.mix(seeds, col, L([0.94, 0.84, 0.52]))                                  # 種子
    col = n.mix(step(n, rn, 0.80), col, wall)                                       # 果肉壁
    col = n.mix(step(n, rn, 0.985), col, L([0.50, 0.02, 0.02]))                     # 皮
    n.color(col)
    sss(n.m, 0.2, (0.08, 0.04, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", fiber, 0.04), n.math("MULTIPLY", seeds, 0.5)), 0.2)
    return bm, o.m, n.m, "甜椒", "bell pepper"


# ---------- 珍珠（2026-12-05 21:00 加：大顆圓珍珠，外層帶粉紅／淡藍暈彩的亮面；切面：由外往內一圈圈很細的珍珠層（象牙白、淡粉、淡金、淡藍交錯），越往內顏色越暖，正中間一小顆不規則的深褐色核） ----------
def make_pearl():
    R = 0.34
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("pearl_out", 0.12)
    o.color(o.ramp(o.noise(3, 4), [(0.0, L([0.92, 0.84, 0.86])), (0.45, L([0.97, 0.95, 0.92])),
                                   (0.7, L([0.86, 0.90, 0.96])), (1.0, L([0.96, 0.90, 0.84]))]))
    for k in ("Coat Weight", "Clearcoat"):
        if k in o.p.inputs:
            o.p.inputs[k].default_value = 1.0
            break
    o.bump(o.math("MULTIPLY", o.noise(40, 2), 0.1), 0.04)
    n = NT("pearl_in", 0.3)
    rn = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.015, n.math("DIVIDE", n.vec("DISTANCE", n.co, (0, 0, ZC)), R))
    band = n.math("FRACT", n.math("MULTIPLY", rn, 22.0))                            # 珍珠層
    layer = n.ramp(band, [(0.0, L([0.97, 0.94, 0.88])), (0.3, L([0.95, 0.84, 0.84])), (0.55, L([0.96, 0.90, 0.74])),
                          (0.8, L([0.86, 0.90, 0.95])), (1.0, L([0.97, 0.94, 0.88]))])
    warm = n.ramp(rn, [(0.0, L([0.82, 0.68, 0.48])), (0.6, L([0.95, 0.90, 0.84])), (1.0, L([1.0, 1.0, 1.0]))])
    col = n.mix(n.math("MULTIPLY_ADD", rn, 0.0, 0.4), layer, warm)                   # 往內偏暖
    core = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(9, 4), 0.06, rn), 0.14)  # 不規則的核
    col = n.mix(core, col, L([0.30, 0.18, 0.10]))
    col = n.mix(step(n, rn, 0.985), col, L([0.96, 0.92, 0.90]))
    n.color(col)
    for k in ("Coat Weight", "Clearcoat"):
        if k in n.p.inputs:
            n.p.inputs[k].default_value = 0.5
            break
    n.bump(n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", rn, 138.0)), 0.3), 0.08)
    return bm, o.m, n.m, "珍珠", "pearl"


# ---------- 蘋果（2026-12-06 09:00 加：亮面紅皮帶黃綠色漸層和細斑點、上方凹窩；切面：奶白色果肉（靠皮一圈淡黃）、中間淡綠色果核區，五角星形的種子腔，每個角有一顆深褐色種子） ----------
def make_apple():
    A, B, C = 0.38, 0.38, 0.35
    ZC = C

    def ap(u, y, z):
        r = math.sqrt(u * u + y * y)
        k = 1 - 0.18 * math.exp(-(r / 0.25) ** 2) * max(z, 0.0) ** 2              # 頂端凹窩
        return (A * u, B * y, ZC + C * z * k)
    bm = mesh_from_sphere(ap, seg=160)
    o = NT("apple_skin", 0.25)
    grad = o.ramp(o.math("MULTIPLY_ADD", o.noise(2, 3), 0.6, o.math("MULTIPLY", o.x, 1.2)),
                  [(0.0, L([0.55, 0.04, 0.05])), (0.55, L([0.78, 0.10, 0.07])), (0.85, L([0.86, 0.40, 0.10])), (1.0, L([0.80, 0.72, 0.22]))])
    dots = o.math("LESS_THAN", o.voronoi(70), 0.05)
    o.color(o.mix(dots, grad, L([0.92, 0.80, 0.50])))
    for k in ("Coat Weight", "Clearcoat"):
        if k in o.p.inputs:
            o.p.inputs[k].default_value = 0.5
            break
    o.bump(o.math("MULTIPLY", o.noise(30, 2), 0.1), 0.05)
    n = NT("apple_in", 0.5)
    rn = n.math("MULTIPLY_ADD", n.noise(7, 2), 0.015, ell_rn(n, A, B, C, ZC))
    th = n.math("ARCTAN2", n.y, n.x)
    star = n.math("MULTIPLY_ADD", n.math("COSINE", n.math("MULTIPLY", th, 5.0)), 0.35, 1.0)   # 五角星
    rc = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (1, 1, 0.8))), 0.075)
    cav = n.math("LESS_THAN", n.math("DIVIDE", rc, star), 1.0)
    core = n.math("LESS_THAN", rc, 2.1)
    seed = n.math("MULTIPLY", cav, n.math("GREATER_THAN", n.math("DIVIDE", rc, star), 0.55))
    seed = n.math("MULTIPLY", seed, n.math("GREATER_THAN", n.math("COSINE", n.math("MULTIPLY", th, 5.0)), 0.6))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(12, 3), 0.05, rn),
                   [(0.0, L([0.96, 0.94, 0.82])), (0.8, L([0.97, 0.93, 0.76])), (1.0, L([0.95, 0.86, 0.55]))])
    col = n.mix(core, flesh, L([0.88, 0.92, 0.74]))                                # 淡綠果核區
    col = n.mix(cav, col, L([0.84, 0.80, 0.66]))                                   # 種子腔
    col = n.mix(seed, col, L([0.24, 0.12, 0.05]))                                  # 種子
    col = n.mix(step(n, rn, 0.985), col, L([0.60, 0.05, 0.05]))                    # 皮
    n.color(col)
    sss(n.m, 0.2, (0.08, 0.07, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", n.noise(50, 2), 0.2), n.math("MULTIPLY", seed, 0.6)), 0.15)
    return bm, o.m, n.m, "蘋果", "apple"


# ---------- 水果蛋糕（2026-12-06 09:00 加：圓頂形，外面深褐色烤過的表皮、頂上一層白色糖霜；切面：淺褐色蛋糕體，裡面散著大塊糖漬水果（紅櫻桃、綠櫻桃、橘皮、金黃鳳梨）和深色葡萄乾、淡色堅果，靠外一圈深色烤皮） ----------
def make_fruitcake():
    A, B, C = 0.40, 0.40, 0.32
    ZC = C

    def fc(u, y, z):
        return (A * u, B * y, ZC + C * (z if z > 0 else 0.85 * z))
    bm = mesh_from_sphere(fc, seg=160)
    o = NT("fruitcake_out", 0.55)
    crust = o.ramp(o.noise(8, 4), [(0.0, L([0.22, 0.10, 0.04])), (1.0, L([0.42, 0.22, 0.08]))])
    icing = o.math("GREATER_THAN", o.math("MULTIPLY_ADD", o.noise(5, 3), 0.06, o.z), ZC + 0.18)
    o.color(o.mix(icing, crust, L([0.97, 0.96, 0.93])))
    o.link(o.math("MULTIPLY_ADD", icing, -0.3, 0.6), o.p.inputs["Roughness"])
    o.bump(o.math("MULTIPLY", o.noise(25, 4), 0.4), 0.15)
    n = NT("fruitcake_in", 0.6)
    rn = n.math("MULTIPLY_ADD", n.noise(6, 2), 0.02, ell_rn(n, A, B, C, ZC))
    crumb = n.ramp(n.noise(40, 5), [(0.0, L([0.62, 0.40, 0.18])), (1.0, L([0.78, 0.54, 0.26]))])
    pick = n.noise(3.5, 1)
    chunk = n.math("LESS_THAN", n.voronoi(9), 0.32)
    fruit = n.ramp(pick, [(0.0, L([0.80, 0.05, 0.08])), (0.38, L([0.80, 0.05, 0.08])), (0.40, L([0.20, 0.55, 0.12])),
                          (0.50, L([0.20, 0.55, 0.12])), (0.52, L([0.95, 0.52, 0.08])), (0.60, L([0.95, 0.52, 0.08])),
                          (0.62, L([0.98, 0.80, 0.22])), (1.0, L([0.98, 0.80, 0.22]))])
    raisin = n.math("LESS_THAN", n.voronoi(28), 0.12)
    nut = n.math("LESS_THAN", n.voronoi(17), 0.10)
    col = n.mix(chunk, crumb, fruit)
    col = n.mix(raisin, col, L([0.14, 0.05, 0.04]))
    col = n.mix(nut, col, L([0.90, 0.80, 0.60]))
    col = n.mix(step(n, rn, 0.95), col, L([0.30, 0.14, 0.05]))                    # 烤皮
    top = n.math("GREATER_THAN", n.z, ZC + 0.18)
    col = n.mix(n.math("MULTIPLY", top, step(n, rn, 0.95)), col, L([0.97, 0.96, 0.93]))  # 糖霜
    n.color(col)
    gl = n.math("MAXIMUM", chunk, raisin)
    n.link(n.math("MULTIPLY_ADD", gl, -0.35, 0.7), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.noise(45, 4), n.math("SUBTRACT", 1.0, gl)), 0.3)
    return bm, o.m, n.m, "水果蛋糕", "fruitcake"


# ---------- 螢石（2026-12-06 15:00 加：拋光、稍微有稜角的圓石；切面是一條條平行但微微起伏的帶狀色層：深紫、薰衣草紫、近乎透明的淡色、薄荷綠、海綠交錯，帶的邊緣有很細的白線，整體帶一點透光） ----------
def make_fluorite():
    A, B, C = 0.42, 0.38, 0.36
    ZC = C

    def fl(u, y, z):
        k = 1 + 0.05 * math.cos(3 * math.atan2(y, u if abs(u) > 1e-6 else 1e-6)) * (1 - z * z)   # 一點點稜角
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(fl, seg=160)

    def bands(t):
        w = t.math("MULTIPLY_ADD", t.noise(2.5, 3), 0.10, t.math("ADD", t.math("MULTIPLY", t.x, 0.8), t.math("MULTIPLY", t.z, 0.6)))
        h = t.math("FRACT", t.math("MULTIPLY", w, 4.5))
        col = t.ramp(h, [(0.0, L([0.22, 0.06, 0.38])), (0.18, L([0.48, 0.30, 0.70])), (0.34, L([0.86, 0.84, 0.92])),
                         (0.50, L([0.40, 0.80, 0.62])), (0.70, L([0.08, 0.46, 0.40])), (0.86, L([0.36, 0.16, 0.56])),
                         (1.0, L([0.22, 0.06, 0.38]))])
        line = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("MULTIPLY", w, 13.5)), 0.5)), 0.03)
        return t.mix(t.math("MULTIPLY", line, 0.7), col, L([0.95, 0.95, 0.98])), h
    o = NT("fluorite_out", 0.08)
    c, h = bands(o)
    o.color(c)
    o.bump(o.math("MULTIPLY", o.noise(50, 2), 0.08), 0.08)
    n = NT("fluorite_in", 0.12)
    c, h = bands(n)
    n.color(c)
    sss(n.m, 0.3, (0.10, 0.08, 0.12))
    n.bump(n.math("MULTIPLY", h, 0.08), 0.08)
    return bm, o.m, n.m, "螢石", "fluorite"


# ---------- 石板街巧克力 rocky road（2026-12-06 15:00 加：圓頂形的深色巧克力塊，表面有凹凸、露出一點棉花糖和堅果；切面：深棕巧克力裡塞滿白色和粉紅色的方形棉花糖塊、淺褐色杏仁／花生切片、紅色櫻桃果乾小點、碎餅乾） ----------
def make_rocky_road():
    A, B, C = 0.42, 0.40, 0.30
    ZC = C

    def rr(u, y, z):
        return (A * u, B * y, ZC + C * (z if z > 0 else 0.8 * z))
    bm = mesh_from_sphere(rr, seg=160)
    o = NT("rocky_road_out", 0.35)
    choc = o.ramp(o.noise(10, 3), [(0.0, L([0.10, 0.05, 0.03])), (1.0, L([0.22, 0.11, 0.06]))])
    peek = o.math("LESS_THAN", o.voronoi(6), 0.10)
    o.color(o.mix(peek, choc, L([0.95, 0.90, 0.86])))
    o.bump(o.math("MULTIPLY", o.noise(12, 4), 0.6), 0.25)
    n = NT("rocky_road_in", 0.4)
    rn = n.math("MULTIPLY_ADD", n.noise(6, 2), 0.02, ell_rn(n, A, B, C, ZC))
    chocn = n.ramp(n.noise(30, 4), [(0.0, L([0.12, 0.06, 0.03])), (1.0, L([0.24, 0.12, 0.06]))])
    mallow = n.math("LESS_THAN", n.voronoi(7), 0.30)
    pink = n.math("GREATER_THAN", n.noise(4, 1), 0.55)
    mcol = n.mix(pink, L([0.97, 0.95, 0.92]), L([0.98, 0.72, 0.78]))
    nut = n.math("LESS_THAN", n.voronoi(16), 0.14)
    cherry = n.math("LESS_THAN", n.voronoi(30), 0.08)
    biscuit = n.math("LESS_THAN", n.voronoi(11), 0.12)
    col = n.mix(mallow, chocn, mcol)
    col = n.mix(biscuit, col, L([0.80, 0.60, 0.32]))
    col = n.mix(nut, col, L([0.86, 0.70, 0.46]))
    col = n.mix(cherry, col, L([0.65, 0.04, 0.08]))
    col = n.mix(step(n, rn, 0.97), col, L([0.10, 0.05, 0.03]))                    # 外層巧克力殼
    n.color(col)
    gl = n.math("MAXIMUM", mallow, cherry)
    n.link(n.math("MULTIPLY_ADD", gl, 0.3, 0.35), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.noise(40, 3), 0.3), 0.15)
    return bm, o.m, n.m, "石板街巧克力", "rocky_road"


# ---------- 青金石 lapis lazuli（2026-12-06 21:00 加：拋光的深藍圓石；切面是濃郁的群青藍，有不規則的白色方解石紋路，和散落的金色黃鐵礦小亮點） ----------
def make_lapis():
    A, B, C = 0.41, 0.37, 0.34
    ZC = C

    def lp(u, y, z):
        k = 1 + 0.04 * math.sin(2 * math.atan2(y, u if abs(u) > 1e-6 else 1e-6) + 1.3 * z)
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(lp, seg=160)

    def stone(t, rough):
        blue = t.ramp(t.noise(5, 4), [(0.0, L([0.03, 0.06, 0.30])), (0.5, L([0.06, 0.12, 0.55])), (1.0, L([0.10, 0.20, 0.70]))])
        vein = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", t.noise(3, 5), 0.5)), 0.025)
        col = t.mix(t.math("MULTIPLY", vein, 0.85), blue, L([0.86, 0.88, 0.92]))
        gold = t.math("LESS_THAN", t.voronoi(40), 0.06)
        col = t.mix(gold, col, L([0.85, 0.65, 0.22]))
        t.color(col)
        t.link(t.math("MULTIPLY_ADD", gold, -rough * 0.8, rough), t.p.inputs["Roughness"])
        return gold
    o = NT("lapis_out", 0.10)
    stone(o, 0.10)
    o.bump(o.math("MULTIPLY", o.noise(60, 2), 0.06), 0.06)
    n = NT("lapis_in", 0.25)
    gold = stone(n, 0.25)
    n.link(n.math("MULTIPLY_ADD", gold, 0.9, 0.0), n.p.inputs["Metallic"])
    n.bump(n.math("MULTIPLY", n.noise(45, 3), 0.15), 0.10)
    return bm, o.m, n.m, "青金石", "lapis"


# ---------- 斑馬蛋糕 zebra cake（2026-12-06 21:00 加：圓頂形的金黃色烤蛋糕；切面是香草和可可麵糊一圈一圈交替的同心波浪環，環的邊緣有一點起伏，最外層是薄薄的烤皮） ----------
def make_zebra_cake():
    A, B, C = 0.43, 0.43, 0.30
    ZC = C

    def zc(u, y, z):
        return (A * u, B * y, ZC + C * (z if z > 0 else 0.75 * z))
    bm = mesh_from_sphere(zc, seg=160)
    o = NT("zebra_cake_out", 0.6)
    o.color(o.ramp(o.noise(8, 3), [(0.0, L([0.45, 0.25, 0.10])), (1.0, L([0.68, 0.42, 0.18]))]))
    o.bump(o.math("MULTIPLY", o.noise(25, 4), 0.5), 0.2)
    n = NT("zebra_cake_in", 0.7)
    rn = ell_rn(n, A, B, C, ZC)
    w = n.math("MULTIPLY_ADD", n.noise(3, 2), 0.06, rn)
    band = n.math("GREATER_THAN", n.math("FRACT", n.math("MULTIPLY", w, 7.0)), 0.5)
    crumb = n.noise(60, 3)
    van = n.ramp(crumb, [(0.0, L([0.88, 0.74, 0.46])), (1.0, L([0.96, 0.86, 0.60]))])
    coc = n.ramp(crumb, [(0.0, L([0.20, 0.10, 0.05])), (1.0, L([0.34, 0.18, 0.09]))])
    col = n.mix(band, van, coc)
    col = n.mix(step(n, rn, 0.96), col, L([0.50, 0.30, 0.12]))                     # 烤皮
    n.color(col)
    n.bump(n.math("MULTIPLY", n.voronoi(50), 0.5), 0.2)
    return bm, o.m, n.m, "斑馬蛋糕", "zebra_cake"


# ---------- 菱錳礦 rhodochrosite（2026-12-07 09:00 加：拋光的玫瑰粉色圓石；切面是粉紅、深玫瑰紅和奶白色一圈一圈的同心波浪環帶（像樹輪但是粉色），環帶邊緣有細細的白線，有一點透光） ----------
def make_rhodochrosite():
    A, B, C = 0.40, 0.38, 0.35
    ZC = C

    def rh(u, y, z):
        k = 1 + 0.05 * math.sin(3 * math.atan2(y, u if abs(u) > 1e-6 else 1e-6) + 0.9 * z)
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(rh, seg=160)

    def bands(t):
        rn = ell_rn(t, A, B, C, ZC)
        w = t.math("MULTIPLY_ADD", t.noise(2.5, 4), 0.10, rn)
        h = t.math("FRACT", t.math("MULTIPLY", w, 6.0))
        col = t.ramp(h, [(0.0, L([0.62, 0.12, 0.24])), (0.25, L([0.86, 0.40, 0.50])), (0.45, L([0.96, 0.84, 0.84])),
                         (0.60, L([0.90, 0.52, 0.60])), (0.82, L([0.70, 0.20, 0.32])), (1.0, L([0.62, 0.12, 0.24]))])
        line = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("MULTIPLY", w, 18.0)), 0.5)), 0.03)
        return t.mix(t.math("MULTIPLY", line, 0.6), col, L([0.97, 0.93, 0.92])), h
    o = NT("rhodochrosite_out", 0.08)
    c, h = bands(o)
    o.color(c)
    o.bump(o.math("MULTIPLY", o.noise(55, 2), 0.06), 0.06)
    n = NT("rhodochrosite_in", 0.15)
    c, h = bands(n)
    n.color(c)
    sss(n.m, 0.25, (0.10, 0.06, 0.07))
    n.bump(n.math("MULTIPLY", h, 0.06), 0.06)
    return bm, o.m, n.m, "菱錳礦", "rhodochrosite"


# ---------- 榴槤 durian（2026-12-07 09:00 加：橄欖綠的橢圓果實，外殼滿是錐狀尖刺（用凹凸做，網格保持封閉）；切面：厚厚一圈米白色海綿狀果殼內層 → 5 個放射狀的室，每室是金黃色奶油狀果肉，中間夾一顆深褐色大種子，室與室之間是白色隔膜） ----------
def make_durian():
    A, B, C = 0.42, 0.40, 0.44
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z), seg=160)
    o = NT("durian_skin", 0.55)
    spk = o.voronoi(9)
    o.color(o.ramp(o.math("MULTIPLY_ADD", spk, 0.7, o.math("MULTIPLY", o.noise(6, 3), 0.3)),
                   [(0.0, L([0.40, 0.34, 0.10])), (0.5, L([0.28, 0.30, 0.08])), (1.0, L([0.16, 0.20, 0.05]))]))
    o.bump(o.math("SUBTRACT", 1.0, spk), 0.9)
    n = NT("durian_in", 0.5)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.03, rn)
    ang = n.math("ARCTAN2", n.y, n.x)
    sw = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 2.5)))                # 5 室
    # 每室中心的距離：用 sin 的峰值附近 + 半徑在 0.45 附近
    cell = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, sw), 1.0)
    seed = n.math("LESS_THAN", n.math("ADD", n.math("MULTIPLY", cell, 2.2),
                                      n.math("ABSOLUTE", n.math("SUBTRACT", rw, 0.42))), 0.16)
    pulp = n.math("LESS_THAN", n.math("ADD", n.math("MULTIPLY", cell, 0.9),
                                      n.math("ABSOLUTE", n.math("SUBTRACT", rw, 0.42))), 0.30)
    husk = n.ramp(n.noise(40, 3), [(0.0, L([0.88, 0.85, 0.70])), (1.0, L([0.96, 0.94, 0.82]))])
    flesh = n.ramp(n.noise(14, 3), [(0.0, L([0.92, 0.70, 0.16])), (1.0, L([0.99, 0.84, 0.34]))])
    col = n.mix(pulp, husk, flesh)
    col = n.mix(seed, col, n.ramp(n.noise(30, 2), [(0.0, L([0.26, 0.13, 0.06])), (1.0, L([0.42, 0.24, 0.10]))]))
    col = n.mix(step(n, rw, 0.93), col, L([0.30, 0.32, 0.08]))                       # 外皮一圈綠
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", pulp, -0.25, 0.55), n.p.inputs["Roughness"])
    sss(n.m, 0.2, (0.08, 0.07, 0.04))
    n.bump(n.math("MULTIPLY", n.noise(35, 3), n.math("SUBTRACT", 1.0, pulp)), 0.25)
    return bm, o.m, n.m, "榴槤", "durian"


# ---------- 松果 pine cone（2026-12-07 15:00 加：蛋形的棕色松果，外表是一片片螺旋排列的鱗片（用凹凸做，網格保持封閉）；切面：中間淺色木質芯 → 外圈放射又帶螺旋的鱗片，每片是深褐邊、焦糖色內部，鱗片之間有細細的暗縫） ----------
def make_pine_cone():
    A, B, C = 0.34, 0.34, 0.46
    ZC = C

    def pc(u, y, z):
        k = 1 - 0.18 * max(z, 0.0) ** 2                                   # 上端稍微收尖
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(pc, seg=160)

    def scales(t, rn, ang):
        sp = t.math("FRACT", t.math("ADD", t.math("MULTIPLY", ang, 13 / (2 * math.pi)), t.math("MULTIPLY", rn, 3.0)))
        sp2 = t.math("FRACT", t.math("SUBTRACT", t.math("MULTIPLY", ang, 8 / (2 * math.pi)), t.math("MULTIPLY", rn, 2.0)))
        e1 = t.math("ABSOLUTE", t.math("SUBTRACT", sp, 0.5))
        e2 = t.math("ABSOLUTE", t.math("SUBTRACT", sp2, 0.5))
        return t.math("MAXIMUM", e1, e2)                                  # 0 = 鱗片中央，0.5 = 縫
    o = NT("pine_cone_out", 0.7)
    ang_o = o.math("ARCTAN2", o.y, o.x)
    so = scales(o, o.math("MULTIPLY", o.z, 2.0), ang_o)
    o.color(o.ramp(so, [(0.0, L([0.55, 0.33, 0.14])), (0.35, L([0.38, 0.21, 0.08])), (0.5, L([0.12, 0.06, 0.02]))]))
    o.bump(o.math("SUBTRACT", 0.5, so), 0.8)
    n = NT("pine_cone_in", 0.65)
    rn = ell_rn(n, A, B, C, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    s = scales(n, rn, ang)
    core = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(6, 2), 0.04, rn), 0.28)
    grain = n.noise(50, 4)
    scale_col = n.ramp(n.math("MULTIPLY_ADD", grain, 0.2, s),
                       [(0.0, L([0.78, 0.52, 0.26])), (0.32, L([0.62, 0.38, 0.16])), (0.44, L([0.32, 0.17, 0.06])), (0.5, L([0.08, 0.04, 0.01]))])
    wood = n.ramp(grain, [(0.0, L([0.86, 0.72, 0.50])), (1.0, L([0.94, 0.84, 0.64]))])
    col = n.mix(core, scale_col, wood)
    col = n.mix(step(n, rn, 0.96), col, L([0.30, 0.17, 0.06]))
    n.color(col)
    n.bump(n.math("ADD", n.math("MULTIPLY", s, 0.6), n.math("MULTIPLY", grain, 0.2)), 0.3)
    return bm, o.m, n.m, "松果", "pine_cone"


# ---------- 藍紋乳酪 blue cheese（2026-12-07 15:00 加：矮圓柱形、灰白粗糙天然外皮的乳酪輪；切面是奶油白的乳酪，佈滿不規則分岔的藍綠色黴紋和小孔洞，靠外皮有一圈淡黃色） ----------
def make_blue_cheese():
    A, B, C = 0.44, 0.44, 0.26
    ZC = C
    def wheel(u, y, z):                                                   # 圓形乳酪輪：水平是圓、上下面平
        r = math.hypot(u, y)
        k = (r ** 0.35) / r if r > 1e-6 else 0.0
        return (A * u * k, B * y * k, ZC + C * math.copysign(abs(z) ** 0.35, z))
    bm = mesh_from_sphere(wheel, seg=160)
    o = NT("blue_cheese_rind", 0.85)
    o.color(o.ramp(o.noise(12, 5), [(0.0, L([0.62, 0.58, 0.50])), (0.6, L([0.78, 0.75, 0.66])), (1.0, L([0.86, 0.83, 0.74]))]))
    o.bump(o.noise(40, 5), 0.3)
    n = NT("blue_cheese_in", 0.6)
    rn = ell_rn(n, A, B, C, ZC)
    vein = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(4, 6), 0.5)), 0.045)
    spots = n.math("LESS_THAN", n.voronoi(22), 0.10)
    mold = n.math("MAXIMUM", vein, n.math("MULTIPLY", spots, n.math("GREATER_THAN", n.noise(3, 2), 0.45)))
    holes = n.math("LESS_THAN", n.voronoi(14), 0.05)
    cream = n.ramp(n.noise(30, 3), [(0.0, L([0.93, 0.89, 0.76])), (1.0, L([0.98, 0.95, 0.86]))])
    blue = n.ramp(n.noise(60, 3), [(0.0, L([0.12, 0.22, 0.24])), (1.0, L([0.26, 0.40, 0.40]))])
    col = n.mix(mold, cream, blue)
    col = n.mix(holes, col, L([0.70, 0.66, 0.55]))
    col = n.mix(step(n, rn, 0.90), col, L([0.94, 0.86, 0.62]))                      # 靠外皮的淡黃一圈
    col = n.mix(step(n, rn, 0.97), col, L([0.70, 0.66, 0.56]))                      # 外皮
    n.color(col)
    n.bump(n.math("ADD", n.math("MULTIPLY", holes, -0.8), n.math("MULTIPLY", n.noise(45, 4), 0.3)), 0.3)
    return bm, o.m, n.m, "藍紋乳酪", "blue_cheese"


# ---------- 威靈頓牛排（橫放的長橢圓；切面：金黃酥皮 → 薄可麗餅 → 深褐蘑菇泥 → 帕瑪火腿 → 粉紅五分熟牛肉，中心最嫩） ----------
def make_beef_wellington():
    A, B, C = 0.58, 0.34, 0.28
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z))
    o = NT("wellington_pastry", 0.45)
    lattice = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SUBTRACT", o.math("FRACT", o.math("MULTIPLY", o.math("ADD", o.x, o.y), 9.0)), 0.5)), 0.08)
    lattice2 = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SUBTRACT", o.math("FRACT", o.math("MULTIPLY", o.math("SUBTRACT", o.x, o.y), 9.0)), 0.5)), 0.08)
    grid = o.math("MAXIMUM", lattice, lattice2)
    base = o.ramp(o.noise(10, 4), [(0.0, L([0.62, 0.34, 0.10])), (0.6, L([0.80, 0.52, 0.18])), (1.0, L([0.90, 0.66, 0.30]))])
    o.color(o.mix(grid, base, L([0.48, 0.24, 0.06])))
    o.bump(o.math("ADD", o.math("MULTIPLY", grid, -0.6), o.math("MULTIPLY", o.noise(60, 3), 0.3)), 0.4)
    n = NT("wellington_in", 0.5)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.025, rn)
    beef = n.ramp(n.math("DIVIDE", rw, 0.66), [(0.0, L([0.82, 0.30, 0.34])), (0.65, L([0.74, 0.28, 0.30])), (0.92, L([0.58, 0.30, 0.26])), (1.0, L([0.46, 0.26, 0.20]))])
    fiber = n.math("MULTIPLY", n.noise(70, 3), 0.12)
    beef = n.mix(fiber, beef, L([0.62, 0.22, 0.24]))
    ham = n.ramp(n.noise(40, 2), [(0.0, L([0.70, 0.30, 0.30])), (1.0, L([0.82, 0.44, 0.40]))])
    duxelles = n.ramp(n.noise(80, 4), [(0.0, L([0.16, 0.10, 0.06])), (1.0, L([0.30, 0.20, 0.12]))])
    crepe = L([0.90, 0.80, 0.56])
    pastry = n.ramp(n.math("FRACT", n.math("MULTIPLY", rw, 90.0)), [(0.0, L([0.96, 0.84, 0.58])), (0.5, L([0.86, 0.66, 0.34])), (1.0, L([0.96, 0.84, 0.58]))])
    col = n.mix(step(n, rw, 0.66), beef, ham)
    col = n.mix(step(n, rw, 0.71), col, duxelles)
    col = n.mix(step(n, rw, 0.80), col, crepe)
    col = n.mix(step(n, rw, 0.83), col, pastry)
    n.color(col)
    sss(n.m, 0.15)
    n.bump(n.math("ADD", n.math("MULTIPLY", step(n, rw, 0.71), n.noise(80, 3)), n.math("MULTIPLY", n.noise(70, 3), 0.3)), 0.25)
    return bm, o.m, n.m, "威靈頓牛排", "beef Wellington"


# ---------- 雪花黑曜石（圓球；切面是漆黑玻璃底＋一朵朵放射狀的灰白雪花斑，邊緣帶細針） ----------
def make_snowflake_obsidian():
    R = 0.42
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z))
    o = NT("obsidian_out", 0.12)
    o.color(o.ramp(o.noise(6, 3), [(0.0, L([0.02, 0.02, 0.025])), (1.0, L([0.06, 0.06, 0.07]))]))
    o.bump(o.noise(30, 2), 0.05)
    n = NT("obsidian_in", 0.08)
    cell = n.voronoi(7)
    core = n.math("LESS_THAN", cell, 0.07)
    petal = n.math("MULTIPLY", n.math("LESS_THAN", cell, 0.16), n.math("GREATER_THAN", n.noise(55, 6), 0.52))
    flake = n.math("MAXIMUM", core, petal)
    flake = n.math("MULTIPLY", flake, n.math("GREATER_THAN", n.noise(2.5, 2), 0.38))
    black = n.ramp(n.noise(8, 3), [(0.0, L([0.01, 0.01, 0.012])), (1.0, L([0.05, 0.05, 0.06]))])
    snow = n.ramp(n.noise(40, 3), [(0.0, L([0.62, 0.62, 0.60])), (1.0, L([0.86, 0.86, 0.84]))])
    n.color(n.mix(flake, black, snow))
    n.bump(n.math("MULTIPLY", flake, 0.5), 0.15)
    return bm, o.m, n.m, "雪花黑曜石", "snowflake obsidian"


# ---------- 粉晶（圓球；外面霧面淡粉，切面是半透明粉紅玻璃底＋乳白雲霧和細白裂紋，中心顏色最深） ----------
def make_rose_quartz():
    R = 0.42
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z))
    o = NT("rose_quartz_out", 0.55)
    o.color(o.ramp(o.noise(8, 4), [(0.0, L([0.86, 0.62, 0.66])), (1.0, L([0.95, 0.78, 0.80]))]))
    o.bump(o.noise(35, 4), 0.2)
    n = NT("rose_quartz_in", 0.1)
    rn = ell_rn(n, R, R, R, ZC)
    base = n.ramp(rn, [(0.0, L([0.88, 0.46, 0.56])), (0.7, L([0.93, 0.62, 0.68])), (1.0, L([0.97, 0.80, 0.82]))])
    cloud = n.math("GREATER_THAN", n.noise(4, 5), 0.56)
    milky = n.ramp(n.noise(20, 3), [(0.0, L([0.96, 0.86, 0.88])), (1.0, L([0.99, 0.94, 0.95]))])
    col = n.mix(n.math("MULTIPLY", cloud, 0.7), base, milky)
    crack = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(3, 8), 0.5)), 0.012)
    col = n.mix(crack, col, L([1.0, 0.97, 0.97]))
    n.color(col)
    sss(n.m, 0.35, (0.10, 0.05, 0.06))
    n.bump(n.math("MULTIPLY", crack, 0.4), 0.1)
    return bm, o.m, n.m, "粉晶", "rose quartz"


# ---------- 胡桃派（扁圓派：底部酥皮＋外圈派皮邊，中間焦糖內餡，上層一片片胡桃；切面看得到三層） ----------
def make_pecan_pie():
    A, B, C = 0.46, 0.46, 0.15
    ZC = C
    def wheel(u, y, z):
        r = math.hypot(u, y)
        k = (r ** 0.3) / r if r > 1e-6 else 0.0
        return (A * u * k, B * y * k, ZC + C * math.copysign(abs(z) ** 0.3, z))
    bm = mesh_from_sphere(wheel, seg=160)
    o = NT("pecan_pie_top", 0.4)
    pecan = o.math("LESS_THAN", o.voronoi(9), 0.32)
    nut = o.ramp(o.noise(50, 4), [(0.0, L([0.26, 0.12, 0.05])), (1.0, L([0.44, 0.22, 0.09]))])
    glaze = L([0.50, 0.26, 0.08])
    o.color(o.mix(pecan, glaze, nut))
    o.bump(o.math("ADD", o.math("MULTIPLY", pecan, 0.6), o.math("MULTIPLY", o.noise(60, 4), 0.4)), 0.4)
    n = NT("pecan_pie_in", 0.45)
    hr = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1 / A, 1 / B, 0.0)))     # 水平半徑：中心 0、邊 1
    zn = n.math("DIVIDE", n.z, 2 * C)                                      # 高度：底 0、頂 1
    zw = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.04, zn)
    crust = n.ramp(n.noise(30, 3), [(0.0, L([0.80, 0.58, 0.30])), (1.0, L([0.92, 0.74, 0.44]))])
    filling = n.ramp(n.math("ADD", zn, n.math("MULTIPLY", n.noise(25, 3), 0.2)), [(0.0, L([0.62, 0.36, 0.10])), (1.0, L([0.46, 0.24, 0.06]))])
    pec = n.ramp(n.noise(45, 5), [(0.0, L([0.30, 0.15, 0.06])), (0.5, L([0.62, 0.42, 0.22])), (1.0, L([0.36, 0.19, 0.08]))])
    col = n.mix(step(n, zw, 0.72), filling, pec)                           # 上層胡桃
    col = n.mix(n.math("LESS_THAN", zw, 0.16), col, crust)                 # 底部酥皮
    col = n.mix(step(n, hr, 0.88), col, crust)                             # 外圈派皮邊
    n.color(col)
    n.bump(n.math("ADD", n.math("MULTIPLY", step(n, zw, 0.72), n.noise(45, 5)), n.math("MULTIPLY", n.noise(30, 3), 0.2)), 0.25)
    return bm, o.m, n.m, "胡桃派", "pecan pie"

# ---------- 血橙（圓球；外皮橙紅帶紫暈，切面是 12 瓣，果肉從橙色到深酒紅一塊塊斑駁，白色瓣膜放射） ----------
def make_blood_orange():
    R = 0.48
    ZC = R * 0.95
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * 0.95 * z))
    o = NT("blood_orange_peel", 0.42)
    o.color(o.ramp(o.noise(5, 4), [(0.0, L([0.92, 0.36, 0.06])), (0.6, L([0.82, 0.24, 0.08])), (1.0, L([0.55, 0.12, 0.12]))]))
    o.bump(o.math("ADD", o.voronoi(75), o.math("MULTIPLY", o.noise(30), 0.3)), 0.25)
    n = NT("blood_orange_in", 0.3)
    rn = ell_rn(n, R, R, R * 0.95, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 6.0)))      # 12 瓣
    memb = n.math("MAXIMUM", n.math("LESS_THAN", seg, 0.05), n.math("LESS_THAN", rn, 0.09))
    blot = n.math("MULTIPLY_ADD", n.noise(3.5, 4), 0.8, n.math("MULTIPLY", n.voronoi(26), 0.35))
    juice = n.ramp(blot, [(0.0, L([0.96, 0.46, 0.08])), (0.45, L([0.86, 0.22, 0.10])), (0.7, L([0.55, 0.05, 0.10])), (1.0, L([0.36, 0.02, 0.08]))])
    flesh = n.mix(memb, juice, L([0.98, 0.86, 0.74]))
    pith = step(n, rn, 0.87)
    peel = step(n, rn, 0.95)
    n.color(n.mix(peel, n.mix(pith, flesh, L([0.99, 0.90, 0.78])), L([0.86, 0.30, 0.08])))
    sss(n.m, 0.2, (0.08, 0.03, 0.03))
    n.bump(n.voronoi(26), 0.3)
    return bm, o.m, n.m, "血橙", "blood orange"


# ---------- 琥珀（略扁的圓石；外面霧面蜂蜜色，切面是透亮的金黃到焦糖色流紋，裡面封著小氣泡和一片深色蕨葉） ----------
def make_amber():
    A, B, C = 0.46, 0.40, 0.34
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z))
    o = NT("amber_out", 0.6)
    o.color(o.ramp(o.noise(6, 4), [(0.0, L([0.78, 0.42, 0.06])), (1.0, L([0.92, 0.58, 0.14]))]))
    o.bump(o.noise(40, 4), 0.25)
    n = NT("amber_in", 0.05)
    rn = ell_rn(n, A, B, C, ZC)
    flow = n.math("FRACT", n.math("MULTIPLY", n.math("ADD", n.z, n.math("MULTIPLY", n.noise(2.5, 5), 0.35)), 7.0))
    base = n.ramp(flow, [(0.0, L([0.98, 0.66, 0.10])), (0.5, L([0.86, 0.42, 0.04])), (1.0, L([0.98, 0.66, 0.10]))])
    base = n.mix(n.math("MULTIPLY", rn, 0.6), base, L([0.62, 0.26, 0.03]))
    bubble = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(22), 0.045), n.math("GREATER_THAN", n.noise(4, 2), 0.5))
    col = n.mix(bubble, base, L([1.0, 0.90, 0.62]))
    q = n.vec("SUBTRACT", n.co, (0.0, 0.0, ZC))
    stem = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.y, n.math("MULTIPLY", n.x, 0.4))), 0.008)
    lv = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", n.math("ADD", n.x, n.math("MULTIPLY", n.y, 0.4)), 60.0)))
    leafband = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.y, n.math("MULTIPLY", n.x, 0.4))), 0.06)
    frond = n.math("MULTIPLY", leafband, n.math("LESS_THAN", lv, 0.35))
    fern = n.math("MULTIPLY", n.math("MAXIMUM", stem, frond), n.math("LESS_THAN", n.vec("LENGTH", q), 0.22))
    col = n.mix(fern, col, L([0.18, 0.08, 0.02]))
    n.color(col)
    sss(n.m, 0.4, (0.10, 0.06, 0.02))
    n.bump(n.math("ADD", n.math("MULTIPLY", bubble, 0.4), n.math("MULTIPLY", fern, 0.3)), 0.1)
    return bm, o.m, n.m, "琥珀", "amber"

# ---------- 花生醬杯（扁圓杯形；外面巧克力殼帶杯緣細褶，切面是外圈深巧克力殼包著淺棕花生醬，中間有花生碎粒） ----------
def make_peanut_butter_cup():
    A, B, C = 0.44, 0.44, 0.17
    ZC = C
    def cup(u, y, z):
        r = math.hypot(u, y)
        k = (r ** 0.35) / r if r > 1e-6 else 0.0
        t = 0.86 + 0.14 * (z + 1) / 2                                         # 底部略窄、上面略寬
        return (A * u * k * t, B * y * k * t, ZC + C * math.copysign(abs(z) ** 0.35, z))
    bm = mesh_from_sphere(cup, seg=160)
    o = NT("pb_cup_shell", 0.35)
    ang = o.math("ARCTAN2", o.y, o.x)
    ridge = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", ang, 18.0)))
    o.color(o.ramp(o.math("ADD", o.math("MULTIPLY", ridge, 0.4), o.math("MULTIPLY", o.noise(30, 3), 0.3)),
                   [(0.0, L([0.12, 0.05, 0.02])), (1.0, L([0.24, 0.11, 0.05]))]))
    o.bump(o.math("ADD", ridge, o.math("MULTIPLY", o.noise(50, 3), 0.2)), 0.35)
    n = NT("pb_cup_in", 0.5)
    rn = ell_rn(n, A, B, C, ZC)
    pb = n.ramp(n.math("ADD", n.math("MULTIPLY", n.noise(18, 4), 0.6), n.math("MULTIPLY", rn, 0.3)),
                [(0.0, L([0.80, 0.56, 0.28])), (1.0, L([0.66, 0.42, 0.18]))])
    nut = n.math("LESS_THAN", n.voronoi(14), 0.10)
    col = n.mix(nut, pb, L([0.88, 0.70, 0.44]))
    shell = step(n, rn, 0.86)
    choc = n.ramp(n.noise(40, 3), [(0.0, L([0.13, 0.05, 0.02])), (1.0, L([0.22, 0.10, 0.04]))])
    n.color(n.mix(shell, col, choc))
    n.bump(n.math("ADD", n.math("MULTIPLY", nut, 0.5), n.math("MULTIPLY", n.noise(18, 4), 0.4)), 0.3)
    return bm, o.m, n.m, "花生醬杯", "peanut butter cup"


# ---------- 翡翠原石（略扁的卵石；外面灰褐風化皮，切面是深淺不一的翠綠＋白色棉絮＋細黑脈，邊緣一圈薄黃皮） ----------
def make_jade():
    A, B, C = 0.47, 0.38, 0.32
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z))
    o = NT("jade_rind", 0.8)
    o.color(o.ramp(o.noise(7, 5), [(0.0, L([0.42, 0.36, 0.28])), (1.0, L([0.60, 0.54, 0.44]))]))
    o.bump(o.noise(45, 5), 0.4)
    n = NT("jade_in", 0.12)
    rn = ell_rn(n, A, B, C, ZC)
    green = n.ramp(n.noise(2.2, 5), [(0.0, L([0.06, 0.38, 0.16])), (0.5, L([0.22, 0.62, 0.32])), (1.0, L([0.55, 0.80, 0.58]))])
    cotton = n.math("GREATER_THAN", n.noise(9, 6), 0.62)
    col = n.mix(n.math("MULTIPLY", cotton, 0.6), green, L([0.88, 0.92, 0.86]))
    vein = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(4, 7), 0.5)), 0.01)
    col = n.mix(vein, col, L([0.05, 0.10, 0.06]))
    skin = step(n, rn, 0.93)
    n.color(n.mix(skin, col, L([0.72, 0.58, 0.30])))
    sss(n.m, 0.35, (0.04, 0.08, 0.05))
    n.bump(n.math("MULTIPLY", vein, 0.4), 0.1)
    return bm, o.m, n.m, "翡翠原石", "raw jade"


# ---------- 玉子燒（長方圓角塊；外面金黃帶焦斑，切面是一層層捲起來的方形螺旋蛋皮，層間有細細的淺褐線） ----------
def make_tamagoyaki():
    A, B, C = 0.58, 0.30, 0.24
    ZC = C
    bm = superellipsoid(A, B, C, e=0.4, zc=ZC)
    o = NT("tamago_out", 0.55)
    o.color(o.ramp(o.noise(6, 4), [(0.0, L([0.96, 0.78, 0.22])), (0.62, L([0.92, 0.68, 0.16])), (1.0, L([0.66, 0.40, 0.10]))]))
    o.bump(o.math("ADD", o.noise(35, 3), o.math("MULTIPLY", o.noise(8, 2), 0.5)), 0.2)
    n = NT("tamago_in", 0.6)
    dy = n.math("DIVIDE", n.math("ABSOLUTE", n.y), B)
    dz = n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, ZC)), C)
    r = n.math("POWER", n.math("ADD", n.math("POWER", dy, 4.0), n.math("POWER", dz, 4.0)), 0.25)   # 方形的「半徑」（先取絕對值，不對負數取 POWER）
    th = n.math("DIVIDE", n.math("ADD", n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y), math.pi), 2 * math.pi)
    spiral = n.math("FRACT", n.math("SUBTRACT", n.math("MULTIPLY", r, 6.0), th))      # 6 層捲
    line = n.math("LESS_THAN", spiral, 0.07)
    egg = n.ramp(n.math("ADD", n.math("MULTIPLY", spiral, 0.5), n.math("MULTIPLY", n.noise(14, 3), 0.5)),
                 [(0.0, L([0.99, 0.86, 0.34])), (1.0, L([0.97, 0.76, 0.22]))])
    col = n.mix(line, egg, L([0.80, 0.56, 0.22]))
    n.color(n.mix(step(n, r, 0.95), col, L([0.86, 0.60, 0.16])))
    sss(n.m, 0.15, (0.06, 0.05, 0.02))
    n.bump(n.math("ADD", n.math("MULTIPLY", line, 0.4), n.math("MULTIPLY", n.noise(60, 2), 0.3)), 0.2)
    return bm, o.m, n.m, "玉子燒", "tamagoyaki"


# ---------- 鉍晶體（方方的金屬塊；外面虹彩氧化膜，切面是一圈圈往內縮的方形階梯「骸晶」，粉金藍綠的虹彩夾著銀灰金屬線） ----------
def make_bismuth():
    A, B, C = 0.42, 0.42, 0.38
    ZC = C
    bm = superellipsoid(A, B, C, e=0.22, zc=ZC)
    o = NT("bismuth_out", 0.25)
    o.p.inputs["Metallic"].default_value = 0.85
    o.color(o.ramp(o.noise(3.5, 5), [(0.0, L([0.85, 0.35, 0.60])), (0.3, L([0.95, 0.72, 0.25])), (0.55, L([0.25, 0.70, 0.55])),
                                      (0.8, L([0.25, 0.40, 0.90])), (1.0, L([0.70, 0.30, 0.80]))]))
    o.bump(o.noise(30, 4), 0.25)
    n = NT("bismuth_in", 0.22)
    n.p.inputs["Metallic"].default_value = 0.8
    ax = n.math("DIVIDE", n.math("ABSOLUTE", n.x), A)
    ay = n.math("DIVIDE", n.math("ABSOLUTE", n.y), B)
    az = n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, ZC)), C)
    cheb = n.math("MAXIMUM", n.math("MAXIMUM", ax, ay), az)                  # 方形距離 → 階梯一圈圈往內
    steps = n.math("FRACT", n.math("MULTIPLY", n.math("ADD", cheb, n.math("MULTIPLY", n.noise(3, 3), 0.04)), 8.0))
    band = n.math("FLOOR", n.math("MULTIPLY", cheb, 8.0))
    hue = n.math("FRACT", n.math("MULTIPLY", band, 0.27))
    irid = n.ramp(hue, [(0.0, L([0.90, 0.40, 0.65])), (0.25, L([0.98, 0.78, 0.30])), (0.5, L([0.30, 0.78, 0.60])),
                        (0.75, L([0.30, 0.48, 0.95])), (1.0, L([0.75, 0.35, 0.85]))])
    silver = L([0.72, 0.72, 0.76])
    col = n.mix(n.math("LESS_THAN", steps, 0.55), irid, silver)
    n.color(col)
    n.bump(n.math("MULTIPLY", steps, 1.0), 0.15)
    return bm, o.m, n.m, "鉍晶體", "bismuth crystal"


# ---------- 木星模型（2026-12-09 15:00 加：外面一條條米白／橘褐的雲帶加一個大紅斑；切面是一圈圈的內部構造：雲層 → 深藍灰液態氫 → 銀藍金屬氫 → 中心橘褐岩核） ----------
def make_jupiter():
    R = 0.46
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("jupiter_out", 0.45)
    lat = o.math("MULTIPLY_ADD", o.noise(5, 4), 0.05, o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), R))
    bands = o.math("FRACT", o.math("MULTIPLY", lat, 4.5))
    col = o.ramp(bands, [(0.0, L([0.95, 0.90, 0.80])), (0.3, L([0.86, 0.66, 0.44])), (0.5, L([0.70, 0.44, 0.26])),
                         (0.7, L([0.90, 0.78, 0.62])), (1.0, L([0.95, 0.90, 0.80]))])
    spot_d = o.vec("LENGTH", o.vec("MULTIPLY", o.vec("SUBTRACT", o.co, (R * 0.86, 0.0, ZC - R * 0.40)), (1.0, 0.55, 1.0)))
    spot = o.math("LESS_THAN", spot_d, 0.09)
    o.color(o.mix(spot, col, L([0.78, 0.30, 0.16])))
    o.bump(o.math("MULTIPLY", o.noise(25, 4), 0.3), 0.15)
    n = NT("jupiter_in", 0.4)
    rn = ell_rn(n, R, R, R, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.012, rn)
    col = n.ramp(rw, [(0.0, L([0.62, 0.30, 0.10])), (0.20, L([0.80, 0.46, 0.18])), (0.215, L([0.70, 0.78, 0.88])),
                      (0.48, L([0.46, 0.56, 0.72])), (0.495, L([0.20, 0.26, 0.42])), (0.90, L([0.32, 0.40, 0.56])),
                      (0.915, L([0.90, 0.76, 0.56])), (1.0, L([0.84, 0.62, 0.40]))])
    core = n.math("SUBTRACT", 1.0, step(n, rw, 0.21))
    grain = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(30), 0.12), core)          # 岩核裡的顆粒
    n.color(n.mix(n.math("MULTIPLY", grain, 0.6), col, L([0.42, 0.20, 0.08])))
    n.bump(n.math("ADD", n.math("MULTIPLY", grain, 0.4), n.math("MULTIPLY", n.noise(40, 3), 0.1)), 0.15)
    return bm, o.m, n.m, "木星模型", "jupiter model"


# ---------- 黑芝麻湯圓（2026-12-09 15:00 加：白白亮亮的糯米圓球；切面是一圈厚厚的半透明白色糯米皮，包著油亮的黑芝麻餡，餡裡有細細的芝麻顆粒） ----------
def make_tangyuan():
    A, B, C = 0.42, 0.42, 0.37
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z), seg=128)
    o = NT("tangyuan_out", 0.22)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.95, 0.94, 0.91])), (1.0, L([0.99, 0.98, 0.96]))]))
    sss(o.m, 0.35, (0.10, 0.10, 0.09))
    o.bump(o.noise(20, 2), 0.05)
    n = NT("tangyuan_in", 0.3)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, rn)
    skin = step(n, rw, 0.66)
    mochi = n.ramp(n.math("ADD", n.math("MULTIPLY", rn, 0.6), n.math("MULTIPLY", n.noise(12, 2), 0.3)),
                   [(0.0, L([0.90, 0.88, 0.85])), (1.0, L([0.98, 0.97, 0.95]))])
    seed = n.math("LESS_THAN", n.voronoi(70), 0.16)
    paste = n.ramp(n.noise(16, 4), [(0.0, L([0.04, 0.035, 0.03])), (1.0, L([0.12, 0.10, 0.09]))])
    paste = n.mix(n.math("MULTIPLY", seed, 0.7), paste, L([0.26, 0.22, 0.18]))
    edge = n.math("MULTIPLY", step(n, rw, 0.63), n.math("SUBTRACT", 1.0, skin))         # 餡和皮交界一圈淡灰
    paste = n.mix(edge, paste, L([0.40, 0.38, 0.36]))
    n.color(n.mix(skin, paste, mochi))
    n.link(n.math("MULTIPLY_ADD", skin, 0.25, 0.12), n.p.inputs["Roughness"])          # 餡油亮、皮霧一點
    sss(n.m, 0.2, (0.08, 0.08, 0.07))
    n.bump(n.math("MULTIPLY", seed, n.math("SUBTRACT", 1.0, skin)), 0.12)
    return bm, o.m, n.m, "黑芝麻湯圓", "black sesame rice ball"


# ---------- 皮蛋（century egg：琥珀色半透明蛋白＋墨綠／灰黃分層蛋黃） ----------
def make_century_egg():
    A, B, ASYM = 0.62, 0.44, 0.10
    xs = np.linspace(-A, A, 400)
    ZC = float(np.max(B * np.sqrt(np.clip(1 - (xs / A) ** 2, 0, 1)) * (1 + ASYM * xs / A)))
    yc, yr = (-0.05, 0.0, ZC), 0.55 * B
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y * (1 + ASYM * u), ZC + B * z * (1 + ASYM * u)))
    o = NT("cegg_out", 0.12)
    o.color(o.ramp(o.noise(6, 4), [(0.0, L([0.22, 0.12, 0.04])), (0.6, L([0.36, 0.20, 0.07])), (1.0, L([0.30, 0.24, 0.10]))]))
    sss(o.m, 0.5, (0.12, 0.07, 0.03))
    o.bump(o.voronoi(18), 0.06)                                           # 表面松花紋
    n = NT("cegg_in", 0.15)
    nz = n.noise(40)
    d = n.math("DIVIDE", n.math("MULTIPLY_ADD", nz, 0.015, n.vec("DISTANCE", n.co, yc)), yr)
    yolk = n.ramp(d, [(0.0, L([0.55, 0.50, 0.22])), (0.30, L([0.48, 0.44, 0.20])), (0.36, L([0.12, 0.16, 0.08])),
                      (0.62, L([0.08, 0.12, 0.07])), (0.70, L([0.28, 0.30, 0.20])), (0.90, L([0.10, 0.14, 0.08])),
                      (0.97, L([0.06, 0.08, 0.05]))])                       # 中心灰黃 → 墨綠 → 一圈淡灰 → 深綠外圈
    white = n.ramp(n.math("MULTIPLY_ADD", n.noise(3, 3), 0.3, n.math("MULTIPLY", d, 0.2)),
                   [(0.0, L([0.30, 0.14, 0.03])), (1.0, L([0.50, 0.28, 0.08]))])   # 琥珀色蛋白
    inyolk = step(n, 1.0, d)
    n.color(n.mix(inyolk, white, yolk))
    n.link(n.math("MULTIPLY_ADD", inyolk, 0.45, 0.08), n.p.inputs["Roughness"])     # 蛋白亮、蛋黃霧
    sss(n.m, 0.4, (0.10, 0.06, 0.02))
    n.bump(n.math("MULTIPLY", inyolk, nz), 0.2)
    return bm, o.m, n.m, "皮蛋", "century egg"


# ---------- 矽化木（petrified wood：年輪變成鏽紅／灰紫／乳白石英，中心有晶洞） ----------
def make_petrified_wood():
    R, LEN = 0.40, 1.15
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=LEN, vertices=160)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, R))
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 1e-4], cuts=8)
    o = NT("pwood_out", 0.7)
    ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, R), o.y)
    ridge = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 3), 6.0, o.math("MULTIPLY", ang, 12.0))))
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(10, 4), 0.5, ridge), [(0.0, L([0.30, 0.24, 0.20])), (1.0, L([0.58, 0.48, 0.40]))]))
    o.bump(ridge, 0.6)
    n = NT("pwood_in", 0.12)                                              # 拋光切面
    r = axis_r(n, "x", R, R)
    rw = n.math("MULTIPLY_ADD", n.noise(2.0, 4), 0.10, r)
    ring = n.math("FRACT", n.math("MULTIPLY", rw, 9.0))
    band = n.ramp(n.math("MULTIPLY_ADD", n.noise(4, 3), 0.35, rw),
                  [(0.0, L([0.62, 0.20, 0.10])), (0.30, L([0.80, 0.42, 0.18])), (0.50, L([0.45, 0.30, 0.38])),
                   (0.72, L([0.70, 0.18, 0.12])), (1.0, L([0.40, 0.30, 0.26]))])   # 鏽紅、橘、灰紫交錯
    stone = n.mix(n.math("MULTIPLY", step(n, ring, 0.82), 0.6), band, L([0.92, 0.88, 0.80]))   # 乳白石英細線
    geode = n.math("LESS_THAN", rw, 0.14)
    crystal = n.ramp(n.voronoi(60), [(0.0, L([0.98, 0.97, 0.95])), (0.5, L([0.80, 0.78, 0.82])), (1.0, L([0.62, 0.58, 0.68]))])
    col = n.mix(geode, stone, crystal)
    col = n.mix(step(n, r, 0.93), col, L([0.34, 0.27, 0.22]))           # 外皮那一圈
    n.color(col)
    n.bump(n.math("MULTIPLY", geode, n.voronoi(60)), 0.3)
    return bm, o.m, n.m, "矽化木", "petrified wood"


# ---------- 紅蘿蔔（carrot：橘色皮層包著淡黃木質芯，芯有放射細紋，越往尖端越細） ----------
def make_carrot():
    A, R = 0.85, 0.22
    ZC = R

    def car(u, y, z):
        k = (1 - 0.2 * abs(u) ** 8) * (1 - 0.30 * (u + 1))                  # 左粗右尖
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(car, seg=160)
    o = NT("carrot_skin", 0.45)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 4), 0.5, o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", o.x, 60.0)))),
                   [(0.0, L([0.78, 0.30, 0.04])), (1.0, L([0.92, 0.42, 0.08]))]))
    o.bump(o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 2), 2.0, o.math("MULTIPLY", o.x, 45.0)))), 0.08), 0.5)  # 一圈圈橫紋
    n = NT("carrot_in", 0.30)
    taper = n.math("MULTIPLY_ADD", n.x, -0.30 / A, 0.70)                    # 該處半徑比例（x=-A → 1.0）
    ra = n.math("DIVIDE", axis_r(n, "x", ZC, R), n.math("MAXIMUM", taper, 0.05))
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    rays = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(3, 2), 1.5, n.math("MULTIPLY", ang, 18.0))))
    core = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, ra), 0.46)
    corecol = n.ramp(n.math("MULTIPLY_ADD", rays, 0.25, ra), [(0.0, L([0.98, 0.80, 0.32])), (0.5, L([0.96, 0.66, 0.18])), (0.75, L([0.95, 0.58, 0.12]))])
    cortex = n.ramp(ra, [(0.45, L([0.97, 0.48, 0.05])), (0.8, L([0.95, 0.40, 0.03])), (1.0, L([0.85, 0.32, 0.03]))])
    ringline = n.math("MULTIPLY", n.math("GREATER_THAN", ra, 0.44), n.math("LESS_THAN", ra, 0.49))   # 芯和皮層交界一圈淡色
    col = n.mix(ringline, n.mix(core, cortex, corecol), L([1.0, 0.86, 0.50]))
    n.color(n.mix(step(n, ra, 0.96), col, L([0.80, 0.30, 0.04])))
    sss(n.m, 0.35, (0.10, 0.05, 0.02))
    n.bump(n.math("MULTIPLY", core, rays), 0.08)
    return bm, o.m, n.m, "紅蘿蔔", "carrot"


# ---------- 拉長石（labradorite：灰黑石頭，拋光切面有一片片藍綠金的閃光） ----------
def make_labradorite():
    A, B, C = 0.58, 0.44, 0.34
    ZC = C

    def lab(u, y, z):
        w = 1 + 0.07 * math.sin(3 * u + 2 * y) + 0.05 * math.sin(5 * z - u)  # 有點不規則的鵝卵石
        return (A * u * w, B * y * w, ZC + C * z * w)
    bm = mesh_from_sphere(lab)
    o = NT("labr_out", 0.75)
    o.color(o.ramp(o.noise(5, 5), [(0.0, L([0.16, 0.17, 0.18])), (0.6, L([0.28, 0.29, 0.30])), (1.0, L([0.38, 0.38, 0.36]))]))
    o.bump(o.noise(14, 5), 0.5)
    n = NT("labr_in", 0.10)
    cell = n.voronoi(5)                                                     # 一片片晶體
    flash = n.ramp(n.math("MULTIPLY_ADD", n.noise(2, 3), 0.8, cell),
                   [(0.0, L([0.05, 0.30, 0.70])), (0.30, L([0.10, 0.55, 0.65])), (0.55, L([0.30, 0.65, 0.35])),
                    (0.75, L([0.80, 0.65, 0.20])), (1.0, L([0.08, 0.20, 0.55]))])   # 藍 → 青 → 綠 → 金
    streak = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(3, 3), 3.0, n.math("MULTIPLY", n.math("ADD", n.x, n.z), 22.0))))
    lit = n.math("MULTIPLY", n.math("GREATER_THAN", n.noise(3, 4), 0.48), n.math("GREATER_THAN", streak, 0.25))
    dark = n.ramp(n.noise(20, 5), [(0.0, L([0.10, 0.11, 0.12])), (1.0, L([0.24, 0.25, 0.26]))])
    n.color(n.mix(lit, dark, flash))
    n.link(n.math("MULTIPLY_ADD", lit, 0.35, 0.10), n.p.inputs["Metallic"])     # 閃光處帶一點金屬光澤
    n.bump(n.math("MULTIPLY", streak, 0.3), 0.05)
    return bm, o.m, n.m, "拉長石", "labradorite"


# ---------- 紅絲絨蛋糕（red velvet：外層白色奶油乳酪霜、頂上紅色碎屑；切面是 3 層深紅海綿夾白色奶油乳酪，紅白對比強） ----------
def make_red_velvet():
    R, H = 0.55, 0.66
    bm = mesh_cylinder(R, H, cuts=10, bevel=0.03)
    o = NT("rvelvet_out", 0.5)
    top = step(o, o.math("DIVIDE", o.z, H), 0.97)
    crumbs = o.math("MULTIPLY", top, o.math("GREATER_THAN", o.voronoi(40), 0.55))     # 頂上撒紅色蛋糕屑
    o.color(o.mix(crumbs, o.ramp(o.noise(25, 3), [(0.0, L([0.95, 0.93, 0.88])), (1.0, L([0.99, 0.98, 0.95]))]),
                  L([0.55, 0.05, 0.08])))
    o.bump(o.math("ADD", o.noise(12, 3), crumbs), 0.25)
    sss(o.m, 0.2)
    n = NT("rvelvet_in", 0.75)
    hz = n.math("MULTIPLY_ADD", n.noise(14), 0.012, n.math("DIVIDE", n.z, H))
    crumb = n.noise(70, 3)
    sponge = n.ramp(crumb, [(0.0, L([0.42, 0.03, 0.06])), (1.0, L([0.62, 0.07, 0.10]))])   # 深紅海綿
    cream = L([0.98, 0.96, 0.90])
    layer = n.ramp(hz, [(0.0, L([1, 1, 1])), (0.04, L([1, 1, 1])), (0.045, L([0, 0, 0])), (0.30, L([0, 0, 0])),
                        (0.305, L([1, 1, 1])), (0.36, L([1, 1, 1])), (0.365, L([0, 0, 0])), (0.62, L([0, 0, 0])),
                        (0.625, L([1, 1, 1])), (0.68, L([1, 1, 1])), (0.685, L([0, 0, 0])), (0.94, L([0, 0, 0])),
                        (0.945, L([1, 1, 1])), (1.0, L([1, 1, 1]))])              # 1＝奶油乳酪、0＝海綿
    r = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    edge = n.math("GREATER_THAN", r, R - 0.04)                              # 外面一圈霜
    n.color(n.mix(n.math("MAXIMUM", layer, edge), sponge, cream))
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, layer), n.voronoi(80)), 0.3)
    return bm, o.m, n.m, "紅絲絨蛋糕", "red velvet cake"


# ---------- 紅寶石黝簾石（ruby in zoisite：深綠石頭；拋光切面是草綠底上一顆顆不規則的桃紅寶石晶體，周圍有黑色角閃石斑點） ----------
def make_ruby_zoisite():
    A, B, C = 0.55, 0.42, 0.33
    ZC = C

    def rz(u, y, z):
        w = 1 + 0.06 * math.sin(4 * u - y) + 0.05 * math.sin(3 * z + 2 * y)
        return (A * u * w, B * y * w, ZC + C * z * w)
    bm = mesh_from_sphere(rz)
    o = NT("rzoi_out", 0.7)
    o.color(o.ramp(o.noise(6, 5), [(0.0, L([0.10, 0.18, 0.08])), (0.6, L([0.20, 0.30, 0.14])), (1.0, L([0.38, 0.18, 0.20]))]))
    o.bump(o.noise(16, 5), 0.5)
    n = NT("rzoi_in", 0.12)
    base = n.ramp(n.noise(8, 5), [(0.0, L([0.18, 0.38, 0.12])), (0.5, L([0.30, 0.50, 0.16])), (1.0, L([0.22, 0.42, 0.20]))])   # 草綠黝簾石
    gem = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(6, 3), 0.25, n.voronoi(4)), 0.32)   # 一顆顆紅寶石
    ruby = n.ramp(n.noise(12, 4), [(0.0, L([0.60, 0.04, 0.18])), (0.6, L([0.85, 0.12, 0.35])), (1.0, L([0.95, 0.40, 0.55]))])
    spots = n.math("GREATER_THAN", n.noise(30, 4), 0.66)                       # 黑色角閃石斑點
    col = n.mix(gem, base, ruby)
    col = n.mix(n.math("MULTIPLY", spots, n.math("SUBTRACT", 1.0, gem)), col, L([0.03, 0.04, 0.03]))
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", gem, -0.06, 0.12), n.p.inputs["Roughness"])     # 寶石更亮
    sss(n.m, 0.15, (0.10, 0.03, 0.04))
    n.bump(n.math("MULTIPLY", gem, 0.3), 0.05)
    return bm, o.m, n.m, "紅寶石黝簾石", "ruby in zoisite"


# ---------- 秋葵（okra：五角稜、尖端變細；切面是綠色五角星外壁，5 個室各有一顆白色圓種子，中心淡綠星形） ----------
def make_okra():
    A, R = 0.85, 0.20
    ZC = R

    def ok(u, y, z):
        k = (1 - 0.15 * abs(u) ** 6) * (1 - 0.35 * (u + 1))                  # 左粗右尖
        p = 1 + 0.10 * math.cos(5 * math.atan2(z, y))                       # 五條稜
        return (A * u, R * y * k * p, ZC + R * z * k * p)
    bm = mesh_from_sphere(ok, seg=160)
    o = NT("okra_skin", 0.55)
    ang_o = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    ridge = o.math("MULTIPLY_ADD", o.math("COSINE", o.math("MULTIPLY", ang_o, 5.0)), 0.5, 0.5)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(6, 4), 0.4, ridge), [(0.0, L([0.12, 0.30, 0.06])), (1.0, L([0.30, 0.52, 0.14]))]))
    o.bump(o.math("ADD", ridge, o.math("MULTIPLY", o.noise(60, 2), 0.3)), 0.4)   # 細絨毛感
    n = NT("okra_in", 0.35)
    taper = n.math("MULTIPLY_ADD", n.x, -0.35 / A, 0.65)                    # 該處半徑比例
    ra = n.math("DIVIDE", axis_r(n, "x", ZC, R), n.math("MAXIMUM", taper, 0.05))
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    c5 = n.math("COSINE", n.math("MULTIPLY", ang, 5.0))
    rp = n.math("DIVIDE", ra, n.math("MULTIPLY_ADD", c5, 0.10, 1.0))      # 依五角形外形正規化的半徑
    dr = n.math("SUBTRACT", rp, 0.55)
    arc = n.math("MULTIPLY", n.math("DIVIDE", n.math("ARCCOSINE", n.math("MULTIPLY", c5, -1.0)), 5.0), 0.55)   # 離室中心的弧長
    dist = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", dr, dr), n.math("MULTIPLY", arc, arc)))
    seed = n.math("LESS_THAN", dist, 0.15)
    seedcol = n.ramp(n.math("DIVIDE", dist, 0.15), [(0.0, L([0.96, 0.95, 0.82])), (0.7, L([0.90, 0.92, 0.72])), (1.0, L([0.62, 0.74, 0.40]))])
    chamber = n.math("LESS_THAN", dist, 0.21)
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(12, 3), 0.15, rp), [(0.0, L([0.86, 0.92, 0.70])), (0.5, L([0.70, 0.84, 0.48])), (1.0, L([0.42, 0.66, 0.24]))])
    col = n.mix(chamber, flesh, L([0.80, 0.90, 0.62]))                      # 室內半透明淡綠
    col = n.mix(seed, col, seedcol)
    col = n.mix(step(n, rp, 0.92), col, L([0.16, 0.38, 0.08]))             # 外皮深綠一圈
    n.color(col)
    sss(n.m, 0.35, (0.05, 0.08, 0.03))
    n.bump(n.math("MULTIPLY", seed, 0.4), 0.08)
    return bm, o.m, n.m, "秋葵", "okra"


# ---------- 海洋碧玉（ocean jasper：灰綠鵝卵石；拋光切面是鼠尾草綠底上一顆顆同心圓球紋，奶油白／粉／橄欖綠一圈圈） ----------
def make_ocean_jasper():
    A, B, C = 0.56, 0.43, 0.32
    ZC = C

    def oj(u, y, z):
        w = 1 + 0.06 * math.sin(3 * u + 3 * z) + 0.05 * math.sin(4 * y - u)
        return (A * u * w, B * y * w, ZC + C * z * w)
    bm = mesh_from_sphere(oj)
    o = NT("ojas_out", 0.75)
    o.color(o.ramp(o.noise(5, 5), [(0.0, L([0.32, 0.36, 0.28])), (0.6, L([0.48, 0.50, 0.40])), (1.0, L([0.60, 0.55, 0.46]))]))
    o.bump(o.noise(15, 5), 0.5)
    n = NT("ojas_in", 0.12)
    d = n.math("MULTIPLY_ADD", n.noise(8, 2), 0.06, n.voronoi(5))          # 離最近球心的距離
    orb = n.math("LESS_THAN", d, 0.30)
    rings = n.math("FRACT", n.math("MULTIPLY", d, 14.0))
    orbcol = n.ramp(rings, [(0.0, L([0.96, 0.92, 0.82])), (0.3, L([0.88, 0.62, 0.60])), (0.55, L([0.45, 0.52, 0.30])),
                            (0.8, L([0.92, 0.88, 0.72])), (1.0, L([0.96, 0.92, 0.82]))])   # 奶油白 → 粉 → 橄欖綠
    core = n.math("LESS_THAN", d, 0.05)
    orbcol = n.mix(core, orbcol, L([0.20, 0.24, 0.16]))                    # 球心一點深色
    base = n.ramp(n.noise(10, 5), [(0.0, L([0.42, 0.52, 0.40])), (0.5, L([0.56, 0.62, 0.48])), (1.0, L([0.70, 0.66, 0.52]))])   # 鼠尾草綠
    n.color(n.mix(orb, base, orbcol))
    n.bump(n.math("MULTIPLY", orb, rings), 0.04)
    return bm, o.m, n.m, "海洋碧玉", "ocean jasper"

# ---------- 芋頭（taro：褐色毛茸茸、一圈圈環紋的外皮；切面是奶油白底上密密的紫色細紋和斑點） ----------
def make_taro():
    R = 0.38
    ZC = R * 0.92

    def tr(u, y, z):
        k = (1 - 0.22 * u * u) * (1 + 0.10 * u) * (1 + 0.025 * math.sin(14 * u))   # 一端較圓、表面一圈圈環節
        return (0.58 * u, R * y * k, ZC + R * 0.92 * z * k)
    bm = mesh_from_sphere(tr)
    o = NT("taro_skin", 0.85)
    rings = o.math("MULTIPLY_ADD", o.math("SINE", o.math("MULTIPLY", o.x, 42.0)), 0.5, 0.5)       # 環節
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(8, 4), 0.5, o.math("MULTIPLY", rings, 0.5)),
                   [(0.0, L([0.20, 0.12, 0.08])), (0.6, L([0.36, 0.24, 0.16])), (1.0, L([0.50, 0.38, 0.28]))]))
    o.bump(o.math("ADD", rings, o.math("MULTIPLY", o.noise(90, 2), 0.6)), 0.5)                  # 細毛感
    n = NT("taro_in", 0.5)
    base = n.ramp(n.noise(6, 3), [(0.0, L([0.92, 0.89, 0.84])), (1.0, L([0.97, 0.95, 0.90]))])   # 奶油白
    vein = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(9, 3), 0.5)), 0.018)   # 紫色細紋
    dots = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(20, 2), 0.04, n.voronoi(48)), 0.07)  # 紫色斑點
    purple = n.ramp(n.noise(30, 2), [(0.0, L([0.42, 0.20, 0.50])), (1.0, L([0.62, 0.38, 0.70]))])
    col = n.mix(n.math("MAXIMUM", vein, dots), base, purple)
    rim = step(n, n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (0.0, 1.0, 1.0 / 0.92))),
                                    n.math("MAXIMUM", n.math("MULTIPLY_ADD", n.math("MULTIPLY", n.x, n.x), -0.22 / (0.58 * 0.58), 1.0), 0.05)),
               R * 0.95)                                                      # 外皮下一圈褐色
    n.color(n.mix(rim, col, L([0.40, 0.28, 0.20])))
    sss(n.m, 0.15, (0.06, 0.05, 0.05))
    n.bump(n.math("MULTIPLY", n.noise(110, 3), 0.4), 0.15)                       # 澱粉顆粒感
    return bm, o.m, n.m, "芋頭", "taro root"


# ---------- 玫瑰鹽磚（himalayan salt block：粉橘色半透明圓角磚；切面是一層層歪斜的粉／白／深橘紅條紋，像結晶層） ----------
def make_salt_block():
    A, B, C = 0.58, 0.40, 0.26
    bm = superellipsoid(A, B, C, 0.18)

    def bands(t):
        h = t.math("MULTIPLY_ADD", t.noise(2.5, 3), 0.35, t.math("MULTIPLY_ADD", t.x, 0.35, t.z))   # 斜的、彎曲的層
        f = t.math("FRACT", t.math("MULTIPLY", h, 6.0))
        return t.ramp(f, [(0.0, L([0.96, 0.62, 0.52])), (0.25, L([0.98, 0.80, 0.72])), (0.45, L([0.99, 0.95, 0.92])),
                          (0.55, L([0.92, 0.50, 0.40])), (0.75, L([0.74, 0.26, 0.20])), (1.0, L([0.96, 0.62, 0.52]))])
    o = NT("salt_out", 0.6)
    o.color(bands(o))
    o.bump(o.noise(30, 5), 0.35)                                               # 未拋光的粗面
    sss(o.m, 0.5, (0.12, 0.06, 0.05))
    n = NT("salt_in", 0.15)
    col = bands(n)
    cracks = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(5, 2), 0.5)), 0.012)  # 白色結晶裂紋
    n.color(n.mix(cracks, col, L([1.0, 0.98, 0.96])))
    sss(n.m, 0.6, (0.15, 0.07, 0.06))                                          # 半透明透光
    n.bump(n.math("MULTIPLY", cracks, 0.5), 0.05)
    return bm, o.m, n.m, "玫瑰鹽磚", "himalayan salt block"

# ---------- 核桃（walnut：黃褐色皺皺的硬殼、中間一圈接縫；切面是木質殼一圈，裡面是像腦紋一樣彎曲的金褐色果仁，中間白色薄隔膜十字分開，縫隙是暗色空洞） ----------
def make_walnut():
    A, B, C = 0.46, 0.40, 0.38
    ZC = C

    def wn(u, y, z):
        w = 1 + 0.035 * math.sin(9 * u + 4 * z) * math.sin(8 * z - 3 * y) + 0.06 * math.exp(-(y * 9) ** 2)   # 皺紋＋中間接縫稜線
        k = 1 + 0.10 * u * 0.5 * (1 - abs(u))                                          # 一端略尖
        return (A * u * w * k, B * y * w, ZC + C * z * w)
    bm = mesh_from_sphere(wn, seg=160, rings=80)
    o = NT("walnut_shell", 0.8)
    o.color(o.ramp(o.noise(9, 5), [(0.0, L([0.42, 0.30, 0.18])), (0.6, L([0.58, 0.44, 0.28])), (1.0, L([0.70, 0.56, 0.38]))]))
    o.bump(o.math("ADD", o.noise(14, 6), o.math("MULTIPLY", o.noise(50, 3), 0.4)), 0.6)
    n = NT("walnut_in", 0.6)
    rn = ell_rn(n, A, B, C, ZC)
    shell = step(n, rn, 0.86)
    shellcol = n.ramp(n.noise(25, 4), [(0.0, L([0.50, 0.36, 0.22])), (1.0, L([0.66, 0.50, 0.32]))])
    sept = n.math("LESS_THAN", n.math("ABSOLUTE", n.y), 0.025)                   # 中間縱向隔膜
    cross = n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, ZC)), 0.02)
    wall = n.math("MAXIMUM", sept, n.math("MULTIPLY", cross, step(n, n.math("ABSOLUTE", n.y), 0.0)))
    fold = n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(6, 3), 0.5))            # 腦紋：等高線附近是縫
    gap = n.math("LESS_THAN", fold, 0.035)
    kernel = n.ramp(n.math("MULTIPLY_ADD", fold, 1.6, n.math("MULTIPLY", n.noise(30, 2), 0.2)),
                    [(0.0, L([0.45, 0.28, 0.12])), (0.15, L([0.72, 0.52, 0.28])), (0.5, L([0.88, 0.74, 0.50])), (1.0, L([0.94, 0.84, 0.64]))])
    col = n.mix(gap, kernel, L([0.12, 0.08, 0.05]))                           # 果仁之間的空隙
    col = n.mix(wall, col, L([0.86, 0.80, 0.66]))                             # 白色薄隔膜
    col = n.mix(shell, col, shellcol)
    n.color(col)
    n.bump(n.math("MULTIPLY_ADD", gap, -0.6, n.math("MULTIPLY", n.noise(60, 2), 0.2)), 0.2)
    return bm, o.m, n.m, "核桃", "walnut"


# ---------- 漢堡（burger：芝麻麵包、生菜、牛肉餅、起司、番茄一層層疊起來；縱切看得到每一層，麵包內是白色組織） ----------
def make_burger():
    R = 0.50
    ZB = 0.16                                                                  # 底部麵包厚度（球的赤道高度）

    def bg(u, y, z):
        if z >= 0:
            zz = ZB + 0.46 * z                                                  # 上層麵包圓頂
        else:
            zz = ZB - ZB * abs(z) ** 0.6                                        # 底部較扁
        bulge = 1 + 0.05 * math.exp(-((zz - 0.24) / 0.05) ** 2)                 # 中間餡料稍微凸出
        return (R * u * bulge, R * y * bulge, zz)
    bm = mesh_from_sphere(bg, seg=160, rings=96)
    H = ZB + 0.46

    def layers(t, inner):
        h = t.math("MULTIPLY_ADD", t.noise(5, 3), 0.012, t.z)                   # 層的邊界稍微波動
        bun_in = L([0.95, 0.88, 0.72]) if inner else L([0.80, 0.52, 0.24])
        zs = [(0.0, L([0.62, 0.36, 0.16])), (0.02, bun_in), (0.128, bun_in),
              (0.132, L([0.32, 0.62, 0.16])), (0.148, L([0.45, 0.75, 0.22])),        # 生菜
              (0.152, L([0.22, 0.12, 0.07])), (0.248, L([0.30, 0.17, 0.10])),        # 牛肉餅
              (0.252, L([0.98, 0.72, 0.12])), (0.268, L([0.98, 0.72, 0.12])),        # 起司
              (0.272, L([0.80, 0.12, 0.08])), (0.308, L([0.90, 0.25, 0.15])),        # 番茄
              (0.312, L([0.40, 0.70, 0.20])), (0.328, L([0.32, 0.62, 0.16])),        # 生菜
              (0.332, bun_in), (H, bun_in)]
        stops = [(z / H, c) for z, c in zs]
        return t.ramp(t.math("DIVIDE", h, H), stops)
    o = NT("burger_out", 0.45)
    top = step(o, o.z, 0.33)
    crust = o.ramp(o.noise(4, 3), [(0.0, L([0.62, 0.34, 0.12])), (1.0, L([0.78, 0.48, 0.20]))])
    seeds = o.math("MULTIPLY", o.math("LESS_THAN", o.voronoi(28), 0.09), step(o, o.z, 0.45))   # 芝麻
    col = o.mix(top, layers(o, False), crust)
    o.color(o.mix(seeds, col, L([0.97, 0.92, 0.78])))
    o.bump(o.math("ADD", o.math("MULTIPLY", seeds, 0.5), o.math("MULTIPLY", o.noise(40, 3), 0.3)), 0.3)
    n = NT("burger_in", 0.65)
    rr = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1.0, 1.0, 0.0))), R)
    col = layers(n, True)
    crumb = n.math("GREATER_THAN", n.noise(70, 2), 0.62)                      # 麵包組織的小氣孔
    bun = n.math("MAXIMUM", step(n, n.z, 0.33), n.math("LESS_THAN", n.z, 0.13))
    col = n.mix(n.math("MULTIPLY", crumb, bun), col, L([0.82, 0.72, 0.54]))
    col = n.mix(n.math("MULTIPLY", step(n, rr, 0.96), bun), col, L([0.66, 0.38, 0.16]))   # 麵包外皮一圈
    n.color(col)
    n.bump(n.math("MULTIPLY", n.noise(60, 3), 0.3), 0.15)
    return bm, o.m, n.m, "漢堡", "burger"


# ---------- 大蒜（garlic：白底帶紫色細紋的外皮、頂端尖；橫切面是 8 瓣蒜瓣圍成一圈，每瓣有薄膜和淡綠色芽心） ----------
def make_garlic():
    R = 0.48
    ZC = R * 0.80

    def gb(u, y, z):
        lobes = 1 + 0.06 * math.cos(4 * math.atan2(y, u + 1e-9)) * (1 - abs(z))      # 外形看得出瓣的凹凸
        k = 1 - 0.55 * max(0.0, z) ** 2                                              # 往上收尖
        return (R * u * k * lobes, R * y * k * lobes, ZC + R * 0.80 * z * (1 + 0.35 * max(0.0, z) ** 2))
    bm = mesh_from_sphere(gb, seg=160, rings=80)
    o = NT("garlic_skin", 0.5)
    streak = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 2), 2.0, o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 24.0))))
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(6, 3), 0.3, streak),
                   [(0.0, L([0.95, 0.93, 0.88])), (0.7, L([0.93, 0.90, 0.86])), (0.9, L([0.78, 0.58, 0.66])), (1.0, L([0.62, 0.36, 0.48]))]))
    o.bump(o.math("ADD", streak, o.math("MULTIPLY", o.noise(40, 3), 0.3)), 0.15)
    sss(o.m, 0.2)
    n = NT("garlic_in", 0.4)
    rn = ell_rn(n, R, R, R * 0.80, ZC)
    rr = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    ang = n.math("ARCTAN2", n.y, n.x)
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(4, 2), 0.25, n.math("MULTIPLY", ang, 4.0))))   # 8 瓣
    memb = n.math("LESS_THAN", seg, 0.07)                                       # 瓣與瓣之間的薄膜
    memb_in = n.math("MULTIPLY", n.math("LESS_THAN", seg, 0.14), n.math("GREATER_THAN", seg, 0.07))   # 每瓣外的半透明皮
    core = n.math("LESS_THAN", rr, 0.12)                                        # 中間的莖
    germ = n.math("MULTIPLY", n.math("GREATER_THAN", seg, 0.985),
                  n.math("MULTIPLY", step(n, rr, 0.30), n.math("LESS_THAN", rr, 0.55)))   # 每瓣中間淡綠芽心
    clove = n.ramp(n.math("MULTIPLY_ADD", n.noise(20, 2), 0.2, rr),
                   [(0.0, L([0.98, 0.95, 0.82])), (0.6, L([0.96, 0.92, 0.76])), (1.0, L([0.92, 0.86, 0.68]))])
    col = n.mix(germ, clove, L([0.72, 0.84, 0.42]))
    col = n.mix(memb_in, col, L([0.96, 0.90, 0.86]))
    col = n.mix(memb, col, L([0.70, 0.52, 0.56]))
    col = n.mix(core, col, L([0.86, 0.80, 0.64]))
    col = n.mix(step(n, rn, 0.95), col, L([0.92, 0.88, 0.84]))                 # 最外層紙皮
    n.color(col)
    sss(n.m, 0.25, (0.08, 0.07, 0.05))
    n.bump(n.math("MULTIPLY_ADD", memb, 0.5, n.math("MULTIPLY", n.noise(70, 2), 0.2)), 0.15)
    return bm, o.m, n.m, "大蒜", "garlic"


# ---------- 巧克力脆皮雪糕（choc_ice：圓角長方塊、外面一層亮面黑巧克力；切面是薄薄的巧克力殼包著香草冰淇淋，中間一根木棒） ----------
def make_choc_ice():
    A, B, C = 0.62, 0.36, 0.17
    ZC = C
    bm = superellipsoid(A, B, C, e=0.45, zc=ZC)
    o = NT("choc_shell", 0.18)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.16, 0.08, 0.04])), (1.0, L([0.24, 0.12, 0.06]))]))
    o.bump(o.math("MULTIPLY", o.noise(12, 4), 0.6), 0.08)
    n = NT("choc_ice_in", 0.5)
    ax = n.math("DIVIDE", n.math("ABSOLUTE", n.x), A)
    ay = n.math("DIVIDE", n.math("ABSOLUTE", n.y), B)
    az = n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, ZC)), C)
    box = n.math("MAXIMUM", ax, n.math("MAXIMUM", ay, az))                      # 方形「正規化半徑」（不用 POWER）
    shell = step(n, box, 0.90)
    vanilla = n.ramp(n.math("MULTIPLY_ADD", n.noise(9, 3), 0.5, n.math("MULTIPLY", n.noise(40, 2), 0.2)),
                     [(0.0, L([0.99, 0.95, 0.80])), (0.6, L([0.98, 0.92, 0.74])), (1.0, L([0.96, 0.88, 0.66]))])
    beans = n.math("LESS_THAN", n.voronoi(60), 0.03)                           # 香草籽小黑點
    col = n.mix(beans, vanilla, L([0.18, 0.12, 0.08]))
    stick = n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, ZC)), 0.025),
                   n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", n.y), 0.09), n.math("LESS_THAN", n.x, 0.15)))
    wood = n.ramp(n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(3, 2), 2.0, n.math("MULTIPLY", n.y, 60.0))),
                  [(0.0, L([0.82, 0.66, 0.42])), (1.0, L([0.90, 0.76, 0.52]))])
    col = n.mix(stick, col, wood)
    shellcol = n.ramp(n.noise(30, 2), [(0.0, L([0.20, 0.10, 0.05])), (1.0, L([0.28, 0.15, 0.08]))])
    n.color(n.mix(shell, col, shellcol))
    n.bump(n.math("MULTIPLY_ADD", shell, 0.3, n.math("MULTIPLY", n.noise(50, 2), 0.2)), 0.12)
    return bm, o.m, n.m, "巧克力脆皮雪糕", "choc ice"


# ---------- 蜂巢（honeycomb：一塊帶蜂蠟蓋的蜂巢；切面是正六角形的蠟格子，格子裡填滿琥珀色蜂蜜，少數空格） ----------
def make_honeycomb():
    A, B, C = 0.60, 0.30, 0.32
    ZC = C
    bm = superellipsoid(A, B, C, e=0.55, zc=ZC)
    o = NT("comb_cap", 0.55)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.voronoi(18), 1.2, o.math("MULTIPLY", o.noise(6, 3), 0.3)),
                   [(0.0, L([0.96, 0.84, 0.48])), (0.5, L([0.92, 0.74, 0.34])), (1.0, L([0.82, 0.60, 0.22]))]))
    o.bump(o.math("SUBTRACT", 1.0, o.voronoi(18)), 0.25)                        # 蜂蠟蓋一格一格鼓起
    sss(o.m, 0.2)
    n = NT("comb_in", 0.15)
    S = 0.045                                                                  # 六角格大小
    k = math.sqrt(3.0)
    px, pz = n.math("DIVIDE", n.x, S), n.math("DIVIDE", n.z, S)

    def wrap(v, r):                                                            # v 對 r 取「中心化」餘數：v - floor(v/r)*r - r/2
        return n.math("SUBTRACT", n.math("SUBTRACT", v, n.math("MULTIPLY", n.math("FLOOR", n.math("DIVIDE", v, r)), r)), r / 2)
    ax, az = wrap(px, 1.0), wrap(pz, k)
    bx, bz = wrap(n.math("SUBTRACT", px, 0.5), 1.0), wrap(n.math("SUBTRACT", pz, k / 2), k)
    da = n.math("ADD", n.math("MULTIPLY", ax, ax), n.math("MULTIPLY", az, az))
    db = n.math("ADD", n.math("MULTIPLY", bx, bx), n.math("MULTIPLY", bz, bz))
    useb = n.math("LESS_THAN", db, da)
    gx = n.math("ABSOLUTE", n.math("ADD", ax, n.math("MULTIPLY", useb, n.math("SUBTRACT", bx, ax))))
    gz = n.math("ABSOLUTE", n.math("ADD", az, n.math("MULTIPLY", useb, n.math("SUBTRACT", bz, az))))
    hexd = n.math("MAXIMUM", n.math("MULTIPLY_ADD", gx, 0.5, n.math("MULTIPLY", gz, k / 2)), gx)   # 到格子中心的六角距離（邊＝0.5）
    wall = step(n, hexd, 0.43)
    honey = n.ramp(n.math("MULTIPLY_ADD", n.noise(4, 2), 0.6, n.math("MULTIPLY", hexd, 0.8)),
                   [(0.0, L([0.98, 0.62, 0.08])), (0.5, L([0.90, 0.48, 0.04])), (1.0, L([0.70, 0.32, 0.02]))])
    empty = n.math("GREATER_THAN", n.noise(3, 1), 0.66)                       # 少數沒有蜜的空格（暗）
    cell = n.mix(empty, honey, L([0.42, 0.26, 0.10]))
    waxcol = n.ramp(n.noise(30, 2), [(0.0, L([0.98, 0.88, 0.58])), (1.0, L([0.94, 0.80, 0.46]))])
    col = n.mix(wall, cell, waxcol)
    rn = ell_rn(n, A, B, C, ZC)
    n.color(n.mix(step(n, rn, 0.96), col, L([0.92, 0.76, 0.38])))
    sss(n.m, 0.3, (0.10, 0.06, 0.02))
    n.bump(n.math("MULTIPLY_ADD", wall, 0.6, n.math("MULTIPLY", empty, -0.4)), 0.15)
    return bm, o.m, n.m, "蜂巢", "honeycomb"


# ---------- 小籠包（xiaolongbao：薄薄半透明的麵皮、頂端打摺收口；切面是一圈薄皮、金黃湯汁層、粉褐色肉餡帶蔥花） ----------
def make_xiaolongbao():
    R = 0.46
    ZC = R * 0.62

    def xb(u, y, z):
        ang = math.atan2(y, u + 1e-9)
        top = max(0.0, z)
        k = 1 - 0.80 * top ** 1.6                                                  # 往上收口
        pleat = 1 + 0.07 * top * math.cos(18 * ang + 3.0 * top)                     # 18 道摺，稍微扭轉
        zz = ZC + R * (0.62 * z if z < 0 else 0.78 * z + 0.10 * top ** 6)            # 底部扁、頂端小尖
        zz = max(zz, 0.0)
        return (R * u * k * pleat * (1.06 if z < 0 else 1.0), R * y * k * pleat * (1.06 if z < 0 else 1.0), zz)
    bm = mesh_from_sphere(xb, seg=160, rings=80)
    o = NT("xlb_skin", 0.35)
    o.color(o.ramp(o.noise(8, 3), [(0.0, L([0.96, 0.93, 0.86])), (1.0, L([0.92, 0.88, 0.80]))]))
    o.bump(o.math("MULTIPLY", o.noise(25, 3), 0.4), 0.08)
    sss(o.m, 0.45, (0.10, 0.08, 0.05))
    n = NT("xlb_in", 0.25)
    rn = ell_rn(n, R, R, R * 0.70, ZC)
    skin = step(n, rn, 0.88)
    soup = n.math("MULTIPLY", step(n, rn, 0.70), step(n, n.z, ZC * 0.9))           # 上半部肉餡外的一層湯汁
    meat = n.ramp(n.math("MULTIPLY_ADD", n.noise(22, 4), 0.8, n.math("MULTIPLY", n.voronoi(35), 0.3)),
                  [(0.0, L([0.62, 0.40, 0.30])), (0.5, L([0.74, 0.50, 0.38])), (1.0, L([0.84, 0.62, 0.48]))])
    scallion = n.math("LESS_THAN", n.voronoi(26), 0.06)                        # 蔥花小綠點
    col = n.mix(scallion, meat, L([0.36, 0.62, 0.20]))
    col = n.mix(soup, col, L([0.94, 0.70, 0.22]))
    knot = step(n, n.z, ZC + R * 0.55)                                           # 頂端摺口麵皮比較厚
    col = n.mix(n.math("MAXIMUM", skin, knot), col, L([0.95, 0.92, 0.84]))
    n.color(col)
    sss(n.m, 0.2, (0.08, 0.06, 0.04))
    n.bump(n.math("MULTIPLY_ADD", soup, -0.3, n.math("MULTIPLY", n.noise(50, 3), 0.3)), 0.15)
    return bm, o.m, n.m, "小籠包", "xiaolongbao"


# ---------- 葡式蛋塔（egg_tart：金黃酥皮杯、邊緣捏摺，上面是焦糖斑點的蛋奶餡；切面是一層層酥皮包著嫩黃蛋奶餡） ----------
def make_egg_tart():
    R, H = 0.52, 0.36

    def tart(u, y, z):
        ang = math.atan2(y, u + 1e-9)
        sg = lambda v: math.copysign(abs(v) ** 0.45, v)
        t = (sg(z) + 1) / 2                                                      # 0＝底、1＝頂（跟切面材質的 z/H 一致）
        taper = 0.80 + 0.20 * t                                                  # 往上變寬的杯形
        crimp = 1 + 0.035 * math.cos(22 * ang) * t ** 2                          # 邊緣捏摺
        return (R * sg(u) * taper * crimp, R * sg(y) * taper * crimp, H * t)
    bm = mesh_from_sphere(tart, seg=176, rings=80)
    o = NT("tart_out", 0.45)
    top = step(o, o.z, H * 0.90)
    flake = o.math("FRACT", o.math("MULTIPLY_ADD", o.noise(6, 3), 1.5, o.math("MULTIPLY", o.z, 70.0)))
    pastry = o.ramp(o.math("MULTIPLY_ADD", o.noise(10, 3), 0.4, flake),
                    [(0.0, L([0.80, 0.50, 0.16])), (0.5, L([0.92, 0.66, 0.26])), (1.0, L([0.98, 0.80, 0.42]))])
    burnt = o.math("GREATER_THAN", o.noise(5, 4), 0.60)                         # 蛋奶餡表面的焦糖斑
    custard_top = o.mix(burnt, L([0.98, 0.80, 0.28]), L([0.45, 0.22, 0.06]))
    o.color(o.mix(top, pastry, custard_top))
    o.bump(o.math("MULTIPLY_ADD", flake, 0.4, o.math("MULTIPLY", o.noise(30, 3), 0.3)), 0.2)
    n = NT("tart_in", 0.4)
    t = n.math("DIVIDE", n.z, H)
    rr = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), n.math("MULTIPLY_ADD", t, R * 0.20, R * 0.80))
    shell = n.math("MAXIMUM", step(n, rr, 0.84), n.math("LESS_THAN", t, 0.16))   # 側邊與底部的酥皮
    lay = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(8, 2), 0.8,
                                 n.math("MULTIPLY", n.math("MAXIMUM", n.math("SUBTRACT", rr, 0.84), n.math("SUBTRACT", 0.16, t)), 55.0)))
    pastry = n.ramp(lay, [(0.0, L([0.97, 0.84, 0.52])), (0.45, L([0.92, 0.70, 0.32])), (0.55, L([0.78, 0.50, 0.18])), (1.0, L([0.96, 0.80, 0.46]))])
    custard = n.ramp(n.math("MULTIPLY_ADD", n.noise(12, 2), 0.3, t),
                     [(0.0, L([1.0, 0.86, 0.40])), (0.7, L([1.0, 0.82, 0.34])), (1.0, L([0.96, 0.72, 0.24]))])
    skin = n.math("MULTIPLY", step(n, t, 0.93), n.math("LESS_THAN", rr, 0.84))   # 頂端一層烤過的薄膜
    col = n.mix(skin, custard, L([0.70, 0.42, 0.12]))
    n.color(n.mix(shell, col, pastry))
    sss(n.m, 0.15, (0.08, 0.06, 0.03))
    n.bump(n.math("MULTIPLY_ADD", n.math("MULTIPLY", shell, lay), 0.6, n.math("MULTIPLY", n.noise(60, 2), 0.15)), 0.2)
    return bm, o.m, n.m, "蛋塔", "egg tart"


# ---------- 網球（tennis_ball：螢光黃毛氈、白色彎曲接縫；切面是一圈毛氈、一圈深灰橡膠，裡面是空心的暗色內壁） ----------
def make_tennis_ball():
    R = 0.34
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("tennis_felt", 0.95)
    nz = o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), R)
    seam_c = o.math("MULTIPLY", o.math("COSINE", o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 2.0)), 0.55)
    seam = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SUBTRACT", nz, seam_c)), 0.035)   # 彎曲的白色接縫
    felt = o.ramp(o.math("MULTIPLY_ADD", o.noise(40, 6), 0.6, o.math("MULTIPLY", o.noise(4, 2), 0.4)),
                  [(0.0, L([0.70, 0.82, 0.10])), (0.5, L([0.80, 0.90, 0.16])), (1.0, L([0.88, 0.95, 0.30]))])
    o.color(o.mix(seam, felt, L([0.95, 0.95, 0.92])))
    o.bump(o.math("MULTIPLY_ADD", o.noise(150, 8), 0.6, o.math("MULTIPLY", seam, -0.4)), 0.35)
    sss(o.m, 0.1)
    n = NT("tennis_in", 0.6)
    rn = n.math("MULTIPLY_ADD", n.noise(8, 2), 0.01, ell_rn(n, R, R, R, ZC))
    feltc = n.ramp(n.noise(60, 4), [(0.0, L([0.74, 0.84, 0.14])), (1.0, L([0.86, 0.94, 0.28]))])
    rubber = n.ramp(n.noise(35, 3), [(0.0, L([0.16, 0.17, 0.16])), (1.0, L([0.24, 0.25, 0.23]))])
    hollow = n.ramp(rn, [(0.0, L([0.03, 0.03, 0.03])), (0.7, L([0.06, 0.06, 0.06])), (0.8, L([0.12, 0.12, 0.11]))])
    col = n.mix(step(n, rn, 0.80), hollow, rubber)
    col = n.mix(step(n, rn, 0.92), col, feltc)
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", step(n, rn, 0.80), 0.3, 0.55), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", step(n, rn, 0.92), n.noise(150, 6)), n.math("MULTIPLY", n.noise(50, 2), 0.1)), 0.3)
    return bm, o.m, n.m, "網球", "tennis ball"


# ---------- 熔岩巧克力蛋糕（lava_cake：圓柱形、頂面微凸撒糖粉；切面是一圈深色烤硬外殼、鬆軟有氣孔的蛋糕體，正中間是亮面的流心巧克力） ----------
def make_lava_cake():
    R, H = 0.40, 0.42
    ZC = H / 2

    def cake(u, y, z):
        sg = lambda v: math.copysign(abs(v) ** 0.40, v)
        t = (sg(z) + 1) / 2                                                      # 0＝底、1＝頂
        taper = 1.0 - 0.10 * t                                                   # 杯模烤出來上面略窄
        dome = 0.04 * max(0.0, 1 - u * u - y * y) if z > 0 else 0.0              # 頂面微凸
        return (R * sg(u) * taper, R * sg(y) * taper, H * t + dome)
    bm = mesh_from_sphere(cake, seg=160, rings=80)
    o = NT("lava_out", 0.6)
    top = step(o, o.z, H * 0.93)
    crust = o.ramp(o.math("MULTIPLY_ADD", o.noise(12, 4), 0.7, o.math("MULTIPLY", o.noise(3, 2), 0.3)),
                   [(0.0, L([0.10, 0.05, 0.03])), (0.5, L([0.16, 0.08, 0.04])), (1.0, L([0.22, 0.12, 0.06]))])
    sugar = o.math("MULTIPLY", top, o.math("GREATER_THAN", o.noise(25, 4), 0.47))   # 頂面一點一點的糖粉
    o.color(o.mix(sugar, crust, L([0.94, 0.92, 0.90])))
    o.bump(o.math("MULTIPLY_ADD", o.noise(40, 6), 0.6, o.math("MULTIPLY", sugar, 0.3)), 0.35)
    n = NT("lava_in", 0.55)
    rn = n.math("MULTIPLY_ADD", n.noise(5, 2), 0.04, ell_rn(n, R * 0.92, R * 0.92, H / 2, ZC))
    rcyl = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R * 0.92)
    edge = n.math("MAXIMUM", n.math("MAXIMUM", step(n, rcyl, 0.93), n.math("LESS_THAN", n.z, H * 0.05)),
                  n.math("GREATER_THAN", n.z, H * 0.95))                        # 烤硬的外殼
    holes = n.math("LESS_THAN", n.voronoi(45), 0.10)                           # 蛋糕體的小氣孔
    crumb = n.ramp(n.math("MULTIPLY_ADD", n.noise(20, 3), 0.6, n.math("MULTIPLY", rn, 0.4)),
                   [(0.0, L([0.30, 0.15, 0.07])), (0.6, L([0.36, 0.19, 0.09])), (1.0, L([0.42, 0.23, 0.11]))])
    crumb = n.mix(holes, crumb, L([0.18, 0.09, 0.04]))
    lava = n.ramp(rn, [(0.0, L([0.22, 0.09, 0.03])), (0.4, L([0.17, 0.07, 0.02])), (0.5, L([0.12, 0.05, 0.02]))])
    core = n.math("LESS_THAN", rn, 0.48)                                       # 流心
    gooey = n.math("MULTIPLY", step(n, rn, 0.48), n.math("LESS_THAN", rn, 0.56))   # 流心和蛋糕體中間半熟的一圈
    col = n.mix(gooey, crumb, L([0.20, 0.09, 0.03]))
    col = n.mix(core, col, lava)
    n.color(n.mix(edge, col, L([0.12, 0.06, 0.03])))
    n.link(n.math("MULTIPLY_ADD", core, -0.45, 0.6), n.p.inputs["Roughness"])   # 流心是亮面
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, core), n.math("MULTIPLY_ADD", holes, -0.5, n.noise(60, 3))), 0.3)
    return bm, o.m, n.m, "熔岩巧克力蛋糕", "chocolate lava cake"


# ---------- 朝鮮薊（artichoke：圓錐蛋形、外面一片片重疊的綠紫苞片；切面是一層層 V 形的苞片（外綠內淡黃），中間淡黃的芯和頂部紫色絨毛） ----------
def make_artichoke():
    R = 0.32
    ZC = R * 1.15

    def choke(u, y, z):
        t = (z + 1) / 2
        w = 1.0 - 0.38 * t * t                                                   # 上面收尖
        scal = 1 + 0.03 * math.sin(30 * t) * t                                   # 苞片一圈圈的起伏
        return (R * u * w * scal, R * y * w * scal, ZC + R * 1.15 * z)
    bm = mesh_from_sphere(choke, seg=160, rings=80)
    o = NT("arti_out", 0.55)
    ang = o.math("ARCTAN2", o.y, o.x)
    sc = o.voronoi(9)
    bract = o.math("FRACT", o.math("MULTIPLY_ADD", o.z, 9.0, o.math("MULTIPLY", o.math("SINE", o.math("MULTIPLY", ang, 7.0)), 0.25)))
    tip = step(o, bract, 0.80)                                                   # 每片苞片尖端偏紫
    green = o.ramp(o.math("MULTIPLY_ADD", o.noise(8, 3), 0.5, o.math("MULTIPLY", sc, 0.5)),
                   [(0.0, L([0.22, 0.36, 0.16])), (0.5, L([0.32, 0.46, 0.22])), (1.0, L([0.44, 0.56, 0.30]))])
    o.color(o.mix(tip, green, L([0.38, 0.22, 0.32])))
    o.bump(o.math("MULTIPLY_ADD", bract, 0.8, o.math("MULTIPLY", o.noise(50, 4), 0.2)), 0.5)
    n = NT("arti_in", 0.6)
    t = n.math("MULTIPLY_ADD", n.math("DIVIDE", n.math("SUBTRACT", n.z, ZC), R * 1.15), 0.5, 0.5)   # 0 底 ~ 1 頂
    w = n.math("MAXIMUM", n.math("MULTIPLY_ADD", n.math("MULTIPLY", t, t), -0.38, 1.0), 0.05)
    rr = n.math("DIVIDE", n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R), w)
    vlay = n.math("SUBTRACT", rr, n.math("MULTIPLY", t, 0.55))                  # 往上斜的 V 形層
    lay = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(6, 2), 0.3, n.math("MULTIPLY", vlay, 9.0)))
    gap = n.math("LESS_THAN", lay, 0.10)                                       # 苞片之間的細縫
    bracts = n.ramp(rr, [(0.0, L([0.92, 0.90, 0.66])), (0.45, L([0.86, 0.88, 0.58])), (0.75, L([0.62, 0.74, 0.40])), (1.0, L([0.34, 0.50, 0.22]))])
    bracts = n.mix(gap, bracts, L([0.50, 0.52, 0.30]))
    heart = n.math("LESS_THAN", rr, 0.30)
    fuzz_zone = n.math("MULTIPLY", heart, step(n, t, 0.48))                   # 芯的上半是紫色絨毛
    fuzz = n.ramp(n.noise(90, 3), [(0.0, L([0.50, 0.30, 0.50])), (1.0, L([0.82, 0.70, 0.80]))])
    heartc = n.ramp(n.noise(15, 2), [(0.0, L([0.94, 0.92, 0.72])), (1.0, L([0.98, 0.96, 0.80]))])
    col = n.mix(heart, bracts, heartc)
    col = n.mix(fuzz_zone, col, fuzz)
    n.color(n.mix(step(n, rr, 0.95), col, L([0.28, 0.42, 0.18])))
    sss(n.m, 0.15, (0.06, 0.08, 0.04))
    n.bump(n.math("MULTIPLY_ADD", gap, -0.5, n.math("MULTIPLY", fuzz_zone, n.noise(150, 4))), 0.25)
    return bm, o.m, n.m, "朝鮮薊", "artichoke"


# ========== 2026-12-22 21:00 加（全部用封閉的球／圓角方塊網格） ==========
# ---------- 果醬甜甜圈（jelly_donut：金黃炸麵團、腰部一圈淡色帶、表面砂糖；切面是鬆軟有氣孔的白色麵包體，正中間一團亮紅覆盆子果醬） ----------
def make_jelly_donut():
    R, C = 0.40, 0.29
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + C * z), seg=160)
    o = NT("jdonut_out", 0.6)
    nz = o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), C)
    band = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("MULTIPLY_ADD", o.noise(6, 2), 0.12, nz)), 0.12)   # 腰部淡色帶
    fried = o.ramp(o.math("MULTIPLY_ADD", o.noise(8, 4), 0.6, o.math("MULTIPLY", o.noise(2, 2), 0.4)),
                   [(0.0, L([0.62, 0.34, 0.12])), (0.5, L([0.74, 0.44, 0.17])), (1.0, L([0.82, 0.54, 0.24]))])
    col = o.mix(band, fried, L([0.95, 0.84, 0.62]))
    sugar = o.math("LESS_THAN", o.voronoi(90), 0.10)
    o.color(o.mix(sugar, col, L([0.98, 0.97, 0.94])))
    o.bump(o.math("MULTIPLY_ADD", sugar, 0.5, o.noise(60, 5)), 0.3)
    n = NT("jdonut_in", 0.6)
    rn = ell_rn(n, R, R, C, ZC)
    jam_r = n.math("MULTIPLY_ADD", n.noise(4, 2), 0.10, ell_rn(n, R * 0.42, R * 0.42, C * 0.45, ZC))
    jam = n.math("LESS_THAN", jam_r, 0.85)
    holes = n.math("LESS_THAN", n.voronoi(40), 0.12)
    crumb = n.ramp(n.noise(18, 3), [(0.0, L([0.96, 0.90, 0.74])), (1.0, L([0.99, 0.95, 0.83]))])
    crumb = n.mix(holes, crumb, L([0.86, 0.76, 0.55]))
    crust = step(n, rn, 0.94)
    jamc = n.ramp(n.math("MULTIPLY_ADD", n.noise(10, 2), 0.5, n.math("MULTIPLY", jam_r, 0.5)),
                  [(0.0, L([0.60, 0.04, 0.08])), (0.6, L([0.74, 0.08, 0.12])), (1.0, L([0.85, 0.15, 0.18]))])
    col = n.mix(crust, crumb, L([0.70, 0.42, 0.16]))
    n.color(n.mix(jam, col, jamc))
    n.link(n.math("MULTIPLY_ADD", jam, -0.45, 0.6), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, jam), n.math("MULTIPLY_ADD", holes, -0.5, n.noise(50, 3))), 0.3)
    return bm, o.m, n.m, "果醬甜甜圈", "jelly donut"


# ---------- 泡芙（cream_puff：表面裂紋的金黃泡芙殼、頂上撒糖粉；切面是薄脆殼、殼內一圈空隙，裡面滿滿香草卡士達） ----------
def make_cream_puff():
    R, C = 0.38, 0.30
    ZC = C * 0.85

    def puff(u, y, z):
        k = 1 + 0.05 * math.sin(7 * u) * math.sin(7 * y) + 0.03 * math.sin(11 * z)
        return (R * u * k, R * y * k, ZC + C * k * (z if z > 0 else 0.80 * z))
    bm = mesh_from_sphere(puff, seg=160)
    o = NT("puff_out", 0.65)
    cracks = o.math("LESS_THAN", o.voronoi(9), 0.06)
    shell = o.ramp(o.math("MULTIPLY_ADD", o.noise(10, 4), 0.7, o.math("MULTIPLY", o.noise(3, 2), 0.3)),
                   [(0.0, L([0.60, 0.36, 0.14])), (0.5, L([0.76, 0.50, 0.22])), (1.0, L([0.86, 0.64, 0.32]))])
    col = o.mix(cracks, shell, L([0.92, 0.78, 0.50]))
    top = step(o, o.z, ZC + C * 0.55)
    sugar = o.math("MULTIPLY", top, o.math("GREATER_THAN", o.noise(30, 4), 0.50))
    o.color(o.mix(sugar, col, L([0.97, 0.96, 0.94])))
    o.bump(o.math("MULTIPLY_ADD", cracks, -0.6, o.noise(25, 6)), 0.45)
    n = NT("puff_in", 0.5)
    rn = n.math("MULTIPLY_ADD", n.noise(5, 2), 0.04, ell_rn(n, R, R, C, ZC))
    shellc = n.ramp(n.noise(30, 3), [(0.0, L([0.70, 0.46, 0.20])), (1.0, L([0.84, 0.62, 0.32]))])
    gap = n.math("MULTIPLY", step(n, rn, 0.78), n.math("LESS_THAN", rn, 0.86))     # 殼內的空隙（暗色）
    custard = n.ramp(n.math("MULTIPLY_ADD", n.noise(6, 2), 0.4, n.math("MULTIPLY", rn, 0.5)),
                     [(0.0, L([0.99, 0.86, 0.42])), (0.6, L([0.98, 0.82, 0.36])), (1.0, L([0.96, 0.78, 0.32]))])
    beans = n.math("LESS_THAN", n.voronoi(70), 0.025)
    custard = n.mix(beans, custard, L([0.20, 0.14, 0.08]))
    col = n.mix(gap, custard, L([0.42, 0.28, 0.14]))
    n.color(n.mix(step(n, rn, 0.86), col, shellc))
    n.link(n.math("MULTIPLY_ADD", step(n, rn, 0.78), 0.4, 0.3), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", step(n, rn, 0.78), n.noise(60, 4)), 0.3)
    return bm, o.m, n.m, "泡芙", "cream puff"


# ---------- 榛果巧克力球（hazelnut_praline：外層巧克力裹碎榛果；切面一圈圈：巧克力碎果層、格紋威化餅殼、滑順榛果醬，正中間一整顆榛果） ----------
def make_hazelnut_praline():
    R = 0.34
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("praline_out", 0.45)
    nuts = o.math("GREATER_THAN", o.noise(14, 3), 0.58)
    choc = o.ramp(o.noise(6, 3), [(0.0, L([0.20, 0.10, 0.05])), (1.0, L([0.30, 0.16, 0.08]))])
    o.color(o.mix(nuts, choc, L([0.62, 0.42, 0.22])))
    o.bump(o.math("MULTIPLY_ADD", o.noise(14, 6), 0.8, o.math("MULTIPLY", nuts, 0.4)), 0.6)
    n = NT("praline_in", 0.45)
    rn = n.math("MULTIPLY_ADD", n.noise(6, 2), 0.015, ell_rn(n, R, R, R, ZC))
    chocc = n.ramp(n.noise(20, 3), [(0.0, L([0.22, 0.11, 0.05])), (1.0, L([0.30, 0.16, 0.08]))])
    bits = n.math("GREATER_THAN", n.noise(18, 3), 0.60)
    chocc = n.mix(bits, chocc, L([0.66, 0.46, 0.25]))
    grid = n.math("MAXIMUM", n.math("LESS_THAN", n.math("FRACT", n.math("MULTIPLY", n.x, 45.0)), 0.25),
                  n.math("LESS_THAN", n.math("FRACT", n.math("MULTIPLY", n.z, 45.0)), 0.25))
    wafer = n.mix(grid, L([0.90, 0.74, 0.46]), L([0.76, 0.58, 0.32]))
    cream = n.ramp(n.math("MULTIPLY_ADD", n.noise(8, 2), 0.3, n.math("MULTIPLY", rn, 0.6)),
                   [(0.0, L([0.50, 0.32, 0.16])), (1.0, L([0.42, 0.26, 0.12]))])
    nut = n.ramp(n.noise(25, 3), [(0.0, L([0.86, 0.72, 0.50])), (1.0, L([0.94, 0.82, 0.62]))])
    skin = n.math("MULTIPLY", step(n, rn, 0.27), n.math("LESS_THAN", rn, 0.31))
    col = n.mix(step(n, rn, 0.80), cream, wafer)
    col = n.mix(step(n, rn, 0.88), col, chocc)
    col = n.mix(n.math("LESS_THAN", rn, 0.31), col, n.mix(skin, nut, L([0.45, 0.25, 0.12])))
    n.color(col)
    n.link(n.math("MULTIPLY_ADD", n.math("MULTIPLY", step(n, rn, 0.31), n.math("LESS_THAN", rn, 0.80)), -0.25, 0.55),
           n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("MULTIPLY", step(n, rn, 0.80), n.math("LESS_THAN", rn, 0.88)), grid),
                  n.math("MULTIPLY", n.noise(40, 3), 0.2)), 0.25)
    return bm, o.m, n.m, "榛果巧克力球", "hazelnut praline"


# ---------- 焦糖布丁（flan：倒扣的圓台、頂面亮亮的焦糖往下流；切面是嫩黃滑順的布丁、細小氣孔，頂上一層琥珀色焦糖） ----------
def make_flan():
    R, H = 0.42, 0.36
    ZC = H / 2

    def flan(u, y, z):
        sg = lambda v: math.copysign(abs(v) ** 0.40, v)
        t = (sg(z) + 1) / 2
        taper = 1.0 - 0.20 * t                                                   # 下寬上窄
        return (R * sg(u) * taper, R * sg(y) * taper, H * t)
    bm = mesh_from_sphere(flan, seg=160, rings=80)
    o = NT("flan_out", 0.15)
    drip = o.math("MULTIPLY_ADD", o.noise(5, 3), 0.35, o.math("DIVIDE", o.z, H))     # 焦糖從上往下流
    custard = L([0.98, 0.80, 0.34])
    caramel = o.ramp(o.noise(4, 2), [(0.0, L([0.45, 0.18, 0.04])), (1.0, L([0.62, 0.28, 0.06]))])
    o.color(o.mix(step(o, drip, 0.82), custard, caramel))
    o.bump(o.noise(30, 2), 0.05)
    sss(o.m, 0.4, (0.10, 0.07, 0.03))
    n = NT("flan_in", 0.3)
    cap = step(n, n.math("MULTIPLY_ADD", n.noise(6, 2), 0.02, n.z), H * 0.90)
    bubbles = n.math("LESS_THAN", n.voronoi(80), 0.05)
    body = n.ramp(n.math("MULTIPLY_ADD", n.noise(5, 2), 0.3, n.math("DIVIDE", n.z, H * 1.4)),
                  [(0.0, L([0.98, 0.84, 0.40])), (1.0, L([0.96, 0.76, 0.30]))])
    body = n.mix(bubbles, body, L([0.90, 0.70, 0.30]))
    n.color(n.mix(cap, body, L([0.52, 0.22, 0.05])))
    n.link(n.math("MULTIPLY_ADD", cap, -0.2, 0.3), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", bubbles, -0.5), 0.1)
    sss(n.m, 0.3, (0.10, 0.07, 0.03))
    return bm, o.m, n.m, "焦糖布丁", "caramel flan"


# ---------- 叉燒包（bao_bun：白胖蒸麵皮、頂上一圈旋轉的摺子；切面是厚厚雪白鬆軟的麵皮，中間一團油亮的紅色叉燒餡） ----------
def make_bao_bun():
    R, C = 0.42, 0.34
    ZC = C * 0.25

    def bao(u, y, z):
        return (R * u, R * y, ZC + (C * z if z > 0 else 0.25 * C * z))
    bm = mesh_from_sphere(bao, seg=160)
    o = NT("bao_out", 0.7)
    ang = o.math("ARCTAN2", o.y, o.x)
    r = o.vec("LENGTH", o.vec("MULTIPLY", o.co, (1, 1, 0)))
    pleat = o.math("MULTIPLY", o.math("SINE", o.math("MULTIPLY_ADD", ang, 14.0, o.math("MULTIPLY", r, 25.0))),
                   o.math("LESS_THAN", r, R * 0.55))
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.95, 0.94, 0.90])), (1.0, L([0.99, 0.98, 0.95]))]))
    o.bump(o.math("MULTIPLY_ADD", pleat, 0.5, o.math("MULTIPLY", o.noise(40, 4), 0.2)), 0.4)
    sss(o.m, 0.2)
    n = NT("bao_in", 0.7)
    fr = n.math("MULTIPLY_ADD", n.noise(4, 2), 0.12, ell_rn(n, R * 0.50, R * 0.50, C * 0.40, ZC + C * 0.35))
    fill = n.math("LESS_THAN", fr, 0.9)
    pores = n.math("LESS_THAN", n.voronoi(90), 0.06)
    dough = n.mix(pores, L([0.98, 0.97, 0.93]), L([0.90, 0.88, 0.82]))
    chunks = n.voronoi(14)
    pork = n.ramp(n.math("MULTIPLY_ADD", chunks, 1.6, n.math("MULTIPLY", n.noise(20, 3), 0.3)),
                  [(0.0, L([0.55, 0.10, 0.06])), (0.5, L([0.70, 0.18, 0.08])), (1.0, L([0.40, 0.08, 0.04]))])
    rim = n.math("MULTIPLY", step(n, fr, 0.82), fill)                         # 醬汁滲進麵皮的一圈
    col = n.mix(fill, dough, pork)
    n.color(n.mix(rim, col, L([0.80, 0.52, 0.36])))
    n.link(n.math("MULTIPLY_ADD", fill, -0.45, 0.7), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", fill, chunks), n.math("MULTIPLY", pores, -0.3)), 0.25)
    return bm, o.m, n.m, "叉燒包", "char siu bao"


# ---------- 蛋黃酥（egg_yolk_pastry：圓鼓鼓、刷蛋液的金褐酥皮、頂上黑芝麻；切面是一層層白色酥皮、深紫紅豆沙，正中間一顆橘紅鹹蛋黃） ----------
def make_egg_yolk_pastry():
    R, C = 0.38, 0.29
    ZC = C * 0.9

    def p(u, y, z):
        return (R * u, R * y, ZC + C * (z if z > 0 else 0.9 * z))
    bm = mesh_from_sphere(p, seg=160)
    o = NT("yolkpastry_out", 0.35)
    nz = o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), C)
    glaze = o.ramp(o.math("MULTIPLY_ADD", o.noise(6, 3), 0.3, nz),
                   [(0.0, L([0.92, 0.80, 0.56])), (0.45, L([0.80, 0.52, 0.20])), (1.0, L([0.58, 0.30, 0.08]))])
    sesame = o.math("MULTIPLY", step(o, nz, 0.75), o.math("LESS_THAN", o.voronoi(28), 0.07))
    o.color(o.mix(sesame, glaze, L([0.05, 0.05, 0.05])))
    o.bump(o.math("MULTIPLY_ADD", sesame, 0.6, o.math("MULTIPLY", o.noise(30, 4), 0.3)), 0.3)
    n = NT("yolkpastry_in", 0.6)
    rn = n.math("MULTIPLY_ADD", n.noise(5, 2), 0.03, ell_rn(n, R, R, C, ZC))
    yr = n.math("MULTIPLY_ADD", n.noise(8, 2), 0.04, ell_rn(n, R * 0.36, R * 0.36, C * 0.40, ZC))
    flakes = n.math("LESS_THAN", n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(10, 2), 0.6, n.math("MULTIPLY", rn, 28.0))), 0.45)
    pastry = n.mix(flakes, L([0.98, 0.94, 0.84]), L([0.90, 0.78, 0.56]))
    bean = n.ramp(n.noise(25, 3), [(0.0, L([0.20, 0.08, 0.08])), (1.0, L([0.30, 0.13, 0.12]))])
    yolk = n.ramp(n.math("MULTIPLY_ADD", n.noise(30, 4), 0.5, n.math("MULTIPLY", yr, 0.5)),
                  [(0.0, L([0.96, 0.46, 0.06])), (0.7, L([0.92, 0.38, 0.04])), (1.0, L([0.82, 0.30, 0.03]))])
    col = n.mix(step(n, rn, 0.80), bean, pastry)
    col = n.mix(n.math("LESS_THAN", yr, 1.0), col, yolk)
    col = n.mix(step(n, rn, 0.96), col, L([0.70, 0.44, 0.16]))
    n.color(col)
    n.bump(n.math("ADD", n.math("MULTIPLY", step(n, rn, 0.80), flakes), n.math("MULTIPLY", n.noise(50, 4), 0.2)), 0.3)
    return bm, o.m, n.m, "蛋黃酥", "egg yolk pastry"


# ---------- 鳳梨酥（pineapple_cake：方方正正的金黃酥餅、頂面烤色較深；切面是一圈奶油色鬆酥餅皮，中間琥珀金色、帶纖維的鳳梨餡） ----------
def make_pineapple_cake():
    A, B, C = 0.46, 0.30, 0.17
    ZC = C
    bm = superellipsoid(A, B, C, e=0.30, zc=ZC)
    o = NT("pcake_out", 0.7)
    top = step(o, o.z, ZC + C * 0.80)
    base = o.ramp(o.noise(8, 4), [(0.0, L([0.86, 0.62, 0.28])), (1.0, L([0.94, 0.74, 0.38]))])
    o.color(o.mix(top, base, L([0.74, 0.46, 0.16])))
    o.bump(o.noise(50, 6), 0.35)
    n = NT("pcake_in", 0.6)
    ax = n.math("DIVIDE", n.math("ABSOLUTE", n.x), A)
    ay = n.math("DIVIDE", n.math("ABSOLUTE", n.y), B)
    az = n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, ZC)), C)
    box = n.math("MAXIMUM", n.math("MULTIPLY", ax, 1.05), n.math("MAXIMUM", ay, az))
    crust = step(n, n.math("MULTIPLY_ADD", n.noise(10, 2), 0.04, box), 0.70)
    pastry = n.ramp(n.noise(30, 4), [(0.0, L([0.96, 0.84, 0.58])), (1.0, L([0.99, 0.90, 0.68]))])
    fiber = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(3, 3), 3.0, n.math("MULTIPLY", n.x, 70.0)))
    fill = n.ramp(n.math("MULTIPLY_ADD", fiber, 0.5, n.math("MULTIPLY", n.noise(8, 2), 0.5)),
                  [(0.0, L([0.62, 0.32, 0.04])), (0.5, L([0.76, 0.44, 0.08])), (1.0, L([0.86, 0.56, 0.14]))])
    n.color(n.mix(crust, fill, pastry))
    n.link(n.math("MULTIPLY_ADD", crust, 0.35, 0.35), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", crust, n.noise(60, 5)), n.math("MULTIPLY", fiber, 0.2)), 0.3)
    return bm, o.m, n.m, "鳳梨酥", "pineapple cake"


# ---------- 菜瓜布海綿（kitchen_sponge：黃色多孔海綿＋上面一層綠色菜瓜布；切面是黃色海綿裡大大小小的氣孔，上層是糾結的綠色纖維） ----------
def make_kitchen_sponge():
    A, B, C = 0.50, 0.30, 0.19
    ZC = C
    bm = superellipsoid(A, B, C, e=0.22, zc=ZC)
    o = NT("sponge_out", 0.9)
    green_o = step(o, o.z, ZC + C * 0.45)
    pores_o = o.voronoi(35)
    yel = o.mix(o.math("LESS_THAN", pores_o, 0.12), L([0.98, 0.82, 0.18]), L([0.70, 0.52, 0.06]))
    scrub = o.ramp(o.noise(60, 8), [(0.0, L([0.04, 0.22, 0.10])), (1.0, L([0.10, 0.42, 0.18]))])
    o.color(o.mix(green_o, yel, scrub))
    o.bump(o.math("MULTIPLY_ADD", green_o, o.noise(80, 8), pores_o), 0.6)
    n = NT("sponge_in", 0.9)
    zz = n.math("MULTIPLY_ADD", n.noise(12, 2), 0.01, n.z)
    green = step(n, zz, ZC + C * 0.45)
    glue = n.math("MULTIPLY", step(n, zz, ZC + C * 0.40), n.math("LESS_THAN", zz, ZC + C * 0.45))
    big = n.voronoi(18)
    small = n.voronoi(55)
    holes = n.math("MAXIMUM", n.math("LESS_THAN", big, 0.14), n.math("LESS_THAN", small, 0.10))
    yel = n.mix(holes, n.ramp(n.noise(10, 2), [(0.0, L([0.97, 0.80, 0.16])), (1.0, L([1.0, 0.88, 0.30]))]),
                L([0.62, 0.44, 0.04]))
    scrub = n.ramp(n.noise(70, 8), [(0.0, L([0.03, 0.18, 0.08])), (0.5, L([0.08, 0.36, 0.15])), (1.0, L([0.14, 0.48, 0.22]))])
    col = n.mix(green, yel, scrub)
    n.color(n.mix(glue, col, L([0.86, 0.74, 0.30])))
    n.bump(n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", 1.0, green), n.math("MULTIPLY", holes, -1.0)),
                  n.math("MULTIPLY", green, n.noise(90, 8))), 0.5)
    return bm, o.m, n.m, "菜瓜布海綿", "kitchen sponge"


# ---------- 焦糖巧克力棒（caramel_bar：亮面牛奶巧克力長條、表面一道道波紋；切面是巧克力殼包著上層金黃焦糖、下層帶花生碎的牛軋糖） ----------
def make_caramel_bar():
    A, B, C = 0.60, 0.19, 0.15
    ZC = C
    bm = superellipsoid(A, B, C, e=0.35, zc=ZC)
    o = NT("cbar_out", 0.2)
    ripple = o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 3.0, o.math("MULTIPLY", o.x, 28.0)))
    o.color(o.ramp(o.math("MULTIPLY_ADD", ripple, 0.2, o.noise(5, 3)),
                   [(0.0, L([0.30, 0.16, 0.08])), (1.0, L([0.42, 0.24, 0.12]))]))
    o.bump(o.math("MULTIPLY", ripple, step(o, o.z, ZC + C * 0.6)), 0.15)
    n = NT("cbar_in", 0.5)
    ax = n.math("DIVIDE", n.math("ABSOLUTE", n.x), A)
    ay = n.math("DIVIDE", n.math("ABSOLUTE", n.y), B)
    az = n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, ZC)), C)
    box = n.math("MAXIMUM", n.math("MULTIPLY", ax, 1.6), n.math("MAXIMUM", ay, az))
    shell = step(n, box, 0.84)
    caramel = step(n, n.math("MULTIPLY_ADD", n.noise(6, 2), 0.015, n.z), ZC + C * 0.05)
    carc = n.ramp(n.noise(8, 2), [(0.0, L([0.78, 0.42, 0.08])), (1.0, L([0.90, 0.56, 0.14]))])
    peanut = n.math("LESS_THAN", n.voronoi(22), 0.12)
    nougat = n.mix(peanut, n.ramp(n.noise(30, 3), [(0.0, L([0.86, 0.72, 0.52])), (1.0, L([0.92, 0.80, 0.60]))]),
                   L([0.70, 0.46, 0.22]))
    col = n.mix(caramel, nougat, carc)
    n.color(n.mix(shell, col, L([0.34, 0.18, 0.09])))
    n.link(n.math("MULTIPLY_ADD", n.math("MULTIPLY", caramel, n.math("SUBTRACT", 1.0, shell)), -0.35, 0.55),
           n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, caramel), n.math("MULTIPLY_ADD", peanut, 0.5, n.noise(50, 3))), 0.25)
    return bm, o.m, n.m, "焦糖巧克力棒", "caramel chocolate bar"


# ---------- 蛋糕棒棒球（cake_pop：粉紅糖衣小球、撒滿彩色糖針；切面是薄薄一圈粉紅糖衣，裡面是撒了彩色碎粒的香草蛋糕） ----------
def make_cake_pop():
    R = 0.32
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    rainbow = [(0.0, L([0.95, 0.25, 0.35])), (0.25, L([0.98, 0.80, 0.15])), (0.5, L([0.30, 0.75, 0.40])),
               (0.75, L([0.25, 0.55, 0.95])), (1.0, L([0.70, 0.35, 0.90]))]
    o = NT("cakepop_out", 0.25)
    spr = o.math("LESS_THAN", o.voronoi(40), 0.09)
    o.color(o.mix(spr, L([0.98, 0.62, 0.74]), o.ramp(o.noise(30, 1), rainbow)))
    o.bump(o.math("MULTIPLY", spr, 0.8), 0.3)
    n = NT("cakepop_in", 0.6)
    rn = n.math("MULTIPLY_ADD", n.noise(6, 2), 0.01, ell_rn(n, R, R, R, ZC))
    confetti = n.math("LESS_THAN", n.voronoi(30), 0.07)
    crumb = n.ramp(n.noise(25, 4), [(0.0, L([0.95, 0.86, 0.62])), (1.0, L([0.99, 0.93, 0.74]))])
    crumb = n.mix(confetti, crumb, n.ramp(n.noise(22, 1), rainbow))
    coat = step(n, rn, 0.92)
    n.color(n.mix(coat, crumb, L([0.98, 0.60, 0.72])))
    n.link(n.math("MULTIPLY_ADD", coat, -0.35, 0.6), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, coat), n.noise(60, 4)), 0.3)
    return bm, o.m, n.m, "蛋糕棒棒球", "cake pop"


# ---------- 2026-12-23 21:00 加（12 個）----------
def _bar_x(R, LEN, verts=160):
    """沿 X 軸躺著的圓柱（底部碰到 z=0）。"""
    bpy.ops.mesh.primitive_cylinder_add(radius=R, depth=LEN, vertices=verts)
    src = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bpy.data.objects.remove(src)
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, R))
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > 1e-4], cuts=8)
    return bm


# ---------- 樹幹蛋糕（yule_log：聖誕節的巧克力樹幹捲、表面叉子劃出的樹皮紋、撒糖粉；切面是巧克力蛋糕捲著白色鮮奶油的螺旋，外面一圈厚甘納許） ----------
def make_yule_log():
    R, LEN = 0.38, 1.15
    bm = _bar_x(R, LEN)
    o = NT("yule_out", 0.45)
    ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, R), o.y)
    ridge = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(1.5, 3), 5.0, o.math("MULTIPLY", ang, 18.0))))
    gan = o.ramp(o.math("MULTIPLY_ADD", ridge, 0.5, o.math("MULTIPLY", o.noise(8, 3), 0.5)),
                 [(0.0, L([0.16, 0.08, 0.04])), (1.0, L([0.32, 0.18, 0.09]))])
    sugar = o.math("MULTIPLY", step(o, o.z, R * 1.55), o.math("GREATER_THAN", o.noise(35, 4), 0.55))
    o.color(o.mix(sugar, gan, L([0.97, 0.96, 0.95])))
    o.bump(ridge, 0.5)
    n = NT("yule_in", 0.6)
    r = axis_r(n, "x", R, R)
    th = n.math("DIVIDE", n.math("ADD", n.math("ARCTAN2", n.math("SUBTRACT", n.z, R), n.y), math.pi), 2 * math.pi)
    spiral = n.math("FRACT", n.math("SUBTRACT", n.math("MULTIPLY", r, 3.5), th))
    cream = n.math("LESS_THAN", spiral, 0.30)
    sponge = n.ramp(n.noise(30, 3), [(0.0, L([0.30, 0.16, 0.08])), (1.0, L([0.40, 0.22, 0.11]))])
    col = n.mix(cream, sponge, L([0.98, 0.96, 0.91]))
    n.color(n.mix(step(n, r, 0.88), col, L([0.20, 0.10, 0.05])))
    n.link(n.math("MULTIPLY_ADD", step(n, r, 0.88), -0.3, 0.65), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", cream, 0.3), n.math("MULTIPLY", n.noise(80, 3), 0.4)), 0.25)
    return bm, o.m, n.m, "樹幹蛋糕", "yule log cake"


# ---------- 肉桂捲（cinnamon_roll：金黃的圓麵包、頂上看得到捲紋和白色糖霜；切面每一刀都看得到一圈圈肉桂糖夾層） ----------
def make_cinnamon_roll():
    R, H = 0.44, 0.30
    bm = mesh_cylinder(R, H, cuts=6)
    o = NT("cinroll_out", 0.55)
    r = o.math("DIVIDE", o.vec("LENGTH", o.vec("MULTIPLY", o.co, (1, 1, 0))), R)
    th = o.math("DIVIDE", o.math("ADD", o.math("ARCTAN2", o.y, o.x), math.pi), 2 * math.pi)
    spo = o.math("FRACT", o.math("SUBTRACT", o.math("MULTIPLY", r, 4.0), th))
    dough = o.ramp(o.math("MULTIPLY_ADD", o.noise(8, 3), 0.4, o.math("MULTIPLY", spo, 0.6)),
                   [(0.0, L([0.58, 0.32, 0.12])), (0.5, L([0.80, 0.54, 0.24])), (1.0, L([0.90, 0.68, 0.36]))])
    icing = o.math("MULTIPLY", step(o, o.z, H * 0.92),
                   o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 4.0, o.math("MULTIPLY", o.x, 22.0)))), 0.35))
    o.color(o.mix(icing, dough, L([0.98, 0.96, 0.92])))
    o.bump(o.math("MULTIPLY_ADD", spo, 0.5, o.math("MULTIPLY", icing, 0.5)), 0.4)
    n = NT("cinroll_in", 0.65)
    rn = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    thn = n.math("DIVIDE", n.math("ADD", n.math("ARCTAN2", n.y, n.x), math.pi), 2 * math.pi)
    sp = n.math("FRACT", n.math("SUBTRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(3, 2), 0.04, rn), 4.0), thn))
    cin = n.math("LESS_THAN", sp, 0.16)
    bread = n.ramp(n.noise(35, 3), [(0.0, L([0.94, 0.84, 0.64])), (1.0, L([0.98, 0.90, 0.72]))])
    cinc = n.ramp(n.noise(20, 3), [(0.0, L([0.38, 0.18, 0.07])), (1.0, L([0.52, 0.26, 0.10]))])
    col = n.mix(cin, bread, cinc)
    col = n.mix(step(n, n.z, H * 0.95), col, L([0.97, 0.95, 0.90]))
    n.color(n.mix(step(n, rn, 0.96), col, L([0.70, 0.44, 0.18])))
    n.bump(n.math("ADD", n.math("MULTIPLY", cin, -0.4), n.math("MULTIPLY", n.noise(70, 3), 0.4)), 0.3)
    return bm, o.m, n.m, "肉桂捲", "cinnamon roll"


# ---------- 年輪蛋糕（baumkuchen：外面一層白糖霜；切面是一圈一圈像樹木年輪的金黃蛋糕層，每層之間一條烤得較深的線） ----------
def make_baumkuchen():
    R, H = 0.46, 0.42
    bm = mesh_cylinder(R, H, cuts=8)
    o = NT("baum_out", 0.35)
    o.color(o.ramp(o.noise(12, 3), [(0.0, L([0.95, 0.93, 0.88])), (1.0, L([0.99, 0.98, 0.95]))]))
    o.bump(o.noise(30, 4), 0.15)
    n = NT("baum_in", 0.6)
    r = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    rw = n.math("MULTIPLY_ADD", n.noise(2.0, 3), 0.03, r)
    ring = n.math("FRACT", n.math("MULTIPLY", rw, 15.0))
    line = n.math("GREATER_THAN", ring, 0.82)
    cake = n.ramp(n.math("MULTIPLY_ADD", n.noise(30, 3), 0.3, n.math("MULTIPLY", ring, 0.7)),
                  [(0.0, L([0.98, 0.84, 0.46])), (1.0, L([0.94, 0.74, 0.34]))])
    col = n.mix(line, cake, L([0.62, 0.36, 0.12]))
    col = n.mix(n.math("LESS_THAN", r, 0.12), col, L([0.88, 0.64, 0.30]))
    n.color(n.mix(step(n, r, 0.96), col, L([0.97, 0.95, 0.90])))
    n.bump(n.math("ADD", n.math("MULTIPLY", line, -0.4), n.math("MULTIPLY", n.noise(80, 3), 0.3)), 0.25)
    return bm, o.m, n.m, "年輪蛋糕", "baumkuchen"


# ---------- 黑森林蛋糕（black_forest：外面鮮奶油抹面＋巧克力碎片；切面是三層深色巧克力蛋糕、夾白色鮮奶油和一顆顆暗紅酒漬櫻桃） ----------
def make_black_forest():
    R, H = 0.58, 0.56
    bm = mesh_cylinder(R, H, cuts=8)
    o = NT("bforest_out", 0.5)
    shav = o.math("MULTIPLY", o.math("LESS_THAN", o.math("DIVIDE", o.z, H), 0.45), o.math("GREATER_THAN", o.noise(18, 4), 0.52))
    top_c = o.math("MULTIPLY", step(o, o.z, H * 0.97), o.math("LESS_THAN", o.voronoi(6), 0.10))
    col = o.mix(shav, L([0.98, 0.96, 0.92]), L([0.22, 0.11, 0.05]))
    o.color(o.mix(top_c, col, L([0.50, 0.03, 0.06])))
    o.bump(o.math("MULTIPLY_ADD", shav, 0.6, o.math("MULTIPLY", o.noise(25, 4), 0.2)), 0.35)
    n = NT("bforest_in", 0.7)
    hz = n.math("MULTIPLY_ADD", n.noise(15, 2), 0.012, n.math("DIVIDE", n.z, H))
    sp, cr = L([0.22, 0.11, 0.06]), L([0.98, 0.96, 0.92])
    layers = n.ramp(hz, [(0.0, sp), (0.26, sp), (0.265, cr), (0.38, cr), (0.385, sp), (0.62, sp), (0.625, cr),
                         (0.74, cr), (0.745, sp), (0.94, sp), (0.945, cr), (1.0, cr)])
    cream_band = n.math("MAXIMUM", n.math("MULTIPLY", step(n, hz, 0.27), n.math("LESS_THAN", hz, 0.38)),
                        n.math("MULTIPLY", step(n, hz, 0.63), n.math("LESS_THAN", hz, 0.74)))
    cherry = n.math("MULTIPLY", cream_band, n.math("LESS_THAN", n.voronoi(9), 0.16))
    col = n.mix(cherry, layers, n.ramp(n.noise(20, 2), [(0.0, L([0.38, 0.02, 0.05])), (1.0, L([0.55, 0.05, 0.08]))]))
    r = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    n.color(n.mix(n.math("GREATER_THAN", r, R - 0.035), col, L([0.98, 0.96, 0.92])))
    n.link(n.math("MULTIPLY_ADD", cherry, -0.5, 0.7), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", cherry, 0.4), n.math("MULTIPLY", n.noise(90, 3), 0.3)), 0.25)
    return bm, o.m, n.m, "黑森林蛋糕", "black forest cake"


# ---------- 三明治（sandwich：方方的吐司；切面由下而上：吐司、火腿、起司、番茄、生菜、吐司，邊緣一圈烤色吐司邊） ----------
def make_sandwich():
    A, B, C = 0.46, 0.46, 0.24
    ZC = C
    bm = superellipsoid(A, B, C, e=0.25, zc=ZC)
    o = NT("sand_out", 0.75)
    o.color(o.ramp(o.noise(10, 4), [(0.0, L([0.66, 0.40, 0.16])), (1.0, L([0.82, 0.56, 0.26]))]))
    o.bump(o.noise(45, 6), 0.4)
    n = NT("sand_in", 0.6)
    hz = n.math("MULTIPLY_ADD", n.noise(7, 3), 0.035, n.math("DIVIDE", n.z, 2 * C))
    bread = n.ramp(n.noise(40, 3), [(0.0, L([0.96, 0.90, 0.76])), (1.0, L([0.99, 0.95, 0.84]))])
    pores = n.math("LESS_THAN", n.voronoi(70), 0.08)
    bread = n.mix(pores, bread, L([0.86, 0.78, 0.60]))
    mid = n.math("MULTIPLY", step(n, n.z, 2 * C * 0.30), n.math("LESS_THAN", n.z, 2 * C * 0.70))
    hz2 = n.math("DIVIDE", n.math("SUBTRACT", hz, 0.30), 0.40)
    col = n.mix(mid, bread, n.ramp(hz2, [(0.0, L([0.92, 0.58, 0.56])), (0.25, L([0.92, 0.58, 0.56])),
                                          (0.26, L([0.99, 0.80, 0.22])), (0.45, L([0.99, 0.80, 0.22])),
                                          (0.46, L([0.86, 0.14, 0.10])), (0.72, L([0.86, 0.14, 0.10])),
                                          (0.73, L([0.36, 0.72, 0.20])), (1.0, L([0.42, 0.78, 0.26]))]))
    ax = n.math("DIVIDE", n.math("ABSOLUTE", n.x), A)
    ay = n.math("DIVIDE", n.math("ABSOLUTE", n.y), B)
    crust = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, mid), step(n, n.math("MAXIMUM", ax, ay), 0.92))
    n.color(n.mix(crust, col, L([0.72, 0.46, 0.20])))
    n.link(n.math("MULTIPLY_ADD", mid, -0.3, 0.7), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", pores, -0.3), n.math("MULTIPLY", n.noise(60, 4), 0.3)), 0.25)
    return bm, o.m, n.m, "三明治", "sandwich"


# ---------- 鉛筆（pencil：六角形黃色鉛筆、一頭金屬套＋粉紅橡皮擦；切面是淺色木頭中間一根黑色筆芯，橡皮擦那頭是整塊粉紅） ----------
def make_pencil():
    R, LEN = 0.14, 1.25
    bm = _bar_x(R, LEN, verts=6)
    o = NT("pencil_out", 0.35)
    ex = o.math("DIVIDE", o.x, LEN / 2)
    eraser = step(o, ex, 0.86)
    ferrule = o.math("MULTIPLY", step(o, ex, 0.72), o.math("LESS_THAN", ex, 0.86))
    groove = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", o.x, 160.0)))
    paint = o.ramp(o.noise(20, 2), [(0.0, L([0.98, 0.76, 0.06])), (1.0, L([1.0, 0.82, 0.14]))])
    col = o.mix(ferrule, paint, o.mix(groove, L([0.62, 0.62, 0.60]), L([0.85, 0.85, 0.82])))
    o.color(o.mix(eraser, col, L([0.96, 0.52, 0.58])))
    o.link(o.math("MULTIPLY_ADD", eraser, 0.5, o.math("MULTIPLY_ADD", ferrule, -0.15, 0.3)), o.p.inputs["Roughness"])
    o.link(ferrule, o.p.inputs["Metallic"])
    o.bump(o.math("MULTIPLY", ferrule, groove), 0.3)
    n = NT("pencil_in", 0.6)
    exn = n.math("DIVIDE", n.x, LEN / 2)
    r = axis_r(n, "x", R, R)
    core = n.math("LESS_THAN", r, 0.26)
    grain = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(3, 2), 2.0, n.math("MULTIPLY", r, 9.0)))
    wood = n.ramp(n.math("MULTIPLY_ADD", grain, 0.5, n.math("MULTIPLY", n.noise(30, 3), 0.5)),
                  [(0.0, L([0.90, 0.72, 0.52])), (1.0, L([0.82, 0.60, 0.40]))])
    col = n.mix(core, wood, L([0.10, 0.10, 0.11]))
    col = n.mix(step(n, r, 0.90), col, L([0.98, 0.78, 0.08]))
    col = n.mix(n.math("MULTIPLY", step(n, exn, 0.72), n.math("LESS_THAN", exn, 0.86)), col, L([0.78, 0.78, 0.76]))
    n.color(n.mix(step(n, exn, 0.86), col, L([0.95, 0.55, 0.60])))
    n.link(n.math("MULTIPLY_ADD", core, -0.35, 0.65), n.p.inputs["Roughness"])
    n.bump(n.math("MULTIPLY", n.math("SUBTRACT", 1.0, core), grain), 0.2)
    return bm, o.m, n.m, "鉛筆", "pencil"


# ---------- 綠松石（turquoise：不規則的原礦、天藍到藍綠色，布滿蜘蛛網一樣的深褐色礦脈；切開後礦脈一路貫穿） ----------
def make_turquoise():
    A, B, C = 0.48, 0.38, 0.32
    ZC = C * 0.95

    def lump(u, y, z):
        k = 1 + 0.10 * math.sin(3 * u + 1.0) * math.sin(2 * y + 0.5) + 0.06 * math.sin(5 * z + 2 * u)
        return (A * u * k, B * y * k, ZC + C * z * k)
    bm = mesh_from_sphere(lump, seg=160)

    def body(m):
        veins = m.math("LESS_THAN", m.math("ABSOLUTE", m.math("SUBTRACT", m.noise(5, 6), 0.5)), 0.018)
        veins2 = m.math("LESS_THAN", m.math("ABSOLUTE", m.math("SUBTRACT", m.noise(11, 4), 0.5)), 0.010)
        stone = m.ramp(m.math("MULTIPLY_ADD", m.noise(3, 3), 0.7, m.math("MULTIPLY", m.noise(14, 2), 0.3)),
                       [(0.0, L([0.18, 0.62, 0.62])), (0.5, L([0.30, 0.74, 0.76])), (1.0, L([0.46, 0.82, 0.84]))])
        v = m.math("MAXIMUM", veins, veins2)
        m.color(m.mix(v, stone, L([0.26, 0.16, 0.08])))
        m.bump(m.math("MULTIPLY", v, -1.0), 0.3)
    o = NT("turq_out", 0.55)
    body(o)
    n = NT("turq_in", 0.25)
    body(n)
    return bm, o.m, n.m, "綠松石", "turquoise"


# ---------- 紫水晶（amethyst：打磨過的雪佛龍紫水晶；切面是一層層 V 字形的深紫、淡紫、白色條紋） ----------
def make_amethyst():
    A, B, C = 0.50, 0.34, 0.30
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z), seg=160)

    def body(m):
        v = m.math("MULTIPLY_ADD", m.math("ABSOLUTE", m.x), 1.2, m.z)                 # V 字形
        band = m.math("FRACT", m.math("MULTIPLY_ADD", m.noise(3, 3), 0.25, m.math("MULTIPLY", v, 9.0)))
        m.color(m.ramp(band, [(0.0, L([0.30, 0.10, 0.48])), (0.35, L([0.52, 0.28, 0.70])),
                              (0.62, L([0.78, 0.66, 0.88])), (0.80, L([0.96, 0.94, 0.97])), (1.0, L([0.36, 0.14, 0.54]))]))
        m.bump(m.noise(40, 3), 0.05)
    o = NT("amethyst_out", 0.12)
    body(o)
    n = NT("amethyst_in", 0.18)
    body(n)
    sss(n.m, 0.15, (0.06, 0.04, 0.08))
    return bm, o.m, n.m, "紫水晶", "amethyst"


# ---------- 巧克力豆餅乾（choc_chip_cookie：厚厚的軟餅乾、表面有裂痕和融化的巧克力豆；切面是邊緣金黃、中間比較淺的濕潤麵團，滿滿大塊巧克力） ----------
def make_choc_chip_cookie():
    R, C = 0.46, 0.15
    ZC = C

    def ck(u, y, z):
        k = 1 + 0.04 * math.sin(6 * math.atan2(y, u + 1e-9))
        return (R * u * k, R * y * k, ZC + C * (z if z > 0 else 0.7 * z))
    bm = mesh_from_sphere(ck, seg=160)
    o = NT("cookie_out", 0.7)
    cracks = o.math("LESS_THAN", o.voronoi(7), 0.07)
    base = o.ramp(o.math("MULTIPLY_ADD", o.noise(9, 4), 0.6, o.math("MULTIPLY", o.noise(2, 2), 0.4)),
                  [(0.0, L([0.62, 0.38, 0.14])), (0.5, L([0.78, 0.52, 0.22])), (1.0, L([0.88, 0.66, 0.32]))])
    chip_o = o.math("GREATER_THAN", o.noise(6, 2), 0.64)
    col = o.mix(cracks, base, L([0.92, 0.76, 0.46]))
    o.color(o.mix(chip_o, col, L([0.18, 0.09, 0.04])))
    o.link(o.math("MULTIPLY_ADD", chip_o, -0.45, 0.7), o.p.inputs["Roughness"])
    o.bump(o.math("MULTIPLY_ADD", cracks, -0.6, o.math("MULTIPLY_ADD", chip_o, 0.4, o.noise(30, 5))), 0.5)
    n = NT("cookie_in", 0.75)
    rn = ell_rn(n, R, R, C, ZC)
    chip = n.math("GREATER_THAN", n.noise(6, 2), 0.64)
    dough = n.ramp(n.math("MULTIPLY_ADD", n.noise(25, 3), 0.2, n.math("MULTIPLY", rn, 0.8)),
                   [(0.0, L([0.92, 0.78, 0.52])), (0.7, L([0.86, 0.66, 0.38])), (1.0, L([0.70, 0.46, 0.20]))])
    oats = n.math("LESS_THAN", n.voronoi(60), 0.08)
    dough = n.mix(oats, dough, L([0.80, 0.60, 0.34]))
    n.color(n.mix(chip, dough, n.ramp(n.noise(30, 2), [(0.0, L([0.16, 0.08, 0.04])), (1.0, L([0.24, 0.12, 0.06]))])))
    n.link(n.math("MULTIPLY_ADD", chip, -0.45, 0.75), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", oats, -0.4), n.math("MULTIPLY", n.noise(70, 3), 0.4)), 0.3)
    return bm, o.m, n.m, "巧克力豆餅乾", "chocolate chip cookie"


# ---------- 義大利水果麵包（panettone：高高的圓筒、頂上烤成深褐色的蘑菇頭；切面是金黃鬆軟、拉絲的麵包，散落葡萄乾和橘色糖漬橙皮） ----------
def make_panettone():
    R, HL, HD = 0.40, 0.48, 0.24

    def pt(u, y, z):
        rr = math.hypot(u, y)
        if z <= 0:                                                   # 下半部：直直的圓筒、底部平
            f = rr ** -0.6 if rr > 1e-9 else 0.0
            return (R * u * f, R * y * f, HL * (1 - (-z) ** 3))
        return (R * u, R * y, HL + HD * z)                           # 上半部：圓頂
    bm = mesh_from_sphere(pt, seg=160, rings=80)
    o = NT("panet_out", 0.6)
    dome = step(o, o.z, HL)
    top = o.ramp(o.math("MULTIPLY_ADD", o.noise(8, 4), 0.6, o.math("MULTIPLY", o.noise(2, 2), 0.4)),
                 [(0.0, L([0.30, 0.15, 0.05])), (0.5, L([0.45, 0.24, 0.08])), (1.0, L([0.58, 0.34, 0.12]))])
    paper = o.ramp(o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 40.0))),
                   [(0.0, L([0.60, 0.40, 0.20])), (1.0, L([0.72, 0.52, 0.28]))])
    o.color(o.mix(dome, paper, top))
    o.bump(o.math("MULTIPLY_ADD", dome, o.noise(20, 6), o.math("MULTIPLY", o.math("SUBTRACT", 1.0, dome), 0.2)), 0.5)
    n = NT("panet_in", 0.7)
    holes = n.math("LESS_THAN", n.voronoi(35), 0.13)
    crumb = n.ramp(n.noise(30, 3), [(0.0, L([0.98, 0.84, 0.48])), (1.0, L([1.0, 0.90, 0.58]))])
    crumb = n.mix(holes, crumb, L([0.86, 0.68, 0.32]))
    rais = n.math("GREATER_THAN", n.noise(9, 2), 0.70)
    peel = n.math("LESS_THAN", n.noise(8, 2), 0.29)
    col = n.mix(rais, crumb, L([0.22, 0.08, 0.06]))
    col = n.mix(peel, col, L([0.96, 0.48, 0.08]))
    r = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    crust = n.math("MAXIMUM", n.math("MULTIPLY", n.math("LESS_THAN", n.z, HL), step(n, r, 0.95)),
                   step(n, n.z, HL + HD * 0.88))
    n.color(n.mix(crust, col, L([0.50, 0.28, 0.10])))
    n.link(n.math("MULTIPLY_ADD", n.math("MAXIMUM", rais, peel), -0.4, 0.7), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", holes, -0.6), n.math("MULTIPLY", n.noise(70, 3), 0.3)), 0.35)
    return bm, o.m, n.m, "義大利水果麵包", "panettone"


# ---------- 布里起司（brie：矮矮的圓餅、毛茸茸的白色外皮；切面是一圈白皮包著奶油色起司，越靠中間越軟、越亮） ----------
def make_brie():
    R, H = 0.50, 0.22
    bm = mesh_cylinder(R, H, cuts=4)
    o = NT("brie_out", 0.95)
    o.color(o.ramp(o.noise(25, 6), [(0.0, L([0.90, 0.88, 0.82])), (0.6, L([0.97, 0.96, 0.92])), (1.0, L([0.99, 0.99, 0.97]))]))
    o.bump(o.noise(60, 8), 0.5)
    n = NT("brie_in", 0.4)
    r = n.math("DIVIDE", n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0))), R)
    dz = n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", n.z, H / 2)), H / 2)
    edge = n.math("MAXIMUM", n.math("MULTIPLY", r, 1.0), dz)
    rind = step(n, n.math("MULTIPLY_ADD", n.noise(20, 3), 0.02, edge), 0.965)
    goo = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(4, 2), 0.15, dz), 0.45)
    paste = n.ramp(n.math("MULTIPLY_ADD", n.noise(10, 2), 0.3, n.math("MULTIPLY", edge, 0.7)),
                   [(0.0, L([0.96, 0.74, 0.32])), (0.7, L([0.97, 0.82, 0.48])), (1.0, L([0.96, 0.86, 0.60]))])
    holes = n.math("LESS_THAN", n.voronoi(45), 0.05)
    paste = n.mix(holes, paste, L([0.84, 0.66, 0.30]))
    n.color(n.mix(rind, paste, L([0.97, 0.96, 0.92])))
    n.link(n.math("MULTIPLY_ADD", rind, 0.5, n.math("MULTIPLY_ADD", goo, -0.2, 0.4)), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", holes, -0.4), n.math("MULTIPLY", rind, n.noise(60, 6))), 0.3)
    sss(n.m, 0.25, (0.08, 0.07, 0.04))
    return bm, o.m, n.m, "布里起司", "brie cheese"


# ---------- 銅鑼燒（dorayaki：兩片金褐色鬆餅夾起來，中間鼓鼓的；切面是上下兩層蓬鬆鬆餅、外緣烤色，中間厚厚一層紅豆餡，看得到整顆的豆子） ----------
def make_dorayaki():
    R, C = 0.46, 0.17
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + C * z), seg=160)
    o = NT("dora_out", 0.5)
    nz = o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), C)
    seam = o.math("LESS_THAN", o.math("ABSOLUTE", nz), 0.10)
    face = o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 3), 0.4, o.math("MULTIPLY", o.math("ABSOLUTE", nz), 0.6)),
                  [(0.0, L([0.80, 0.56, 0.26])), (0.5, L([0.62, 0.34, 0.12])), (1.0, L([0.50, 0.26, 0.08]))])
    o.color(o.mix(seam, face, L([0.94, 0.78, 0.48])))
    o.bump(o.noise(40, 4), 0.2)
    n = NT("dora_in", 0.65)
    nzn = n.math("DIVIDE", n.math("SUBTRACT", n.math("MULTIPLY_ADD", n.noise(5, 2), 0.02, n.z), ZC), C)
    rn = ell_rn(n, R, R, C, ZC)
    bean = n.math("LESS_THAN", n.math("ABSOLUTE", nzn), n.math("MULTIPLY_ADD", rn, -0.40, 0.48))
    pores = n.math("LESS_THAN", n.voronoi(80), 0.07)
    cake = n.ramp(n.noise(30, 3), [(0.0, L([0.96, 0.82, 0.52])), (1.0, L([0.99, 0.88, 0.62]))])
    cake = n.mix(pores, cake, L([0.88, 0.70, 0.40]))
    whole = n.math("LESS_THAN", n.voronoi(22), 0.14)
    paste = n.ramp(n.noise(25, 3), [(0.0, L([0.20, 0.07, 0.07])), (1.0, L([0.30, 0.11, 0.10]))])
    paste = n.mix(whole, paste, L([0.38, 0.12, 0.12]))
    col = n.mix(bean, cake, paste)
    n.color(n.mix(step(n, rn, 0.95), col, L([0.58, 0.32, 0.10])))
    n.link(n.math("MULTIPLY_ADD", bean, -0.3, 0.7), n.p.inputs["Roughness"])
    n.bump(n.math("ADD", n.math("MULTIPLY", whole, 0.4), n.math("MULTIPLY", pores, -0.3)), 0.3)
    return bm, o.m, n.m, "銅鑼燒", "dorayaki"


# ========== 2026-12-25 15:00 加：切面顏色鮮豔、有放射／瓣／種子／年輪結構的蔬果為主，加 1 顆分層球、1 顆寶石 ==========

# ---------- 黃金奇異果（光滑古銅皮、金黃果肉、黑籽一圈、淡黃放射芯） ----------
def make_gold_kiwi():
    A, B = 0.56, 0.41
    ZC = B * 0.97
    bm = mesh_from_sphere(lambda u, y, z: (A * u * (1 + 0.06 * abs(u) ** 6), B * y * (1 - 0.12 * abs(u) ** 4), ZC + B * z * (1 - 0.12 * abs(u) ** 4)))
    o = NT("gkiwi_skin", 0.55)
    o.color(o.ramp(o.noise(9, 4), [(0.0, L([0.48, 0.32, 0.14])), (1.0, L([0.62, 0.44, 0.20]))]))
    o.bump(o.noise(160, 2), 0.25)
    n = NT("gkiwi_in", 0.25)
    rn = ell_rn(n, A, B, B, ZC)
    ra = axis_r(n, "x", ZC, B)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    rays = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 16.0)))
    flesh = n.ramp(n.math("MULTIPLY_ADD", rays, 0.22, ra),
                   [(0.0, L([1.0, 0.97, 0.78])), (0.22, L([0.99, 0.92, 0.55])), (0.30, L([0.99, 0.80, 0.12])),
                    (0.75, L([0.98, 0.74, 0.06])), (1.0, L([0.94, 0.70, 0.08]))])
    ring = n.math("MULTIPLY", step(n, ra, 0.25), n.math("LESS_THAN", ra, 0.38))
    seeds = n.math("MULTIPLY", ring, n.math("LESS_THAN", n.voronoi(36), 0.11))
    col = n.mix(seeds, flesh, L([0.05, 0.04, 0.03]))
    n.color(n.mix(step(n, rn, 0.965), col, L([0.60, 0.45, 0.18])))
    sss(n.m, 0.3, (0.10, 0.08, 0.02))
    n.bump(n.noise(70), 0.2)
    return bm, o.m, n.m, "黃金奇異果", "golden kiwi"


# ---------- 粉紅檸檬（綠黃條紋皮、粉紅果肉，跟檸檬同形） ----------
def make_pink_lemon():
    A, R = 0.60, 0.43
    ZC = R * 0.95

    def lemon(u, y, z):
        tip = 1 - 0.55 * abs(u) ** 6
        return (A * u * (1 + 0.1 * abs(u) ** 8), R * y * tip, ZC + R * 0.95 * z * tip)
    bm = mesh_from_sphere(lemon)
    o = NT("plemon_peel", 0.4)
    ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    stripe = o.math("GREATER_THAN", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 1.5, o.math("MULTIPLY", ang, 5.0))), 0.25)
    o.color(o.mix(stripe, o.ramp(o.noise(8, 3), [(0.0, L([0.98, 0.84, 0.18])), (1.0, L([1.0, 0.90, 0.30]))]),
                  L([0.40, 0.58, 0.14])))
    o.bump(o.math("ADD", o.voronoi(80), o.math("MULTIPLY", o.noise(30), 0.3)), 0.25)
    n = NT("plemon_in", 0.3)
    rn = ell_rn(n, A, R, R * 0.95, ZC)
    ang2 = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang2, 5.0)))
    ra = axis_r(n, "x", ZC, R)
    memb = n.math("MAXIMUM", n.math("LESS_THAN", seg, 0.05), n.math("LESS_THAN", ra, 0.09))
    juice = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(30), 0.6, n.math("MULTIPLY", n.noise(12), 0.3)),
                   [(0.0, L([0.99, 0.66, 0.70])), (1.0, L([0.94, 0.44, 0.52]))])
    flesh = n.mix(memb, juice, L([1.0, 0.94, 0.88]))
    n.color(n.mix(step(n, rn, 0.95), n.mix(step(n, rn, 0.87), flesh, L([1.0, 0.95, 0.86])), L([0.96, 0.86, 0.24])))
    n.bump(n.voronoi(30), 0.3)
    sss(n.m, 0.15)
    return bm, o.m, n.m, "粉紅檸檬", "pink lemon"


# ---------- 紅柚（大顆、黃綠皮、超厚白色中果皮、16 瓣粉紅果肉） ----------
def make_pomelo():
    R = 0.62
    ZC = R * 0.90

    def pom(u, y, z):
        k = 1 - 0.18 * max(0.0, z) ** 3
        return (R * u * k, R * y * k, ZC + R * 0.90 * z * (1 + 0.12 * max(0.0, z) ** 2))
    bm = mesh_from_sphere(pom)
    o = NT("pomelo_peel", 0.45)
    o.color(o.ramp(o.noise(4, 4), [(0.0, L([0.72, 0.80, 0.22])), (1.0, L([0.92, 0.88, 0.36]))]))
    o.bump(o.math("ADD", o.voronoi(60), o.math("MULTIPLY", o.noise(25), 0.3)), 0.2)
    n = NT("pomelo_in", 0.32)
    rn = ell_rn(n, R, R, R * 0.90, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 8.0)))
    memb = n.math("MAXIMUM", n.math("LESS_THAN", seg, 0.045), n.math("LESS_THAN", rn, 0.12))
    juice = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(18), 0.7, n.math("MULTIPLY", n.noise(10), 0.3)),
                   [(0.0, L([0.99, 0.62, 0.58])), (0.6, L([0.95, 0.46, 0.46])), (1.0, L([0.88, 0.34, 0.38]))])
    flesh = n.mix(memb, juice, L([1.0, 0.95, 0.90]))
    pith = n.ramp(n.math("MULTIPLY_ADD", n.noise(20, 3), 0.15, rn), [(0.0, L([1.0, 0.97, 0.92])), (1.0, L([0.97, 0.94, 0.86]))])
    col = n.mix(step(n, rn, 0.74), flesh, pith)
    n.color(n.mix(step(n, rn, 0.965), col, L([0.80, 0.84, 0.28])))
    sss(n.m, 0.2, (0.08, 0.05, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", n.voronoi(18), n.math("LESS_THAN", rn, 0.74)), n.math("MULTIPLY", n.noise(60), 0.2)), 0.25)
    return bm, o.m, n.m, "紅柚", "pomelo"


# ---------- 黃肉西瓜（同西瓜的條紋皮，切面是亮黃果肉＋黑籽） ----------
def make_yellow_watermelon():
    A, B = 0.78, 0.55
    ZC = B * 0.96
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + B * z))
    o = NT("ymelon_out", 0.35)
    n_ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    w = o.math("SINE", o.math("ADD", o.math("MULTIPLY", n_ang, 8.0), o.math("MULTIPLY", o.noise(4, 6), 3.0)))
    o.color(o.ramp(w, [(0.0, L([0.05, 0.22, 0.06])), (0.45, L([0.07, 0.28, 0.08])), (0.6, L([0.30, 0.55, 0.20])), (1.0, L([0.36, 0.60, 0.24]))]))
    o.bump(o.noise(40), 0.05)
    n = NT("ymelon_in", 0.55)
    q = n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (1 / A, 1 / B, 1 / B))
    rn = n.vec("LENGTH", q)
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(25), 0.01, rn),
                   [(0.0, L([1.0, 0.80, 0.10])), (0.84, L([1.0, 0.86, 0.28])), (0.88, L([0.97, 0.94, 0.78])),
                    (0.95, L([0.70, 0.85, 0.55])), (0.965, L([0.07, 0.30, 0.08])), (1.0, L([0.05, 0.22, 0.06]))])
    sparkle = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(40), 0.25), n.math("LESS_THAN", rn, 0.84))
    flesh = n.mix(n.math("MULTIPLY", sparkle, 0.25), flesh, L([1.0, 0.92, 0.55]))
    seed = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(9), 0.07),
                  n.math("MULTIPLY", n.math("GREATER_THAN", rn, 0.42), n.math("LESS_THAN", rn, 0.78)))
    n.color(n.mix(seed, flesh, L([0.04, 0.03, 0.03])))
    sss(n.m, 0.2, (0.10, 0.08, 0.02))
    n.bump(n.noise(80), 0.2)
    return bm, o.m, n.m, "黃肉西瓜", "yellow watermelon"


# ---------- 紅肉火龍果（洋紅鱗片皮；切面整片深洋紅果肉＋密密的小黑籽） ----------
def make_red_dragonfruit():
    A, B = 0.56, 0.43
    ZC = B * 0.97
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + B * z))
    o = NT("rdragon_skin", 0.35)
    v = o.voronoi(4)
    o.color(o.ramp(v, [(0.0, L([0.92, 0.10, 0.40])), (0.75, L([0.82, 0.06, 0.34])), (0.88, L([0.75, 0.55, 0.20])), (1.0, L([0.45, 0.70, 0.15]))]))
    o.bump(v, 0.4)
    n = NT("rdragon_in", 0.3)
    rn = ell_rn(n, A, B, B, ZC)
    seeds = n.math("LESS_THAN", n.voronoi(42), 0.09)
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(6, 3), 0.6, n.math("MULTIPLY", rn, 0.4)),
                   [(0.0, L([0.62, 0.02, 0.32])), (0.5, L([0.75, 0.04, 0.40])), (1.0, L([0.85, 0.10, 0.48]))])
    flesh = n.mix(seeds, flesh, L([0.04, 0.02, 0.03]))
    col = n.mix(step(n, rn, 0.90), flesh, L([0.96, 0.60, 0.72]))
    n.color(n.mix(step(n, rn, 0.95), col, L([0.90, 0.12, 0.42])))
    sss(n.m, 0.3, (0.12, 0.03, 0.06))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.5), n.math("MULTIPLY", n.noise(80), 0.2)), 0.15)
    return bm, o.m, n.m, "紅肉火龍果", "red dragon fruit"


# ---------- 紅甜菜根（深紫紅皮；切面是一圈圈深淺洋紅的年輪） ----------
def make_beetroot():
    R = 0.46
    ZC = R * 0.95

    def beet(u, y, z):
        k = 1 - 0.32 * max(0.0, -z) ** 2
        return (R * u * k, R * y * k, ZC + R * 0.95 * z * (1 + 0.28 * max(0.0, -z) ** 2))
    bm = mesh_from_sphere(beet)
    o = NT("rbeet_skin", 0.5)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.28, 0.04, 0.10])), (1.0, L([0.42, 0.08, 0.16]))]))
    o.bump(o.noise(35, 4), 0.3)
    n = NT("rbeet_in", 0.25)
    rn = ell_rn(n, R, R, R * 0.95, ZC)
    rings = n.math("FRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(2.5, 2), 0.04, rn), 8.0))
    col = n.ramp(rings, [(0.0, L([0.82, 0.18, 0.42])), (0.35, L([0.62, 0.04, 0.26])), (0.75, L([0.50, 0.02, 0.20])), (1.0, L([0.82, 0.18, 0.42]))])
    n.color(n.mix(step(n, rn, 0.95), col, L([0.35, 0.05, 0.14])))
    n.link(n.math("MULTIPLY_ADD", rings, 0.1, 0.18), n.p.inputs["Roughness"])
    sss(n.m, 0.3, (0.1, 0.03, 0.05))
    n.bump(n.noise(80, 2), 0.12)
    return bm, o.m, n.m, "甜菜根", "beetroot"


# ---------- 仙人掌果（橢圓、綠轉紅皮帶小刺點；切面亮洋紅果肉＋一顆顆黑籽，外圈一層綠白皮） ----------
def make_prickly_pear():
    A, B = 0.54, 0.38
    ZC = B * 0.98
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y * (1 - 0.15 * max(0.0, -u) ** 2), ZC + B * z * (1 - 0.15 * max(0.0, -u) ** 2)))
    o = NT("ppear_skin", 0.5)
    fx = o.math("MULTIPLY_ADD", o.noise(3, 3), 0.4, o.math("MULTIPLY_ADD", o.x, 1.0 / (2 * A), 0.5))
    skin = o.ramp(fx, [(0.0, L([0.40, 0.55, 0.15])), (0.45, L([0.75, 0.35, 0.15])), (1.0, L([0.78, 0.10, 0.25]))])
    dots = o.math("LESS_THAN", o.voronoi(14), 0.07)
    o.color(o.mix(dots, skin, L([0.90, 0.80, 0.45])))
    o.bump(o.math("SUBTRACT", 1.0, o.math("MINIMUM", o.math("DIVIDE", o.voronoi(14), 0.08), 1.0)), 0.5)
    n = NT("ppear_in", 0.25)
    rn = ell_rn(n, A, B, B, ZC)
    seeds = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(16), 0.12), n.math("LESS_THAN", rn, 0.78))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(6, 3), 0.5, n.math("MULTIPLY", rn, 0.5)),
                   [(0.0, L([0.90, 0.08, 0.45])), (0.6, L([0.96, 0.16, 0.52])), (1.0, L([0.98, 0.30, 0.58]))])
    flesh = n.mix(seeds, flesh, L([0.10, 0.06, 0.05]))
    col = n.mix(step(n, rn, 0.88), flesh, L([0.80, 0.85, 0.55]))
    n.color(n.mix(step(n, rn, 0.96), col, L([0.60, 0.30, 0.18])))
    sss(n.m, 0.35, (0.12, 0.03, 0.06))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.6), n.math("MULTIPLY", n.noise(60), 0.2)), 0.2)
    return bm, o.m, n.m, "仙人掌果", "prickly pear"


# ---------- 樹番茄（蛋形、亮紅皮；切面橘紅果肉，中間兩室深紫果膠＋黑籽） ----------
def make_tamarillo():
    A, B = 0.40, 0.40
    C = 0.56
    ZC = C

    def tam(u, y, z):
        k = 1 - 0.28 * max(0.0, z) ** 2
        return (A * u * k, B * y * k, ZC + C * z)
    bm = mesh_from_sphere(tam, seg=160)
    o = NT("tama_skin", 0.12)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.62, 0.04, 0.04])), (1.0, L([0.82, 0.10, 0.06]))]))
    o.bump(o.noise(30), 0.03)
    n = NT("tama_in", 0.2)
    rn = ell_rn(n, A, B, C, ZC)
    # 兩個子房：左右對稱的兩顆橢圓
    l1 = n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (-0.15, 0, ZC)), (1 / 0.13, 1 / 0.26, 1 / 0.40)))
    l2 = n.vec("LENGTH", n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0.15, 0, ZC)), (1 / 0.13, 1 / 0.26, 1 / 0.40)))
    loc = n.math("MAXIMUM", n.math("LESS_THAN", l1, 1.0), n.math("LESS_THAN", l2, 1.0))
    seeds = n.math("MULTIPLY", loc, n.math("LESS_THAN", n.voronoi(30), 0.13))
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(8, 3), 0.3, rn), [(0.0, L([0.98, 0.50, 0.10])), (0.7, L([0.95, 0.38, 0.08])), (1.0, L([0.90, 0.30, 0.06]))])
    gel = n.ramp(n.noise(10, 3), [(0.0, L([0.35, 0.03, 0.12])), (1.0, L([0.50, 0.06, 0.18]))])
    col = n.mix(seeds, n.mix(loc, flesh, gel), L([0.08, 0.03, 0.05]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.70, 0.06, 0.05])))
    n.link(n.math("MULTIPLY_ADD", loc, -0.12, 0.28), n.p.inputs["Roughness"])
    sss(n.m, 0.25, (0.15, 0.05, 0.03))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.5), n.math("MULTIPLY", n.noise(60), 0.15)), 0.2)
    return bm, o.m, n.m, "樹番茄", "tamarillo"


# ---------- 綠高麗菜（皺皺的淺綠葉；切面一層層彎曲的白綠葉脈＋白色菜心） ----------
def make_green_cabbage():
    R = 0.52
    ZC = R * 0.90
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * 0.90 * z))
    o = NT("gcab_leaf", 0.4)
    ang = o.math("ARCTAN2", o.y, o.x)
    vein = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 2), 2.0, o.math("MULTIPLY", ang, 7.0)))), 0.06)
    o.color(o.mix(vein, o.ramp(o.noise(5, 3), [(0.0, L([0.50, 0.70, 0.30])), (1.0, L([0.68, 0.82, 0.45]))]), L([0.88, 0.94, 0.78])))
    o.bump(o.math("ADD", o.math("MULTIPLY", vein, 0.5), o.noise(25, 5)), 0.3)
    n = NT("gcab_in", 0.4)
    rn = ell_rn(n, R, R, R * 0.90, ZC)
    wob = n.math("MULTIPLY_ADD", n.noise(2.2, 3), 0.30, rn)
    wob = n.math("MULTIPLY_ADD", n.noise(6.0, 4), 0.12, wob)
    layer = n.math("FRACT", n.math("MULTIPLY", wob, 13.0))
    pale = n.math("LESS_THAN", layer, 0.28)
    green = n.ramp(n.math("MULTIPLY_ADD", n.noise(9), 0.2, rn), [(0.0, L([0.86, 0.92, 0.62])), (0.6, L([0.72, 0.86, 0.42])), (1.0, L([0.55, 0.76, 0.30]))])
    col = n.mix(pale, green, L([0.97, 0.98, 0.90]))
    rxy = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    core = n.math("MULTIPLY", n.math("LESS_THAN", rxy, n.math("MULTIPLY_ADD", n.math("SUBTRACT", ZC + 0.15, n.z), 0.25, 0.03)),
                  n.math("LESS_THAN", n.z, ZC + 0.15))
    col = n.mix(core, col, L([0.96, 0.97, 0.86]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.55, 0.74, 0.32])))
    sss(n.m, 0.2, (0.06, 0.08, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", pale, 0.3), n.noise(80)), 0.15)
    return bm, o.m, n.m, "高麗菜", "green cabbage"


# ---------- 紅毛丹（紅色毛刺外殼；切面半透明白果肉＋中間一顆米色大籽） ----------
def make_rambutan():
    A, B, C = 0.40, 0.38, 0.42
    ZC = C * 1.04

    def ram(u, y, z):
        th = math.atan2(y, u)
        ph = math.acos(max(-1.0, min(1.0, z)))
        h = abs(math.sin(9 * th) * math.sin(8 * ph)) ** 4
        k = 1 + 0.10 * h * math.sin(ph)
        return (A * u * k, B * y * k, ZC + C * z * k)
    bm = mesh_from_sphere(ram, seg=160)
    o = NT("ramb_skin", 0.55)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(5, 3), 0.6, o.math("MULTIPLY", o.noise(30, 2), 0.4)),
                   [(0.0, L([0.62, 0.04, 0.06])), (0.6, L([0.85, 0.12, 0.08])), (0.85, L([0.90, 0.45, 0.10])), (1.0, L([0.50, 0.62, 0.15]))]))
    o.bump(o.noise(60, 4), 0.4)
    n = NT("ramb_in", 0.15)
    rn = ell_rn(n, A, B, C, ZC)
    seed = ell_rn(n, 0.20, 0.13, 0.14, ZC)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    streak = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(3, 2), 2.0, n.math("MULTIPLY", ang, 20.0))))
    flesh = n.ramp(n.math("MULTIPLY_ADD", streak, 0.12, rn), [(0.0, L([0.88, 0.88, 0.84])), (0.6, L([0.95, 0.95, 0.92])), (1.0, L([0.98, 0.98, 0.96]))])
    seedcol = n.ramp(n.noise(12, 3), [(0.0, L([0.80, 0.68, 0.48])), (1.0, L([0.90, 0.80, 0.60]))])
    col = n.mix(n.math("LESS_THAN", seed, 1.0), flesh, seedcol)
    col = n.mix(step(n, rn, 0.82), col, L([0.92, 0.88, 0.82]))
    n.color(n.mix(step(n, rn, 0.90), col, L([0.75, 0.10, 0.08])))
    n.link(n.math("MULTIPLY_ADD", step(n, rn, 0.82), 0.4, 0.12), n.p.inputs["Roughness"])
    sss(n.m, 0.5, (0.12, 0.12, 0.10))
    n.bump(n.math("ADD", n.math("MULTIPLY", streak, 0.15), n.math("MULTIPLY", n.noise(90, 3), 0.2)), 0.2)
    return bm, o.m, n.m, "紅毛丹", "rambutan"


# ---------- 板球（亮紅皮革＋白色縫線赤道；切面：軟木芯 → 一層層木栓與麻線交替 → 紅皮） ----------
def make_cricket_ball():
    R = 0.38
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    o = NT("cricket_out", 0.22)
    nz = o.math("DIVIDE", o.math("SUBTRACT", o.z, ZC), R)
    th = o.math("ARCTAN2", o.y, o.x)
    band = o.math("LESS_THAN", o.math("ABSOLUTE", nz), 0.06)
    dash = step(o, o.math("SINE", o.math("MULTIPLY", th, 90.0)), 0.1)
    stitch = o.math("MULTIPLY", band, o.math("MAXIMUM", dash, o.math("LESS_THAN", o.math("ABSOLUTE", nz), 0.012)))
    leather = o.ramp(o.noise(6, 3), [(0.0, L([0.55, 0.04, 0.05])), (1.0, L([0.72, 0.08, 0.07]))])
    o.color(o.mix(stitch, leather, L([0.96, 0.94, 0.88])))
    o.bump(o.math("ADD", stitch, o.math("MULTIPLY", o.noise(70, 3), 0.1)), 0.35)
    n = NT("cricket_in", 0.65)
    rn = ell_rn(n, R, R, R, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(7, 2), 0.012, rn)
    cork = n.ramp(n.voronoi(70), [(0.0, L([0.32, 0.20, 0.10])), (0.4, L([0.58, 0.40, 0.22])), (1.0, L([0.72, 0.55, 0.34]))])
    band2 = n.math("FRACT", n.math("MULTIPLY", rw, 9.0))
    twine = n.ramp(n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(3, 5), 18.0, n.math("MULTIPLY", rn, 50.0))),
                   [(0.0, L([0.75, 0.68, 0.55])), (1.0, L([0.90, 0.85, 0.72]))])
    layers = n.mix(n.math("LESS_THAN", band2, 0.5), twine, cork)
    col = n.mix(step(n, rw, 0.30), cork, layers)
    col = n.mix(step(n, rw, 0.90), col, L([0.95, 0.92, 0.84]))
    col = n.mix(step(n, rw, 0.95), col, L([0.62, 0.05, 0.06]))
    n.color(col)
    n.bump(n.math("ADD", n.math("MULTIPLY", n.voronoi(70), 0.4), n.math("MULTIPLY", band2, 0.2)), 0.25)
    return bm, o.m, n.m, "板球", "cricket ball"


# ---------- 西瓜碧璽（watermelon tourmaline：長六角柱水晶；切面外圈綠、中間粉紅，像一片西瓜） ----------
def make_watermelon_tourmaline():
    R, A = 0.30, 0.50
    ZC = R * 0.90

    def tour(u, y, z):                                   # 圓角的六角長柱（用球變形，網格一定封閉）
        d = math.hypot(y, z)
        if d < 1e-9:
            return (A * math.copysign(1.0, u), 0.0, ZC)
        th = math.atan2(z, y) + 0.26                     # 轉一點，平面不要剛好水平（刀會貼著面切）
        hexk = math.cos(math.pi / 6) / math.cos(((th + math.pi / 6) % (math.pi / 3)) - math.pi / 6)
        k = R * (0.7 * hexk + 0.3) * d ** 0.4 / d        # 截面：六角形；兩端：方方的柱頭
        return (A * math.copysign(abs(u) ** 0.4, u), y * k, ZC + z * k)
    bm = mesh_from_sphere(tour, seg=128, rings=96)
    o = NT("wtour_out", 0.12)
    ra = axis_r(o, "x", ZC, R)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 3), 0.3, o.math("MULTIPLY_ADD", o.x, 0.5, 0.5)),
                   [(0.0, L([0.12, 0.45, 0.22])), (0.6, L([0.20, 0.60, 0.30])), (1.0, L([0.85, 0.30, 0.50]))]))
    o.bump(o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 3.0, o.math("MULTIPLY", o.x, 120.0)))), 0.15)
    n = NT("wtour_in", 0.08)
    ra = n.math("MULTIPLY_ADD", n.noise(4, 2), 0.04, axis_r(n, "x", ZC, R))
    col = n.ramp(ra, [(0.0, L([0.95, 0.20, 0.45])), (0.45, L([0.98, 0.35, 0.55])), (0.58, L([0.98, 0.85, 0.85])),
                      (0.64, L([0.40, 0.75, 0.40])), (0.85, L([0.10, 0.48, 0.22])), (1.0, L([0.06, 0.32, 0.15]))])
    n.color(col)
    sss(n.m, 0.4, (0.15, 0.08, 0.10))
    n.bump(n.noise(50, 2), 0.05)
    return bm, o.m, n.m, "西瓜碧璽", "watermelon tourmaline"



# ---------- 紅肉臍橙（cara cara：橙皮、粉紅紅色果肉，11 瓣） ----------
def make_cara_cara():
    return citrus("caracara", 0.54, 0.50, ([0.96, 0.52, 0.08], [1.0, 0.62, 0.14]), [1.0, 0.94, 0.86],
                  [0.99, 0.50, 0.42], [0.92, 0.32, 0.30], 11, "紅肉臍橙", "cara cara orange")


# ---------- 椪柑（扁扁的深橘色，10 瓣） ----------
def make_tangerine():
    A, R = 0.46, 0.46
    ZC = R * 0.95 * 0.80

    def tang(u, y, z):                     # 上下扁的柑
        k = 1 + 0.03 * math.cos(10 * math.atan2(y, u))
        return (A * u * k, R * y * k, ZC + R * 0.95 * 0.80 * z)
    bm, o, n, zh, en = citrus("tangerine", A, R, ([0.95, 0.40, 0.04], [1.0, 0.50, 0.08]), [1.0, 0.86, 0.62],
                              [1.0, 0.62, 0.12], [0.96, 0.48, 0.06], 10, "椪柑", "tangerine", shape=tang)
    return bm, o, n, zh, en


# ---------- 柚子（yuzu：凹凸的檸檬黃皮、淡黃果肉＋很多白色籽，9 瓣） ----------
def make_yuzu():
    A, R = 0.48, 0.46
    ZC = R * 0.95

    def yz(u, y, z):
        bump = 1 + 0.025 * math.sin(9 * u) * math.sin(11 * y) * math.sin(7 * z)
        return (A * u * bump, R * y * bump, ZC + R * 0.95 * z * bump)
    bm = mesh_from_sphere(yz)
    o = NT("yuzu_peel", 0.45)
    o.color(o.ramp(o.noise(6, 4), [(0.0, L([0.86, 0.78, 0.08])), (1.0, L([1.0, 0.88, 0.18]))]))
    o.bump(o.math("ADD", o.voronoi(45), o.math("MULTIPLY", o.noise(12), 0.6)), 0.35)
    n = NT("yuzu_in", 0.3)
    rn = ell_rn(n, A, R, R * 0.95, ZC)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    seg = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 4.5)))
    ra = axis_r(n, "x", ZC, R)
    memb = n.math("MAXIMUM", n.math("LESS_THAN", seg, 0.06), n.math("LESS_THAN", ra, 0.12))
    juice = n.ramp(n.math("MULTIPLY_ADD", n.voronoi(30), 0.6, n.math("MULTIPLY", n.noise(12), 0.3)),
                   [(0.0, L([1.0, 0.94, 0.55])), (1.0, L([0.98, 0.86, 0.36]))])
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", step(n, ra, 0.16), n.math("LESS_THAN", ra, 0.45)),
                   n.math("LESS_THAN", n.voronoi(11), 0.12))
    flesh = n.mix(seeds, n.mix(memb, juice, L([1.0, 0.97, 0.86])), L([0.97, 0.95, 0.85]))
    n.color(n.mix(step(n, rn, 0.95), n.mix(step(n, rn, 0.82), flesh, L([1.0, 0.97, 0.84])), L([0.98, 0.86, 0.16])))
    n.bump(n.voronoi(30), 0.3)
    sss(n.m, 0.15)
    return bm, o.m, n.m, "日本柚子", "yuzu"


# ---------- 星蘋果（star apple：紫皮；橫切面外圈紫、白果肉，中間 8 角星形的透明果凍＋黑籽） ----------
def make_star_apple():
    R = 0.48
    ZC = R * 0.92
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * 0.92 * z))
    o = NT("starapple_skin", 0.2)
    o.color(o.ramp(o.noise(4, 3), [(0.0, L([0.26, 0.06, 0.20])), (0.6, L([0.40, 0.10, 0.30])), (1.0, L([0.50, 0.20, 0.36]))]))
    o.bump(o.noise(40), 0.03)
    n = NT("starapple_in", 0.3)
    rn = ell_rn(n, R, R, R * 0.92, ZC)
    rxy = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    ang = n.math("ARCTAN2", n.y, n.x)
    star = n.math("MULTIPLY_ADD", n.math("ABSOLUTE", n.math("COSINE", n.math("MULTIPLY", ang, 4.0))), 0.22, 0.10)
    jelly = n.math("LESS_THAN", n.math("DIVIDE", rxy, R), star)
    seeds = n.math("MULTIPLY", jelly, n.math("MULTIPLY", step(n, n.math("DIVIDE", rxy, R), 0.12), n.math("LESS_THAN", n.voronoi(16), 0.10)))
    flesh = n.ramp(rn, [(0.0, L([0.96, 0.92, 0.95])), (0.62, L([0.93, 0.86, 0.92])), (0.72, L([0.75, 0.42, 0.66])),
                        (0.90, L([0.55, 0.18, 0.46])), (1.0, L([0.40, 0.10, 0.30]))])
    col = n.mix(jelly, flesh, L([0.98, 0.94, 0.98]))
    col = n.mix(seeds, col, L([0.10, 0.06, 0.04]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.30, 0.06, 0.22])))
    sss(n.m, 0.3, (0.08, 0.06, 0.08))
    n.bump(n.math("ADD", n.math("MULTIPLY", jelly, 0.3), n.noise(60)), 0.1)
    return bm, o.m, n.m, "星蘋果", "star apple"


# ---------- 山苦瓜（熟的：長條、疙瘩綠皮；切面綠色外圈、白色海綿中心＋鮮紅籽） ----------
def make_bitter_melon():
    A, R = 0.82, 0.25
    ZC = R

    def bm_(u, y, z):
        k = (1 - 0.45 * abs(u) ** 3) * (1 + 0.05 * math.cos(10 * math.atan2(z, y)))
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(bm_, seg=160)
    o = NT("goya_skin", 0.3)
    o.color(o.ramp(o.noise(4, 3), [(0.0, L([0.18, 0.48, 0.10])), (1.0, L([0.36, 0.66, 0.16]))]))
    o.bump(o.math("LESS_THAN", o.voronoi(22), 0.35), 0.6)
    n = NT("goya_in", 0.35)
    ra = n.math("MULTIPLY_ADD", n.noise(5, 2), 0.05, axis_r(n, "x", ZC, R))
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    seedring = n.math("MULTIPLY", n.math("MULTIPLY", step(n, ra, 0.18), n.math("LESS_THAN", ra, 0.52)),
                      n.math("GREATER_THAN", n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 3.0))), 0.55))
    seeds = n.math("MULTIPLY", seedring, n.math("LESS_THAN", n.voronoi(9), 0.32))
    wall = n.ramp(ra, [(0.0, L([0.96, 0.95, 0.88])), (0.55, L([0.92, 0.94, 0.80])), (0.62, L([0.70, 0.86, 0.48])),
                       (0.88, L([0.40, 0.70, 0.22])), (1.0, L([0.22, 0.52, 0.12]))])
    col = n.mix(seeds, wall, L([0.90, 0.08, 0.10]))
    n.color(col)
    sss(n.m, 0.3, (0.08, 0.08, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.4), n.noise(60)), 0.15)
    return bm, o.m, n.m, "山苦瓜", "bitter melon"


# ---------- 奶油南瓜（butternut：花生形、米色皮；切面亮橘果肉，下半球有籽腔） ----------
def make_butternut():
    A, R = 0.80, 0.30
    ZC = R * 1.1

    def bn(u, y, z):
        w = 0.62 + 0.38 * (0.5 + 0.5 * math.tanh(3.0 * (u + 0.1)))   # 右端（籽腔那頭）比較胖
        return (A * u, R * y * w * 1.1, ZC + R * z * w * 1.1)
    bm = mesh_from_sphere(bn, seg=160)
    o = NT("butternut_skin", 0.45)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.86, 0.66, 0.40])), (1.0, L([0.94, 0.76, 0.50]))]))
    o.bump(o.noise(50), 0.05)
    n = NT("butternut_in", 0.4)
    q = n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (A * 0.55, 0, ZC)), (1 / 0.20, 1 / 0.13, 1 / 0.13))
    cav = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.25, n.vec("LENGTH", q))
    seeds = n.math("MULTIPLY", n.math("LESS_THAN", cav, 1.0), n.math("LESS_THAN", n.voronoi(14), 0.07))
    fib = n.ramp(n.noise(20), [(0.0, L([0.98, 0.58, 0.10])), (1.0, L([0.96, 0.68, 0.26]))])
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(8), 0.1, axis_r(n, "x", ZC, R * 1.1)),
                   [(0.0, L([1.0, 0.52, 0.04])), (0.93, L([0.99, 0.48, 0.03])), (1.0, L([0.94, 0.66, 0.28]))])
    col = n.mix(n.math("LESS_THAN", cav, 1.0), flesh, fib)
    col = n.mix(seeds, col, L([0.96, 0.90, 0.70]))
    n.color(col)
    sss(n.m, 0.2, (0.10, 0.06, 0.02))
    n.bump(n.noise(70), 0.1)
    return bm, o.m, n.m, "奶油南瓜", "butternut squash"


# ---------- 綠斑馬番茄（綠黃條紋皮；切面翠綠果肉、黃綠果膠＋籽） ----------
def make_green_zebra():
    R = 0.50
    ZC = R * 0.82

    def tom(u, y, z):
        lobe = 1 + 0.05 * math.cos(4 * math.atan2(y, u))
        return (R * u * lobe, R * y * lobe, ZC + R * 0.80 * z)
    bm = mesh_from_sphere(tom)
    o = NT("gzebra_skin", 0.15)
    ang0 = o.math("ARCTAN2", o.y, o.x)
    stripe = o.math("GREATER_THAN", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 3), 2.0, o.math("MULTIPLY", ang0, 9.0))), 0.1)
    o.color(o.mix(stripe, L([0.42, 0.66, 0.12]), L([0.86, 0.84, 0.22])))
    o.bump(o.noise(30), 0.03)
    n = NT("gzebra_in", 0.25)
    rn = ell_rn(n, R, R, R * 0.80, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    lob = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 2.0)))          # 4 個子房
    loc = n.math("MULTIPLY", n.math("GREATER_THAN", lob, 0.35), n.math("MULTIPLY", step(n, rn, 0.22), n.math("LESS_THAN", rn, 0.72)))
    seeds = n.math("MULTIPLY", loc, n.math("LESS_THAN", n.voronoi(30), 0.10))
    wall = n.ramp(n.noise(10), [(0.0, L([0.40, 0.72, 0.12])), (1.0, L([0.52, 0.80, 0.18]))])
    gel = n.ramp(n.noise(14), [(0.0, L([0.78, 0.86, 0.30])), (1.0, L([0.88, 0.92, 0.42]))])
    col = n.mix(seeds, n.mix(loc, wall, gel), L([0.95, 0.92, 0.60]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.60, 0.72, 0.16])))
    sss(n.m, 0.2, (0.06, 0.12, 0.03))
    n.bump(n.noise(60), 0.1)
    return bm, o.m, n.m, "綠斑馬番茄", "green zebra tomato"


# ---------- 黃火龍果（黃皮綠尖鱗片；切面白果肉＋黑籽，比紅白火龍果籽大） ----------
def make_yellow_dragonfruit():
    A, B = 0.50, 0.38
    ZC = B * 0.97
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y * (1 - 0.15 * abs(u) ** 4), ZC + B * z * (1 - 0.15 * abs(u) ** 4)))
    o = NT("ydragon_skin", 0.3)
    v = o.voronoi(6)
    o.color(o.ramp(v, [(0.0, L([0.98, 0.84, 0.10])), (0.75, L([0.95, 0.78, 0.08])), (0.9, L([0.70, 0.72, 0.15])), (1.0, L([0.40, 0.62, 0.12]))]))
    o.bump(v, 0.5)
    n = NT("ydragon_in", 0.4)
    rn = ell_rn(n, A, B, B, ZC)
    seeds = n.math("LESS_THAN", n.voronoi(26), 0.15)
    flesh = n.mix(seeds, n.ramp(n.noise(8), [(0.0, L([0.99, 0.98, 0.95])), (1.0, L([0.95, 0.94, 0.90]))]), L([0.04, 0.03, 0.03]))
    n.color(n.mix(step(n, rn, 0.95), flesh, L([0.98, 0.86, 0.20])))
    sss(n.m, 0.2)
    n.bump(n.noise(80), 0.15)
    return bm, o.m, n.m, "黃火龍果", "yellow dragon fruit"


# ---------- 紫黃晶（ametrine：同一顆水晶一半紫、一半黃，V 字成長紋） ----------
def make_ametrine():
    A, B, C = 0.50, 0.34, 0.30
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z), seg=160)

    def body(m):
        v = m.math("MULTIPLY_ADD", m.math("ABSOLUTE", m.y), 1.3, m.z)
        band = m.math("FRACT", m.math("MULTIPLY_ADD", m.noise(3, 3), 0.25, m.math("MULTIPLY", v, 8.0)))
        purple = m.ramp(band, [(0.0, L([0.34, 0.12, 0.52])), (0.5, L([0.60, 0.36, 0.78])), (0.8, L([0.90, 0.84, 0.96])), (1.0, L([0.40, 0.16, 0.58]))])
        gold = m.ramp(band, [(0.0, L([0.92, 0.58, 0.08])), (0.5, L([1.0, 0.78, 0.24])), (0.8, L([1.0, 0.95, 0.80])), (1.0, L([0.94, 0.62, 0.10]))])
        side = m.ramp(m.math("MULTIPLY_ADD", m.noise(5, 3), 0.25, m.math("MULTIPLY_ADD", m.x, 1.2, 0.5)),
                      [(0.0, L([0.0, 0.0, 0.0])), (0.45, L([0.0, 0.0, 0.0])), (0.55, L([1.0, 1.0, 1.0])), (1.0, L([1.0, 1.0, 1.0]))])
        m.color(m.mix(side, purple, gold))
        m.bump(m.noise(40, 3), 0.05)
    o = NT("ametrine_out", 0.12)
    body(o)
    n = NT("ametrine_in", 0.15)
    body(n)
    sss(n.m, 0.15, (0.06, 0.05, 0.06))
    return bm, o.m, n.m, "紫黃晶", "ametrine"


# ---------- 祖母綠原石（六角柱；切面深淺綠色六角環帶） ----------
def make_emerald():
    R, A = 0.30, 0.48
    ZC = R * 0.90

    def hexp(u, y, z):
        d = math.hypot(y, z)
        if d < 1e-9:
            return (A * math.copysign(1.0, u), 0.0, ZC)
        th = math.atan2(z, y) + 0.37
        hexk = math.cos(math.pi / 6) / math.cos(((th + math.pi / 6) % (math.pi / 3)) - math.pi / 6)
        k = R * (0.7 * hexk + 0.3) * d ** 0.4 / d
        return (A * math.copysign(abs(u) ** 0.4, u), y * k, ZC + z * k)
    bm = mesh_from_sphere(hexp, seg=128, rings=96)
    o = NT("emerald_out", 0.15)
    o.color(o.ramp(o.noise(4, 4), [(0.0, L([0.02, 0.32, 0.16])), (0.6, L([0.06, 0.50, 0.26])), (1.0, L([0.30, 0.66, 0.42]))]))
    o.bump(o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 3.0, o.math("MULTIPLY", o.x, 110.0)))), 0.15)
    n = NT("emerald_in", 0.06)
    ra = n.math("MULTIPLY_ADD", n.noise(4, 2), 0.05, axis_r(n, "x", ZC, R))
    band = n.math("FRACT", n.math("MULTIPLY", ra, 5.0))
    col = n.ramp(band, [(0.0, L([0.02, 0.42, 0.22])), (0.5, L([0.10, 0.70, 0.40])), (0.8, L([0.45, 0.88, 0.62])), (1.0, L([0.03, 0.46, 0.24]))])
    n.color(col)
    sss(n.m, 0.4, (0.04, 0.12, 0.06))
    n.bump(n.noise(50, 2), 0.04)
    return bm, o.m, n.m, "祖母綠原石", "emerald"


# ---------- 大彈珠（玻璃球，裡面有彩色螺旋帶：橘、藍、白三色扭在一起） ----------
def make_glass_marble():
    R = 0.45
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z))

    def body(m):
        ang = m.math("ARCTAN2", m.y, m.x)
        tw = m.math("MULTIPLY_ADD", m.math("SUBTRACT", m.z, ZC), 9.0, m.math("MULTIPLY", ang, 3.0))
        tw = m.math("MULTIPLY_ADD", m.noise(3, 2), 1.2, tw)
        rxy = m.math("DIVIDE", m.vec("LENGTH", m.vec("MULTIPLY", m.co, (1, 1, 0))), R)
        ribbon = m.math("MULTIPLY", m.math("GREATER_THAN", m.math("SINE", tw), 0.55), m.math("LESS_THAN", rxy, 0.75))
        hue = m.math("FRACT", m.math("MULTIPLY", tw, 0.159))
        rc = m.ramp(hue, [(0.0, L([1.0, 0.42, 0.06])), (0.33, L([1.0, 0.42, 0.06])), (0.34, L([0.08, 0.36, 0.92])),
                          (0.66, L([0.08, 0.36, 0.92])), (0.67, L([0.97, 0.97, 0.97])), (1.0, L([0.97, 0.97, 0.97]))])
        glass = m.ramp(rxy, [(0.0, L([0.70, 0.90, 0.92])), (1.0, L([0.50, 0.78, 0.82]))])
        m.color(m.mix(ribbon, glass, rc))
    o = NT("marble_out", 0.03)
    body(o)
    n = NT("marble_in", 0.05)
    body(n)
    sss(n.m, 0.2, (0.06, 0.06, 0.06))
    return bm, o.m, n.m, "大彈珠", "giant marble"


# ---------- 紅菊苣（radicchio：深紅葉片＋白色葉脈；切面紅白相間的層層皺褶） ----------
def make_radicchio():
    R = 0.46
    ZC = R * 0.95
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * 0.95 * z * (1 + 0.08 * max(0.0, z))))
    o = NT("radicchio_leaf", 0.3)
    ang = o.math("ARCTAN2", o.y, o.x)
    vein = o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 2), 2.0, o.math("MULTIPLY", ang, 9.0)))), 0.08)
    o.color(o.mix(vein, o.ramp(o.noise(5, 3), [(0.0, L([0.50, 0.04, 0.14])), (1.0, L([0.66, 0.08, 0.20]))]), L([0.96, 0.92, 0.94])))
    o.bump(o.math("ADD", o.math("MULTIPLY", vein, 0.5), o.noise(25)), 0.2)
    n = NT("radicchio_in", 0.35)
    rn = ell_rn(n, R, R, R * 0.95, ZC)
    wob = n.math("MULTIPLY_ADD", n.noise(2.5, 3), 0.28, rn)
    wob = n.math("MULTIPLY_ADD", n.noise(7.0, 4), 0.10, wob)
    layer = n.math("FRACT", n.math("MULTIPLY", wob, 9.0))
    white = n.math("LESS_THAN", layer, 0.42)
    red = n.ramp(n.math("MULTIPLY_ADD", n.noise(9), 0.2, rn), [(0.0, L([0.62, 0.06, 0.18])), (1.0, L([0.75, 0.10, 0.24]))])
    col = n.mix(white, red, L([0.97, 0.95, 0.95]))
    rxy = n.vec("LENGTH", n.vec("MULTIPLY", n.co, (1, 1, 0)))
    core = n.math("MULTIPLY", n.math("LESS_THAN", rxy, n.math("MULTIPLY_ADD", n.math("SUBTRACT", ZC + 0.12, n.z), 0.22, 0.03)),
                  n.math("LESS_THAN", n.z, ZC + 0.12))
    col = n.mix(core, col, L([0.97, 0.96, 0.92]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.55, 0.05, 0.16])))
    sss(n.m, 0.2, (0.1, 0.05, 0.06))
    n.bump(n.math("ADD", n.math("MULTIPLY", white, 0.3), n.noise(80)), 0.15)
    return bm, o.m, n.m, "紅菊苣", "radicchio"


# ---------- 白蘭瓜（淡綠白皮；切面淺翠綠果肉＋中間籽腔） ----------
def make_honeydew():
    A, B, C = 0.50, 0.46, 0.43
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z), seg=160)
    o = NT("honeydew_skin", 0.3)
    o.color(o.ramp(o.noise(3, 3), [(0.0, L([0.86, 0.88, 0.70])), (1.0, L([0.94, 0.94, 0.80]))]))
    o.bump(o.noise(60, 2), 0.04)
    n = NT("honeydew_in", 0.45)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, rn)
    flesh = n.ramp(rw, [(0.0, L([0.82, 0.92, 0.55])), (0.38, L([0.80, 0.92, 0.50])), (0.44, L([0.62, 0.88, 0.36])),
                        (0.82, L([0.70, 0.92, 0.42])), (0.92, L([0.88, 0.95, 0.66])), (0.96, L([0.80, 0.86, 0.60])),
                        (1.0, L([0.86, 0.88, 0.70]))])
    core = n.math("LESS_THAN", rw, 0.40)
    fib = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", n.noise(7, 3), 25.0)))
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", core, n.math("GREATER_THAN", rw, 0.12)),
                   n.math("LESS_THAN", n.voronoi(16), 0.10))
    col = n.mix(n.math("MULTIPLY", core, n.math("MULTIPLY", fib, 0.3)), flesh, L([0.94, 0.94, 0.72]))
    n.color(n.mix(seeds, col, L([0.96, 0.92, 0.76])))
    sss(n.m, 0.3, (0.07, 0.10, 0.04))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.6), n.math("MULTIPLY", fib, n.math("MULTIPLY", core, 0.3))), 0.3)
    return bm, o.m, n.m, "白蘭瓜", "honeydew melon"


# ---------- 紅心奇異果（綠黃果肉、芯外一圈放射狀紅色） ----------
def make_red_kiwi():
    A, B = 0.56, 0.40
    ZC = B * 0.97
    bm = mesh_from_sphere(lambda u, y, z: (A * u * (1 + 0.05 * abs(u) ** 6), B * y, ZC + B * z))
    o = NT("rkiwi_skin", 0.6)
    o.color(o.ramp(o.noise(9, 4), [(0.0, L([0.42, 0.30, 0.14])), (1.0, L([0.56, 0.42, 0.20]))]))
    o.bump(o.noise(180, 2), 0.3)
    n = NT("rkiwi_in", 0.25)
    rn = ell_rn(n, A, B, B, ZC)
    ra = axis_r(n, "x", ZC, B)
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    rays = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 17.0)))
    flesh = n.ramp(n.math("MULTIPLY_ADD", rays, 0.22, ra),
                   [(0.0, L([1.0, 0.96, 0.78])), (0.20, L([0.98, 0.90, 0.62])), (0.26, L([0.86, 0.10, 0.18])),
                    (0.42, L([0.80, 0.16, 0.16])), (0.50, L([0.78, 0.86, 0.30])), (1.0, L([0.62, 0.80, 0.18]))])
    ring = n.math("MULTIPLY", step(n, ra, 0.27), n.math("LESS_THAN", ra, 0.40))
    seeds = n.math("MULTIPLY", ring, n.math("LESS_THAN", n.voronoi(36), 0.11))
    col = n.mix(seeds, flesh, L([0.05, 0.03, 0.03]))
    n.color(n.mix(step(n, rn, 0.965), col, L([0.50, 0.36, 0.16])))
    sss(n.m, 0.3, (0.10, 0.06, 0.03))
    n.bump(n.noise(70), 0.2)
    return bm, o.m, n.m, "紅心奇異果", "red kiwi"


# ---------- 紫胡蘿蔔（深紫外圈、橘黃芯，切面兩色同心） ----------
def make_purple_carrot():
    A, R = 0.85, 0.22
    ZC = R

    def car(u, y, z):
        k = (1 - 0.2 * abs(u) ** 8) * (1 - 0.30 * (u + 1))
        return (A * u, R * y * k, ZC + R * z * k)
    bm = mesh_from_sphere(car, seg=160)
    o = NT("pcarrot_skin", 0.45)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 4), 0.5, o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY", o.x, 60.0)))),
                   [(0.0, L([0.20, 0.03, 0.18])), (1.0, L([0.32, 0.06, 0.28]))]))
    o.bump(o.math("LESS_THAN", o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 2), 2.0, o.math("MULTIPLY", o.x, 45.0)))), 0.08), 0.5)
    n = NT("pcarrot_in", 0.30)
    taper = n.math("MULTIPLY_ADD", n.x, -0.30 / A, 0.70)
    ra = n.math("DIVIDE", axis_r(n, "x", ZC, R), n.math("MAXIMUM", taper, 0.05))
    ang = n.math("ARCTAN2", n.math("SUBTRACT", n.z, ZC), n.y)
    rays = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(3, 2), 1.5, n.math("MULTIPLY", ang, 18.0))))
    core = n.math("LESS_THAN", n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, ra), 0.50)
    corecol = n.ramp(n.math("MULTIPLY_ADD", rays, 0.25, ra), [(0.0, L([1.0, 0.86, 0.30])), (0.5, L([0.99, 0.66, 0.10])), (0.75, L([0.97, 0.52, 0.06]))])
    cortex = n.ramp(ra, [(0.48, L([0.52, 0.06, 0.40])), (0.8, L([0.40, 0.04, 0.32])), (1.0, L([0.28, 0.03, 0.24]))])
    n.color(n.mix(step(n, ra, 0.96), n.mix(core, cortex, corecol), L([0.24, 0.04, 0.22])))
    sss(n.m, 0.35, (0.08, 0.04, 0.06))
    n.bump(n.math("MULTIPLY", core, rays), 0.08)
    return bm, o.m, n.m, "紫胡蘿蔔", "purple carrot"


# ---------- 黃金甜菜（橘褐皮；切面金黃深淺年輪） ----------
def make_golden_beet():
    R = 0.46
    ZC = R * 0.95

    def beet(u, y, z):
        k = 1 - 0.30 * max(0.0, -z) ** 2
        return (R * u * k, R * y * k, ZC + R * 0.95 * z * (1 + 0.25 * max(0.0, -z) ** 2))
    bm = mesh_from_sphere(beet)
    o = NT("gbeet_skin", 0.45)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.62, 0.36, 0.12])), (1.0, L([0.78, 0.50, 0.20]))]))
    o.bump(o.noise(35, 4), 0.25)
    n = NT("gbeet_in", 0.3)
    rn = ell_rn(n, R, R, R * 0.95, ZC)
    rings = n.math("FRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(2.5, 2), 0.03, rn), 7.0))
    col = n.ramp(rings, [(0.0, L([1.0, 0.86, 0.30])), (0.45, L([0.99, 0.80, 0.18])), (0.55, L([0.97, 0.62, 0.06])),
                         (0.92, L([0.96, 0.58, 0.05])), (1.0, L([1.0, 0.86, 0.30]))])
    n.color(n.mix(step(n, rn, 0.95), col, L([0.70, 0.42, 0.14])))
    sss(n.m, 0.3, (0.10, 0.07, 0.02))
    n.bump(n.noise(80, 2), 0.12)
    return bm, o.m, n.m, "黃金甜菜", "golden beet"


# ---------- 黃洋蔥（金褐外皮；切面一圈圈淡黃白同心層） ----------
def make_yellow_onion():
    R = 0.50
    ZC = R * 0.92

    def onion(u, y, z):
        k = 1 - 0.18 * max(0.0, z) ** 2
        return (R * u * k, R * y * k, ZC + R * 0.92 * z * (1 + 0.15 * max(0.0, z) ** 3))
    bm = mesh_from_sphere(onion)
    o = NT("yonion_skin", 0.35)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 2), 0.3, o.math("SINE", o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 18.0))),
                   [(0.0, L([0.62, 0.36, 0.10])), (1.0, L([0.80, 0.52, 0.20]))]))
    o.bump(o.noise(50), 0.05)
    n = NT("yonion_in", 0.25)
    rn = ell_rn(n, R, R, R * 0.92, ZC)
    rings = n.math("FRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(3, 2), 0.02, rn), 10.0))
    edge = n.math("MAXIMUM", n.math("GREATER_THAN", rings, 0.88), n.math("LESS_THAN", rings, 0.04))
    body = n.ramp(n.math("MULTIPLY_ADD", rings, 0.5, n.math("MULTIPLY", rn, 0.5)),
                  [(0.0, L([0.98, 0.96, 0.80])), (0.6, L([0.97, 0.92, 0.66])), (1.0, L([0.92, 0.86, 0.50]))])
    col = n.mix(edge, body, L([0.86, 0.80, 0.40]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.72, 0.44, 0.14])))
    sss(n.m, 0.4, (0.1, 0.1, 0.06))
    n.bump(edge, 0.15)
    return bm, o.m, n.m, "黃洋蔥", "yellow onion"


# ---------- 藍寶石原石（六角柱；切面深淺藍色六角環帶） ----------
def make_sapphire():
    R, A = 0.30, 0.48
    ZC = R * 0.90

    def hexp(u, y, z):
        d = math.hypot(y, z)
        if d < 1e-9:
            return (A * math.copysign(1.0, u), 0.0, ZC)
        th = math.atan2(z, y) + 0.37
        hexk = math.cos(math.pi / 6) / math.cos(((th + math.pi / 6) % (math.pi / 3)) - math.pi / 6)
        k = R * (0.7 * hexk + 0.3) * d ** 0.4 / d
        return (A * math.copysign(abs(u) ** 0.4, u), y * k, ZC + z * k)
    bm = mesh_from_sphere(hexp, seg=128, rings=96)
    o = NT("sapphire_out", 0.15)
    o.color(o.ramp(o.noise(4, 4), [(0.0, L([0.03, 0.08, 0.36])), (0.6, L([0.06, 0.16, 0.56])), (1.0, L([0.30, 0.42, 0.74]))]))
    o.bump(o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 3.0, o.math("MULTIPLY", o.x, 110.0)))), 0.15)
    n = NT("sapphire_in", 0.06)
    ra = n.math("MULTIPLY_ADD", n.noise(4, 2), 0.05, axis_r(n, "x", ZC, R))
    band = n.math("FRACT", n.math("MULTIPLY", ra, 6.0))
    col = n.ramp(band, [(0.0, L([0.04, 0.10, 0.48])), (0.45, L([0.10, 0.26, 0.78])), (0.8, L([0.50, 0.66, 0.94])), (1.0, L([0.05, 0.12, 0.52]))])
    n.color(col)
    sss(n.m, 0.4, (0.04, 0.06, 0.14))
    n.bump(n.noise(50, 2), 0.04)
    return bm, o.m, n.m, "藍寶石原石", "sapphire"


# ---------- 彩虹毛線球（外面繞滿毛線；切面一層層彩色毛線環） ----------
def make_yarn_ball():
    R = 0.44
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    pal = [(0.0, L([0.95, 0.30, 0.35])), (0.2, L([0.99, 0.62, 0.20])), (0.4, L([0.98, 0.88, 0.30])),
           (0.6, L([0.35, 0.78, 0.45])), (0.8, L([0.30, 0.55, 0.92])), (1.0, L([0.70, 0.40, 0.85]))]
    o = NT("yarn_out", 0.85)
    ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    strand = o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 4.0, o.math("MULTIPLY", o.x, 70.0))))
    hue = o.math("FRACT", o.math("MULTIPLY", o.math("FLOOR", o.math("MULTIPLY_ADD", o.noise(1.5, 2), 4.0, o.math("MULTIPLY", ang, 1.0))), 0.618))
    o.color(o.mix(o.math("MULTIPLY", o.math("LESS_THAN", strand, 0.15), 0.4), o.ramp(hue, pal), L([0.15, 0.12, 0.12])))
    o.bump(o.math("ADD", strand, o.math("MULTIPLY", o.noise(120, 2), 0.3)), 0.4)
    n = NT("yarn_in", 0.85)
    rn = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, ell_rn(n, R, R, R, ZC))
    idx = n.math("FLOOR", n.math("MULTIPLY", rn, 7.0))
    hue = n.math("FRACT", n.math("MULTIPLY", idx, 0.618))
    fib = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY_ADD", n.noise(8, 3), 6.0, n.math("MULTIPLY", rn, 160.0))))
    col = n.mix(n.math("MULTIPLY", n.math("LESS_THAN", fib, 0.2), 0.35), n.ramp(hue, pal), L([0.10, 0.08, 0.08]))
    col = n.mix(n.math("LESS_THAN", rn, 0.08), col, L([0.92, 0.88, 0.80]))
    n.color(col)
    n.bump(n.math("ADD", fib, n.math("MULTIPLY", n.noise(150, 2), 0.3)), 0.35)
    return bm, o.m, n.m, "彩虹毛線球", "rainbow yarn ball"


# ---------- 栗子南瓜（深綠皮、扁圓有棱；切面亮橘厚果肉＋籽腔） ----------
def make_kabocha():
    R = 0.50
    ZC = R * 0.72

    def kab(u, y, z):
        th = math.atan2(y, u)
        k = 1 - 0.06 * abs(math.sin(5 * th)) - 0.25 * max(0.0, z) ** 4
        return (R * u * k, R * y * k, ZC + R * 0.72 * z)
    bm = mesh_from_sphere(kab, seg=160)
    o = NT("kabocha_skin", 0.4)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(6, 4), 0.6, o.math("MULTIPLY", o.voronoi(20), 0.4)),
                   [(0.0, L([0.06, 0.18, 0.08])), (0.7, L([0.10, 0.26, 0.10])), (1.0, L([0.42, 0.50, 0.24]))]))
    o.bump(o.noise(40, 3), 0.15)
    n = NT("kabocha_in", 0.45)
    rn = ell_rn(n, R, R, R * 0.72, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.05, rn)
    cav = n.math("LESS_THAN", rw, 0.42)
    fib = n.ramp(n.noise(20), [(0.0, L([0.98, 0.58, 0.10])), (1.0, L([0.96, 0.70, 0.28]))])
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", cav, n.math("GREATER_THAN", rw, 0.14)), n.math("LESS_THAN", n.voronoi(12), 0.08))
    flesh = n.ramp(rw, [(0.0, L([1.0, 0.56, 0.06])), (0.90, L([0.99, 0.50, 0.03])), (0.95, L([0.80, 0.70, 0.20])), (1.0, L([0.10, 0.26, 0.10]))])
    col = n.mix(cav, flesh, fib)
    n.color(n.mix(seeds, col, L([0.96, 0.90, 0.70])))
    sss(n.m, 0.2, (0.10, 0.06, 0.02))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.5), n.math("MULTIPLY", n.noise(70), 0.1)), 0.2)
    return bm, o.m, n.m, "栗子南瓜", "kabocha squash"


# ---------- 金桔（小顆橢圓亮橘；切面 6 瓣） ----------
def make_kumquat():
    return citrus("kumquat", 0.50, 0.38, ([0.98, 0.52, 0.04], [1.0, 0.62, 0.10]), [1.0, 0.86, 0.56],
                  [1.0, 0.66, 0.16], [0.98, 0.56, 0.08], 6, "金桔", "kumquat")


# ---------- 不知火柑（頭上一顆凸起；深橘皮、橘色果肉 12 瓣） ----------
def make_dekopon():
    A, R = 0.52, 0.48
    ZC = R * 0.95

    def deko(u, y, z):
        knob = 0.20 * max(0.0, z) ** 10
        return (A * u * (1 - 0.5 * knob), R * y * (1 - 0.5 * knob), ZC + R * 0.95 * z + R * knob)
    return citrus("dekopon", A, R, ([0.96, 0.46, 0.04], [1.0, 0.56, 0.10]), [1.0, 0.88, 0.62],
                  [1.0, 0.60, 0.14], [0.97, 0.48, 0.06], 12, "不知火柑", "dekopon", shape=deko)


# ---------- 方形西瓜（方塊造型；切面紅色果肉＋白綠方框皮） ----------
def make_square_watermelon():
    S = 0.42
    ZC = S
    bm = superellipsoid(S, S, S, e=0.30, zc=ZC)
    o = NT("sqmelon_out", 0.3)
    w = o.math("SINE", o.math("ADD", o.math("MULTIPLY", o.y, 22.0), o.math("MULTIPLY", o.noise(4, 6), 3.0)))
    o.color(o.ramp(w, [(0.0, L([0.05, 0.22, 0.06])), (0.45, L([0.07, 0.28, 0.08])), (0.6, L([0.30, 0.55, 0.20])), (1.0, L([0.36, 0.60, 0.24]))]))
    o.bump(o.noise(40), 0.05)
    n = NT("sqmelon_in", 0.6)
    ax = n.math("ABSOLUTE", n.math("DIVIDE", n.x, S))
    ay = n.math("ABSOLUTE", n.math("DIVIDE", n.y, S))
    az = n.math("ABSOLUTE", n.math("DIVIDE", n.math("SUBTRACT", n.z, ZC), S))
    rn = n.math("MAXIMUM", n.math("MAXIMUM", ax, ay), az)
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(25), 0.01, rn),
                   [(0.0, L([0.92, 0.12, 0.18])), (0.80, L([0.95, 0.26, 0.28])), (0.85, L([0.96, 0.90, 0.80])),
                    (0.93, L([0.70, 0.85, 0.55])), (0.955, L([0.07, 0.30, 0.08])), (1.0, L([0.05, 0.22, 0.06]))])
    seed = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(9), 0.07),
                  n.math("MULTIPLY", n.math("GREATER_THAN", rn, 0.38), n.math("LESS_THAN", rn, 0.72)))
    n.color(n.mix(seed, flesh, L([0.04, 0.03, 0.03])))
    sss(n.m, 0.2, (0.2, 0.05, 0.04))
    n.bump(n.noise(80), 0.2)
    return bm, o.m, n.m, "方形西瓜", "square watermelon"


# ---------- 黃番茄（金黃皮；切面黃色果壁＋綠黃果膠子房） ----------
def make_golden_tomato():
    R = 0.50
    ZC = R * 0.82

    def tom(u, y, z):
        lobe = 1 + 0.05 * math.cos(6 * math.atan2(y, u))
        return (R * u * lobe, R * y * lobe, ZC + R * 0.80 * z)
    bm = mesh_from_sphere(tom)
    o = NT("gtomato_skin", 0.15)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.96, 0.62, 0.04])), (1.0, L([1.0, 0.74, 0.10]))]))
    o.bump(o.noise(30), 0.03)
    n = NT("gtomato_in", 0.25)
    rn = ell_rn(n, R, R, R * 0.80, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    lob = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 3.0)))           # 6 個子房
    loc = n.math("MULTIPLY", n.math("GREATER_THAN", lob, 0.35), n.math("MULTIPLY", step(n, rn, 0.22), n.math("LESS_THAN", rn, 0.72)))
    seeds = n.math("MULTIPLY", loc, n.math("LESS_THAN", n.voronoi(30), 0.10))
    wall = n.ramp(n.noise(10), [(0.0, L([0.98, 0.70, 0.06])), (1.0, L([1.0, 0.80, 0.16]))])
    gel = n.ramp(n.noise(14), [(0.0, L([0.80, 0.82, 0.24])), (1.0, L([0.92, 0.88, 0.36]))])
    col = n.mix(seeds, n.mix(loc, wall, gel), L([0.98, 0.92, 0.62]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.96, 0.62, 0.04])))
    sss(n.m, 0.2, (0.2, 0.12, 0.03))
    n.bump(n.noise(60), 0.1)
    return bm, o.m, n.m, "黃番茄", "golden tomato"


# ---------- 金絲雀瓜（亮黃皮、長橢圓；切面淡白綠果肉＋籽腔） ----------
def make_canary_melon():
    A, B, C = 0.60, 0.42, 0.40
    ZC = C
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + C * z), seg=160)
    o = NT("canary_skin", 0.3)
    o.color(o.ramp(o.noise(3, 3), [(0.0, L([0.98, 0.78, 0.06])), (1.0, L([1.0, 0.86, 0.18]))]))
    o.bump(o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(3, 2), 2.0, o.math("MULTIPLY", o.x, 40.0)))), 0.06)
    n = NT("canary_in", 0.45)
    rn = ell_rn(n, A, B, C, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(5, 3), 0.04, rn)
    flesh = n.ramp(rw, [(0.0, L([0.96, 0.90, 0.66])), (0.40, L([0.94, 0.88, 0.62])), (0.46, L([0.94, 0.96, 0.80])),
                        (0.86, L([0.88, 0.96, 0.70])), (0.94, L([0.84, 0.92, 0.56])), (0.965, L([0.98, 0.84, 0.30])),
                        (1.0, L([0.98, 0.78, 0.06]))])
    core = n.math("LESS_THAN", rw, 0.42)
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", core, n.math("GREATER_THAN", rw, 0.14)),
                   n.math("LESS_THAN", n.voronoi(16), 0.10))
    n.color(n.mix(seeds, flesh, L([0.98, 0.94, 0.80])))
    sss(n.m, 0.3, (0.08, 0.10, 0.05))
    n.bump(n.math("ADD", n.math("MULTIPLY", seeds, 0.6), n.math("MULTIPLY", n.noise(70), 0.1)), 0.3)
    return bm, o.m, n.m, "金絲雀瓜", "canary melon"


# ---------- 共用：六角柱原石（切面一圈圈六角色帶） ----------
def hexgem(name, out_stops, band_stops, bands, zh, en, R=0.30, A=0.48):
    ZC = R * 0.90

    def hexp(u, y, z):
        d = math.hypot(y, z)
        if d < 1e-9:
            return (A * math.copysign(1.0, u), 0.0, ZC)
        th = math.atan2(z, y) + 0.37
        hexk = math.cos(math.pi / 6) / math.cos(((th + math.pi / 6) % (math.pi / 3)) - math.pi / 6)
        k = R * (0.7 * hexk + 0.3) * d ** 0.4 / d
        return (A * math.copysign(abs(u) ** 0.4, u), y * k, ZC + z * k)
    bm = mesh_from_sphere(hexp, seg=128, rings=96)
    o = NT(f"{name}_out", 0.15)
    o.color(o.ramp(o.noise(4, 4), [(a, L(c)) for a, c in out_stops]))
    o.bump(o.math("ABSOLUTE", o.math("SINE", o.math("MULTIPLY_ADD", o.noise(2, 2), 3.0, o.math("MULTIPLY", o.x, 110.0)))), 0.15)
    n = NT(f"{name}_in", 0.06)
    ra = n.math("MULTIPLY_ADD", n.noise(4, 2), 0.05, axis_r(n, "x", ZC, R))
    band = n.math("FRACT", n.math("MULTIPLY", ra, bands))
    n.color(n.ramp(band, [(a, L(c)) for a, c in band_stops]))
    sss(n.m, 0.4, (0.10, 0.08, 0.04))
    n.bump(n.noise(50, 2), 0.04)
    return bm, o.m, n.m, zh, en


def make_citrine():
    return hexgem("citrine", [(0.0, [0.70, 0.32, 0.02]), (0.6, [0.92, 0.56, 0.06]), (1.0, [1.0, 0.80, 0.30])],
                  [(0.0, [0.80, 0.36, 0.02]), (0.45, [0.98, 0.62, 0.08]), (0.8, [1.0, 0.88, 0.44]), (1.0, [0.84, 0.40, 0.03])],
                  5.0, "黃水晶原石", "citrine", R=0.31, A=0.46)


def make_aquamarine():
    return hexgem("aquamarine", [(0.0, [0.10, 0.46, 0.58]), (0.6, [0.30, 0.70, 0.80]), (1.0, [0.66, 0.90, 0.94])],
                  [(0.0, [0.08, 0.42, 0.56]), (0.45, [0.26, 0.72, 0.84]), (0.8, [0.70, 0.94, 0.96]), (1.0, [0.10, 0.46, 0.60])],
                  7.0, "海藍寶原石", "aquamarine")


# ---------- 彈力球（亮面；裡外都是扭轉的彩色大理石紋） ----------
def make_bouncy_ball():
    R = 0.42
    ZC = R
    bm = mesh_from_sphere(lambda u, y, z: (R * u, R * y, ZC + R * z), seg=160)
    pal = [(0.0, L([0.96, 0.18, 0.42])), (0.2, L([1.0, 0.56, 0.10])), (0.4, L([1.0, 0.90, 0.20])),
           (0.6, L([0.20, 0.80, 0.50])), (0.8, L([0.18, 0.50, 0.96])), (1.0, L([0.62, 0.28, 0.90]))]
    o = NT("bball_out", 0.08)
    sw = o.math("FRACT", o.math("MULTIPLY_ADD", o.noise(1.6, 3), 3.0, o.math("MULTIPLY", o.x, 2.0)))
    o.color(o.ramp(sw, pal))
    o.bump(o.noise(200, 2), 0.02)
    n = NT("bball_in", 0.15)
    sw2 = n.math("FRACT", n.math("MULTIPLY_ADD", n.noise(1.6, 3), 3.0, n.math("MULTIPLY", n.x, 2.0)))
    n.color(n.ramp(sw2, pal))
    sss(n.m, 0.15, (0.06, 0.04, 0.04))
    n.bump(n.noise(90, 2), 0.05)
    return bm, o.m, n.m, "彈力球", "bouncy ball"


# ---------- 梅爾檸檬（深黃偏橘的檸檬，切面橘黃果肉 10 瓣） ----------
def make_meyer_lemon():
    A, R = 0.58, 0.45

    def ml(u, y, z):
        tip = 1 - 0.45 * abs(u) ** 6
        return (A * u * (1 + 0.08 * abs(u) ** 8), R * y * tip, R * 0.95 + R * 0.95 * z * tip)
    return citrus("meyer", A, R, ([0.98, 0.70, 0.06], [1.0, 0.80, 0.16]), [1.0, 0.94, 0.78],
                  [1.0, 0.80, 0.22], [0.98, 0.66, 0.10], 10, "梅爾檸檬", "meyer lemon", shape=ml)


# ---------- 甜蜜柚（oroblanco：綠皮、淡黃果肉 11 瓣） ----------
def make_oroblanco():
    return citrus("oroblanco", 0.56, 0.54, ([0.46, 0.66, 0.12], [0.70, 0.80, 0.22]), [1.0, 0.97, 0.88],
                  [1.0, 0.94, 0.62], [0.96, 0.86, 0.44], 11, "甜蜜柚", "oroblanco")


# ---------- 四季桔（calamansi：小圓、綠轉橘的皮，亮橘果肉 9 瓣） ----------
def make_calamansi():
    return citrus("calamansi", 0.40, 0.39, ([0.36, 0.62, 0.10], [0.96, 0.58, 0.08]), [1.0, 0.88, 0.60],
                  [1.0, 0.62, 0.10], [0.98, 0.50, 0.04], 9, "四季桔", "calamansi")


# ---------- 橘肉西瓜（同西瓜的條紋皮，切面亮橘果肉＋黑籽） ----------
def make_orange_watermelon():
    A, B = 0.76, 0.54
    ZC = B * 0.96
    bm = mesh_from_sphere(lambda u, y, z: (A * u, B * y, ZC + B * z))
    o = NT("omelon_out", 0.35)
    n_ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    w = o.math("SINE", o.math("ADD", o.math("MULTIPLY", n_ang, 8.0), o.math("MULTIPLY", o.noise(4, 6), 3.0)))
    o.color(o.ramp(w, [(0.0, L([0.05, 0.22, 0.06])), (0.45, L([0.07, 0.28, 0.08])), (0.6, L([0.30, 0.55, 0.20])), (1.0, L([0.36, 0.60, 0.24]))]))
    o.bump(o.noise(40), 0.05)
    n = NT("omelon_in", 0.55)
    q = n.vec("MULTIPLY", n.vec("SUBTRACT", n.co, (0, 0, ZC)), (1 / A, 1 / B, 1 / B))
    rn = n.vec("LENGTH", q)
    flesh = n.ramp(n.math("MULTIPLY_ADD", n.noise(25), 0.01, rn),
                   [(0.0, L([1.0, 0.46, 0.08])), (0.84, L([1.0, 0.58, 0.20])), (0.88, L([0.97, 0.92, 0.76])),
                    (0.95, L([0.70, 0.85, 0.55])), (0.965, L([0.07, 0.30, 0.08])), (1.0, L([0.05, 0.22, 0.06]))])
    sparkle = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(40), 0.25), n.math("LESS_THAN", rn, 0.84))
    flesh = n.mix(n.math("MULTIPLY", sparkle, 0.25), flesh, L([1.0, 0.72, 0.42]))
    seed = n.math("MULTIPLY", n.math("LESS_THAN", n.voronoi(9), 0.07),
                  n.math("MULTIPLY", n.math("GREATER_THAN", rn, 0.42), n.math("LESS_THAN", rn, 0.78)))
    n.color(n.mix(seed, flesh, L([0.04, 0.03, 0.03])))
    sss(n.m, 0.2, (0.12, 0.06, 0.02))
    n.bump(n.noise(80), 0.2)
    return bm, o.m, n.m, "橘肉西瓜", "orange watermelon"


# ---------- 紫番茄（深紅紫皮；切面紫紅果壁＋綠色果膠子房） ----------
def make_purple_tomato():
    R = 0.50
    ZC = R * 0.82

    def tom(u, y, z):
        lobe = 1 + 0.06 * math.cos(6 * math.atan2(y, u))
        return (R * u * lobe, R * y * lobe, ZC + R * 0.80 * z)
    bm = mesh_from_sphere(tom)
    o = NT("ptomato_skin", 0.15)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.36, 0.08, 0.12])), (0.6, L([0.50, 0.12, 0.14])), (1.0, L([0.44, 0.30, 0.12]))]))
    o.bump(o.noise(30), 0.03)
    n = NT("ptomato_in", 0.25)
    rn = ell_rn(n, R, R, R * 0.80, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    lob = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 3.0)))
    loc = n.math("MULTIPLY", n.math("GREATER_THAN", lob, 0.35), n.math("MULTIPLY", step(n, rn, 0.22), n.math("LESS_THAN", rn, 0.72)))
    seeds = n.math("MULTIPLY", loc, n.math("LESS_THAN", n.voronoi(30), 0.10))
    wall = n.ramp(n.noise(10), [(0.0, L([0.62, 0.10, 0.16])), (1.0, L([0.76, 0.18, 0.20]))])
    gel = n.ramp(n.noise(14), [(0.0, L([0.40, 0.56, 0.16])), (1.0, L([0.56, 0.66, 0.24]))])
    col = n.mix(seeds, n.mix(loc, wall, gel), L([0.92, 0.86, 0.56]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.40, 0.10, 0.12])))
    sss(n.m, 0.2, (0.2, 0.05, 0.05))
    n.bump(n.noise(60), 0.1)
    return bm, o.m, n.m, "紫番茄", "purple tomato"


# ---------- 紅蔥頭（長圓、銅粉色外皮；切面粉紫色同心圈） ----------
def make_shallot():
    R = 0.40
    ZC = R * 1.10

    def sh(u, y, z):
        k = 1 - 0.30 * max(0.0, z) ** 2
        return (R * u * k, R * y * k, ZC + R * 1.10 * z * (1 + 0.12 * max(0.0, z) ** 3))
    bm = mesh_from_sphere(sh)
    o = NT("shallot_skin", 0.35)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(4, 2), 0.3, o.math("SINE", o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 18.0))),
                   [(0.0, L([0.62, 0.30, 0.24])), (1.0, L([0.80, 0.50, 0.40]))]))
    o.bump(o.noise(50), 0.05)
    n = NT("shallot_in", 0.25)
    rn = ell_rn(n, R, R, R * 1.10, ZC)
    rings = n.math("FRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(3, 2), 0.02, rn), 9.0))
    edge = n.math("MAXIMUM", n.math("GREATER_THAN", rings, 0.86), n.math("LESS_THAN", rings, 0.05))
    body = n.ramp(n.math("MULTIPLY_ADD", rings, 0.5, n.math("MULTIPLY", rn, 0.5)),
                  [(0.0, L([0.98, 0.92, 0.94])), (0.6, L([0.94, 0.80, 0.86])), (1.0, L([0.86, 0.66, 0.78]))])
    col = n.mix(edge, body, L([0.66, 0.26, 0.48]))
    n.color(n.mix(step(n, rn, 0.97), col, L([0.70, 0.38, 0.30])))
    sss(n.m, 0.4, (0.1, 0.08, 0.08))
    n.bump(edge, 0.15)
    return bm, o.m, n.m, "紅蔥頭", "shallot"


def make_morganite():
    return hexgem("morganite", [(0.0, [0.78, 0.46, 0.46]), (0.6, [0.94, 0.66, 0.62]), (1.0, [1.0, 0.86, 0.80])],
                  [(0.0, [0.86, 0.46, 0.50]), (0.45, [0.98, 0.70, 0.68]), (0.8, [1.0, 0.92, 0.88]), (1.0, [0.88, 0.50, 0.54])],
                  6.0, "摩根石原石", "morganite", R=0.31, A=0.46)


def make_red_beryl():
    return hexgem("redberyl", [(0.0, [0.42, 0.04, 0.10]), (0.6, [0.66, 0.08, 0.18]), (1.0, [0.86, 0.30, 0.36])],
                  [(0.0, [0.48, 0.04, 0.12]), (0.45, [0.80, 0.10, 0.22]), (0.8, [0.98, 0.46, 0.50]), (1.0, [0.54, 0.05, 0.14])],
                  5.0, "紅色綠柱石", "red beryl", R=0.29, A=0.47)


# ---------- 橘柚（tangelo：深紅橘皮、頭上小凸起，切面紅橘果肉 11 瓣） ----------
def make_tangelo():
    A, R = 0.52, 0.49
    ZC = R * 0.95

    def tg(u, y, z):
        neck = 0.12 * max(0.0, u) ** 12
        return (A * u * (1 + neck), R * y * (1 - 0.6 * neck), ZC + R * 0.95 * z * (1 - 0.6 * neck))
    return citrus("tangelo", A, R, ([0.94, 0.30, 0.04], [1.0, 0.42, 0.08]), [1.0, 0.88, 0.70],
                  [1.0, 0.44, 0.10], [0.94, 0.32, 0.06], 11, "橘柚", "tangelo", shape=tg)


# ---------- 酢橘（sudachi：小顆深綠皮，切面黃綠果肉 8 瓣） ----------
def make_sudachi():
    return citrus("sudachi", 0.36, 0.35, ([0.12, 0.40, 0.08], [0.24, 0.54, 0.12]), [0.96, 0.98, 0.82],
                  [0.86, 0.92, 0.36], [0.74, 0.86, 0.24], 8, "酢橘", "sudachi")


# ---------- 香檸（bergamot：黃綠皮、梨形，切面淡黃果肉 10 瓣） ----------
def make_bergamot():
    A, R = 0.56, 0.47

    def bg(u, y, z):
        k = 1 - 0.22 * max(0.0, u) ** 2 + 0.06 * max(0.0, -u)
        return (A * u, R * y * k, R * 0.95 + R * 0.95 * z * k)
    return citrus("bergamot", A, R, ([0.66, 0.74, 0.12], [0.90, 0.86, 0.20]), [0.99, 0.97, 0.84],
                  [0.98, 0.92, 0.48], [0.92, 0.84, 0.34], 10, "香檸", "bergamot", shape=bg)


# ---------- 人參果（pepino：奶黃皮＋紫色條紋；切面淡黃果肉＋中心籽腔） ----------
def make_pepino():
    A, B = 0.50, 0.40
    ZC = B
    bm = mesh_from_sphere(lambda u, y, z: (A * u * (1 - 0.08 * u), B * y * (1 - 0.08 * u), ZC + B * z * (1 - 0.08 * u)), seg=160)
    o = NT("pepino_skin", 0.12)
    ang = o.math("ARCTAN2", o.math("SUBTRACT", o.z, ZC), o.y)
    st = o.math("SINE", o.math("ADD", o.math("MULTIPLY", ang, 7.0), o.math("MULTIPLY", o.noise(3, 4), 2.0)))
    o.color(o.ramp(st, [(0.0, L([0.98, 0.90, 0.56])), (0.70, L([0.98, 0.88, 0.50])), (0.82, L([0.62, 0.30, 0.56])), (1.0, L([0.48, 0.18, 0.46]))]))
    o.bump(o.noise(40), 0.02)
    n = NT("pepino_in", 0.35)
    rn = ell_rn(n, A, B, B, ZC)
    rw = n.math("MULTIPLY_ADD", n.noise(6, 3), 0.03, rn)
    flesh = n.ramp(rw, [(0.0, L([0.96, 0.90, 0.62])), (0.36, L([0.98, 0.92, 0.66])), (0.42, L([1.0, 0.84, 0.44])),
                        (0.90, L([1.0, 0.82, 0.40])), (0.965, L([0.98, 0.90, 0.56])), (1.0, L([0.90, 0.80, 0.46]))])
    core = n.math("LESS_THAN", rw, 0.40)
    seeds = n.math("MULTIPLY", n.math("MULTIPLY", core, n.math("GREATER_THAN", rw, 0.12)),
                   n.math("LESS_THAN", n.voronoi(22), 0.09))
    n.color(n.mix(seeds, flesh, L([0.98, 0.96, 0.84])))
    sss(n.m, 0.3, (0.12, 0.10, 0.04))
    n.bump(n.noise(70), 0.1)
    return bm, o.m, n.m, "人參果", "pepino melon"


# ---------- 紫色大頭菜（kohlrabi：紫皮，切面淡綠白、細細的年輪＋紫邊） ----------
def make_kohlrabi():
    R = 0.46
    ZC = R * 0.92

    def kr(u, y, z):
        k = 1 + 0.06 * max(0.0, -z)
        return (R * u * k, R * y * k, ZC + R * 0.92 * z)
    bm = mesh_from_sphere(kr)
    o = NT("kohlrabi_skin", 0.25)
    o.color(o.ramp(o.noise(5, 3), [(0.0, L([0.34, 0.12, 0.42])), (0.6, L([0.46, 0.18, 0.52])), (1.0, L([0.56, 0.30, 0.58]))]))
    o.bump(o.noise(25), 0.04)
    n = NT("kohlrabi_in", 0.3)
    rn = ell_rn(n, R, R, R * 0.92, ZC)
    rings = n.math("FRACT", n.math("MULTIPLY", n.math("MULTIPLY_ADD", n.noise(4, 2), 0.02, rn), 7.0))
    body = n.ramp(n.math("MULTIPLY_ADD", rings, 0.15, n.math("MULTIPLY", rn, 0.85)),
                  [(0.0, L([0.92, 0.96, 0.80])), (0.6, L([0.86, 0.94, 0.70])), (1.0, L([0.74, 0.88, 0.56]))])
    fib = n.math("MULTIPLY", n.math("GREATER_THAN", rings, 0.92), 0.5)
    col = n.mix(fib, body, L([0.70, 0.84, 0.52]))
    n.color(n.mix(step(n, rn, 0.96), col, L([0.46, 0.16, 0.50])))
    sss(n.m, 0.3, (0.1, 0.12, 0.08))
    n.bump(n.noise(60), 0.08)
    return bm, o.m, n.m, "紫色大頭菜", "kohlrabi"


# ---------- 檸檬黃瓜（圓圓黃皮；切面淡綠果肉＋三瓣籽腔） ----------
def make_lemon_cucumber():
    R = 0.40
    ZC = R * 0.96
    bm = mesh_from_sphere(lambda u, y, z: (R * 1.06 * u, R * y, ZC + R * 0.96 * z), seg=160)
    o = NT("lcuc_skin", 0.3)
    o.color(o.ramp(o.math("MULTIPLY_ADD", o.noise(3, 3), 0.5, o.math("SINE", o.math("MULTIPLY", o.math("ARCTAN2", o.y, o.x), 10.0))),
                   [(0.0, L([0.92, 0.78, 0.16])), (1.0, L([1.0, 0.88, 0.32]))]))
    o.bump(o.math("LESS_THAN", o.voronoi(30), 0.05), 0.3)
    n = NT("lcuc_in", 0.35)
    rn = ell_rn(n, R * 1.06, R, R * 0.96, ZC)
    ang = n.math("ARCTAN2", n.y, n.x)
    tri = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", ang, 1.5)))
    core = n.math("LESS_THAN", rn, n.math("MULTIPLY_ADD", tri, 0.14, 0.42))
    seeds = n.math("MULTIPLY", core, n.math("MULTIPLY", n.math("GREATER_THAN", rn, 0.18), n.math("LESS_THAN", n.voronoi(26), 0.10)))
    flesh = n.ramp(rn, [(0.0, L([0.90, 0.94, 0.74])), (0.5, L([0.84, 0.93, 0.66])), (0.88, L([0.72, 0.88, 0.50])), (1.0, L([0.90, 0.82, 0.30]))])
    col = n.mix(seeds, n.mix(core, flesh, L([0.94, 0.96, 0.82])), L([0.98, 0.96, 0.86]))
    n.color(n.mix(step(n, rn, 0.95), col, L([0.96, 0.82, 0.22])))
    sss(n.m, 0.3)
    n.bump(n.noise(60), 0.1)
    return bm, o.m, n.m, "檸檬黃瓜", "lemon cucumber"


def make_tanzanite():
    return hexgem("tanzanite", [(0.0, [0.16, 0.12, 0.46]), (0.6, [0.30, 0.24, 0.70]), (1.0, [0.56, 0.48, 0.88])],
                  [(0.0, [0.14, 0.10, 0.44]), (0.45, [0.34, 0.26, 0.78]), (0.8, [0.66, 0.58, 0.96]), (1.0, [0.18, 0.12, 0.50])],
                  6.0, "丹泉石原石", "tanzanite", R=0.30, A=0.47)


def make_peridot():
    return hexgem("peridot", [(0.0, [0.36, 0.50, 0.06]), (0.6, [0.56, 0.72, 0.12]), (1.0, [0.80, 0.90, 0.34])],
                  [(0.0, [0.34, 0.50, 0.04]), (0.45, [0.58, 0.78, 0.12]), (0.8, [0.86, 0.96, 0.44]), (1.0, [0.40, 0.56, 0.06])],
                  5.0, "橄欖石原石", "peridot", R=0.31, A=0.46)


OBJECTS = {"egg": make_egg, "watermelon": make_watermelon, "cake": make_cake,
           "orange": make_orange, "kiwi": make_kiwi, "avocado": make_avocado, "dragonfruit": make_dragonfruit,
           "cheese": make_cheese, "bread": make_bread, "rainbow_cake": make_rainbow_cake, "geode": make_geode,
           "candle": make_candle, "soap": make_soap,
           # 2026-11-17 加（一天 6 支 Blender）
           "lemon": make_lemon, "swiss_roll": make_swiss_roll, "tomato": make_tomato, "jawbreaker": make_jawbreaker,
           "pomegranate": make_pomegranate, "sushi_roll": make_sushi_roll, "lime": make_lime, "tiramisu": make_tiramisu,
           "red_onion": make_red_onion, "peach": make_peach, "grapefruit": make_grapefruit, "cucumber": make_cucumber,
           # 2026-11-20 加
           "starfruit": make_starfruit, "log": make_log,
           # 2026-11-21 加
           "battenberg": make_battenberg, "corn": make_corn,
           # 2026-11-22 加
           "red_cabbage": make_red_cabbage, "pineapple": make_pineapple,
           # 2026-11-24 加
           "lotus_root": make_lotus_root, "scotch_egg": make_scotch_egg,
           # 2026-11-25 加
           "fig": make_fig, "mosaic_jelly": make_mosaic_jelly,
           # 2026-11-26 加
           "papaya": make_papaya, "sandstone": make_sandstone,
           # 2026-11-27 加（站長：多排切割）
           "agate": make_agate, "neapolitan": make_neapolitan, "galaxy_resin": make_galaxy_resin,
           # 2026-11-27 15:00 加
           "honeycomb_toffee": make_honeycomb_toffee, "mille_crepe": make_mille_crepe,
           # 2026-11-27 21:00 加
           "chioggia_beet": make_chioggia_beet, "bath_bomb": make_bath_bomb,
           # 2026-11-28 09:00 加
           "marble_cake": make_marble_cake, "purple_yam": make_purple_yam,
           # 2026-11-28 15:00 加
           "strawberry": make_strawberry, "river_resin": make_river_resin,
           # 2026-11-28 21:00 加
           "melted_crayon": make_melted_crayon, "brownie": make_brownie,
           # 2026-11-29 09:00 加
           "pumpkin": make_pumpkin, "lasagna": make_lasagna,
           # 2026-11-29 15:00 加
           "mooncake": make_mooncake, "coconut": make_coconut,
           # 2026-11-29 21:00 加
           "persimmon": make_persimmon, "nougat": make_nougat,
           # 2026-11-30 09:00 加
           "salami": make_salami, "pear": make_pear,
           # 2026-11-30 15:00 加
           "eggplant": make_eggplant, "terrazzo": make_terrazzo,
           # 2026-11-30 21:00 加
           "truffle": make_truffle, "rubber_band_ball": make_rubber_band_ball,
           # 2026-12-01 09:00 加
           "licorice_allsort": make_licorice_allsort, "golf_ball": make_golf_ball,
           # 2026-12-01 15:00 加
           "lychee": make_lychee, "swirl_lollipop": make_swirl_lollipop,
           # 2026-12-01 21:00 加
           "mango": make_mango, "millefiori": make_millefiori,
           # 2026-12-02 09:00 加
           "ammonite": make_ammonite, "watermelon_radish": make_watermelon_radish,
           # 2026-12-02 15:00 加
           "macaron": make_macaron, "banana": make_banana,
           # 2026-12-02 21:00 加
           "passion_fruit": make_passion_fruit, "onigiri": make_onigiri,
           # 2026-12-03 09:00 加
           "guava": make_guava, "sand_art": make_sand_art,
           # 2026-12-03 15:00 加
           "cantaloupe": make_cantaloupe, "malachite": make_malachite,
           # 2026-12-03 21:00 加
           "daifuku": make_daifuku, "opal": make_opal,
           # 2026-12-04 09:00 加
           "tiger_eye": make_tiger_eye, "cheesecake": make_cheesecake,
           # 2026-12-04 15:00 加
           "earth": make_earth, "kiwano": make_kiwano,
           # 2026-12-04 21:00 加
           "mangosteen": make_mangosteen, "baseball": make_baseball,
           # 2026-12-05 09:00 加
           "mousse_dome": make_mousse_dome, "tourmaline": make_tourmaline,
           # 2026-12-05 15:00 加
           "plum": make_plum, "bowling_ball": make_bowling_ball,
           # 2026-12-05 21:00 加
           "bell_pepper": make_bell_pepper, "pearl": make_pearl,
           # 2026-12-06 09:00 加
           "apple": make_apple, "fruitcake": make_fruitcake,
           # 2026-12-06 15:00 加
           "fluorite": make_fluorite, "rocky_road": make_rocky_road,
           # 2026-12-06 21:00 加
           "lapis": make_lapis, "zebra_cake": make_zebra_cake,
           # 2026-12-07 09:00 加
           "rhodochrosite": make_rhodochrosite, "durian": make_durian,
           # 2026-12-07 15:00 加
           "pine_cone": make_pine_cone, "blue_cheese": make_blue_cheese,
           # 2026-12-07 21:00 加
           "beef_wellington": make_beef_wellington, "snowflake_obsidian": make_snowflake_obsidian,
           # 2026-12-08 09:00 加
           "rose_quartz": make_rose_quartz, "pecan_pie": make_pecan_pie,
           # 2026-12-08 15:00 加
           "blood_orange": make_blood_orange, "amber": make_amber,
           # 2026-12-08 21:00 加
           "peanut_butter_cup": make_peanut_butter_cup, "jade": make_jade,
           # 2026-12-09 09:00 加
           "tamagoyaki": make_tamagoyaki, "bismuth": make_bismuth,
           # 2026-12-09 15:00 加
           "jupiter": make_jupiter, "tangyuan": make_tangyuan,
           # 2026-12-09 21:00 加
           "century_egg": make_century_egg, "petrified_wood": make_petrified_wood,
           # 2026-12-10 09:00 加
           "carrot": make_carrot, "labradorite": make_labradorite,
           # 2026-12-10 15:00 加
           "red_velvet": make_red_velvet, "ruby_zoisite": make_ruby_zoisite,
           # 2026-12-10 21:00 加
           "okra": make_okra, "ocean_jasper": make_ocean_jasper,
           # 2026-12-11 09:00 加
           "taro": make_taro, "salt_block": make_salt_block,
           # 2026-12-11 15:00 加
           "walnut": make_walnut, "burger": make_burger,
           # 2026-12-11 21:00 加
           "garlic": make_garlic, "choc_ice": make_choc_ice,
           # 2026-12-12 09:00 加
           "honeycomb": make_honeycomb, "xiaolongbao": make_xiaolongbao,
           # 2026-12-12 15:00 加
           "egg_tart": make_egg_tart, "tennis_ball": make_tennis_ball,
           # 2026-12-12 21:00 加
           "lava_cake": make_lava_cake, "artichoke": make_artichoke,
           # 2026-12-22 21:00 加
           "jelly_donut": make_jelly_donut, "cream_puff": make_cream_puff,
           "hazelnut_praline": make_hazelnut_praline, "flan": make_flan,
           "bao_bun": make_bao_bun, "egg_yolk_pastry": make_egg_yolk_pastry,
           "pineapple_cake": make_pineapple_cake, "kitchen_sponge": make_kitchen_sponge,
           "caramel_bar": make_caramel_bar, "cake_pop": make_cake_pop,
           # 2026-12-23 21:00 加
           "yule_log": make_yule_log, "cinnamon_roll": make_cinnamon_roll,
           "baumkuchen": make_baumkuchen, "black_forest": make_black_forest,
           "sandwich": make_sandwich, "pencil": make_pencil,
           "turquoise": make_turquoise, "amethyst": make_amethyst,
           "choc_chip_cookie": make_choc_chip_cookie, "panettone": make_panettone,
           "brie": make_brie, "dorayaki": make_dorayaki,
           # 2026-12-25 15:00 加
           "gold_kiwi": make_gold_kiwi, "pink_lemon": make_pink_lemon,
           "pomelo": make_pomelo, "yellow_watermelon": make_yellow_watermelon,
           "red_dragonfruit": make_red_dragonfruit, "beetroot": make_beetroot,
           "prickly_pear": make_prickly_pear, "tamarillo": make_tamarillo,
           "green_cabbage": make_green_cabbage, "rambutan": make_rambutan,
           "cricket_ball": make_cricket_ball, "watermelon_tourmaline": make_watermelon_tourmaline,
           # 2026-12-27 15:00 加（依切割排行：柑橘、鮮豔蔬果、寶石、分層球）
           "cara_cara": make_cara_cara, "tangerine": make_tangerine,
           "yuzu": make_yuzu, "star_apple": make_star_apple,
           "bitter_melon": make_bitter_melon, "butternut": make_butternut,
           "green_zebra": make_green_zebra, "yellow_dragonfruit": make_yellow_dragonfruit,
           "ametrine": make_ametrine, "emerald": make_emerald,
           "glass_marble": make_glass_marble, "radicchio": make_radicchio,
           # 2026-12-28 09:00 加（依切割排行：鮮豔蔬果、寶石、分層球）
           "honeydew": make_honeydew, "red_kiwi": make_red_kiwi,
           "purple_carrot": make_purple_carrot, "golden_beet": make_golden_beet,
           "yellow_onion": make_yellow_onion, "sapphire": make_sapphire,
           "yarn_ball": make_yarn_ball, "kabocha": make_kabocha,
           # 2026-12-30 09:00 加（依切割排行：柑橘、鮮豔蔬果、寶石、彩色球）
           "kumquat": make_kumquat, "dekopon": make_dekopon,
           "square_watermelon": make_square_watermelon, "golden_tomato": make_golden_tomato,
           "canary_melon": make_canary_melon, "citrine": make_citrine,
           "aquamarine": make_aquamarine, "bouncy_ball": make_bouncy_ball,
           # 2026-12-31 21:00 加（依切割排行：柑橘、鮮豔蔬果、寶石）
           "meyer_lemon": make_meyer_lemon, "oroblanco": make_oroblanco,
           "calamansi": make_calamansi, "orange_watermelon": make_orange_watermelon,
           "purple_tomato": make_purple_tomato, "shallot": make_shallot,
           "morganite": make_morganite, "red_beryl": make_red_beryl,
           # 2027-01-01 21:00 加（依切割排行：柑橘、鮮豔蔬果、寶石）
           "tangelo": make_tangelo, "sudachi": make_sudachi,
           "bergamot": make_bergamot, "pepino": make_pepino,
           "kohlrabi": make_kohlrabi, "lemon_cucumber": make_lemon_cucumber,
           "tanzanite": make_tanzanite, "peridot": make_peridot}
