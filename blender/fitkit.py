"""「剛好塞進去」系列共用：2D 不規則輪廓（純 numpy，可在 Blender 外測試）、擠出成積木、挖洞、木頭材質、緩動曲線。
輪廓一律逆時針（CCW）、以面積重心為原點、最遠點半徑＝1。
"""
import math

import numpy as np

# ---------- 2D 幾何 ----------


def _arc(c, r, a0, a1, n=24):
    a = np.linspace(a0, a1, n)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def centroid(P):
    x, y = P[:, 0], P[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * cr.sum()
    return np.array([np.sum((x + np.roll(x, -1)) * cr), np.sum((y + np.roll(y, -1)) * cr)]) / (6 * a)


def dedupe(P, eps=1e-6):
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) > eps:
            keep.append(i)
    P = P[keep]
    if np.linalg.norm(P[0] - P[-1]) < eps:
        P = P[:-1]
    return P


def fillet(P, r, seg=7, min_turn=12):
    """每個轉角（轉超過 min_turn 度）改成半徑 r 的圓弧（凸角、凹角都行）。"""
    P = dedupe(np.asarray(P, float))
    n = len(P)
    out = []
    for i in range(n):
        a, p, b = P[i - 1], P[i], P[(i + 1) % n]
        l1, l2 = np.linalg.norm(p - a), np.linalg.norm(b - p)
        d1, d2 = (p - a) / l1, (b - p) / l2
        turn = math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2)
        if abs(turn) < math.radians(min_turn):
            out.append(p)
            continue
        half = abs(turn) / 2
        t = min(r * math.tan(half), 0.45 * min(l1, l2))
        re = t / math.tan(half)
        t1 = p - d1 * t
        nl = np.array([-d1[1], d1[0]]) * (1 if turn > 0 else -1)
        c = t1 + nl * re
        a0 = math.atan2(*(t1 - c)[::-1])
        out.extend(_arc(c, re, a0, a0 + turn, seg))
    return dedupe(np.array(out))


def offset(P, d):
    """沿頂點法線往外推 d（負值往內）。輪廓要先 fillet 過（沒有尖角）。"""
    n = len(P)
    nrm = np.zeros_like(P)
    for i in range(n):
        e1 = P[i] - P[i - 1]
        e2 = P[(i + 1) % n] - P[i]
        n1 = np.array([e1[1], -e1[0]]) / np.linalg.norm(e1)
        n2 = np.array([e2[1], -e2[0]]) / np.linalg.norm(e2)
        m = n1 + n2
        m /= np.linalg.norm(m) or 1
        nrm[i] = m / max(0.5, m @ n1)
    return P + nrm * d


def normalize(P):
    P = np.asarray(P, float)
    if area(P) < 0:
        P = P[::-1]
    P = P - centroid(P)
    return P / np.max(np.linalg.norm(P, axis=1))


def resample(P, n):
    """沿周長等距取 n 點（polar 形狀用不到）。"""
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])], 1)


def inside(pts, P):
    """點在多邊形內？（ray casting）"""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x1, y1 = P[:, 0][None], P[:, 1][None]
    x2, y2 = np.roll(P[:, 0], -1)[None], np.roll(P[:, 1], -1)[None]
    c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
    return c.sum(1) % 2 == 1


def rot2(P, a):
    c, s = math.cos(a), math.sin(a)
    return P @ np.array([[c, s], [-s, c]])


def polar(fn, n=240):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = fn(a)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


# ---------- 形狀庫 ----------


def _knob(p0, p1, s, rc=0.17, wn=0.09, nk=0.04):
    """拼圖邊：p0→p1 中間一個凸出（s=+1，往右手邊＝外面）或凹進（s=-1）的圓頭。"""
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([u[1], -u[0]]) * s
    m = (p0 + p1) / 2
    c = m + n * (nk + math.sqrt(rc * rc - wn * wn))
    e1 = c - u * wn - n * math.sqrt(rc * rc - wn * wn)
    e2 = c + u * wn - n * math.sqrt(rc * rc - wn * wn)
    a0 = math.atan2(*(e1 - c)[::-1])
    a1 = math.atan2(*(e2 - c)[::-1])
    far = c + n * rc
    best = None
    for sweep in ((a1 - a0) % (2 * math.pi), (a1 - a0) % (2 * math.pi) - 2 * math.pi):
        mid = c + rc * np.array([math.cos(a0 + sweep / 2), math.sin(a0 + sweep / 2)])
        d = np.linalg.norm(mid - far)
        if best is None or d < best[0]:
            best = (d, sweep)
    pts = [p0, m - u * wn, m - u * wn + n * nk]
    pts += list(_arc(c, rc, a0, a0 + best[1], 28))
    pts += [m + u * wn + n * nk, m + u * wn]
    return pts


def puzzle(pattern=(1, -1, 1, -1)):
    sq = [np.array(p, float) for p in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
    pts = []
    for k in range(4):
        s = pattern[k]
        e = _knob(sq[k], sq[(k + 1) % 4], -s)        # CCW 時右手邊是外面 → 往外凸要用 -1
        pts += e
    return fillet(np.array(pts), 0.035, min_turn=30)


def keyhole():
    c, r = np.array([0, 0.32]), 0.42
    w = 0.16
    y = c[1] - math.sqrt(r * r - w * w)
    a0 = math.atan2(y - c[1], w)
    a1 = math.atan2(y - c[1], -w) + 2 * math.pi
    pts = [(0.3, -0.95), (w, y)] + list(_arc(c, r, a0, a1, 64)) + [(-w, y), (-0.3, -0.95)]
    return fillet(np.array(pts), 0.06)


def star(k=5, inner=0.5):
    a = np.arange(2 * k) * math.pi / k + math.pi / 2
    r = np.where(np.arange(2 * k) % 2 == 0, 1.0, inner)
    return fillet(np.stack([r * np.cos(a), r * np.sin(a)], 1), 0.09)


def gear(k=8, ro=1.0, ri=0.78):
    pts = []
    for i in range(k):
        a = 2 * math.pi * i / k
        da = 2 * math.pi / k
        for f, r in ((0.0, ri), (0.18, ro), (0.42, ro), (0.6, ri)):
            pts.append((r * math.cos(a + f * da), r * math.sin(a + f * da)))
    return fillet(np.array(pts), 0.05)


def heart():
    """兩個圓＋一個 V：尖底、上面圓弧中間凹。"""
    r, cy, cx = 0.55, 0.35, 0.5
    tip = np.array([0.0, -1.15])
    ytop = cy + math.sqrt(r * r - cx * cx)

    def tangent(c, side):
        d = np.linalg.norm(c - tip)
        phi = math.atan2(*(tip - c)[::-1])
        b = math.acos(r / d)
        cand = [phi + b, phi - b]
        pts = [c + r * np.array([math.cos(a), math.sin(a)]) for a in cand]
        k = int(np.argmax([side * p[0] for p in pts]))
        return cand[k]

    cr, cl = np.array([cx, cy]), np.array([-cx, cy])
    rf = 0.12                                   # 中間凹處用一個跟兩圓都相切的小圓收圓
    cf = np.array([0.0, cy + math.sqrt((r + rf) ** 2 - cx * cx)])
    tr = cr + (cf - cr) / np.linalg.norm(cf - cr) * r
    tl = cl + (cf - cl) / np.linalg.norm(cf - cl) * r
    a_r0 = tangent(cr, 1)
    a_r1 = math.atan2(*(tr - cr)[::-1])
    a_l0 = math.atan2(*(tl - cl)[::-1])
    a_l1 = tangent(cl, -1)
    a_r1 = a_r1 if a_r1 > a_r0 else a_r1 + 2 * math.pi
    a_l1 = a_l1 if a_l1 > a_l0 else a_l1 + 2 * math.pi
    f0 = math.atan2(*(tr - cf)[::-1])
    f1 = math.atan2(*(tl - cf)[::-1])
    if f1 > f0:
        f1 -= 2 * math.pi
    pts = [tip] + list(_arc(cr, r, a_r0, a_r1, 40)) + list(_arc(cf, rf, f0, f1, 10)[1:-1]) + list(_arc(cl, r, a_l0, a_l1, 40))
    return fillet(np.array(pts), 0.1, min_turn=25)


def bolt():
    return fillet(np.array([(0.2, 1), (-0.55, -0.1), (-0.05, -0.1), (-0.3, -1), (0.6, 0.18), (0.08, 0.18)]), 0.07)


def plus():
    a, b = 0.3, 0.95
    return fillet(np.array([(a, -b), (a, -a), (b, -a), (b, a), (a, a), (a, b), (-a, b), (-a, a), (-b, a), (-b, -a), (-a, -a), (-a, -b)]), 0.08)


def house():
    return fillet(np.array([(-0.7, -0.8), (0.7, -0.8), (0.7, 0.15), (0.0, 0.85), (-0.35, 0.5), (-0.35, 0.78), (-0.55, 0.78), (-0.55, 0.3), (-0.7, 0.15)]), 0.06)


def flower(k=6):
    return polar(lambda a: 0.78 + 0.22 * np.cos(k * a))


def blob(seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 6.3, 3)
    return polar(lambda a: 1 + 0.16 * np.sin(2 * a + p[0]) + 0.12 * np.sin(3 * a + p[1]) + 0.07 * np.sin(5 * a + p[2]))


def tetro_l():
    return fillet(np.array([(0, 0), (2, 0), (2, 1), (1, 1), (1, 3), (0, 3)]) * 0.5, 0.06)


def cat():
    """貓頭：橢圓臉＋兩個尖耳朵。"""
    ears = [(math.radians(48), (0.85, 1.3)), (math.radians(132), (-0.85, 1.3))]
    out = []
    for ang in np.linspace(0, 2 * math.pi, 180, endpoint=False):
        ear = [e for e in ears if abs(ang - e[0]) < math.radians(20)]
        if not ear:
            out.append((math.cos(ang), 0.85 * math.sin(ang)))
        elif not out or tuple(out[-1]) != ear[0][1]:
            out.append(ear[0][1])
    return fillet(np.array(out), 0.08, min_turn=20)


def weird(seed=0):
    """奇形怪狀：長短不一的「手臂」＋深淺不一的凹口，不對稱，只有一個角度放得進去。"""
    rng = np.random.default_rng(seed)
    arms = int(rng.integers(4, 7))
    n = arms * 2
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + rng.uniform(-0.3, 0.3, n) * math.pi / arms
    r = np.where(np.arange(n) % 2 == 0, rng.uniform(0.62, 1.0, n), rng.uniform(0.32, 0.6, n))
    pts = []
    for k in range(n):
        if k % 2 == 0 and rng.random() < 0.6:          # 手臂末端做成平頭（兩個點），比較像積木
            w = rng.uniform(0.08, 0.16)
            pts += [(r[k] * math.cos(a[k] - w), r[k] * math.sin(a[k] - w)), (r[k] * math.cos(a[k] + w), r[k] * math.sin(a[k] + w))]
        else:
            pts.append((r[k] * math.cos(a[k]), r[k] * math.sin(a[k])))
    return fillet(np.array(pts), 0.06)


SHAPES = {"puzzle": puzzle, "keyhole": keyhole, "star": star, "gear": gear, "heart": heart, "bolt": bolt,
          "plus": plus, "house": house, "flower": flower, "blob": blob, "tetro": tetro_l, "cat": cat, "weird": weird}
SYM = {"star": 5, "gear": 8, "flower": 6, "plus": 4}       # 旋轉對稱：故意轉錯角度時要轉半格


def shape(name, **kw):
    return normalize(SHAPES[name](**kw))


# ---------- 緩動 ----------


def clamp01(x):
    return min(1.0, max(0.0, x))


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def ease_out(x, p=3):
    return 1 - (1 - clamp01(x)) ** p


def ease_in(x, p=2):
    return clamp01(x) ** p


def sink(u):
    """空氣墊下沉：放手後很快到「終端速度」然後幾乎等速，最後一下子坐到底。0→1。"""
    u = clamp01(u)
    k = 5.0
    f = lambda v: v - (1 - math.exp(-k * v)) / k
    return f(u) / f(1.0)


def lerp(a, b, t):
    return a + (b - a) * t


# ---------- Blender 端（import bpy 才能用） ----------


def prism_bm(P, z0, z1):
    """2D 輪廓擠出成柱體（bmesh）。"""
    import bmesh
    bm = bmesh.new()
    lo = [bm.verts.new((x, y, z0)) for x, y in P]
    hi = [bm.verts.new((x, y, z1)) for x, y in P]
    n = len(P)
    top = bm.faces.new(hi)
    bot = bm.faces.new(lo[::-1])
    top.smooth = bot.smooth = False
    for i in range(n):
        f = bm.faces.new((lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]))
        f.smooth = True
    bm.normal_update()
    return bm


def prism(name, P, z0, z1, m=None, bevel=0.0, coll=None):
    import bpy
    bm = prism_bm(P, z0, z1)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if hasattr(me, "use_auto_smooth"):
        me.use_auto_smooth = True
        me.auto_smooth_angle = math.radians(40)
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    if bevel:
        b = ob.modifiers.new("bev", "BEVEL")
        b.width = bevel
        b.segments = 3
        b.limit_method = "ANGLE"
        b.angle_limit = math.radians(50)
        b.harden_normals = False
    if m:
        me.materials.append(m)
    return ob


def cut(target, cutter, apply=True):
    """布林減：target 減掉 cutter（cutter 會被刪掉）。"""
    import bpy
    md = target.modifiers.new("bool", "BOOLEAN")
    md.operation = "DIFFERENCE"
    md.solver = "EXACT"
    md.object = cutter
    if apply:
        bpy.context.view_layer.objects.active = target
        for o in bpy.context.selected_objects:
            o.select_set(False)
        target.select_set(True)
        # 先做布林（在倒角之前，倒角留著當活的修改器，洞口也會一起倒角）
        bpy.ops.object.modifier_move_to_index(modifier=md.name, index=0)
        bpy.ops.object.modifier_apply(modifier=md.name)
        bpy.data.objects.remove(cutter)
    return target


WOODS = {   # (淺, 深) sRGB
    "maple": ((0.90, 0.76, 0.56), (0.76, 0.58, 0.38)),
    "walnut": ((0.42, 0.27, 0.17), (0.25, 0.15, 0.09)),
    "cherry": ((0.78, 0.43, 0.26), (0.58, 0.28, 0.15)),
    "padauk": ((0.90, 0.40, 0.20), (0.70, 0.24, 0.11)),
    "purple": ((0.55, 0.27, 0.44), (0.38, 0.16, 0.30)),
    "oak": ((0.82, 0.66, 0.45), (0.64, 0.48, 0.30)),
    "wenge": ((0.30, 0.21, 0.15), (0.15, 0.10, 0.07)),
    "yellow": ((0.95, 0.78, 0.34), (0.82, 0.62, 0.22)),
    "ash": ((0.88, 0.82, 0.70), (0.74, 0.66, 0.52)),
}


def wood_mat(name, wood="maple", rough=0.42, coat=0.25, seed=0, scale=3.0, offset=None):
    """程序木紋（Wave texture 年輪＋拉長的雜訊纖維）。同一個 seed＝同一塊木板；
    offset＝物件座標先加這個向量再取紋理（積木用：放到定位時跟桌面紋理完全接上）。"""
    import bpy
    from kit import srgb2lin as L
    light, dark = WOODS[wood]
    rng = np.random.default_rng(seed)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links
    p = N["Principled BSDF"]
    p.inputs["Roughness"].default_value = rough
    for k in ("Coat Weight", "Clearcoat"):
        if k in p.inputs:
            p.inputs[k].default_value = coat
            break
    tc = N.new("ShaderNodeTexCoord")
    co = tc.outputs["Object"]
    if offset is not None:
        add = N.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.inputs[1].default_value = tuple(offset)
        Lk.new(co, add.inputs[0])
        co = add.outputs[0]
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = tuple(rng.uniform(-50, 50, 3))
    mp.inputs["Rotation"].default_value = (0, 0, rng.uniform(-0.3, 0.3))
    mp.inputs["Scale"].default_value = (0.25, 1.0, 1.0)
    Lk.new(co, mp.inputs["Vector"])
    wv = N.new("ShaderNodeTexWave")
    wv.bands_direction = "Y"
    wv.inputs["Scale"].default_value = scale
    wv.wave_profile = "SAW"
    wv.inputs["Distortion"].default_value = 4.0
    wv.inputs["Detail"].default_value = 6.0
    wv.inputs["Detail Scale"].default_value = 1.5
    Lk.new(mp.outputs["Vector"], wv.inputs["Vector"])
    mp2 = N.new("ShaderNodeMapping")
    mp2.inputs["Scale"].default_value = (2.0, 60.0, 60.0)
    Lk.new(co, mp2.inputs["Vector"])
    fib = N.new("ShaderNodeTexNoise")
    fib.inputs["Scale"].default_value = 3.0
    fib.inputs["Detail"].default_value = 4.0
    Lk.new(mp2.outputs["Vector"], fib.inputs["Vector"])
    mx = N.new("ShaderNodeMath")
    mx.operation = "MULTIPLY_ADD"
    Lk.new(wv.outputs["Fac"], mx.inputs[0])
    mx.inputs[1].default_value = 0.8
    mx2 = N.new("ShaderNodeMath")
    mx2.operation = "MULTIPLY"
    Lk.new(fib.outputs["Fac"], mx2.inputs[0])
    mx2.inputs[1].default_value = 0.25
    Lk.new(mx2.outputs[0], mx.inputs[2])
    cr = N.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.45
    cr.color_ramp.elements[1].position = 1.0
    cr.color_ramp.elements[0].color = (*L(light), 1)
    cr.color_ramp.elements[1].color = (*L(dark), 1)
    mid = cr.color_ramp.elements.new(0.8)
    mid.color = (*L(np.add(np.multiply(light, 0.75), np.multiply(dark, 0.25))), 1)
    Lk.new(mx.outputs[0], cr.inputs["Fac"])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.05
    bp.inputs["Distance"].default_value = 0.02
    Lk.new(mx.outputs[0], bp.inputs["Height"])
    Lk.new(bp.outputs["Normal"], p.inputs["Normal"])
    Lk.new(cr.outputs["Color"], p.inputs["Base Color"])
    return m


def ring_mat(name, wood="oak", S=0.4, rings=5, rough=0.4, coat=0.2, seed=0):
    """年輪（樹幹橫切面）木紋，圓心在物件原點，年輪半徑是等比的：每縮小 S 倍剛好多 rings 圈，
    所以「整個畫面縮放 S 倍」後紋理一模一樣 → 無限推近的循環也接得起來。只看 xy，所以每層積木都同一塊木頭、紋理連續。"""
    import bpy
    from kit import srgb2lin as L
    light, dark = WOODS[wood]
    rng = np.random.default_rng(seed)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links
    p = N["Principled BSDF"]
    p.inputs["Roughness"].default_value = rough
    for k in ("Coat Weight", "Clearcoat"):
        if k in p.inputs:
            p.inputs[k].default_value = coat
            break

    def math(op, a, b=None, v=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                Lk.new(x, n.inputs[i])
        return n.outputs[0]

    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    Lk.new(tc.outputs["Object"], sep.inputs[0])
    x, y = sep.outputs["X"], sep.outputs["Y"]
    r = math("SQRT", math("ADD", math("MULTIPLY", x, x), math("MULTIPLY", y, y)))
    th = math("ARCTAN2", y, x)
    # 相位＝ log(r)/log(S) * rings ＋ 只跟角度有關的扭動（縮放不變）
    ph = math("MULTIPLY", math("LOGARITHM", math("MAXIMUM", r, 1e-6), 2.718281828), rings / math_log(S))
    a1, a2, a3 = rng.uniform(0, 6.28, 3)
    for k, amp, ph0 in ((2, 0.22, a1), (3, 0.12, a2), (7, 0.05, a3)):
        ph = math("ADD", ph, math("MULTIPLY", math("SINE", math("ADD", math("MULTIPLY", th, k), ph0)), amp))
    fr = math("FRACT", ph)
    # 放射狀的細紋（木射線）：只跟角度有關
    cx = math("COSINE", th)
    sy = math("SINE", th)
    comb = N.new("ShaderNodeCombineXYZ")
    Lk.new(math("MULTIPLY", cx, 6.0), comb.inputs[0])
    Lk.new(math("MULTIPLY", sy, 6.0), comb.inputs[1])
    comb.inputs[2].default_value = float(rng.uniform(0, 10))
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 4.0
    nz.inputs["Detail"].default_value = 8.0
    Lk.new(comb.outputs[0], nz.inputs["Vector"])
    cr = N.new("ShaderNodeValToRGB")          # 早材（淺、寬）→ 晚材（深、窄）
    cr.color_ramp.interpolation = "EASE"
    e = cr.color_ramp.elements
    e[0].position, e[0].color = 0.0, (*L(light), 1)
    e[1].position, e[1].color = 1.0, (*L(light), 1)
    m1 = e.new(0.62)
    m1.color = (*L(np.add(np.multiply(light, 0.8), np.multiply(dark, 0.2))), 1)
    m2 = e.new(0.86)
    m2.color = (*L(dark), 1)
    Lk.new(fr, cr.inputs["Fac"])
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    Lk.new(cr.outputs["Color"], mix.inputs[6])
    gray = N.new("ShaderNodeCombineColor")
    v = math("MULTIPLY_ADD", nz.outputs["Fac"], 0.35, 0.82)
    for i in range(3):
        Lk.new(v, gray.inputs[i])
    Lk.new(gray.outputs[0], mix.inputs[7])
    Lk.new(mix.outputs[2], p.inputs["Base Color"])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.04
    bp.inputs["Distance"].default_value = 0.01
    Lk.new(fr, bp.inputs["Height"])
    Lk.new(bp.outputs["Normal"], p.inputs["Normal"])
    return m


def math_log(x):
    return math.log(x)
