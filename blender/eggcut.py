"""Blender：一個東西（水煮蛋／西瓜／蛋糕…，見 cutobjects.py）三個方向越切越多刀（真的把網格切開，切面看得到內部）。
每一輪：新的蛋滑進來 → 刀由左到右沿 X 切 n 刀 → 沿 Y 切 n 刀 → 橫的（Z）切 n 刀
       （每切一刀，切開的兩邊就分開一點點，下面的 PIECES 即時增加）
       → 全部的塊往外散開（像爆炸圖）讓你看清楚有幾塊 → 合回去 → 滑出去，下一輪刀數更多。
  blender -b --python blender/eggcut.py -- --out out/bl-eggcut-1 [--object egg|watermelon|cake] [--variant 0..] [--res 1080] [--test 1,200,900]
"""
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cutobjects  # noqa: E402
import kit  # noqa: E402

OUT = os.path.abspath(kit.arg("--out", "out/bl-eggcut-1"))
RES = kit.arg("--res", 1080, int)
TEST = [int(x) for x in kit.arg("--test", "").split(",") if x]
FPS = 30
VARIANT = int(kit.arg("--variant", 0, int))
# 變化（YouTube 會抓重複題材）：刀數組合、速度（時長）、鏡頭運動、配色（影響縮圖）都依 variant 換
ROUND_SETS = [[1, 2, 4, 7, 11], [1, 3, 6, 10], [2, 4, 8, 12], [1, 2, 3, 5, 8], [3, 6, 9, 12], [1, 4, 7, 10]]
SPEEDS = [1.0, 0.8, 1.2]
ROUNDS = ROUND_SETS[VARIANT % len(ROUND_SETS)]                       # 每個方向切幾刀
SPEED = SPEEDS[VARIANT % len(SPEEDS)]
CUT_SECS = [(2.4 + 0.27 * n) * SPEED for n in ROUNDS]               # 這一輪 3n 刀總共花多久
CAM_MODES = ["orbit", "low", "top", "dolly", "sweep"]
CAM = CAM_MODES[VARIANT % len(CAM_MODES)]
PALETTES = [   # (檯面, 牆, 世界光, 砧板淺, 砧板深)
    ((0.80, 0.78, 0.74), (0.62, 0.55, 0.48), (0.30, 0.24, 0.20), (0.78, 0.58, 0.38), (0.55, 0.36, 0.20)),
    ((0.30, 0.32, 0.36), (0.16, 0.18, 0.22), (0.12, 0.13, 0.16), (0.70, 0.52, 0.34), (0.45, 0.30, 0.18)),
    ((0.92, 0.90, 0.88), (0.70, 0.82, 0.86), (0.30, 0.34, 0.36), (0.86, 0.74, 0.56), (0.66, 0.52, 0.36)),
    ((0.56, 0.62, 0.50), (0.84, 0.76, 0.64), (0.30, 0.28, 0.22), (0.62, 0.40, 0.24), (0.38, 0.22, 0.12)),
]
PAL = PALETTES[VARIANT % len(PALETTES)]
SLIDE = 0.55                               # 蛋滑進來
EXPLODE, HOLD, BACK = 0.8, 1.1, 0.5        # 散開、停住、合回去
SLIDE_OUT = 0.45
GAPC = 0.007                               # 切一刀，兩邊分開的距離
L = kit.srgb2lin

OBJ = kit.arg("--object", "egg")            # egg / watermelon / cake（見 cutobjects.py）

sc = kit.reset(RES, FPS, "EEVEE", kit.arg("--samples", 24, int))   # 取樣數：24 夠用，48 稍細但慢約一倍
kit.world_color(L(PAL[2]), 0.7)
EGG_BM, white, inner, NAME_ZH, NAME_EN = cutobjects.OBJECTS[OBJ]()
LO = np.array([min(v.co[k] for v in EGG_BM.verts) for k in range(3)])
HI = np.array([max(v.co[k] for v in EGG_BM.verts) for k in range(3)])
CEN = (LO + HI) / 2


def cut_positions(n):
    """n 刀平均分在蛋的範圍裡（每個方向）。"""
    return [[LO[a] + (HI[a] - LO[a]) * (k + 1) / (n + 1) for k in range(n)] for a in range(3)]


def bisect(bm_src, axis, c, keep_hi):
    bm = bm_src.copy()
    no = Vector([1.0 if k == axis else 0.0 for k in range(3)])
    co = Vector([c if k == axis else 0.0 for k in range(3)])
    res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no,
                                 clear_inner=keep_hi, clear_outer=not keep_hi)
    if len(bm.verts) < 4:
        bm.free()
        return None
    cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
    # 刀剛好落在原本的頂點上時，geom_cut 會漏掉那些既有的邊 → 補不起來、碎塊變空心。改成補所有開口的邊。
    cut = list({*cut, *(e for e in bm.edges if e.is_boundary)})
    for e in cut:
        e.smooth = False
    if cut:
        made = bmesh.ops.holes_fill(bm, edges=cut, sides=0)
        for f in made["faces"]:
            f.material_index = 1
            f.smooth = False
    return bm


def dice(n):
    """把蛋切成 (n+1)^3 格；回傳 [(格子編號 (i,j,k), bmesh), …]（空的格子不算）。"""
    cuts = cut_positions(n)
    cells = [((), EGG_BM.copy())]
    for a in range(3):
        nxt = []
        for idx, bm in cells:
            rest = bm
            for k, c in enumerate(cuts[a]):
                lo = bisect(rest, a, c, False)
                hi = bisect(rest, a, c, True)
                rest.free()
                if lo is not None:
                    nxt.append((idx + (k,), lo))
                if hi is None:
                    rest = None
                    break
                rest = hi
            if rest is not None:
                nxt.append((idx + (len(cuts[a]),), rest))
        cells = nxt
    return cells


def check_solid():
    """新物件上線前的檢查（--check，不算圖）：每一輪切完，每一塊都要是封閉的（沒有開口邊），
    而且切面要真的補上（有切面材質的面）。有開口＝畫面上會看到空心的碎塊。"""
    bad = []
    for n in ROUNDS:
        cells = dice(n)
        opn = sum(1 for _, bm in cells if any(e.is_boundary for e in bm.edges))
        nocap = sum(1 for _, bm in cells if not any(f.material_index == 1 for f in bm.faces))
        for _, bm in cells:
            bm.free()
        print(f"CHECK round {n}: pieces {len(cells)} open {opn} uncut {nocap}", flush=True)
        if opn or nocap or not cells:
            bad.append(n)
    src_open = sum(1 for e in EGG_BM.edges if e.is_boundary)
    print(("CHECK_FAIL" if bad or src_open else "CHECK_OK"), OBJ, f"bad_rounds={bad} source_open_edges={src_open}", flush=True)


if kit.flag("--check"):
    check_solid()
    sys.exit(0)

# ---------- 每一輪的碎塊物件 ----------
rounds = []
for r, n in enumerate(ROUNDS):
    cells = dice(n)
    root = bpy.data.objects.new(f"egg{r}", None)
    sc.collection.objects.link(root)
    obs, idxs, cents = [], [], []
    for idx, bm in cells:
        me = bpy.data.meshes.new(f"p{r}")
        bm.to_mesh(me)
        bm.free()
        if hasattr(me, "use_auto_smooth"):
            me.use_auto_smooth = True
            me.auto_smooth_angle = math.pi
        me.materials.append(white)
        me.materials.append(inner)
        ob = bpy.data.objects.new(f"p{r}", me)
        sc.collection.objects.link(ob)
        ob.parent = root
        co = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        obs.append(ob)
        idxs.append(idx)
        cents.append(co.reshape(-1, 3).mean(0))
    rounds.append({"n": n, "root": root, "obs": obs, "idx": np.array(idxs), "cen": np.array(cents),
                   "cuts": cut_positions(n)})
    print("round", r, "n", n, "pieces", len(obs), flush=True)

# ---------- 場景 ----------
bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, -0.07))
kit.assign(bpy.context.object, kit.mat("counter", L(PAL[0]), 0.35))
bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 7, 0), rotation=(math.pi / 2, 0, 0))
kit.assign(bpy.context.object, kit.mat("wall", L(PAL[1]), 0.9))

board = kit.cube((0, 0, -0.035), (3.0, 1.9, 0.07), bevel=0.015, name="board")
wm = bpy.data.materials.new("wood")
wm.use_nodes = True
nt = wm.node_tree
p = nt.nodes["Principled BSDF"]
p.inputs["Roughness"].default_value = 0.5
tc = nt.nodes.new("ShaderNodeTexCoord")
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (0.35, 1.0, 1.0)
wv = nt.nodes.new("ShaderNodeTexWave")
wv.bands_direction = "Y"
wv.inputs["Scale"].default_value = 4.0
wv.inputs["Distortion"].default_value = 7.0
wv.inputs["Detail"].default_value = 10.0
wv.inputs["Detail Scale"].default_value = 2.0
cr = nt.nodes.new("ShaderNodeValToRGB")
cr.color_ramp.elements[0].color = (*L(PAL[4]), 1)
cr.color_ramp.elements[1].color = (*L(PAL[3]), 1)
nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
nt.links.new(wv.outputs["Fac"], cr.inputs["Fac"])
nt.links.new(cr.outputs["Color"], p.inputs["Base Color"])
bp = nt.nodes.new("ShaderNodeBump")
bp.inputs["Strength"].default_value = 0.08
nt.links.new(wv.outputs["Fac"], bp.inputs["Height"])
nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
kit.assign(board, wm)

# 刀：刀刃在本地 z=0（x 從 -0.95 到 0.62），刀背在 z=0.30，很薄（y）
steel = kit.mat("steel", (0.80, 0.82, 0.85), 0.22, metal=0.6)
handle_m = kit.mat("handle", L([0.10, 0.07, 0.05]), 0.4)
knife = bpy.data.objects.new("knife", None)
sc.collection.objects.link(knife)
bv = [(-0.95, 0.0), (0.55, 0.0), (0.62, 0.30), (-0.55, 0.30), (-0.95, 0.06)]
me = bpy.data.meshes.new("blade")
verts = [(x, -0.004, z) for x, z in bv] + [(x, 0.004, z) for x, z in bv]
nb = len(bv)
faces = [tuple(range(nb)), tuple(range(2 * nb - 1, nb - 1, -1))] + [(k, (k + 1) % nb, nb + (k + 1) % nb, nb + k) for k in range(nb)]
me.from_pydata(verts, [], faces)
blade = bpy.data.objects.new("blade", me)
sc.collection.objects.link(blade)
blade.parent = knife
kit.assign(blade, steel)
hd = kit.cube((0.95, 0, 0.17), (0.7, 0.07, 0.14), handle_m, bevel=0.025, name="handle")
hd.parent = knife
for k in (0.78, 1.12):
    rv = kit.cylinder((k, 0, 0.17), 0.018, 0.08, steel, 16, (math.pi / 2, 0, 0), "rivet")
    rv.parent = knife
EDGE_MID = Vector((-0.2, 0, 0))
ORIENT = [Matrix(((0, -1, 0), (1, 0, 0), (0, 0, 1))),       # X 刀：刀面垂直 x，往下切（刀柄朝後）
          Matrix.Identity(3),                                # Y 刀：刀面垂直 y，往下切
          Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))]         # Z 刀：刀面水平，從 +x 往 -x 推
# Matrix 的欄＝本地軸在世界的方向（刀刃本地 x、薄的方向本地 y、刀背方向本地 z）

kit.area_light((-2.5, -2.5, 4.0), (0, 0, 0.3), 800, 4.0, (1.0, 0.95, 0.88), "key")
kit.area_light((3.0, -1.5, 1.8), (0, 0, 0.3), 220, 3.0, (0.85, 0.9, 1.0), "fill")
kit.area_light((0.5, 3.0, 3.0), (0, 0, 0.3), 450, 2.0, name="rim")
cam = kit.camera((1.6, -4.6, 2.6), (0, 0, 0.3), 42)
cam.data.dof.use_dof = True
cam.data.dof.aperture_fstop = 5.6

# ---------- 時間軸 ----------
HOOK = 0.0
plan = []
t = 0.0
for r, n in enumerate(ROUNDS):
    st = {"t0": t, "slide": (t, t + SLIDE)}
    t += SLIDE + 0.15
    slot = CUT_SECS[r] / (3 * n)
    cuts = []
    for a in range(3):
        for k in range(n):
            cuts.append((a, k, t, t + slot))
            t += slot
    st["cuts"] = cuts
    st["explode"] = (t + 0.15, t + 0.15 + EXPLODE)
    t += 0.15 + EXPLODE + HOLD + (0.8 if r == len(ROUNDS) - 1 else 0)
    st["back"] = (t, t + BACK)
    t += BACK + 0.1
    st["out"] = (t, t + SLIDE_OUT)
    if r < len(ROUNDS) - 1:
        t += SLIDE_OUT - SLIDE * 0.6                   # 下一顆在上一顆滑出時就開始進來
    else:
        st["out"] = (1e9, 1e9)
        t += 0.6
    plan.append(st)
TOTAL = t
N_FRAMES = int(round(TOTAL * FPS))
# --test 裡的負數：-1＝最後一輪散開到最大的那一格（檢查新物件的切面）、-2＝倒數第二輪
TEST = [int((plan[x]["explode"][1] + 0.3) * FPS) + 1 if x < 0 else x for x in TEST]


def ease(q):
    q = min(1.0, max(0.0, q))
    return q * q * (3 - 2 * q)


def ease_out(q):
    q = min(1.0, max(0.0, q))
    return 1 - (1 - q) ** 3


def cut_phase(c0, c1, t):
    """一刀的進度：0–0.3 移到上方，0.3–0.82 切下去，之後抬起。回傳 (移動 q, 切入深度 0..1, 這刀完成度)。"""
    q = (t - c0) / (c1 - c0)
    return q, ease(min(1, max(0, (q - 0.3) / 0.52))) ** 1.3


def round_state(r, t):
    """回傳這一輪的 (每個方向已切的刀數[浮點], 刀的狀態)。"""
    st = plan[r]
    done = [0.0, 0.0, 0.0]
    kn = None
    for a, k, c0, c1 in st["cuts"]:
        if t >= c1:
            done[a] = k + 1
        elif t >= c0:
            q, depth = cut_phase(c0, c1, t)
            done[a] = k + depth
            kn = (a, k, q, depth)
            break
        else:
            break
    return done, kn


def knife_matrix(r, t):
    st = plan[r]
    cuts = st["cuts"]
    n = ROUNDS[r]
    if not cuts or t < cuts[0][2] - 0.4 or t > cuts[-1][3] + 0.35:
        return None
    _, kn = round_state(r, t)
    top = HI[2] + 0.18

    def pose(a, k, depth):
        c = rounds[r]["cuts"][a][k]
        if a < 2:
            p = Vector((0, 0, top + 0.02 - (top + 0.02) * depth))
            p[a] = c
        else:
            p = Vector((HI[0] + 0.2 - (HI[0] - LO[0] + 0.28) * depth, 0, c))
        return p

    if kn is None:                                   # 第一刀之前或最後一刀之後：刀在上面待命／離開
        if t < cuts[0][2]:
            a, k = 0, 0
            lift = (cuts[0][2] - t) / 0.4
        else:
            a, k = 2, n - 1
            lift = (t - cuts[-1][3]) / 0.35
        p = pose(a, k, 0)
        p += Vector((0, 0, 1.2 * ease(lift))) if a < 2 else Vector((1.0 * ease(lift), 0, 0.3 * ease(lift)))
        R = ORIENT[a]
    else:
        a, k, q, depth = kn
        p = pose(a, k, depth)
        if q < 0.3:                                  # 從上一刀的位置移過來
            pa, pk = (a, k - 1) if k > 0 else ((a - 1, n - 1) if a > 0 else (a, k))
            p0 = pose(pa, pk, 0)
            m = ease(q / 0.3)
            if pa != a:                              # 換方向：刀先抬高再轉
                p0 = p0 + Vector((0, 0, 0.25))
                p = p + Vector((0, 0, 0.25 * (1 - m)))
                R0 = ORIENT[pa].to_quaternion().slerp(ORIENT[a].to_quaternion(), m).to_matrix()
                p = p0.lerp(p, m)
                R = R0
            else:
                p = p0.lerp(p, m)
                R = ORIENT[a]
        else:
            R = ORIENT[a]
        if q >= 0.82:                                # 切到底後稍微抬起
            lift = ease((q - 0.82) / 0.18)
            p = p + (Vector((0, 0, 0.08 * lift)) if a < 2 else Vector((0.05 * lift, 0, 0)))
    M = R.to_4x4()
    return Matrix.Translation(p) @ M @ Matrix.Translation(-EDGE_MID)


def piece_count(r, done):
    d = np.floor(np.array(done) + 1e-6)
    g = np.minimum(rounds[r]["idx"], d[None, :])
    return len({tuple(x) for x in g.astype(int)})


def egg_offset(r, t):
    st = plan[r]
    s0, s1 = st["slide"]
    o0, o1 = st["out"]
    x = 0.0
    if t < s1:
        x = 3.2 * (1 - ease_out((t - s0) / (s1 - s0)))
    if t >= o0:
        x = -3.2 * ease((t - o0) / (o1 - o0))
    return Vector((x, 0, 0))


def active_rounds(t):
    out = []
    for r, st in enumerate(plan):
        if st["slide"][0] <= t <= st["out"][1] + 0.05:
            out.append(r)
    return out


def set_frame(i):
    t = (i - 1) / FPS
    act = active_rounds(t) or [len(ROUNDS) - 1]
    for r, R in enumerate(rounds):
        vis = r in act
        R["root"].hide_render = not vis
        for ob in R["obs"]:
            ob.hide_render = not vis
    knife.matrix_world = Matrix.Translation((0, 0, 50))
    for r in act:
        R = rounds[r]
        st = plan[r]
        done, _ = round_state(r, t)
        idx = R["idx"]
        gaps = np.minimum(idx, np.array(done)[None, :]) - np.array(done)[None, :] / 2
        off = gaps * GAPC * 2.2
        e0, e1 = st["explode"]
        b0, b1 = st["back"]
        spread = 0.55 if R["n"] < 4 else 0.75
        if t >= e0:
            q = ease_out((t - e0) / (e1 - e0)) - (ease((t - b0) / (b1 - b0)) if t >= b0 else 0)
            dist = np.linalg.norm(R["cen"] - CEN, axis=1)
            off = off + ((R["cen"] - CEN) * spread + np.array([0, 0, (CEN[2] - LO[2]) * spread + 0.05])) * q
        base = egg_offset(r, t)
        for ob, o in zip(R["obs"], off):
            ob.location = base + Vector(o)
        M = knife_matrix(r, t)
        if M is not None:
            knife.matrix_world = Matrix.Translation(base) @ M
    # 鏡頭：每一輪慢慢繞一點，散開時拉遠
    r = act[-1]
    st = plan[r]
    e0, e1 = st["explode"]
    b0, _ = st["back"]
    pull = ease((t - e0) / 0.6) - ease((t - b0) / 0.6) if t >= e0 else 0
    end = st["out"][1] if r < len(ROUNDS) - 1 else TOTAL
    prog = min(1.0, max(0.0, (t - st["t0"]) / (end - st["t0"])))
    swing = (-1 + 2 * prog) if r % 2 == 0 else (1 - 2 * prog)
    if CAM == "low":            # 低角度、近一點，看得到切面的側面
        az, dist, el = 25 * swing, 4.3 + 1.0 * pull, 13 + 10 * pull
    elif CAM == "top":          # 高角度往下看，切線格子很清楚
        az, dist, el = 10 * swing, 5.4 + 0.8 * pull, 52 + 6 * pull
    elif CAM == "dolly":        # 每一輪慢慢推近，散開時拉回
        az, dist, el = 8 * swing + 10, 5.8 - 1.3 * prog + 1.2 * pull, 24 + 6 * pull
    elif CAM == "sweep":        # 大角度橫掃（每輪從一側掃到另一側）
        az, dist, el = 40 * swing, 5.0 + 0.9 * pull, 30 + 6 * pull
    else:                       # orbit：原本的小幅來回
        az, dist, el = 15 * swing, 5.0 + 0.9 * pull, 27 + 6 * pull
    az, el = math.radians(az), math.radians(el)
    tgt = Vector((0, 0, 0.32 + 0.1 * pull))
    cam.location = tgt + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
    kit.look_at(cam, tgt)
    cam.data.dof.focus_distance = dist


# ---------- 聲音與數字 ----------
events = []
top, bot = [], []
for r, st in enumerate(plan):
    events.append([st["slide"][0], "whoosh", 0.5])
    for a, k, c0, c1 in st["cuts"]:
        events.append([c0 + (c1 - c0) * 0.80, "cut", 1.0])
    events.append([st["explode"][0], "whoosh", 1.0])
    events.append([st["back"][0], "whoosh", 0.6])
for i in range(1, N_FRAMES + 1):
    t = (i - 1) / FPS
    act = active_rounds(t)
    r = act[-1] if act else len(ROUNDS) - 1
    if len(act) > 1 and t < plan[act[-1]]["slide"][1]:
        r = act[0]
    done, _ = round_state(r, t)
    d = [math.floor(x + 1e-6) for x in done]
    top.append(str(ROUNDS[r]))
    bot.append(f"{piece_count(r, done):,}")
meta = {"kind": "eggcut", "object": OBJ, "name_en": NAME_EN, "hook": None, "variant": VARIANT, "rounds": ROUNDS, "cam": CAM,
        "overlay": {"top": {"values": top, "label": "CUTS EACH WAY", "color": [255, 225, 150]},
                    "bottom": {"values": bot, "label": "PIECES", "color": [255, 200, 90]}},
        "ambience": [{"kind": "room", "gain": 0.05}],
        "events": sorted(events)}
print("frames", N_FRAMES, "secs", round(TOTAL, 1), flush=True)
kit.render_frames(OUT, N_FRAMES, set_frame, only=TEST or None, meta=meta)
