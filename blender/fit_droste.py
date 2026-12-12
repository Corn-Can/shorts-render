"""Blender：無限套洞（木頭版的「骰子填洞無限推近」）。
每塊積木頂面都挖了一個更小的不規則洞；更小的積木掉下來、轉正、靠空氣墊沉進去剛好齊平
→ 它頂面又有一個更小的洞 → 鏡頭一路推近（其實是整個世界放大），一輪 K 個形狀後畫面跟開頭一模一樣，可以無限循環。
  blender -b --python blender/fit_droste.py -- --out out/bl-fit-droste-1 [--seed 1] [--res 1080] [--loops 2] [--test 1,30]
"""
import math
import os
import random
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fitkit as F  # noqa: E402
import kit  # noqa: E402

OUT = os.path.abspath(kit.arg("--out", "out/bl-fit-droste-1"))
RES = kit.arg("--res", 1080, int)
SEED = kit.arg("--seed", 1, int)
LOOPS = kit.arg("--loops", 2, int)
TEST = [int(x) for x in kit.arg("--test", "").split(",") if x]
FPS = 30
L = kit.srgb2lin
K = 4                 # 一輪幾個形狀
S = 0.4               # 每層縮小倍率
PHI = 0.0             # 每層多轉幾度（0：年輪紋理才能循環）
H = 0.55              # 第 0 層積木高度（半徑 1）
GAP = 0.002
T = 2.4               # 每層幾秒
N = int(round(K * T * FPS)) * LOOPS

rng = random.Random(SEED * 131)
CAND = ["flower", "star", "heart", "gear", "cat", "blob", "house"]
OUTLINES = {n: F.shape(n) for n in CAND}


def fits(a, b):
    inner = F.rot2(OUTLINES[b] * S, PHI)
    return bool(F.inside(F.offset(inner, 0.01), F.offset(OUTLINES[a], -0.07)).all())


# 隨機找一圈 K 個彼此套得進去的形狀（a 的洞能放 b、最後一個能放回第一個）
for _ in range(5000):
    seq = rng.sample(CAND, K)
    if all(fits(seq[i], seq[(i + 1) % K]) for i in range(K)):
        break
print("shapes", seq, flush=True)
WOOD = rng.choice(["oak", "walnut", "cherry", "maple"])     # 全部同一塊木頭、年輪連續

sc = kit.reset(RES, FPS, "EEVEE", kit.arg("--samples", 24, int))
sc.eevee.gtao_distance = 0.15
kit.world_color(L([0.30, 0.26, 0.23]), 0.5)
wood = F.ring_mat("rings", WOOD, S, rings=5, seed=SEED)
mats = [wood] * K

root = bpy.data.objects.new("root", None)
sc.collection.objects.link(root)


def outline(n):
    return F.rot2(OUTLINES[seq[n % K]] * S ** n, PHI * n)


LV0, LV1 = -4, K + 1
blocks = {}
for n in range(LV0, LV1 + 1):
    r = S ** n
    if n == LV0:          # 最外面當桌子：一大塊
        ob = kit.cube((0, 0, -H * r), (60 * r, 60 * r, 2 * H * r), name="desk")
        kit.assign(ob, mats[n % K])
    else:
        ob = F.prism(f"b{n}", outline(n), -H * r, 0, mats[n % K], bevel=0.003 * r)
    if n < LV1:           # 頂面挖下一層的洞
        c = F.prism("cut", F.offset(outline(n + 1), GAP * S ** (n + 1)), -H * S ** (n + 1), 0.2 * r)
        F.cut(ob, c)
    if hasattr(ob.data, "use_auto_smooth"):
        ob.data.use_auto_smooth = True
        ob.data.auto_smooth_angle = math.radians(40)
    kit.smooth(ob)
    for p in ob.data.polygons:
        if abs(p.normal.z) > 0.9:
            p.use_smooth = False
    ob.parent = root
    blocks[n] = ob
    assert len(ob.data.vertices) > 0, f"level {n} {seq[n % K]} 布林失敗"

kit.area_light((-3, -4, 7), (0, 0, 0), 900, 6, (1.0, 0.93, 0.85), name="key")
kit.area_light((5, -1, 4), (0, 0, 0), 300, 5, (0.85, 0.9, 1.0), name="fill")
kit.area_light((0, 6, 3), (0, 0, 0), 400, 6, (1.0, 0.85, 0.7), name="rim")
cam = kit.camera((0, -2.6, 3.7), (0, 0.15, 0), 35)

events = []
for lp in range(LOOPS):
    for c in range(K):
        t0 = (lp * K + c) * T
        events += [[t0 + 0.38 * T, "tap", 0.35], [t0 + 0.42 * T, "air", 0.4 * T, 0.8], [t0 + 0.82 * T, "seat", 0.9]]


def set_frame(f):
    t = ((f - 1) / FPS) % (K * T)
    tau = t / T
    root.scale = [S ** -tau] * 3
    root.rotation_euler = (0, 0, -PHI * tau)
    c = int(tau)
    u = tau - c
    for n, ob in blocks.items():
        if n <= c:
            ob.location = (0, 0, 0)
            ob.rotation_euler = (0, 0, 0)
        elif n == c + 1:
            r = S ** n
            if u < 0.38:                              # 從上面掉下來、邊轉邊減速
                k = F.ease_out(u / 0.38, 3)
                z = F.lerp(7.0 * r / S, 0.05 * r, k)
                rot = F.lerp(1.4, 0.0, F.ease_out(u / 0.38, 2))
            elif u < 0.42:
                z, rot = 0.05 * r * (1 - (u - 0.38) / 0.04), 0.0
            elif u < 0.82:                            # 空氣墊下沉
                z, rot = -H * r * F.sink((u - 0.42) / 0.4), 0.0
            else:
                z, rot = -H * r, 0.0
            ob.location = (0, 0, z + H * r)
            ob.rotation_euler = (0, 0, rot)
        else:
            ob.location = (0, 0, 1e4)


meta = {"kind": "fitdroste", "seed": SEED, "shapes": seq, "wood": WOOD, "events": events, "ambience": [{"kind": "room", "gain": 0.12}]}
kit.render_frames(OUT, N, set_frame, TEST or None, meta)
