"""長影片畫面風格化＋PV 風資訊字（HUD）。純 numpy/scipy/PIL。

風格：
  film  — 電影感 PV：光暈、分離色調（暗部靛紫／亮部粉橘）、色差、暗角、底片顆粒
  anime — 動畫賽璐璐：Kuwahara 油畫平塗＋線稿＋色階＋提高飽和
  riso  — 孔版印刷：螢光粉＋藍雙色網點、套色錯位、紙紋
HUD：架空電台「NIGHT SHIFT FM」的資訊排版（時間、座標、天氣、正在播放、進度條、直書日文、框線）

  python longform/stylize.py preview      # 用第 0 格輸出三種風格對比圖 out/longform/style/
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, sobel, uniform_filter

FONTS = "C:/Windows/Fonts/"
USER_FONTS = os.path.expandvars("%LOCALAPPDATA%/Microsoft/Windows/Fonts/")
W, H = 1920, 1080


def font(name, size, index=0):
    """字型（皆為 SIL OFL 授權，可商用）：Exo（使用者字型夾）、Cascadia Mono（Windows 內建）。"""
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", name)
    for path in (repo, USER_FONTS + name, FONTS + name):
        if os.path.exists(path):
            return ImageFont.truetype(path, size, index=index)
    raise FileNotFoundError(name)


TITLE, LABEL, LIGHT, MONO = "Exo-SemiBold.ttf", "Exo-Medium.ttf", "Exo-Light.ttf", "CascadiaMono.ttf"


def text_rot(im, xy, s, f, fill):
    """直排（旋轉 90° 的英文）。"""
    tmp = Image.new("RGBA", (int(f.getlength(s)) + 8, f.size + 12), (0, 0, 0, 0))
    ImageDraw.Draw(tmp).text((4, 2), s, font=f, fill=fill)
    tmp = tmp.rotate(-90, expand=True)
    im.alpha_composite(tmp, (int(xy[0]), int(xy[1])))


def hexc(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


# ---------- 風格 ----------
def chroma_shift(x, amt=2.5):
    yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]].astype(np.float32)
    cy, cx = x.shape[0] / 2, x.shape[1] / 2
    r = np.hypot((xx - cx) / cx, (yy - cy) / cy)
    out = x.copy()
    for c, s in ((0, amt), (2, -amt)):
        k = 1 + s * r / max(cx, cy)
        out[..., c] = map_coordinates(x[..., c], [cy + (yy - cy) * k, cx + (xx - cx) * k], order=1, mode="nearest")
    return out


def vignette(x, strength=0.45):
    yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]]
    r = np.hypot((xx / x.shape[1] - 0.5) * 1.2, yy / x.shape[0] - 0.5)
    return x * (1 - strength * np.clip(r / 0.75, 0, 1) ** 2)[..., None]


def glow(x, thr=0.55, sigma=18, amt=0.55):
    hi = np.clip(x - thr, 0, None)
    g = np.stack([gaussian_filter(hi[..., c], sigma) for c in range(3)], -1)
    return 1 - (1 - x) * (1 - g * amt * 2)


def grain(shape, seed, amt=0.035):
    rng = np.random.default_rng(seed)
    g = gaussian_filter(rng.standard_normal(shape[:2]), 0.7)
    return (g / g.std() * amt)[..., None]


def style_film(x, frame=0):
    x = glow(x, 0.5, 22, 0.6)
    L = lum(x)[..., None]
    shadow, high = hexc("#2b2a6e"), hexc("#ffb7a8")
    x = x * 0.85 + 0.15 * (shadow * (1 - L) + high * L)            # 分離色調
    x = np.clip((x - 0.03) * 1.12, 0, 1) ** 0.95 + hexc("#140c28") * 0.06   # 抬黑、微對比
    x = chroma_shift(x, 3.0)
    x = vignette(x, 0.5)
    return np.clip(x + grain(x.shape, frame), 0, 1)


def kuwahara(x, r=5):
    L = lum(x)
    k = r + 1
    mean_c = [uniform_filter(x[..., c], k) for c in range(3)]
    mL = uniform_filter(L, k)
    vL = uniform_filter(L * L, k) - mL ** 2
    best_v = np.full(L.shape, np.inf)
    out = np.zeros_like(x)
    h = k // 2
    for dy in (-h, h):
        for dx in (-h, h):
            v = np.roll(vL, (dy, dx), (0, 1))
            m = v < best_v
            best_v[m] = v[m]
            for c in range(3):
                out[..., c][m] = np.roll(mean_c[c], (dy, dx), (0, 1))[m]
    return out


def style_anime(x, frame=0):
    x = kuwahara(x, 6)
    x = np.round(x * 10) / 10 * 0.6 + x * 0.4                          # 柔性色階
    L = lum(x)
    hsv_s = x - L[..., None]
    x = np.clip(L[..., None] + hsv_s * 1.35, 0, 1)                     # 飽和
    e = np.hypot(sobel(gaussian_filter(L, 1.2), 0), sobel(gaussian_filter(L, 1.2), 1))
    line = np.clip((e - 0.12) * 4, 0, 1)[..., None]
    x = x * (1 - line * 0.55) + hexc("#1d1235") * line * 0.55
    x = glow(x, 0.55, 14, 0.45)
    return np.clip(vignette(x, 0.35), 0, 1)


def style_riso(x, frame=0):
    paper = hexc("#efe6d6")
    inks = [(hexc("#ff4f9a"), 15, (3, -2)), (hexc("#2f4fb0"), 75, (-2, 2))]
    L = lum(gaussian_filter(x, (1, 1, 0)))
    tone = [np.clip(1 - (L * 1.6) ** 0.8, 0, 1) * 0.9, np.clip(1 - L * 2.4, 0, 1)]
    tone[0] = np.clip(tone[0] * 0.55 + 0.6 * np.clip(x[..., 0] - x[..., 2] + 0.15, 0, 1), 0, 1)
    yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]].astype(np.float32)
    out = np.ones_like(x) * paper
    for (ink, ang, off), t in zip(inks, tone):
        a = math.radians(ang)
        u = (xx * math.cos(a) + yy * math.sin(a)) / 6.0
        v = (-xx * math.sin(a) + yy * math.cos(a)) / 6.0
        d = np.hypot(u - np.round(u), v - np.round(v))
        t = np.roll(t, off, (0, 1))
        dot = np.clip((np.sqrt(t * 0.7) * 0.62 - d) * 8, 0, 1)[..., None]
        out = out * (1 - dot) + out * ink * dot                       # 疊印（相乘）
    rng = np.random.default_rng(frame + 99)
    fiber = gaussian_filter(rng.standard_normal(x.shape[:2]), 1.5)[..., None] * 0.03
    return np.clip(out + fiber, 0, 1)


STYLES = {"film": style_film, "anime": style_anime, "riso": style_riso}


# ---------- HUD ----------
def text_v(draw, xy, s, f, fill, gap=4):
    x, y = xy
    for ch in s:
        if ch in "、。":   # 直書標點放右上
            draw.text((x + f.size * 0.55, y - f.size * 0.55), ch, font=f, fill=fill)
        else:
            draw.text((x, y), ch, font=f, fill=fill)
        y += f.size + gap


def tracked(d, xy, s, f, fill, track=0.0):
    """帶字距的文字（track＝字級的比例）。"""
    x, y = xy
    for ch in s:
        d.text((x, y), ch, font=f, fill=fill)
        x += d.textlength(ch, font=f) + f.size * track
    return x


def tw_(d, s, f, track):
    return sum(d.textlength(ch, font=f) for ch in s) + f.size * track * len(s)


def hud(info, ink=(255, 255, 255), sub=(255, 255, 255), accent=(255, 160, 210), shadow=None, parts=("static", "clock", "now", "spec")):
    """info：dict(clock, track_no, n_tracks, title, meta, elapsed, length, progress, spectrum)。回傳 RGBA 圖層。"""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    big = font(TITLE, 66)
    mid = font(LABEL, 30)
    mono = font(MONO, 21)
    monos = font(MONO, 17)
    vert = font(LIGHT, 26)
    a = lambda c, al: (*c, int(255 * al))
    m = 56
    S_, C_, N_ = "static" in parts, "clock" in parts, "now" in parts
    # 框線角
    for (x, y, sx, sy) in ((m - 20, m - 20, 1, 1), (W - m + 20, m - 20, -1, 1), (m - 20, H - m + 20, 1, -1), (W - m + 20, H - m + 20, -1, -1)):
        if S_:
            d.line([(x, y), (x + 36 * sx, y)], fill=a(ink, 0.8), width=2)
            d.line([(x, y), (x, y + 36 * sy)], fill=a(ink, 0.8), width=2)
    # 左上：電台
    if S_:
      d.ellipse((m, m + 8, m + 12, m + 20), fill=a(accent, 1))
      tracked(d, (m + 22, m), "NIGHT SHIFT FM", mid, a(ink, 0.95), 0.12)
      tracked(d, (m + 22, m + 40), f"EP.{STATION['ep']:02d}  {STATION['room']}  //  24-HOUR ARCHIVE", monos, a(sub, 0.7), 0.18)
    # 右上：時間、座標、天氣
    clk = info["clock"]
    tw = d.textlength(clk, font=big)
    if C_:
        d.text((W - m - tw, m - 14), clk, font=big, fill=a(ink, 0.95))
    for i, s in enumerate(() if not S_ else ("TOKYO  35.6812°N  139.7671°E", STATION["wx"], STATION["wind"])):
        tw = tw_(d, s, mono, 0.1)
        tracked(d, (W - m - tw, m + 66 + i * 26), s, mono, a(sub, 0.72), 0.1)
        if i == 1:   # 雨量格
            x0 = W - m - tw + tw_(d, STATION["wx"][:4] + "  ", mono, 0.1)
            for k in range(5):
                box = (x0 + k * 12, m + 66 + 26 + 4, x0 + k * 12 + 8, m + 66 + 26 + 18)
                d.rectangle(box, fill=a(sub, 0.72)) if k < 4 else d.rectangle(box, outline=a(sub, 0.72))
    # 左下：正在播放
    y0 = H - m - 150
    if not N_:
        info = None
    if info is not None:
      tracked(d, (m, y0), f"NOW PLAYING   TRACK {info['track_no']:02d}/{info['n_tracks']:02d}", mono, a(accent, 0.95), 0.2)
      tracked(d, (m, y0 + 26), info["title"], big, a(ink, 0.97), 0.02)
      tracked(d, (m, y0 + 100), info["meta"], mono, a(sub, 0.75), 0.15)
      bw = 520
      by = y0 + 136
      d.line([(m, by), (m + bw, by)], fill=a(sub, 0.35), width=2)
      px = m + bw * info["progress"]
      d.line([(m, by), (px, by)], fill=a(ink, 0.95), width=2)
      d.ellipse((px - 5, by - 5, px + 5, by + 5), fill=a(ink, 1))
      tt = f"{info['elapsed']} / {info['length']}"
      d.text((m + bw + 18, by - 10), tt, font=monos, fill=a(sub, 0.75))
    # 右下：頻譜＋條碼
    sx = W - m - 300
    for i, v in enumerate(info["spectrum"] if info is not None and "spec" in parts else []):
        hgt = 6 + 70 * v
        d.rectangle((sx + i * 10, H - m - 40 - hgt, sx + i * 10 + 5, H - m - 40), fill=a(ink, 0.75))
    rng = np.random.default_rng(3)
    bx = W - m - 300
    for i in range(60 if S_ else 0):
        w = int(rng.integers(1, 4))
        if rng.random() < 0.6:
            d.rectangle((bx, H - m - 24, bx + w - 1, H - m - 8), fill=a(sub, 0.6))
        bx += w + 1
    if S_:
        d.text((W - m - 112, H - m - 26), "NSFM-0001", font=monos, fill=a(sub, 0.6))
    if shadow:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        alpha = np.asarray(im)[..., 3].astype(np.float32)
        alpha = gaussian_filter(alpha, 3) * 0.6
        sh_arr = np.zeros((H, W, 4), np.uint8)
        sh_arr[..., :3] = shadow
        sh_arr[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        sh = Image.fromarray(sh_arr, "RGBA")
        sh.alpha_composite(im)
        im = sh
    return im


HUD_COLORS = {
    "film": dict(ink=(255, 250, 252), sub=(230, 220, 245), accent=(255, 150, 200), shadow=(20, 10, 40)),
    "anime": dict(ink=(255, 255, 255), sub=(240, 232, 255), accent=(255, 170, 215), shadow=(40, 20, 80)),
    "riso": dict(ink=(246, 238, 222), sub=(240, 230, 214), accent=(255, 110, 170), shadow=(30, 30, 90)),
}


# 每集不同的 HUD 文字（集數、房間名、天氣）；預設＝第 1 集原樣。produce.py／preview.py 用 set_episode() 換
THEME_HUD = {
    "rain_night": ("RAINY ROOM", "RAIN          87%    18°C", "WIND  NNE 3m/s   HUMID 92%"),
    "snow_night": ("SNOWY ROOM", "SNOW          64%    -2°C", "WIND  N 1m/s     HUMID 80%"),
    "dusk_rain": ("DUSK ROOM", "RAIN          58%    21°C", "WIND  SW 2m/s    HUMID 85%"),
    "teal_rain": ("BLUE ROOM", "RAIN          92%    14°C", "WIND  NE 4m/s    HUMID 94%"),
    "dawn_clear": ("DAWN ROOM", "FAIR          12%    11°C", "WIND  E 1m/s     HUMID 60%"),
}
STATION = {"ep": 1, "room": THEME_HUD["rain_night"][0], "wx": THEME_HUD["rain_night"][1], "wind": THEME_HUD["rain_night"][2]}


def set_episode(ep, theme):
    room, wx, wind = THEME_HUD.get(theme or "rain_night", THEME_HUD["rain_night"])
    STATION.update(ep=int(ep), room=room, wx=wx, wind=wind)


def demo_info():
    rng = np.random.default_rng(1)
    return dict(clock="02:14 AM", track_no=2, n_tracks=4, title="Late Bus", meta="LO-FI  ·  72 BPM  ·  C MINOR  ·  NO.002",
                elapsed="01:12", length="02:40", progress=0.45, spectrum=list(np.abs(np.sin(np.arange(28) * 0.55)) * rng.uniform(0.4, 1, 28)))


def thumbnail(src, out, big="2 A.M. RAIN", line1="lo-fi for the quiet hours", tag="1 HOUR"):
    """孔版印刷風縮圖 1280×720：雙色網點場景＋大字（套色錯位）。"""
    global W, H
    TW, TH = 1280, 720
    img = Image.fromarray((src * 255).astype(np.uint8)).resize((TW, TH), Image.LANCZOS)
    x = np.asarray(img, np.float32) / 255
    x = np.clip((x - 0.04) * 1.5, 0, 1)                                  # 提亮對比，網點才有層次
    base = Image.fromarray((style_riso(x) * 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(base)
    pink, blue, paper = (255, 79, 154), (47, 79, 176), (246, 238, 222)
    # 左側紙色色塊（讓字可讀）
    panel = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    pd = ImageDraw.Draw(panel)
    pd.polygon([(0, 0), (610, 0), (520, TH), (0, TH)], fill=(*paper, 235))
    base.alpha_composite(panel)
    fb = font("Exo-Black.ttf", 150)
    words = big.split(" ")
    y = 120
    for wd in (" ".join(words[:2]), " ".join(words[2:])):
        if not wd:
            continue
        d.text((52 + 6, y + 6), wd, font=fb, fill=(*pink, 255))          # 粉色版錯位
        d.text((52, y), wd, font=fb, fill=(*blue, 255))
        y += 150
    d.text((58, y + 26), line1, font=font("Exo-SemiBold.ttf", 40), fill=(*blue, 255))
    # 標籤
    tf = font("Exo-Black.ttf", 40)
    tw = d.textlength(tag, font=tf)
    d.rounded_rectangle((58, TH - 120, 58 + tw + 44, TH - 62), radius=29, fill=(*pink, 255))
    d.text((80, TH - 118), tag, font=tf, fill=(*paper, 255))
    d.text((58 + tw + 70, TH - 106), "NIGHT SHIFT FM", font=font(MONO, 24), fill=(*blue, 255))
    base.convert("RGB").save(out, quality=95)


def compose_film(src, info, frame=0):
    """先把 HUD 疊到畫面上，再一起過電影風格化 → 文字也有光暈、色差、顆粒、暗角。"""
    base = Image.fromarray((np.clip(src, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    layer = hud(info, **HUD_COLORS["film"])
    al = np.asarray(layer, np.float32)[..., 3] / 255
    halo = gaussian_filter(al, 6) * 0.35                      # 文字柔光
    x = np.asarray(base, np.float32)[..., :3] / 255
    x = 1 - (1 - x) * (1 - halo[..., None] * np.array([1.0, 0.82, 0.95]))
    base = Image.fromarray((x * 255).astype(np.uint8)).convert("RGBA")
    base.alpha_composite(layer)
    x = np.asarray(base.convert("RGB"), np.float32) / 255
    x = gaussian_filter(x, (0.6, 0.6, 0))                     # 微柔焦，去掉數位銳利感
    return style_film(x, frame)


def _quote_font(size):
    """縮圖短句字型：Windows 用 Arial Bold；雲端（Linux）沒有 Arial，用字寬相同的 Liberation Sans Bold。"""
    for path in (FONTS + "arialbd.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    raise FileNotFoundError("arialbd.ttf / LiberationSans-Bold.ttf（Linux 請裝 fonts-liberation）")


def thumb_quote(src, out, quote="slow progress is still progress."):
    """縮圖：孔版印刷畫面（無字）＋一句全小寫宣言，緊字距無襯線、紙色字＋粉紅錯位。"""
    TW, TH = 1280, 720
    x = style_riso(src.copy())
    img = Image.fromarray((x * 255).astype(np.uint8)).resize((TW, TH), Image.LANCZOS).convert("RGBA")
    band = np.zeros((TH, TW), np.float32)                     # 字後方的柔和暗帶，讓句子浮出來
    yy = np.arange(TH)[:, None]
    band[:] = np.exp(-((yy - TH / 2) / 95.0) ** 2)
    arr = np.asarray(img, np.float32)
    arr[..., :3] *= (1 - 0.2 * band)[..., None]
    img = Image.fromarray(arr.astype(np.uint8), "RGBA")
    d = ImageDraw.Draw(img)
    f = _quote_font(92)
    track = -0.055
    w = tw_(d, quote, f, track)
    while w > TW - 140:
        f = _quote_font(f.size - 4)
        w = tw_(d, quote, f, track)
    x0, y0 = (TW - w) / 2, TH / 2 - f.size * 0.62
    sh = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))            # 柔和陰影（取代粉色錯位）
    sd = ImageDraw.Draw(sh)
    tracked(sd, (x0, y0 + 3), quote, f, (30, 25, 70, 255), track)
    a_ = np.asarray(sh, np.float32)
    a_[..., 3] = gaussian_filter(a_[..., 3], 6) * 0.55
    img.alpha_composite(Image.fromarray(a_.astype(np.uint8), "RGBA"))
    tracked(d, (x0, y0), quote, f, (246, 238, 222, 255), track)
    img.convert("RGB").save(out, quality=95)


def glitch(x, amt, seed):
    """數位故障：水平切片錯位、RGB 大幅分離、方塊壓縮破圖、掃描線。amt 0..1。"""
    rng = np.random.default_rng(seed)
    h, w = x.shape[:2]
    y = x.copy()
    for _ in range(int(3 + 9 * amt)):                         # 切片錯位
        y0 = int(rng.integers(0, h - 8))
        bh = int(rng.integers(4, int(10 + 70 * amt)))
        y[y0:y0 + bh] = np.roll(y[y0:y0 + bh], int(rng.integers(-1, 2) * rng.uniform(15, 140) * amt), axis=1)
    dx = int(4 + 22 * amt)                                     # RGB 分離
    y[..., 0] = np.roll(y[..., 0], dx, axis=1)
    y[..., 2] = np.roll(y[..., 2], -dx, axis=1)
    for _ in range(int(1 + 4 * amt)):                          # 方塊破圖
        bw, bh = int(rng.integers(60, 360)), int(rng.integers(16, 90))
        x0, y0 = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
        blk = y[y0:y0 + bh, x0:x0 + bw]
        q = 16
        hh, ww = bh // q * q, bw // q * q
        if hh and ww:
            m = blk[:hh, :ww].reshape(hh // q, q, ww // q, q, 3).mean(axis=(1, 3))
            blk[:hh, :ww] = np.round(np.repeat(np.repeat(m, q, 0), q, 1) * 5) / 5
            blk[:hh, :ww] = np.roll(blk[:hh, :ww], int(rng.integers(-40, 40)), axis=1)
    lines = (rng.random(h) < 0.04 * amt)[:, None, None]       # 亮掃描線
    y = np.where(lines, np.clip(y * 1.6 + 0.08, 0, 1), y)
    return np.clip(y, 0, 1)


def hud_layer(info, parts=("static", "clock", "now", "spec")):
    """風格化的 HUD 透明圖層：柔光、紅藍色差（之後再疊到已風格化的背景上）。"""
    return stylize_rgba(np.asarray(hud(info, parts=parts, **HUD_COLORS["film"]), np.float32) / 255)


def stylize_rgba(layer):
    rgb, al = layer[..., :3], layer[..., 3]
    halo = gaussian_filter(al, 6) * 0.35
    out = np.zeros_like(layer)
    for c, dx in ((0, 2), (1, 0), (2, -2)):                    # 色差：各通道左右錯開
        a_c = np.roll(al, dx, axis=1)
        out[..., c] = np.roll(rgb[..., c], dx, axis=1) * a_c + np.array([1.0, 0.82, 0.95])[c] * halo * (1 - a_c)
    out[..., 3] = np.clip(np.maximum.reduce([np.roll(al, 2, 1), al, np.roll(al, -2, 1)]) + halo, 0, 1)
    out[..., :3] = np.where(out[..., 3:] > 0, out[..., :3] / np.maximum(out[..., 3:], 1e-4), 0)
    out[..., :3] = gaussian_filter(out[..., :3], (0.6, 0.6, 0))
    return np.clip(out, 0, 1)


def over(bg, layer):
    a = layer[..., 3:]
    return bg * (1 - a) + layer[..., :3] * a


if __name__ == "__main__":
    if sys.argv[1:2] == ["preview"]:
        src = np.asarray(Image.open("out/longform/scene/frames/f_0000.png").convert("RGB"), np.float32) / 255
        od = "out/longform/style"
        os.makedirs(od, exist_ok=True)
        thumbs = []
        for name, fn in STYLES.items():
            img = Image.fromarray((fn(src.copy()) * 255).astype(np.uint8)).convert("RGBA")
            img.alpha_composite(hud(demo_info(), **HUD_COLORS[name]))
            img.convert("RGB").save(f"{od}/style_{name}.png")
            thumbs.append(img.convert("RGB").resize((960, 540)))
            print(name, flush=True)
        sheet = Image.new("RGB", (960, 540 * 3))
        for i, t in enumerate(thumbs):
            sheet.paste(t, (0, i * 540))
        sheet.save(f"{od}/style_sheet.png")
    if sys.argv[1:2] == ["v2"]:
        src = np.asarray(Image.open("out/longform/scene/frames/f_0000.png").convert("RGB"), np.float32) / 255
        Image.fromarray((compose_film(src, demo_info()) * 255).astype(np.uint8)).save("out/longform/style/film_hud.png")
        thumb_quote(src, "out/longform/style/thumb_quote.jpg")
    if sys.argv[1:2] == ["v3"]:
        src = np.asarray(Image.open("out/longform/scene/frames/f_0000.png").convert("RGB"), np.float32) / 255
        thumb_quote(src, "out/longform/style/thumb_quote.jpg")
        bg = style_film(src.copy())
        hl = hud_layer(demo_info())
        for i, amt in enumerate((0.35, 0.9)):
            Image.fromarray((over(glitch(bg, amt, i + 5), hl) * 255).astype(np.uint8)).save(f"out/longform/style/glitch_{i}.png")
    if sys.argv[1:2] == ["thumb"]:
        src = np.asarray(Image.open("out/longform/scene/frames/f_0000.png").convert("RGB"), np.float32) / 255
        os.makedirs("out/longform/style", exist_ok=True)
        thumbnail(src, "out/longform/style/thumb_riso.jpg")
        img = Image.fromarray((style_anime(src.copy()) * 255).astype(np.uint8)).convert("RGBA")
        img.alpha_composite(hud(demo_info(), **HUD_COLORS["anime"]))
        img.convert("RGB").save("out/longform/style/style_anime.png")
