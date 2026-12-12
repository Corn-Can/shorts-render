"""Blender 算好的畫面 → 加數字／標題 → 依事件合成聲音 → 輸出 mp4。（一般 Python 執行，不是在 Blender 裡）
用法：python blender/finish.py out/bl-eggcut-1
讀 <dir>/timeline.json：
  fps, frames, res
  hook:      開頭顯示的標題（可省略）
  overlay:   {"top": {"values": [每格字串或 null], "label": "CUTS", "color": [r,g,b]}, "bottom": {...}}
  events:    [[秒, 種類, 參數…], …]  種類：cut / crumble / thud / chime / bass / click / pop / tick / whoosh / note / clack / tap / seat / air(秒數) / slide(秒數)
  ambience:  [{"kind": "rain"|"room"|"wind"|"fire", "gain": 0.1}, …]  整支影片底下鋪的環境音（ASMR）
"""
import json
import pathlib
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import fftconvolve, lfilter

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import music  # noqa: E402
import sfx  # noqa: E402

SR = 44100


def font(size):
    for f in ["C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, int(size))
    return ImageFont.load_default()


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def chime(m, vel=1.0, dur=2.2):
    """金屬管（像風鈴／鐵琴）：基音＋幾個不和諧泛音，泛音衰減較快。"""
    t = np.arange(int(SR * dur)) / SR
    f = hz(m)
    y = np.zeros_like(t)
    for ratio, amp, dec in ((1.0, 1.0, 1.6), (2.0, 0.25, 3.0), (2.76, 0.35, 4.5), (5.40, 0.18, 9.0), (8.93, 0.08, 14.0)):
        if f * ratio < SR / 2.2:
            y += amp * np.sin(2 * np.pi * f * ratio * t + ratio) * np.exp(-t * dec)
    strike = np.random.default_rng(int(m)).normal(0, 1, len(t)) * np.exp(-t * 300) * 0.25
    y = (y + strike) * np.minimum(1, t / 0.002)
    return y / (np.max(np.abs(y)) or 1) * 0.5 * vel


def bass(m, dur):
    t = np.arange(int(SR * (dur + 0.6))) / SR
    f = hz(m)
    y = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)
    env = np.minimum(1, t / 0.02) * np.exp(-t * 1.8)
    return y * env * 0.18


def click(seed=0, low=False):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * 0.12)) / SR
    x = rng.normal(0, 1, len(t)) * np.exp(-t * 260)
    x = lfilter([1, -0.6], [1], x)
    body = np.sin(2 * np.pi * (1900 if not low else 1100) * t) * np.exp(-t * 90) * 0.6
    thock = np.sin(2 * np.pi * 180 * t) * np.exp(-t * 45) * 0.5
    y = x + body + thock
    return y / np.max(np.abs(y)) * 0.8


def tick(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * 0.05)) / SR
    y = rng.normal(0, 1, len(t)) * np.exp(-t * 500) + np.sin(2 * np.pi * 3200 * t) * np.exp(-t * 200)
    return y / np.max(np.abs(y)) * 0.25


def chop(seed=0):
    """刀切下去：短的滑切＋碰到砧板的「叩」。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * 0.16)) / SR
    slice_ = sfx._bp(rng.normal(0, 1, len(t)), 2500, 9000) * np.exp(-t * 40) * 0.35
    knock = np.sin(2 * np.pi * (420 + 120 * rng.random()) * t) * np.exp(-t * 70) * 0.7
    knock += sfx._lp(rng.normal(0, 1, len(t)), 1500) * np.exp(-t * 90) * 0.5
    y = slice_ + knock
    return y / np.max(np.abs(y)) * 0.6


_CLACKS = {}


def clack(var=0, soft=False):
    """彈珠碰撞：很短的「喀」（兩個不和諧的高頻共振＋一點點低頻敲擊），不帶音高旋律感。"""
    key = (var % 24, soft)
    if key not in _CLACKS:
        rng = np.random.default_rng(1000 + var % 24 + (100 if soft else 0))
        t = np.arange(int(SR * 0.09)) / SR
        f1 = rng.uniform(2300, 4200) * (0.7 if soft else 1.0)
        y = np.sin(2 * np.pi * f1 * t) * np.exp(-t * 140) + 0.5 * np.sin(2 * np.pi * f1 * 1.63 * t + 1) * np.exp(-t * 200)
        y += sfx._hp(rng.normal(0, 1, len(t)), 3000) * np.exp(-t * 900) * 0.6
        y += np.sin(2 * np.pi * rng.uniform(500, 800) * t) * np.exp(-t * 70) * (0.45 if soft else 0.25)
        y *= np.minimum(1, t / 0.0004)
        _CLACKS[key] = y / np.max(np.abs(y)) * 0.5
    return _CLACKS[key]


def woodtap(seed=0, deep=False):
    """木頭碰木頭：短促的「叩」（中低頻共振＋一點點敲擊雜訊），deep＝坐到底那一下比較沉。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * (0.35 if deep else 0.18))) / SR
    f0 = (210 if deep else 380) * rng.uniform(0.92, 1.08)
    y = np.sin(2 * np.pi * f0 * t) * np.exp(-t * (28 if deep else 55))
    y += 0.45 * np.sin(2 * np.pi * f0 * 2.37 * t + 1) * np.exp(-t * 90)
    y += sfx._bp(rng.normal(0, 1, len(t)), 800, 4000) * np.exp(-t * 260) * 0.7
    if deep:
        y += np.sin(2 * np.pi * 85 * t) * np.exp(-t * 18) * 0.8
    y *= np.minimum(1, t / 0.0006)
    return y / np.max(np.abs(y)) * 0.7


def airpush(dur, seed=0):
    """空氣墊：縫隙擠出空氣的輕柔「呼——」（低通雜訊、慢慢變大最後收掉）。"""
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = sfx._bp(rng.normal(0, 1, n), 300, 2200)
    x += sfx._bp(rng.normal(0, 1, n), 3000, 7000) * 0.15
    env = np.minimum(1, t / 0.25) * (0.6 + 0.4 * t / dur) * np.minimum(1, (dur - t) / 0.05)
    return x / (np.std(x) or 1) * env * 0.12


def woodslide(dur, seed=0):
    """木頭在木頭上滑／轉：顆粒感的摩擦聲。"""
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = sfx._bp(rng.normal(0, 1, n), 120, 900)                       # 低沉的「嚕——」
    x += sfx._bp(rng.normal(0, 1, n), 900, 2200) * 0.15
    grain = np.abs(sfx._lp(rng.normal(0, 1, n), 25))
    grain /= np.max(grain) or 1
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.8
    return x / (np.std(x) or 1) * (0.5 + 0.5 * grain) * env * 0.07


def ambience(kind, n, seed=0):
    """環境音底：rain 細雨、room 房間底噪、wind 風、fire 柴火劈啪。"""
    rng = np.random.default_rng(seed)
    if kind == "room":
        x = np.cumsum(rng.normal(0, 1, n))
        x = sfx._hp(x, 30)
        return sfx._lp(x, 260) / (np.std(x) or 1) * 0.5
    if kind == "rain":
        bed = sfx._bp(rng.normal(0, 1, n), 400, 5000)
        bed /= np.std(bed) or 1
        drops = np.zeros(n)
        k = rng.integers(0, n, int(n / SR * 90))
        drops[k] = rng.uniform(0.2, 1.0, len(k)) ** 2
        drops = sfx._bp(drops, 1800, 7000) * 6
        return (bed * 0.25 + drops) * 0.6
    if kind == "wind":
        x = sfx._bp(rng.normal(0, 1, n), 200, 1200)
        env = sfx._lp(rng.normal(0, 1, n), 0.4)
        env = 0.6 + 0.4 * env / (np.max(np.abs(env)) or 1)
        return x / (np.std(x) or 1) * env * 0.4
    if kind == "fire":
        x = sfx._lp(rng.normal(0, 1, n), 500)
        x /= np.std(x) or 1
        cr = np.zeros(n)
        k = rng.integers(0, n, int(n / SR * 25))
        cr[k] = rng.uniform(0.3, 1.0, len(k)) ** 3
        cr = sfx._hp(cr, 1500) * 8
        return x * 0.25 + cr
    return np.zeros(n)


def build_audio(tl, dur):
    a = np.zeros(int(SR * (dur + 3)))

    def put(s, at, g=1.0):
        k = int(at * SR)
        if k < 0 or k >= len(a):
            return
        a[k:k + len(s)] += s[: len(a) - k] * g

    last_cut = -1
    for ev in tl.get("events", []):
        t, kind, *p = ev
        if kind == "cut":
            if t - last_cut < 0.035:
                continue
            last_cut = t
            put(chop(int(t * 1000)), t, p[0] if p else 1.0)
        elif kind == "crumble":
            d, dens = p[0], p[1]
            put(sfx.crunch(d, dens, int(t * 100)) * np.linspace(1, 0.2, int(SR * d)), t, 0.7)
        elif kind == "thud":
            put(sfx.thud(p[0] if p else 1.0, int(t * 10)), t, 0.6)
        elif kind == "chime":
            put(chime(p[0], p[1] if len(p) > 1 else 1.0), t)
        elif kind == "bass":
            put(bass(p[0], p[1]), t)
        elif kind == "note":
            put(music.pluck(int(p[0]), 1.6, 0.5), t, (p[1] if len(p) > 1 else 1.0) * 2.0)
        elif kind == "click":
            put(click(int(t * 100), bool(p and p[0])), t, 0.9)
        elif kind == "tick":
            put(tick(int(t * 1000)), t, p[0] if p else 1.0)
        elif kind == "pop":
            m = p[0]
            put(music.pluck(int(m), 0.8, 0.7), t, p[1] if len(p) > 1 else 1.0)
        elif kind == "whoosh":
            put(sfx.swish(int(t * 10)), t, (p[0] if p else 1.0) * 0.5)
        elif kind == "tap":
            put(woodtap(int(t * 977)), t, p[0] if p else 1.0)
        elif kind == "seat":
            put(woodtap(int(t * 977), True), t, p[0] if p else 1.0)
        elif kind == "air":
            put(airpush(p[0], int(t * 31)), t, p[1] if len(p) > 1 else 1.0)
        elif kind == "slide":
            put(woodslide(p[0], int(t * 37)), t, p[1] if len(p) > 1 else 1.0)
        elif kind == "clack":
            put(clack(int(t * 7919) + (p[1] if len(p) > 1 else 0), bool(len(p) > 2 and p[2])), t, p[0] if p else 1.0)
    # 殘響＋正規化
    n = int(SR * 1.2)
    tt = np.arange(n) / SR
    ir = np.random.default_rng(3).normal(0, 1, n) * np.exp(-tt * 4)
    ir = lfilter([0.15], [1, -0.85], ir)
    ir /= np.sqrt(np.sum(ir ** 2)) or 1
    y = a * 0.85 + fftconvolve(a, ir)[: len(a)] * 0.18
    y /= np.max(np.abs(y)) or 1
    for k, amb in enumerate(tl.get("ambience", [])):
        y += ambience(amb["kind"], len(y), k + 7) * amb.get("gain", 0.1)
    y = np.tanh(y / (np.max(np.abs(y)) or 1) * 1.5) / np.tanh(1.5)
    y = y[: int(SR * dur)]
    fade = int(SR * 0.05)
    y[-fade:] *= np.linspace(1, 0, fade)
    return y / (np.max(np.abs(y)) or 1) * 0.89


def draw_text(dr, cx, y, text, f, fill, stroke=6):
    w = dr.textlength(text, font=f)
    dr.text((cx - w / 2, y), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))


_FONTS = {}


def font_px(px):
    px = max(8, int(round(px)))
    if px not in _FONTS:
        _FONTS[px] = font(px)
    return _FONTS[px]


def stamp(im, cx, cy, text, size, fill, stroke, scale=1.0, alpha=1.0):
    """文字（以 (cx, cy) 為中心）縮放＋透明度後貼上去。"""
    if alpha <= 0.01 or scale <= 0.05:
        return
    f = font_px(size * scale)
    st = max(1, int(round(stroke * scale)))
    x0, y0, x1, y1 = f.getbbox(text, stroke_width=st)
    layer = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((2 - x0, 2 - y0), text, font=f, fill=(*fill, 255), stroke_width=st, stroke_fill=(0, 0, 0, 255))
    if alpha < 1:
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    im.paste(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)), layer)


def back_out(x, c=1.9):
    """先衝過頭再回來（0→1）。"""
    x = min(1.0, max(0.0, x)) - 1
    return 1 + (c + 1) * x ** 3 + c * x ** 2


def caption_anim(t, t0, t1):
    """字幕：彈出（放大衝過頭）→ 輕輕上下浮動 → 往上飄、淡出。回傳 (scale, alpha, dy) 或 None。"""
    if t < t0 or t > t1:
        return None
    age, left = t - t0, t1 - t
    sc_ = 0.35 + 0.65 * back_out(age / 0.32)
    al = min(1.0, age / 0.12)
    dy = 6 * np.sin(2 * np.pi * 0.7 * age)
    sc_ *= 1 + 0.025 * np.sin(2 * np.pi * 1.1 * age)
    if left < 0.35:
        u = 1 - left / 0.35
        al *= 1 - u
        dy -= 40 * u * u
        sc_ *= 1 - 0.12 * u
    return sc_, al, dy


def main():
    d = pathlib.Path(sys.argv[1])
    tl = json.loads((d / "timeline.json").read_text(encoding="utf-8"))
    fps, N = tl["fps"], tl["frames"]
    W, H = tl["res"]
    k = W / 1080
    f_big, f_lab, f_hook = font(150 * k), font(46 * k), font(66 * k)
    ov = tl.get("overlay", {})
    hook = tl.get("hook")
    out_mp4 = d.parent / f"{d.name}.mp4"
    missing = [i for i in range(1, N + 1) if not (d / "frames" / f"f_{i:04d}.png").exists()]
    if missing:                                      # 畫面不齊就不要動到原本的影片
        sys.exit(f"缺 {len(missing)} 張畫面（例如 f_{missing[0]:04d}.png），不輸出影片，{out_mp4.name} 保持原樣")
    dur = N / fps
    a = build_audio(tl, dur)
    wav = d / "audio.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((a * 32767).astype(np.int16).tobytes())
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                             "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
                             "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4)], stdin=subprocess.PIPE)
    # 字幕：captions＝[[開始秒, 結束秒, 文字], …]；舊的 hook 也當成一條字幕（會動畫進出）
    caps = [tuple(c) for c in tl.get("captions", [])]
    if hook:
        caps.insert(0, (0.0, tl.get("hook_secs", 3.0), hook))
    cap_y, cap_px = tl.get("caption_y", 140), tl.get("caption_px", 72)
    changed = {}
    for pos in ("top", "bottom"):
        vals = ov.get(pos, {}).get("values") or [None] * N
        rec, last, ch, first = [], None, -9.0, None
        for j, v in enumerate(vals):
            if v is not None and v != last:
                ch = j / fps
                first = ch if first is None else first
            last = v
            rec.append((ch, first if first is not None else 0.0))
        changed[pos] = rec
    for i in range(1, N + 1):
        im = Image.open(d / "frames" / f"f_{i:04d}.png").convert("RGB")
        dr = ImageDraw.Draw(im)
        t = (i - 1) / fps
        for pos, y0 in (("top", 170), ("bottom", 1500)):
            spec = ov.get(pos)
            if not spec:
                continue
            v = spec["values"][i - 1]
            if v is None:
                continue
            col = tuple(spec.get("color", [255, 255, 255]))
            # 數字一變就「彈」一下、閃一下顏色；第一次出現時淡入
            ch, first = changed[pos][i - 1]
            age = t - ch
            pop = 1 + 0.4 * np.exp(-age * 9) * np.cos(age * 22) if age < 0.6 else 1.0
            al = min(1.0, (t - first) / 0.2)
            flash = np.exp(-age * 6)
            num_col = tuple(int(255 * (1 - flash) + c * flash) for c in col)
            stamp(im, W / 2, (y0 + 85) * k, str(v), 150 * k, num_col, 7 * k, pop, al)
            stamp(im, W / 2, (y0 + 205) * k, spec["label"], 46 * k, col, 4 * k, 1.0, al)
        for c0, c1, text in caps:
            an = caption_anim(t, c0, c1)
            if an:
                sc_, al, dy = an
                stamp(im, W / 2, (cap_y + dy) * k, text, cap_px * k, (255, 255, 255), 6 * k, sc_, al)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait()
    print("video:", out_mp4)


if __name__ == "__main__":
    main()
