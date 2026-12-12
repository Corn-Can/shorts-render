"""長影片正式生產：電影風格背景（含隨機數位故障）＋動態 HUD＋實際音訊頻譜＋歌單音訊。

步驟（每步有快取，重跑會跳過已完成的部分）：
  1. 背景 300 格 → 電影風格化 → out/longform/prod/film/
  2. 背景片段：乾淨版＋4 個故障變體（故障出現在不同時間點）→ 10 秒 H.264 片段
  3. 音訊：歌單交叉淡化（沿用 make_long.make_audio）
  4. HUD：每秒一張透明 PNG（時鐘、正在播放、進度條；靜態部分只算一次）
  5. ffmpeg：隨機串接背景片段 → 疊 HUD → 疊即時頻譜 → NVENC 輸出

用法：python longform/produce.py --minutes 60 --name rainy_room_1h
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_long as M  # noqa: E402
import stylize as S    # noqa: E402

PROD = "out/longform/prod"
SRC = "out/longform/scene/frames"
LOOP = 300
SR = 44100
import loopgen as LG  # noqa: E402
# 曲目資訊（標題、HUD 的 BPM／調性／編號）都從 loopgen.SONGS 來，新曲只要加在那裡
SONGINFO = {k: (v["title"], f"LO-FI  ·  {int(v['bpm'])} BPM  ·  {v.get('key', '')}  ·  NO.{i + 1:03d}") for i, (k, v) in enumerate(LG.SONGS.items())}
GLITCH_STARTS = (40, 115, 190, 255)
BURST = (0.25, 0.85, 0.0, 0.45, 1.0, 0.35, 0.0, 0.6, 0.2)     # 一次故障的逐格強度（約 0.3 秒，忽強忽弱）


def _film(i):
    out = f"{PROD}/film/f_{i:04d}.png"
    if not os.path.exists(out):
        x = np.asarray(Image.open(f"{SRC}/f_{i:04d}.png").convert("RGB"), np.float32) / 255
        Image.fromarray((S.style_film(x, i) * 255).astype(np.uint8)).save(out)
    return i


def step_film(scene_video=None):
    os.makedirs(f"{PROD}/film", exist_ok=True)
    global SRC
    if scene_video and not os.path.exists(f"{SRC}/f_0000.png"):        # 雲端：從壓縮的原始場景影片還原 300 格
        SRC = f"{PROD}/src"
        os.makedirs(SRC, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", scene_video, "-start_number", "0",
                        f"{SRC}/f_%04d.png"], check=True)
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(_film, range(LOOP)))


def encode_clip(out, glitch_at=None):
    if os.path.exists(out):
        return
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
                          "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                          "-x264-params", "keyint=300:min-keyint=300:scenecut=0", out], stdin=subprocess.PIPE)
    for i in range(LOOP):
        img = np.asarray(Image.open(f"{PROD}/film/f_{i:04d}.png").convert("RGB"))
        if glitch_at is not None and 0 <= i - glitch_at < len(BURST) and BURST[i - glitch_at] > 0:
            x = S.glitch(img.astype(np.float32) / 255, BURST[i - glitch_at], seed=glitch_at * 100 + i)
            img = (x * 255).astype(np.uint8)
        p.stdin.write(np.ascontiguousarray(img).tobytes())
    p.stdin.close()
    p.wait()


def step_clips():
    encode_clip(f"{PROD}/clip_clean.mp4")
    for k, g in enumerate(GLITCH_STARTS):
        encode_clip(f"{PROD}/clip_glitch{k}.mp4", g)


def mmss(t):
    t = int(t)
    return f"{t // 60:02d}:{t % 60:02d}"


def over_rgba(top, bot):
    """非預乘 RGBA 的 over 合成（float 0..1）。"""
    ta, ba = top[..., 3:], bot[..., 3:]
    oa = ta + ba * (1 - ta)
    rgb = (top[..., :3] * ta + bot[..., :3] * ba * (1 - ta)) / np.maximum(oa, 1e-6)
    return np.concatenate([rgb, oa], -1)


def step_hud(seconds, segs, outdir, start=0):
    os.makedirs(outdir, exist_ok=True)
    static = S.hud_layer(S.demo_info(), parts=("static",))
    order = list(dict.fromkeys(x for _, _, x in segs))                # 這一集歌單的順序
    W, H = S.W, S.H
    regions = [(W - 640, 0, W, 150), (0, H - 280, 1000, H)]          # 時鐘區、正在播放區
    for sec in range(start, seconds):
        out = f"{outdir}/h_{sec:05d}.png"
        if os.path.exists(out):
            continue
        k = max(i for i, (st, _, _) in enumerate(segs) if st <= sec + 1e-6)
        st, en, song = segs[k]
        title, meta = SONGINFO[song]
        t = 2 * 3600 + sec                                             # 時鐘從 02:00 AM 開始
        hh = (t // 3600) % 12 or 12
        info = dict(clock=f"{hh:02d}:{t % 3600 // 60:02d} AM", track_no=order.index(song) + 1, n_tracks=len(order),
                    title=title, meta=meta, elapsed=mmss(sec - st), length=mmss(en - st),
                    progress=min(1.0, (sec - st) / (en - st)), spectrum=[])
        dyn = np.asarray(S.hud(info, parts=("clock", "now"), **S.HUD_COLORS["film"]), np.float32) / 255
        frame = static.copy()
        for (x0, y0, x1, y1) in regions:
            crop = S.stylize_rgba(dyn[y0:y1, x0:x1])
            frame[y0:y1, x0:x1] = over_rgba(crop, frame[y0:y1, x0:x1])
        Image.fromarray((np.clip(frame, 0, 1) * 255).astype(np.uint8), "RGBA").save(out, compress_level=1)


def step_spectrum(wav, total, out, start=0):
    """依實際音訊算 28 條對數頻帶（30 fps），畫成風格化頻譜條，輸出含透明度的 qtrle 影片。"""
    if os.path.exists(out):
        return
    from scipy.io import wavfile
    sr, a = wavfile.read(wav)
    x = a.astype(np.float32).mean(axis=1) / 32768
    N, nb, fps = 2048, 28, 30
    edges = np.geomspace(45, 9000, nb + 1)
    f = np.fft.rfftfreq(N, 1 / sr)
    idx = np.searchsorted(f, edges)
    band = [slice(i0, max(i1, i0 + 1)) for i0, i1 in zip(idx[:-1], idx[1:])]   # 每個頻帶至少一個 bin
    win = np.hanning(N).astype(np.float32)
    CW, CH = 320, 110
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{CW}x{CH}",
                          "-r", str(fps), "-i", "-", "-c:v", "qtrle", out], stdin=subprocess.PIPE)
    ink = np.array(S.HUD_COLORS["film"]["ink"], np.float32) / 255
    prev = np.zeros(nb)
    warm = 30 if start else 0                                           # 分段製作：先空跑 1 秒讓衰減狀態接上
    for k in range(start * fps - warm, total * fps):
        c = int(k / fps * sr)
        seg = x[max(0, c - N // 2): c + N // 2]
        if len(seg) < N:
            seg = np.pad(seg, (0, N - len(seg)))
        mag = np.abs(np.fft.rfft(seg * win))
        db = np.array([20 * np.log10(mag[b].mean() + 1e-9) for b in band])
        v = np.clip((db + 10) / 50, 0, 1) ** 1.3                       # 約 -60..-10 dB → 0..1
        prev = np.maximum(v, prev * 0.86)                               # 快起慢落
        if k < start * fps:
            continue
        lay = np.zeros((CH, CW, 4), np.float32)
        for i, val in enumerate(prev):
            hgt = int(6 + 80 * val)
            x0 = 10 + i * 10
            lay[CH - 15 - hgt:CH - 15, x0:x0 + 5, :3] = ink
            lay[CH - 15 - hgt:CH - 15, x0:x0 + 5, 3] = 0.8
        lay = S.stylize_rgba(lay)
        p.stdin.write((np.clip(lay, 0, 1) * 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()


def clip_names(total, seed, glitch_p):
    rng = random.Random(seed)
    names, prev = [], False
    for i in range(math.ceil(total / 10)):
        g = i > 0 and not prev and rng.random() < glitch_p
        names.append(f"clip_glitch{rng.randrange(4)}.mp4" if g else "clip_clean.mp4")
        prev = g
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--name", default="rainy_room_1h")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--glitch_p", type=float, default=0.2, help="每個 10 秒片段出現故障的機率")
    ap.add_argument("--scene_video", help="雲端用：原始場景 300 格的壓縮影片")
    ap.add_argument("--songs", default="", help="歌單（逗號分隔，loopgen.SONGS 的名字；空白＝原本 4 首）")
    ap.add_argument("--episode", default="", help="集數設定檔名（例如 ep02）：HUD 的集數、房間名、天氣跟著換")
    ap.add_argument("--cpu", action="store_true", help="沒有 NVIDIA 顯示卡時用 libx264 編碼")
    ap.add_argument("--part", type=int, help="分段平行製作：第幾段（0 起算），只輸出無聲的影片段")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--audio_out", help="另外輸出整支的 AAC 音訊（分段模式由第 0 段負責）")
    a = ap.parse_args()
    if a.episode:
        ep = json.load(open(f"longform/episodes/{a.episode}.json", encoding="utf-8"))
        S.set_episode(int(a.episode[2:]), ep.get("theme"))
        a.songs = a.songs or ",".join(ep.get("songs", []))
    total = int(a.minutes * 60)
    os.makedirs(PROD, exist_ok=True)
    clips = [f"{PROD}/clip_clean.mp4"] + [f"{PROD}/clip_glitch{k}.mp4" for k in range(len(GLITCH_STARTS))]
    if not all(os.path.exists(c) for c in clips):                       # 有快取就跳過
        print("1/5 背景風格化", flush=True)
        step_film(a.scene_video)
        print("2/5 背景片段（乾淨＋故障變體）", flush=True)
        step_clips()
    print("3/5 音訊", flush=True)
    wav = f"{PROD}/{a.name}.wav"
    M.LOOPDIR = "out/longform/loop"
    if a.songs:
        M.SONGS = [x for x in a.songs.split(",") if x]
    M.TITLES = {k: v[0] for k, v in SONGINFO.items()}
    marks = M.make_audio(wav, a.minutes, 2, a.seed)
    starts = [t for t, _ in marks]
    songs = [M.SONGS[i % len(M.SONGS)] for i in range(len(marks))]
    segs = [(starts[i], starts[i + 1] if i + 1 < len(starts) else total, songs[i]) for i in range(len(starts))]
    os.makedirs("out/longform/video", exist_ok=True)
    with open(f"out/longform/video/{a.name}_tracklist.txt", "w", encoding="utf-8") as f:
        f.writelines(f"{M.stamp(t)} {title}\n" for t, title in marks)
    if a.audio_out:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "aac", "-b:a", "256k", a.audio_out], check=True)
    names = clip_names(total, a.seed, a.glitch_p)
    if a.part is None:
        t0, t1, tag = 0, total, a.name
    else:
        seg_len = math.ceil(total / 10 / a.parts) * 10                  # 每段長度取 10 秒的倍數，對齊背景片段
        t0, t1, tag = a.part * seg_len, min(total, (a.part + 1) * seg_len), f"{a.name}_part{a.part}"
    if t0 >= total:
        print("這一段超出影片長度，略過", flush=True)
        return
    print(f"4/5 HUD {t0}-{t1}s", flush=True)
    hud_dir = f"{PROD}/hud_{a.name}"
    step_hud(t1, segs, hud_dir, t0)
    spec = f"{PROD}/spec_{tag}.mov"
    print("4b/5 頻譜", flush=True)
    step_spectrum(wav, t1, spec, t0)
    print("5/5 合成輸出", flush=True)
    lst = f"{PROD}/concat_{tag}.txt"
    with open(lst, "w") as f:
        f.writelines(f"file '{x}'\n" for x in names[t0 // 10: math.ceil(t1 / 10)])
    out = f"out/longform/video/{tag}.mp4"
    venc = (["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-x264-params", "keyint=300:min-keyint=30"] if a.cpu
            else ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "20", "-b:v", "0"])
    fc = "[1:v]fps=30,format=rgba[h];[0:v][h]overlay=0:0[v1];[2:v]format=rgba[sp];[v1][sp]overlay=W-56-310:H-56-40-95[v]"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-stats", "-f", "concat", "-safe", "0", "-i", lst,
           "-framerate", "1", "-start_number", str(t0), "-i", f"{hud_dir}/h_%05d.png", "-i", spec]
    if a.part is None:
        cmd += ["-i", wav, "-filter_complex", fc, "-map", "[v]", "-map", "3:a", "-c:a", "aac", "-b:a", "256k"]
    else:
        cmd += ["-filter_complex", fc, "-map", "[v]", "-an"]
    # 2026-12-07：12M 時 30 分鐘一段可到 2.6 GB，超過 GitHub Release 單檔 2 GB 上限（ep05 因此失敗）→ 8M（YouTube 1080p30 建議值），30 分鐘最多約 1.8 GB
    cmd += [*venc, "-maxrate", "8M", "-bufsize", "16M", "-pix_fmt", "yuv420p", "-t", str(t1 - t0), "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    print(out, "glitch clips:", sum(x != "clip_clean.mp4" for x in names), "/", len(names))


if __name__ == "__main__":
    main()
