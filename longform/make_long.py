"""組裝長影片：循環背景畫面 × 歌單（無縫循環曲，曲間交叉淡化）。

1. 背景：PNG 序列 → 10 秒 H.264 循環片段（關閉場景切換、整段一個 GOP，可直接 copy 串接）
2. 音訊：依歌單每首重複 N 輪，曲間 4 秒等功率交叉淡化，總長到 --minutes 為止，頭 2 秒淡入、尾 6 秒淡出
3. 串接：concat demuxer 複製視訊（不重新編碼）＋ AAC 音訊
4. 輸出曲目時間戳（貼到 YouTube 說明欄）

用法：python longform/make_long.py --frames out/longform/scene/frames --minutes 60 --name rainy_room_1h
"""
import argparse
import math
import os
import subprocess
import wave

import numpy as np
from scipy.io import wavfile

SR = 44100
SONGS = ["rainy_window", "late_bus", "sunday_steam", "paper_lanterns"]
TITLES = {"rainy_window": "Rainy Window", "late_bus": "Late Bus", "sunday_steam": "Sunday Steam", "paper_lanterns": "Paper Lanterns"}
LOOPDIR = "out/longform/loop"


def run(cmd):
    subprocess.run(cmd, check=True)


def make_bg(frames, out):
    run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(frames, "f_%04d.png"),
         "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
         "-x264-params", "keyint=300:min-keyint=300:scenecut=0", "-r", "30", out])


def load(song, seed):
    sr, x = wavfile.read(os.path.join(LOOPDIR, f"{song}_s{seed}_loop.wav"))
    assert sr == SR
    return x.astype(np.float32) / 32768


def make_audio(out_wav, minutes, loops, seed, xfade=4.0):
    total = int(minutes * 60 * SR)
    X = int(xfade * SR)
    th = np.linspace(0, np.pi / 2, X, dtype=np.float32)[:, None]
    fin, fout = np.sin(th), np.cos(th)
    w = wave.open(out_wav, "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    written, tail, i, marks = 0, None, 0, []
    cache = {}

    def emit(a):
        nonlocal written
        a = a[: max(0, total - written)]
        if len(a):
            g = np.ones(len(a), np.float32)
            idx = np.arange(written, written + len(a))
            g *= np.clip(idx / (2.0 * SR), 0, 1)                       # 淡入
            g *= np.clip((total - idx) / (6.0 * SR), 0, 1)             # 淡出
            w.writeframes((np.clip(a * g[:, None], -1, 1) * 32767).astype(np.int16).tobytes())
            written += len(a)

    while written < total:
        song = SONGS[i % len(SONGS)]
        if song not in cache:
            cache[song] = load(song, seed)
        seg = np.tile(cache[song], (loops, 1))
        start = written - (X if tail is not None else 0)
        marks.append((max(0, start) / SR, TITLES[song]))
        if tail is not None:
            emit(tail * fout + seg[:X] * fin)
            seg = seg[X:]
        emit(seg[:-X])
        tail = seg[-X:]
        i += 1
    w.close()
    return marks


def stamp(t):
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="out/longform/scene/frames")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--loops", type=int, default=2, help="每首曲子連續重複幾輪")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--name", default="rainy_room_1h")
    a = ap.parse_args()
    od = "out/longform/video"
    os.makedirs(od, exist_ok=True)
    bg = os.path.join(od, "bg_loop.mp4")
    if not os.path.exists(bg):
        make_bg(a.frames, bg)
    wav = os.path.join(od, a.name + ".wav")
    marks = make_audio(wav, a.minutes, a.loops, a.seed)
    n = math.ceil(a.minutes * 60 / 10)
    lst = os.path.join(od, "concat.txt")
    with open(lst, "w") as f:
        f.writelines("file 'bg_loop.mp4'\n" for _ in range(n))
    out = os.path.join(od, a.name + ".mp4")
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav,
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
         "-t", str(a.minutes * 60), "-movflags", "+faststart", out])
    os.remove(wav)
    with open(os.path.join(od, a.name + "_tracklist.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{stamp(t)} {title}\n" for t, title in marks)
    print(out)
    print("".join(f"{stamp(t)} {title}\n" for t, title in marks))
