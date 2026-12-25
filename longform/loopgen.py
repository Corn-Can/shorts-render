"""高品質無縫循環 lo-fi：程式作曲＋物理模型合成，不用 AI 模型、不用取樣，版權完全自有。

無縫循環的做法：
- 所有音符寫入「環狀」緩衝區，殘響／餘音的尾巴自動繞回開頭。
- 濾波、殘響、側鏈在頻域做循環摺積；壓縮器用「前面先接一段曲尾」取穩態；
  磁帶抖動的 LFO 頻率取整數週期。→ 輸出的 WAV 首尾在數學上連續，可以無限重複。

曲目見 SONGS（每首 48 小節）
  A(8) → A'(8, 加小動機) → B(8, 主旋律) → B'(8, 旋律＋鐘琴疊奏) → Break(8, 無鼓、pad) → Build(8, 鼓逐漸回來) → 回到 A
用法：python longform/loopgen.py [曲名|all] [--seed 7] [--preview 2]
"""
import argparse
import os
import re
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 44100


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ---------- 環狀音軌與循環式處理 ----------
class Loop:
    def __init__(self, n):
        self.n = n
        self.buf = np.zeros((n, 2), np.float64)

    def add(self, s, at, gain=1.0, pan=0.0):
        i = int(round(at * SR)) % self.n
        th = (pan + 1) * np.pi / 4
        s = np.asarray(s, np.float64) * gain
        cl, cr = np.cos(th), np.sin(th)
        pos = 0
        while pos < len(s):
            k = min(len(s) - pos, self.n - i)
            self.buf[i:i + k, 0] += s[pos:pos + k] * cl
            self.buf[i:i + k, 1] += s[pos:pos + k] * cr
            pos += k
            i = 0


def fdf(x, lp=None, hp=None, order=2):
    """零相位、循環式的 Butterworth 幅度響應濾波（頻域相乘）。"""
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    H = np.ones_like(f)
    if lp:
        H /= np.sqrt(1 + (f / lp) ** (2 * order))
    if hp:
        H /= np.sqrt(1 + (hp / np.maximum(f, 1e-3)) ** (2 * order))
    return np.fft.irfft(X * H[:, None], n=len(x), axis=0)


def creverb(x, seconds, seed, predelay=0.018):
    """循環摺積殘響：高頻衰減得比低頻快，左右聲道去相關。只回傳濕訊號。"""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.zeros((len(x), 2))
    lo_s, hi_s = butter(2, 2500, "low", fs=SR, output="sos"), butter(2, 2500, "high", fs=SR, output="sos")
    for c in range(2):
        w = rng.standard_normal(n)
        lo = sosfilt(lo_s, w) * np.exp(-t * 6.9 / seconds)
        hi = sosfilt(hi_s, w) * np.exp(-t * 6.9 / (seconds * 0.45))
        ir[:n, c] = lo + 0.6 * hi
    ir[: int(predelay * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    return np.fft.irfft(np.fft.rfft(x, axis=0) * np.fft.rfft(ir, axis=0), n=len(x), axis=0)


def compress(x, thr_db=-20, ratio=2.5, pre=3.0):
    """RMS 壓縮器；先在前面接上曲尾 pre 秒，讓偵測器進入穩態，結果首尾連續。"""
    k = int(pre * SR)
    y = np.concatenate([x[-k:], x])
    a = np.exp(-1 / (0.03 * SR))
    from scipy.signal import lfilter
    rms = np.sqrt(lfilter([1 - a], [1, -a], (y ** 2).mean(axis=1)) + 1e-12)
    thr = 10 ** (thr_db / 20)
    g = np.minimum(1.0, (rms / thr) ** (1 / ratio - 1))
    b = np.exp(-1 / (0.08 * SR))
    g = lfilter([1 - b], [1, -b], g)
    return (y * g[:, None])[k:]


def tape(x, seed):
    """磁帶 wow/flutter：LFO 取整數週期，循環內插。"""
    L = len(x)
    T = L / SR
    rng = np.random.default_rng(seed)
    t = np.arange(L) / SR
    f1, f2 = round(0.35 * T) / T, round(5.7 * T) / T
    d = SR * (0.0011 * np.sin(2 * np.pi * f1 * t + rng.uniform(0, 6)) + 0.00007 * np.sin(2 * np.pi * f2 * t))
    idx = (np.arange(L) + d) % L
    i0 = np.floor(idx).astype(int)
    fr = (idx - i0)[:, None]
    return x[i0] * (1 - fr) + x[(i0 + 1) % L] * fr


def lowshelf(x, fc, db):
    """循環式低頻擱架 EQ。"""
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    H = 1 + (10 ** (db / 20) - 1) / (1 + (f / fc) ** 2)
    return np.fft.irfft(X * H[:, None], n=len(x), axis=0)


def periodic_noise(L, rng, lp=None, hp=None, order=2):
    X = rng.standard_normal((L // 2 + 1, 2)) + 1j * rng.standard_normal((L // 2 + 1, 2))
    x = np.fft.irfft(X, n=L, axis=0)
    x = fdf(x, lp, hp, order)
    return x / np.sqrt((x ** 2).mean())


# ---------- 樂器 ----------
_pc = {}


def piano(m, dur, vel, tone=1.0):
    """毛氈鋼琴（加法式物理模型）：不和諧泛音、各泛音獨立兩段衰減、雙弦微失諧拍頻、琴槌聲、制音器。"""
    vel = round(vel * 20) / 20
    key = (m, round(dur, 2), vel, tone)
    if key in _pc:
        return _pc[key]
    f0 = hz(m)
    rel = 0.3
    n = int((dur + rel + 0.05) * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(m * 31 + int(vel * 20))
    B = 0.00032
    tau0 = float(np.clip(6.0 * (261.6 / f0) ** 0.65, 0.7, 10))
    soft = 2.0 + 7.0 * vel * tone
    y = np.zeros(n)
    for k in range(1, 40):
        fk = f0 * k * np.sqrt(1 + B * k * k)
        if fk > 15000:
            break
        a = k ** -1.0 * np.exp(-(k - 1) / soft)
        if a < 2e-4:
            break
        tau = tau0 / (1 + 0.32 * (k - 1))
        env = 0.62 * np.exp(-t / (tau * 0.22)) + 0.38 * np.exp(-t / tau)
        if k <= 12:
            dc = 2 ** (rng.uniform(0.35, 0.9) / 1200)
            s = 0.5 * (np.sin(2 * np.pi * fk / dc * t + rng.uniform(0, 6.28)) + np.sin(2 * np.pi * fk * dc * t + rng.uniform(0, 6.28)))
        else:
            s = np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.28))
        y += a * env * s
    y *= np.minimum(1, t / 0.005)
    ham = sosfilt(butter(2, [200, 1800], "band", fs=SR, output="sos"), rng.standard_normal(n)) * np.exp(-t / 0.018)
    y += ham * 0.05 * vel * tone
    after = t > dur
    y[after] *= np.exp(-(t[after] - dur) / 0.1)
    y *= vel ** 1.4
    _pc[key] = y
    return y


def glock(m, vel):
    f = hz(m)
    n = int(2.5 * SR)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.9) + 0.1 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / 0.15)
    return y * np.minimum(1, t / 0.002) * vel


def bass(m, dur, vel):
    f = hz(m)
    n = int((dur + 0.12) * SR)
    t = np.arange(n) / SR
    fr = f * (1 + 0.025 * np.exp(-t / 0.02))
    ph = 2 * np.pi * np.cumsum(fr) / SR
    y = np.sin(ph) + 0.35 * np.sin(2 * ph) * np.exp(-t / 0.5) + 0.12 * np.sin(3 * ph) * np.exp(-t / 0.18)
    env = np.minimum(1, t / 0.008) * (0.55 * np.exp(-t / 0.45) + 0.45 * np.exp(-t / 2.5))
    after = t > dur
    env[after] *= np.exp(-(t[after] - dur) / 0.05)
    return np.tanh(1.3 * y) * env * vel


def pad(m, dur, seed):
    f = hz(m)
    rel = 3.0
    n = int((dur + rel) * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for det in (-0.0035, 0.0035):
        for h in range(1, 9):
            fh = f * h * (1 + det)
            y += (1 / h) ** 1.8 * np.sin(2 * np.pi * fh * t + rng.uniform(0, 6.28))
    env = np.minimum(1, t / 2.2) * np.where(t > dur, np.exp(-(t - dur) / (rel / 4)), 1.0)
    return y * env


def _sos(kind, f, order=2):
    return butter(order, f, kind, fs=SR, output="sos")


def kick(vel, rng):
    n = int(0.55 * SR)
    t = np.arange(n) / SR
    f = 50 + 95 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * (0.75 * np.exp(-t / 0.3) + 0.25 * np.exp(-t / 0.08))
    click = sosfilt(_sos("low", 2500), rng.standard_normal(n)) * np.exp(-t / 0.004) * 0.3
    return np.tanh(1.5 * (body + click)) * vel


def snare(vel, rng):
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    noise = sosfilt(_sos("band", [1100, 7500]), rng.standard_normal(n))
    noise *= np.minimum(1, t / 0.002) * (0.6 * np.exp(-t / 0.05) + 0.4 * np.exp(-t / 0.16))
    tone = (np.sin(2 * np.pi * 195 * t) + 0.5 * np.sin(2 * np.pi * 330 * t)) * np.exp(-t / 0.045)
    return (noise * 0.85 + tone * 0.5) * vel


_HAT_F = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]


def hat(vel, rng, open_=False):
    n = int((0.35 if open_ else 0.09) * SR)
    t = np.arange(n) / SR
    ph = rng.uniform(0, 6.28, 6)
    metal = sum(np.sign(np.sin(2 * np.pi * f * 1.02 * t + p)) for f, p in zip(_HAT_F, ph))
    y = sosfilt(_sos("band", [6500, 13000], 3), metal + 0.6 * rng.standard_normal(n))
    return y * np.exp(-t / (0.12 if open_ else 0.024)) * vel * 0.25


# ---------- 樂曲 ----------
# 每首曲子：和弦表（右手 MIDI, 貝斯根音）、A 段 4 和弦、B 段 8 和弦、
# B 段主旋律 MEL（小節, 八分音符位置, 長度[八分音符], MIDI）、B' 收尾 END2、A' 小動機 MOTIF、大鼓型態
SONGS = {
    "rainy_window": dict(
        title="Rainy Window", key="F MAJOR", bpm=76.0, swing=0.6,
        ch={"Bbmaj9": ([62, 65, 69, 72], 46), "Am7": ([60, 64, 67, 74], 45), "Gm9": ([58, 62, 65, 69], 43),
            "Fmaj9": ([57, 60, 64, 67], 41), "Dm9": ([60, 64, 65, 69], 38), "C9": ([58, 62, 64, 67], 36)},
        pa=["Bbmaj9", "Am7", "Gm9", "Fmaj9"],
        pb=["Dm9", "Gm9", "C9", "Fmaj9", "Bbmaj9", "Am7", "Gm9", "C9"],
        mel=[(0, 0, 3, 69), (0, 3, 1, 72), (0, 4, 4, 74), (1, 1, 2, 77), (1, 3, 1, 74), (1, 4, 4, 72),
             (2, 0, 2, 70), (2, 2, 1, 72), (2, 3, 1, 74), (2, 4, 2, 76), (2, 6, 2, 79), (3, 0, 6, 77),
             (4, 1, 1, 74), (4, 2, 2, 77), (4, 4, 4, 81), (5, 0, 2, 79), (5, 2, 2, 76), (5, 4, 4, 72),
             (6, 0, 2, 70), (6, 2, 2, 74), (6, 4, 2, 77), (6, 6, 2, 76), (7, 0, 2, 74), (7, 2, 6, 72)],
        end2=[(7, 0, 2, 72), (7, 2, 1, 69), (7, 3, 1, 67), (7, 4, 4, 65)],
        motif=[(1, 4, 1, 76), (1, 5, 1, 74), (1, 6, 2, 72), (3, 4, 1, 69), (3, 5, 1, 72), (3, 6, 2, 76)],
        kick=([0, 5], [0, 3, 7]),
    ),
    "late_bus": dict(
        title="Late Bus", key="C MINOR", bpm=72.0, swing=0.6,
        ch={"Cm9": ([63, 67, 70, 74], 36), "Abmaj9": ([60, 63, 67, 70], 44), "Fm9": ([63, 67, 68, 72], 41),
            "G7sus": ([62, 65, 68, 72], 43), "Bb13": ([62, 67, 68, 72], 46), "Ebmaj9": ([62, 65, 67, 70], 39),
            "Dm7b5": ([62, 65, 68, 72], 38), "G7b9": ([59, 62, 65, 68], 43)},
        pa=["Cm9", "Abmaj9", "Fm9", "G7sus"],
        pb=["Fm9", "Bb13", "Ebmaj9", "Abmaj9", "Dm7b5", "G7b9", "Cm9", "G7sus"],
        mel=[(0, 0, 2, 72), (0, 2, 1, 75), (0, 3, 1, 72), (0, 4, 4, 68), (1, 1, 2, 74), (1, 3, 1, 72), (1, 4, 4, 67),
             (2, 0, 3, 70), (2, 3, 1, 72), (2, 4, 2, 74), (2, 6, 2, 79), (3, 0, 2, 79), (3, 2, 4, 75),
             (4, 1, 1, 77), (4, 2, 2, 80), (4, 4, 4, 77), (5, 0, 2, 74), (5, 2, 2, 71), (5, 4, 2, 68), (5, 6, 2, 71),
             (6, 0, 4, 72), (6, 4, 2, 74), (6, 6, 2, 75), (7, 0, 2, 74), (7, 2, 6, 72)],
        end2=[(7, 0, 2, 74), (7, 2, 1, 72), (7, 3, 1, 70), (7, 4, 4, 67)],
        motif=[(1, 4, 1, 72), (1, 5, 1, 70), (1, 6, 2, 67), (3, 4, 1, 68), (3, 5, 1, 72), (3, 6, 2, 74)],
        kick=([0, 5], [0, 4, 7]),
    ),
    "sunday_steam": dict(
        title="Sunday Steam", key="D MAJOR", bpm=82.0, swing=0.57,
        ch={"Gmaj9": ([59, 62, 66, 69], 43), "F#m7": ([57, 61, 64, 69], 42), "Em9": ([55, 59, 62, 66], 40),
            "A13": ([55, 59, 61, 66], 45), "Bm9": ([57, 61, 62, 66], 47), "Dmaj9": ([57, 61, 64, 66], 38),
            "F#7b13": ([58, 62, 64, 66], 42), "A7sus": ([59, 62, 64, 67], 45)},
        pa=["Gmaj9", "F#m7", "Em9", "A13"],
        pb=["Bm9", "Em9", "A13", "Dmaj9", "Gmaj9", "F#7b13", "Bm9", "A7sus"],
        mel=[(0, 0, 2, 73), (0, 2, 2, 74), (0, 4, 2, 76), (0, 6, 2, 78), (1, 0, 4, 79), (1, 4, 2, 78), (1, 6, 2, 74),
             (2, 0, 3, 76), (2, 3, 1, 73), (2, 4, 4, 71), (3, 0, 2, 69), (3, 2, 6, 73),
             (4, 1, 1, 74), (4, 2, 2, 78), (4, 4, 4, 81), (5, 0, 2, 78), (5, 2, 2, 76), (5, 4, 4, 70),
             (6, 0, 2, 71), (6, 2, 2, 74), (6, 4, 2, 78), (6, 6, 2, 76), (7, 0, 2, 74), (7, 2, 6, 71)],
        end2=[(7, 0, 2, 76), (7, 2, 1, 74), (7, 3, 1, 71), (7, 4, 4, 69)],
        motif=[(1, 4, 1, 73), (1, 5, 1, 71), (1, 6, 2, 69), (3, 4, 1, 71), (3, 5, 1, 73), (3, 6, 2, 76)],
        kick=([0, 3, 5], [0, 5, 7]),
    ),
    "paper_lanterns": dict(
        title="Paper Lanterns", key="E♭ MAJOR", bpm=70.0, swing=0.62,
        ch={"Abmaj9": ([60, 63, 67, 70], 44), "Gm11": ([60, 62, 65, 70], 43), "Fm9": ([60, 63, 67, 68], 41),
            "Bb7sus": ([60, 63, 65, 68], 46), "Cm9": ([62, 63, 67, 70], 36), "Bb13": ([62, 67, 68, 72], 46),
            "Ebmaj9": ([62, 65, 67, 70], 39)},
        pa=["Abmaj9", "Gm11", "Fm9", "Bb7sus"],
        pb=["Cm9", "Fm9", "Bb13", "Ebmaj9", "Abmaj9", "Gm11", "Fm9", "Bb7sus"],
        mel=[(0, 0, 2, 67), (0, 2, 2, 70), (0, 4, 4, 74), (1, 0, 2, 75), (1, 2, 2, 72), (1, 4, 4, 68),
             (2, 0, 2, 67), (2, 2, 1, 68), (2, 3, 1, 70), (2, 4, 4, 74), (3, 0, 2, 75), (3, 2, 6, 70),
             (4, 1, 1, 72), (4, 2, 2, 75), (4, 4, 4, 79), (5, 0, 2, 77), (5, 2, 2, 74), (5, 4, 4, 70),
             (6, 0, 2, 68), (6, 2, 2, 72), (6, 4, 2, 75), (6, 6, 2, 79), (7, 0, 2, 77), (7, 2, 6, 75)],
        end2=[(7, 0, 2, 72), (7, 2, 1, 70), (7, 3, 1, 67), (7, 4, 4, 63)],
        motif=[(1, 4, 1, 74), (1, 5, 1, 72), (1, 6, 2, 70), (3, 4, 1, 68), (3, 5, 1, 70), (3, 6, 2, 72)],
        kick=([0, 5], [0, 5, 7]),
    ),
    # 2026-11-25 加（ep03）
    "cold_coffee": dict(
        title="Cold Coffee", key="A MINOR", bpm=74.0, swing=0.6,
        ch={"Am9": ([60, 64, 67, 71], 45), "Fmaj9": ([57, 60, 64, 67], 41), "Dm9": ([60, 64, 65, 69], 38),
            "E7b9": ([56, 59, 62, 65], 40), "G13": ([59, 64, 65, 69], 43), "Cmaj9": ([59, 62, 64, 67], 36),
            "Bm7b5": ([57, 62, 65, 69], 47), "E7sus": ([57, 62, 64, 69], 40)},
        pa=["Am9", "Fmaj9", "Dm9", "E7b9"],
        pb=["Fmaj9", "G13", "Cmaj9", "Am9", "Dm9", "Bm7b5", "Am9", "E7sus"],
        mel=[(0, 0, 2, 69), (0, 2, 2, 72), (0, 4, 4, 76), (1, 1, 2, 74), (1, 3, 1, 76), (1, 4, 4, 71),
             (2, 0, 2, 72), (2, 2, 1, 71), (2, 3, 1, 72), (2, 4, 2, 74), (2, 6, 2, 79), (3, 0, 6, 76),
             (4, 1, 1, 74), (4, 2, 2, 77), (4, 4, 4, 81), (5, 0, 2, 77), (5, 2, 2, 74), (5, 4, 4, 69),
             (6, 0, 2, 71), (6, 2, 2, 72), (6, 4, 2, 76), (6, 6, 2, 74), (7, 0, 2, 74), (7, 2, 6, 71)],
        end2=[(7, 0, 2, 72), (7, 2, 1, 71), (7, 3, 1, 68), (7, 4, 4, 69)],
        motif=[(1, 4, 1, 72), (1, 5, 1, 71), (1, 6, 2, 69), (3, 4, 1, 68), (3, 5, 1, 71), (3, 6, 2, 74)],
        kick=([0, 5], [0, 3, 7]),
    ),
    "velvet_hour": dict(
        title="Velvet Hour", key="B♭ MAJOR", bpm=80.0, swing=0.58,
        ch={"Ebmaj9": ([62, 65, 67, 70], 39), "Dm7": ([60, 65, 69, 72], 38), "Cm9": ([62, 63, 67, 70], 36),
            "F13": ([57, 62, 63, 67], 41), "Gm9": ([57, 58, 62, 65], 43), "Bbmaj9": ([57, 60, 62, 65], 46),
            "D7b9": ([54, 57, 60, 63], 38), "F7sus": ([58, 60, 63, 65], 41)},
        pa=["Ebmaj9", "Dm7", "Cm9", "F13"],
        pb=["Gm9", "Cm9", "F13", "Bbmaj9", "Ebmaj9", "D7b9", "Gm9", "F7sus"],
        mel=[(0, 0, 2, 70), (0, 2, 2, 74), (0, 4, 4, 77), (1, 0, 2, 79), (1, 2, 2, 75), (1, 4, 4, 74),
             (2, 0, 3, 72), (2, 3, 1, 74), (2, 4, 2, 75), (2, 6, 2, 77), (3, 0, 2, 81), (3, 2, 6, 77),
             (4, 1, 1, 74), (4, 2, 2, 79), (4, 4, 4, 82), (5, 0, 2, 81), (5, 2, 2, 78), (5, 4, 4, 75),
             (6, 0, 2, 74), (6, 2, 2, 77), (6, 4, 2, 81), (6, 6, 2, 79), (7, 0, 2, 77), (7, 2, 6, 75)],
        end2=[(7, 0, 2, 74), (7, 2, 1, 72), (7, 3, 1, 74), (7, 4, 4, 70)],
        motif=[(1, 4, 1, 77), (1, 5, 1, 74), (1, 6, 2, 72), (3, 4, 1, 69), (3, 5, 1, 72), (3, 6, 2, 75)],
        kick=([0, 3, 5], [0, 4, 7]),
    ),
    # 2026-12-09 加（ep06）
    "porch_light": dict(
        title="Porch Light", key="G MAJOR", bpm=78.0, swing=0.59,
        ch={"Cmaj9": ([59, 62, 64, 67], 36), "Bm7": ([57, 62, 66, 69], 47), "Am9": ([60, 64, 67, 71], 45),
            "D7sus": ([60, 62, 67, 69], 38), "Em9": ([59, 62, 66, 67], 40), "Gmaj9": ([57, 59, 62, 66], 43),
            "B7b9": ([57, 60, 63, 66], 47), "D13": ([60, 64, 66, 71], 38)},
        pa=["Cmaj9", "Bm7", "Am9", "D7sus"],
        pb=["Em9", "Am9", "D13", "Gmaj9", "Cmaj9", "B7b9", "Em9", "D7sus"],
        mel=[(0, 0, 2, 71), (0, 2, 2, 74), (0, 4, 4, 78), (1, 0, 3, 76), (1, 3, 1, 74), (1, 4, 4, 72),
             (2, 0, 2, 69), (2, 2, 1, 71), (2, 3, 1, 72), (2, 4, 2, 74), (2, 6, 2, 76), (3, 0, 6, 78), (3, 6, 2, 74),
             (4, 1, 1, 72), (4, 2, 2, 76), (4, 4, 4, 79), (5, 0, 2, 78), (5, 2, 2, 75), (5, 4, 4, 71),
             (6, 0, 2, 67), (6, 2, 2, 71), (6, 4, 2, 74), (6, 6, 2, 78), (7, 0, 2, 76), (7, 2, 6, 74)],
        end2=[(7, 0, 2, 72), (7, 2, 1, 71), (7, 3, 1, 69), (7, 4, 4, 67)],
        motif=[(1, 4, 1, 78), (1, 5, 1, 76), (1, 6, 2, 74), (3, 4, 1, 69), (3, 5, 1, 72), (3, 6, 2, 74)],
        kick=([0, 5], [0, 3, 7]),
    ),
    "station_clock": dict(
        title="Station Clock", key="D MINOR", bpm=71.0, swing=0.61,
        ch={"Dm9": ([60, 64, 65, 69], 38), "Bbmaj9": ([57, 60, 62, 65], 46), "Gm9": ([57, 58, 62, 65], 43),
            "A7b13": ([55, 61, 64, 65], 45), "Fmaj9": ([57, 60, 64, 67], 41), "C13": ([58, 62, 64, 69], 36),
            "Em7b5": ([55, 58, 62, 64], 40), "A7sus": ([55, 57, 62, 64], 45)},
        pa=["Dm9", "Bbmaj9", "Gm9", "A7b13"],
        pb=["Gm9", "C13", "Fmaj9", "Dm9", "Bbmaj9", "Em7b5", "Dm9", "A7sus"],
        mel=[(0, 0, 2, 70), (0, 2, 2, 74), (0, 4, 4, 77), (1, 1, 2, 76), (1, 3, 1, 74), (1, 4, 4, 69),
             (2, 0, 3, 72), (2, 3, 1, 74), (2, 4, 2, 76), (2, 6, 2, 79), (3, 0, 2, 77), (3, 2, 6, 74),
             (4, 1, 1, 72), (4, 2, 2, 74), (4, 4, 4, 81), (5, 0, 2, 79), (5, 2, 2, 76), (5, 4, 4, 70),
             (6, 0, 2, 69), (6, 2, 2, 72), (6, 4, 2, 76), (6, 6, 2, 77), (7, 0, 2, 76), (7, 2, 6, 74)],
        end2=[(7, 0, 2, 72), (7, 2, 1, 69), (7, 3, 1, 67), (7, 4, 4, 62)],
        motif=[(1, 4, 1, 77), (1, 5, 1, 74), (1, 6, 2, 72), (3, 4, 1, 73), (3, 5, 1, 76), (3, 6, 2, 77)],
        kick=([0, 5], [0, 4, 7]),
    ),
    # 2026-12-25 加（ep11、ep12）
    "first_light": dict(
        title="First Light", key="E MAJOR", bpm=76.0, swing=0.59,
        ch={"Amaj9": ([61, 64, 68, 71], 45), "G#m7": ([59, 63, 66, 68], 44), "F#m9": ([57, 61, 64, 68], 42),
            "B9sus": ([57, 61, 64, 66], 47), "C#m9": ([59, 63, 64, 68], 37), "Emaj9": ([56, 59, 63, 66], 40),
            "G#7": ([60, 63, 66, 68], 44)},
        pa=["Amaj9", "G#m7", "F#m9", "B9sus"],
        pb=["C#m9", "F#m9", "B9sus", "Emaj9", "Amaj9", "G#7", "C#m9", "B9sus"],
        mel=[(0, 0, 2, 68), (0, 2, 2, 71), (0, 4, 4, 75), (1, 1, 2, 73), (1, 3, 1, 71), (1, 4, 4, 69),
             (2, 0, 3, 71), (2, 3, 1, 73), (2, 4, 2, 76), (2, 6, 2, 78), (3, 0, 2, 75), (3, 2, 6, 71),
             (4, 1, 1, 73), (4, 2, 2, 76), (4, 4, 4, 80), (5, 0, 2, 78), (5, 2, 2, 75), (5, 4, 4, 72),
             (6, 0, 2, 73), (6, 2, 2, 71), (6, 4, 2, 68), (6, 6, 2, 71), (7, 0, 2, 73), (7, 2, 6, 71)],
        end2=[(7, 0, 2, 73), (7, 2, 1, 71), (7, 3, 1, 68), (7, 4, 4, 64)],
        motif=[(1, 4, 1, 73), (1, 5, 1, 71), (1, 6, 2, 68), (3, 4, 1, 71), (3, 5, 1, 73), (3, 6, 2, 75)],
        kick=([0, 5], [0, 3, 7]),
    ),
    "night_ferry": dict(
        title="Night Ferry", key="G MINOR", bpm=72.0, swing=0.61,
        ch={"Gm9": ([57, 58, 62, 65], 43), "Ebmaj9": ([62, 65, 67, 70], 39), "Cm9": ([62, 63, 67, 70], 36),
            "D7b9": ([54, 57, 60, 63], 38), "Bbmaj9": ([57, 60, 62, 65], 46), "F13": ([57, 62, 63, 67], 41),
            "Am7b5": ([57, 60, 63, 67], 45), "D7sus": ([57, 60, 62, 67], 38)},
        pa=["Gm9", "Ebmaj9", "Cm9", "D7b9"],
        pb=["Cm9", "F13", "Bbmaj9", "Gm9", "Ebmaj9", "Am7b5", "Gm9", "D7sus"],
        mel=[(0, 0, 2, 67), (0, 2, 2, 70), (0, 4, 4, 74), (1, 0, 2, 75), (1, 2, 2, 72), (1, 4, 4, 69),
             (2, 0, 2, 70), (2, 2, 1, 72), (2, 3, 1, 74), (2, 4, 2, 77), (2, 6, 2, 81), (3, 0, 6, 79),
             (4, 1, 1, 74), (4, 2, 2, 79), (4, 4, 4, 82), (5, 0, 2, 79), (5, 2, 2, 75), (5, 4, 4, 72),
             (6, 0, 2, 70), (6, 2, 2, 74), (6, 4, 2, 77), (6, 6, 2, 74), (7, 0, 2, 72), (7, 2, 6, 69)],
        end2=[(7, 0, 2, 70), (7, 2, 1, 69), (7, 3, 1, 70), (7, 4, 4, 67)],
        motif=[(1, 4, 1, 74), (1, 5, 1, 72), (1, 6, 2, 70), (3, 4, 1, 67), (3, 5, 1, 70), (3, 6, 2, 74)],
        kick=([0, 5], [0, 4, 7]),
    ),
    "lamp_glow": dict(
        title="Lamp Glow", key="A♭ MAJOR", bpm=74.0, swing=0.6,
        ch={"Dbmaj9": ([60, 63, 65, 68], 37), "Cm7": ([60, 63, 67, 70], 36), "Bbm9": ([60, 61, 65, 68], 46),
            "Eb13": ([55, 60, 61, 65], 39), "Fm9": ([60, 63, 67, 68], 41), "Abmaj9": ([58, 60, 63, 67], 44),
            "C7b9": ([58, 61, 64, 67], 36), "Eb7sus": ([58, 61, 63, 68], 39)},
        pa=["Dbmaj9", "Cm7", "Bbm9", "Eb13"],
        pb=["Fm9", "Bbm9", "Eb13", "Abmaj9", "Dbmaj9", "C7b9", "Fm9", "Eb7sus"],
        mel=[(0, 0, 2, 72), (0, 2, 2, 75), (0, 4, 4, 77), (1, 1, 2, 77), (1, 3, 1, 73), (1, 4, 4, 70),
             (2, 0, 3, 72), (2, 3, 1, 73), (2, 4, 2, 75), (2, 6, 2, 79), (3, 0, 2, 80), (3, 2, 6, 75),
             (4, 1, 1, 77), (4, 2, 2, 80), (4, 4, 4, 84), (5, 0, 2, 82), (5, 2, 2, 79), (5, 4, 4, 76),
             (6, 0, 2, 72), (6, 2, 2, 75), (6, 4, 2, 77), (6, 6, 2, 75), (7, 0, 2, 73), (7, 2, 6, 70)],
        end2=[(7, 0, 2, 72), (7, 2, 1, 70), (7, 3, 1, 72), (7, 4, 4, 68)],
        motif=[(1, 4, 1, 77), (1, 5, 1, 73), (1, 6, 2, 72), (3, 4, 1, 72), (3, 5, 1, 75), (3, 6, 2, 79)],
        kick=([0, 3, 5], [0, 5, 7]),
    ),
    "quiet_harbor": dict(
        title="Quiet Harbor", key="B MINOR", bpm=70.0, swing=0.62,
        ch={"Bm9": ([61, 62, 66, 69], 47), "Gmaj9": ([59, 62, 66, 69], 43), "Em9": ([59, 62, 66, 67], 40),
            "F#7b9": ([55, 58, 61, 64], 42), "A13": ([55, 59, 61, 66], 45), "Dmaj9": ([57, 61, 64, 66], 38),
            "C#m7b5": ([59, 61, 64, 67], 37), "F#7sus": ([59, 61, 64, 66], 42)},
        pa=["Bm9", "Gmaj9", "Em9", "F#7b9"],
        pb=["Em9", "A13", "Dmaj9", "Bm9", "Gmaj9", "C#m7b5", "Bm9", "F#7sus"],
        mel=[(0, 0, 2, 71), (0, 2, 2, 74), (0, 4, 4, 78), (1, 1, 2, 76), (1, 3, 1, 73), (1, 4, 4, 69),
             (2, 0, 2, 73), (2, 2, 1, 74), (2, 3, 1, 76), (2, 4, 2, 78), (2, 6, 2, 81), (3, 0, 6, 78),
             (4, 1, 1, 74), (4, 2, 2, 78), (4, 4, 4, 81), (5, 0, 2, 79), (5, 2, 2, 76), (5, 4, 4, 73),
             (6, 0, 2, 71), (6, 2, 2, 74), (6, 4, 2, 78), (6, 6, 2, 76), (7, 0, 2, 73), (7, 2, 6, 71)],
        end2=[(7, 0, 2, 73), (7, 2, 1, 74), (7, 3, 1, 73), (7, 4, 4, 71)],
        motif=[(1, 4, 1, 76), (1, 5, 1, 73), (1, 6, 2, 69), (3, 4, 1, 73), (3, 5, 1, 74), (3, 6, 2, 78)],
        kick=([0, 5], [0, 3, 7]),
    ),
}


def compose(song, seed=7):
    S = SONGS[song]
    CH, PA, PB, bpm, swing = S["ch"], S["pa"], S["pb"], S["bpm"], S["swing"]
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    bar = 4 * beat
    secs = ["A"] * 8 + ["A2"] * 8 + ["B"] * 8 + ["B2"] * 8 + ["BR"] * 8 + ["BU"] * 8
    nb = len(secs)
    L = int(round(nb * bar * SR))
    st = {k: Loop(L) for k in ("keys", "mel", "bass", "drums", "pad")}
    kicks = []

    def t8(b, e):
        e = float(e)
        return b * bar + (e // 2) * beat + (swing * beat if int(e) % 2 else 0.0)

    def hum(s=0.006):
        return rng.normal(0, s)

    for b, s in enumerate(secs):
        si = b % 8
        name = PB[si] if s in ("B", "B2") else PA[si % 4]
        rh, root = CH[name]
        nxt_s = secs[(b + 1) % nb]
        nxt_root = CH[PB[(b + 1) % 8] if nxt_s in ("B", "B2") else PA[(b + 1) % 4]][1]
        quiet = s == "BR"

        # 鋼琴和弦（踏板延音、由下往上滾奏）
        v0 = rng.uniform(0.40, 0.48) * (0.85 if s in ("B", "B2") else 1.0) * (0.9 if quiet else 1.0)
        roll = rng.uniform(0.012, 0.028)
        t0 = b * bar + hum(0.004)
        for k, m in enumerate(rh):
            st["keys"].add(piano(m, bar * 0.97, v0 * rng.uniform(0.92, 1.05)), t0 + k * roll, 1.0, pan=-0.35 + 0.7 * k / (len(rh) - 1))
        if quiet:  # Break：左手根音＋五度，第三拍再輕輕重彈
            for m in (root - 12 if root >= 43 else root, (root - 12 if root >= 43 else root) + 7):
                st["keys"].add(piano(m, bar * 0.97, 0.36), t0 - 0.01, 1.0, pan=-0.4)
            for k, m in enumerate(rh[1:]):
                st["keys"].add(piano(m, beat * 1.8, 0.26), t8(b, 4) + k * 0.03 + hum(), 1.0, pan=-0.2 + 0.4 * k / 2)
        elif s != "B2" and rng.random() < 0.55:
            for k, m in enumerate(rh[2:]):
                st["keys"].add(piano(m, beat * 1.2, 0.28), t8(b, 5) + k * 0.02 + hum(), 1.0, pan=0.2 + 0.15 * k)

        # Break 的 pad
        if quiet:
            for k, m in enumerate(rh):
                st["pad"].add(pad(m, bar, seed + b * 7 + k), b * bar, 1.0, pan=-0.6 + 1.2 * k / 3)

        # 貝斯
        bass_on = not (s == "BR" and si < 4)
        if bass_on:
            if s == "BR":
                st["bass"].add(bass(root, bar * 0.9, 0.6), b * bar, 1.0)
            else:
                st["bass"].add(bass(root, beat * 1.6, rng.uniform(0.85, 0.95)), t8(b, 0) + hum(0.003), 1.0)
                alt = [root, root + 7, root + 12][b % 3]
                st["bass"].add(bass(alt, beat * 0.8, 0.7), t8(b, 5) + hum(0.004), 1.0)
                if rng.random() < 0.35 and nxt_root != root:
                    st["bass"].add(bass(nxt_root - 1, beat * 0.4, 0.55), t8(b, 7) + hum(0.004), 1.0)

        # 鼓
        if s in ("A", "A2", "B", "B2") or (s == "BU"):
            build_soft = s == "BU" and si < 4
            stop = si == 7 and s in ("A2", "B2")  # 段落最後一拍停頓
            kp = S["kick"][b % 2]
            for e in kp:
                if stop and e >= 6:
                    continue
                tt = t8(b, e) + hum(0.004)
                st["drums"].add(kick(rng.uniform(0.85, 1.0) * (0.6 if build_soft else 1), rng), tt, 1.0)
                kicks.append(tt)
            if not build_soft:
                for e in (2, 6):
                    if stop and e >= 6:
                        continue
                    st["drums"].add(snare(rng.uniform(0.8, 0.92), rng), t8(b, e) + 0.008 + hum(0.004), 0.55, pan=-0.08)
                if rng.random() < 0.3 and 7 not in kp and not stop:
                    st["drums"].add(snare(0.22, rng), t8(b, 7) + hum(), 0.55, pan=-0.08)
            for e in range(8):
                if (stop and e >= 6) or rng.random() < 0.07:
                    continue
                op = e == 7 and b % 4 == 3 and not stop
                acc = 1.0 if e % 2 == 0 else 0.62
                st["drums"].add(hat(rng.uniform(0.75, 0.95) * acc, rng, op), t8(b, e) + hum(0.005), 1.0, pan=0.3)

    # 旋律
    def put(notes, base_bar, gain=1.0, gl=False):
        for (bb, e, ln, m) in notes:
            tt = t8(base_bar + bb, e) + hum(0.007)
            d = max(beat * 0.45, ln * beat / 2 * 0.95)
            v = rng.uniform(0.58, 0.68)
            st["mel"].add(piano(m, d, v, tone=0.45), tt, gain, pan=0.12)
            if gl:
                st["mel"].add(glock(m + 12, 0.35), tt, 0.12 * gain, pan=0.35)

    put(S["motif"], 8)
    put([(b + 4, e, l, m) for (b, e, l, m) in S["motif"]], 8)
    put(S["mel"], 16)
    put([n for n in S["mel"] if n[0] != 7] + S["end2"], 24, gl=True)
    return st, kicks, L, bar


def rms_active(x):
    fr = x[: len(x) // 2048 * 2048].reshape(-1, 2048, 2)
    r = np.sqrt((fr ** 2).mean(axis=(1, 2)))
    act = r[r > r.max() * 0.05]
    return float(np.sqrt((act ** 2).mean())) if len(act) else 1e-9


def lufs(x, tmp):
    wavfile.write(tmp, SR, (np.clip(np.tile(x, (2, 1)), -1, 1) * 32767).astype(np.int16))
    out = subprocess.run(["ffmpeg", "-hide_banner", "-i", tmp, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", out)[-1])


def soft_limit(x, knee=0.72, ceil=0.89):
    a = np.abs(x)
    over = a > knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + (ceil - knee) * np.tanh((a[over] - knee) / (ceil - knee)))
    return y


def master(st, kicks, L, seed):
    def norm(x, db):
        return x / rms_active(x) * 10 ** (db / 20)

    keys = norm(st["keys"].buf, 0)
    mel = norm(fdf(st["mel"].buf, lp=3000), -1.5)
    bassb = norm(fdf(st["bass"].buf, lp=1400, hp=32), 1.5)
    drums = st["drums"].buf
    drums = drums + creverb(drums, 0.7, seed + 1) * 0.12
    drums = norm(np.tanh(fdf(drums, lp=6500, hp=30) / np.abs(drums).max() * 1.3), -3)
    padb = norm(fdf(st["pad"].buf, lp=2200), -9)

    # 側鏈（循環摺積）
    imp = np.zeros(L)
    for k in kicks:
        imp[int(round(k * SR)) % L] = 1
    kern = np.zeros(L)
    m = int(0.3 * SR)
    kern[:m] = np.exp(-np.arange(m) / SR / 0.11)
    duck = 1 - 0.22 * np.clip(np.fft.irfft(np.fft.rfft(imp) * np.fft.rfft(kern), n=L), 0, 1)

    tonal = (keys + mel) * duck[:, None]
    tonal = tonal + creverb(tonal + padb, 2.6, seed) * 0.32 + padb
    tonal = fdf(tonal, hp=45, order=1)  # 鋼琴最低頻讓給貝斯
    music = tonal + bassb * duck[:, None] + drums
    music = lowshelf(music, 140, 3.5)

    # 環境：雨聲（循環雜訊＋水滴）、黑膠雜音、底噪
    rng = np.random.default_rng(seed + 99)
    rain = periodic_noise(L, rng, lp=4500, hp=250, order=1) * 0.5
    drops = np.zeros((L, 2))
    nd = int(L / SR * 18)
    for p, c, f, a in zip(rng.integers(0, L, nd), rng.integers(0, 2, nd), rng.uniform(1800, 5500, nd), rng.random(nd) ** 2):
        k = int(0.012 * SR)
        tt = np.arange(k) / SR
        seg = np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.004) * a
        idx = (p + np.arange(k)) % L
        drops[idx, c] += seg
    rain = rain + drops * 1.2
    crack = np.zeros((L, 2))
    nc = int(L / SR * 5)
    for p, c, a in zip(rng.integers(0, L, nc), rng.integers(0, 2, nc), rng.random(nc) ** 3):
        k = 60
        crack[(p + np.arange(k)) % L, c] += np.exp(-np.arange(k) / 10) * a * rng.choice([-1, 1])
    crack = fdf(crack, lp=7000, hp=1200)
    hiss = periodic_noise(L, rng, lp=10000, hp=3000)

    r0 = rms_active(music)
    music = music + rain / rms_active(rain) * r0 * 10 ** (-22 / 20) \
        + crack / max(np.abs(crack).max(), 1e-9) * r0 * 0.35 + hiss * r0 * 10 ** (-40 / 20)

    music = compress(music / np.abs(music).max(), thr_db=-16, ratio=2.2)
    music = np.tanh(music / np.abs(music).max() * 1.1)
    music = tape(music, seed)
    music = fdf(music, lp=11500, order=1)
    music /= np.abs(music).max()

    tmp = os.path.join(os.environ.get("TEMP", "."), "loopgen_tmp.wav")
    for _ in range(3):  # 線性增益調到 -14 LUFS，再用無記憶的軟限幅（不破壞循環）
        g = 10 ** ((-14 - lufs(music, tmp)) / 20)
        music = soft_limit(music * g)
    return music


def write(x, path):
    wavfile.write(path, SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("song", nargs="?", default="all", choices=["all"] + list(SONGS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--preview", type=int, default=2, help="預覽檔重複幾輪")
    ap.add_argument("--out", default="out/longform/loop")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for song in (SONGS if a.song == "all" else [a.song]):
        _pc.clear()
        st, kicks, L, bar = compose(song, a.seed)
        x = master(st, kicks, L, a.seed)
        base = os.path.join(a.out, f"{song}_s{a.seed}")
        write(x, base + "_loop.wav")
        write(np.tile(x, (a.preview, 1)), base + "_preview.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", base + "_preview.wav", "-b:a", "256k", base + "_preview.mp3"], check=True)
        os.remove(base + "_preview.wav")
        print(f"{song}: loop {L / SR:.2f}s -> {base}_loop.wav", flush=True)
