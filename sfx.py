"""程式合成的擬真音效（Foley），不用任何錄音檔、沒有版權問題。
研究結論：療癒影片的聲音比畫面重要；聲音要跟畫面的接觸瞬間對上；不要用音樂蓋過觸發音。

提供：
  squish(dur, wet)        果凍／史萊姆被擠壓的黏滑聲（持續）
  squelch()               一下短促的「啾」（接觸、彈回）
  crunch(dur, density)    動力沙、冰、餅乾被切／壓碎的沙沙聲
  pop()                   爆開
  thud(depth)             悶重的撞擊
  hiss(dur)               液壓／氣壓的嘶聲
  motor(dur)              液壓馬達低鳴（含諧波與些微不穩）
  creak(dur)              金屬受力的嘎吱聲
  swish()                 刀劃過空氣
  wobble(dur, freq)       果凍彈回時的低頻晃動聲
  Track                   時間軸混音器：place(聲音, 秒數, 音量)；最後 master() 加殘響、壓縮、正規化
"""
import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

SR = 44100
_rng = np.random.default_rng(12345)


def _t(dur):
    return np.arange(int(SR * dur)) / SR


def _bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], btype="band", fs=SR, output="sos"), x)


def _lp(x, f, order=2):
    return sosfilt(butter(order, f, btype="low", fs=SR, output="sos"), x)


def _hp(x, f, order=2):
    return sosfilt(butter(order, f, btype="high", fs=SR, output="sos"), x)


def _norm(x, peak=1.0):
    m = np.max(np.abs(x)) or 1
    return x / m * peak


def _resonator(x, freqs, q=12):
    """一組會隨時間變動頻率的共振峰（模擬濕黏的「嘰咕」聲）。freqs 為每個取樣的頻率陣列。"""
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for i in range(len(x)):
        w = 2 * np.pi * freqs[i] / SR
        r = np.exp(-w / (2 * q))
        a1, a2 = -2 * r * np.cos(w), r * r
        yi = (1 - r) * x[i] - a1 * y1 - a2 * y2
        y2, y1 = y1, yi
        y[i] = yi
    return y


def squish(dur=1.0, wet=0.7, seed=0):
    """持續被擠壓：低通雜訊＋隨機起伏的共振峰（黏滑感）＋小氣泡破裂的細碎聲。"""
    rng = np.random.default_rng(seed)
    t = _t(dur)
    n = len(t)
    base = _lp(rng.normal(0, 1, n), 1800)
    wob = np.interp(t, np.linspace(0, dur, max(4, int(dur * 9))), rng.uniform(0, 1, max(4, int(dur * 9))))
    freqs = 260 + 900 * wob ** 1.5
    body = _resonator(base * 0.6, freqs, q=6)
    bubbles = np.zeros(n)
    for _ in range(int(dur * 35 * wet)):
        k = rng.integers(0, max(1, n - 800))
        bt = np.arange(600) / SR
        f = rng.uniform(600, 2400)
        bubbles[k:k + 600] += np.sin(2 * np.pi * f * bt * (1 + bt * 40)) * np.exp(-bt * 120) * rng.uniform(0.2, 0.7)
    env = np.minimum(1, t / 0.05) * np.minimum(1, (dur - t) / 0.15)
    return _norm((_norm(body) + 0.35 * wet * _norm(bubbles)) * env, 0.9)


def squelch(seed=0):
    rng = np.random.default_rng(seed)
    t = _t(0.28)
    x = _lp(rng.normal(0, 1, len(t)), 2500)
    freqs = 1100 * np.exp(-t * 9) + 220
    y = _resonator(x, freqs, q=5) * np.exp(-t * 14)
    return _norm(y, 0.9)


def crunch(dur=0.5, density=900, seed=0):
    """一大堆極短的顆粒破裂聲（granular），像切動力沙、壓碎餅乾。"""
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    y = np.zeros(n)
    count = int(density * dur)
    for _ in range(count):
        k = rng.integers(0, max(1, n - 300))
        L = rng.integers(60, 280)
        g = rng.normal(0, 1, L) * np.exp(-np.arange(L) / (L / 4))
        y[k:k + L] += g * rng.uniform(0.2, 1.0)
    y = _bp(y, 900, 9000)
    t = _t(dur)
    env = np.minimum(1, t / 0.01) * np.exp(-t * 1.5)
    return _norm(y * env, 0.9)


def pop(seed=0):
    rng = np.random.default_rng(seed)
    t = _t(0.35)
    crack = _hp(rng.normal(0, 1, len(t)), 2000) * np.exp(-t * 90)
    boom = np.sin(2 * np.pi * (90 + 120 * np.exp(-t * 30)) * t) * np.exp(-t * 14)
    return _norm(crack * 0.7 + boom, 0.95)


def thud(depth=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = _t(0.5)
    tone = np.sin(2 * np.pi * (55 + 70 * np.exp(-t * 25)) * t) * np.exp(-t * 9)
    knock = _lp(rng.normal(0, 1, len(t)), 900) * np.exp(-t * 40)
    return _norm(tone * depth + knock * 0.4, 0.95)


def hiss(dur=0.8, seed=0):
    rng = np.random.default_rng(seed)
    t = _t(dur)
    x = _bp(rng.normal(0, 1, len(t)), 2500, 11000)
    env = np.minimum(1, t / 0.04) * np.exp(-t * 2.2)
    return _norm(x * env, 0.7)


def motor(dur=3.0, seed=0):
    rng = np.random.default_rng(seed)
    t = _t(dur)
    drift = 1 + 0.01 * np.sin(2 * np.pi * 0.7 * t)
    tone = sum(np.sin(2 * np.pi * 50 * h * drift * t) / h for h in (1, 2, 3, 4, 6))
    rumble = _lp(rng.normal(0, 1, len(t)), 220)
    env = np.minimum(1, t / 0.3) * np.minimum(1, (dur - t) / 0.3)
    return _norm((_norm(tone) * 0.6 + _norm(rumble) * 0.5) * env, 0.6)


def creak(dur=0.9, seed=0):
    rng = np.random.default_rng(seed)
    t = _t(dur)
    pulses = np.zeros(len(t))
    rate = 35 + 25 * np.sin(np.pi * t / dur)                     # 摩擦脈衝的密度
    ph = np.cumsum(rate / SR)
    pulses[np.where(np.diff(np.floor(ph), prepend=0) > 0)] = 1.0
    x = lfilter([1], [1, -0.97], pulses * rng.uniform(0.5, 1, len(t)))
    y = _bp(x, 400, 2600)
    env = np.minimum(1, t / 0.1) * np.minimum(1, (dur - t) / 0.2)
    return _norm(y * env, 0.5)


def swish(seed=0):
    rng = np.random.default_rng(seed)
    t = _t(0.25)
    x = _bp(rng.normal(0, 1, len(t)), 1800, 7000)
    env = np.sin(np.pi * np.clip(t / 0.25, 0, 1)) ** 2
    return _norm(x * env, 0.5)


def wobble(dur=1.2, freq=6.0, seed=0):
    """果凍彈回後的低頻晃動：低沉的「嗡嗡」隨晃動起伏。"""
    rng = np.random.default_rng(seed)
    t = _t(dur)
    am = 0.5 + 0.5 * np.sin(2 * np.pi * freq * t)
    x = _lp(rng.normal(0, 1, len(t)), 500) * am * np.exp(-t * 2.5)
    tone = np.sin(2 * np.pi * 120 * t) * am * np.exp(-t * 3)
    return _norm(_norm(x) * 0.6 + tone * 0.5, 0.6)


class Track:
    def __init__(self, dur):
        self.a = np.zeros(int(SR * (dur + 1.0)))
        self.dur = dur

    def place(self, s, at, gain=1.0):
        k = int(at * SR)
        if k < 0:
            s, k = s[-k:], 0
        if k < len(self.a):
            self.a[k:k + len(s)] += s[: len(self.a) - k] * gain

    def master(self, room=0.12):
        n = int(SR * 0.6)
        t = np.arange(n) / SR
        ir = _lp(_rng.normal(0, 1, n), 4000) * np.exp(-t * 7)
        ir /= np.sqrt(np.sum(ir ** 2)) or 1
        y = self.a * (1 - room) + fftconvolve(self.a, ir)[: len(self.a)] * room
        y = np.tanh(_norm(y) * 1.4) / np.tanh(1.4)
        return _norm(y, 0.89)[: int(SR * self.dur)]
