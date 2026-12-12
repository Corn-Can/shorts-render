"""影片配樂 v2：好聽優先。

- 十二平均律（A4=440Hz），全部在同一個調內。
- 音色：Karplus-Strong 撥弦（像豎琴／卡林巴）加一點正弦當溫暖的基底，不用金屬感的不和諧泛音。
- 和聲：每次碰撞彈「目前和弦」的分解音（C → G → Am → F 這類常見進行），聽起來一直是和諧的。
- 收尾：最後成功的瞬間一定解決到主音 Do（V → I 終止式），不會停在半空中。
- 碰撞太密時自動跳過音符，避免糊成一團。
- 殘響：低通過的指數衰減雜訊，柔和不刺耳；最後輕微壓縮並把音量正規化。
旋律模式只用版權已過期的古典曲目或傳統民謠，由程式重新編寫音符。
"""
import numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 44100
MIN_GAP = 0.075          # 兩個音最少間隔（秒），更密的碰撞不發聲


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


# 和弦（根音位置，C4 附近）
C, D_M, E_M, F, G, A_M = [60, 64, 67], [62, 65, 69], [64, 67, 71], [65, 69, 72], [55, 59, 62, 67], [57, 60, 64]

# key: (顯示名稱, 旋律音符或 None（None＝彈和弦分解音）, 和弦進行, 主和弦)
# Do Re Mi Fa Sol La Si Do：C 大調音階，往上爬到高八度的 Do 再往下，像爬樓梯一樣來回
SCALE_UP = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 83, 84]
DOREMI = SCALE_UP + SCALE_UP[-2:0:-1]

MELODIES = {
    "doremi": ("", DOREMI, [C, G, A_M, F], C),
    "arpeggio": ("", None, [C, G, A_M, F], C),
    "arpeggio_pop": ("", None, [F, G, C, A_M], C),
    "ode_to_joy": ("Ode to Joy", [64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 64, 62, 62,
                                  64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 62, 60, 60], [C, G, C, G], C),
    "twinkle": ("Twinkle Twinkle Little Star", [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60,
                                                67, 67, 65, 65, 64, 64, 62, 67, 67, 65, 65, 64, 64, 62], [C, F, C, G], C),
    "canon": ("Canon in D (Pachelbel)", [76, 74, 72, 71, 69, 67, 69, 71, 72, 71, 69, 67, 65, 64, 65, 67], [C, G, A_M, E_M, F, C, F, G], C),
}

_cache = {}


def pluck(midi, dur=1.6, bright=0.5):
    """Karplus-Strong 撥弦，用一階全通濾波器做分數延遲，精確調音（誤差 < 2 音分）。結果快取。"""
    key = (midi, dur, bright)
    if key in _cache:
        return _cache[key]
    f = hz(midi)
    n = int(SR * dur)
    loop = SR / f - 0.5                  # 兩點平均本身有 0.5 取樣延遲
    p = int(loop - 0.1)
    d = loop - p                         # 交給全通濾波器的分數延遲（0.1～1.1）
    c = (1 - d) / (1 + d)
    rng = np.random.default_rng(midi)
    burst = lfilter([1 - bright], [1, -bright], rng.uniform(-1, 1, p))
    buf = list(burst)
    out = np.empty(n)
    decay = 0.993 if f > 440 else 0.996
    prev_x = prev_y = 0.0
    idx = 0
    last = buf[-1]
    for i in range(n):
        x = buf[idx]
        avg = 0.5 * (x + last)
        last = x
        ap = c * avg + prev_x - c * prev_y   # 全通濾波
        prev_x, prev_y = avg, ap
        out[i] = x
        buf[idx] = ap * decay
        idx += 1
        if idx == p:
            idx = 0
    t = np.arange(n) / SR
    body = 0.35 * np.sin(2 * np.pi * f * t) * np.exp(-t * 3.0)          # 溫暖的基音
    res = (out / (np.max(np.abs(out)) or 1)) * 0.75 + body
    res *= np.minimum(1, t / 0.003) * np.exp(-t * 3.2)   # 餘音短一點，音階一個一個聽得清楚
    _cache[key] = res * 0.32
    return _cache[key]


def add(a, s, at, gain=1.0):
    k = int(at * SR)
    if 0 <= k < len(a):
        a[k:k + len(s)] += s[: len(a) - k] * gain


def arpeggio_note(chord, step):
    """在和弦內往上爬：根音、三音、五音、高八度根音…兩個八度後回頭往下，不突然跳回低音。"""
    tones = sorted(set(chord[:3]))
    ladder = [m + 12 * o for o in (0, 1) for m in tones] + [tones[0] + 24]
    cycle = ladder + ladder[-2:0:-1]
    return cycle[step % len(cycle)] + 12      # 整體提高一個八度，聽起來更亮更清楚


def reverb(a, seconds=1.4, mix=0.2):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    ir = np.random.default_rng(3).normal(0, 1, n) * np.exp(-t * 3.2)
    ir = lfilter([0.15], [1, -0.85], ir)      # 低通，去掉刺耳的高頻嘶聲
    ir[: int(SR * 0.012)] = 0                  # 12ms 預延遲，乾淨一點
    ir /= np.sqrt(np.sum(ir ** 2)) or 1
    wet = fftconvolve(a, ir)[: len(a)]
    return a * (1 - mix) + wet * mix


def render(dur, hits, breaks=(), finish=None, melody="doremi"):
    """hits：碰撞秒數；breaks：突破（例如圓環碎掉）秒數；finish：成功的秒數。"""
    _, notes, prog, tonic = MELODIES.get(melody, MELODIES["doremi"])
    a = np.zeros(int(SR * (dur + 2.5)))
    last = -1.0
    played = 0
    for ht in hits:
        if finish is not None and ht >= finish - 0.05:
            break
        if ht - last < MIN_GAP:
            continue
        chord = prog[(played // 4) % len(prog)]
        m = notes[played % len(notes)] + 12 if notes else arpeggio_note(chord, played)
        add(a, pluck(m), ht, 0.9)
        last, played = ht, played + 1
    for j, bt in enumerate(breaks):
        chord = prog[j % len(prog)]
        for k, m in enumerate(chord[:3]):
            add(a, pluck(m + 12, 2.2, 0.35), bt + k * 0.025, 0.55)       # 輕柔的和弦撥奏
    if finish is not None:
        # 終止式：屬和弦（G）→ 主和弦（C），最後落在 Do
        for k, m in enumerate([55, 59, 62, 67]):
            add(a, pluck(m + 12, 1.2, 0.4), finish - 0.32 + k * 0.03, 0.45)
        for k, m in enumerate(tonic[:3] + [tonic[0] + 12]):
            add(a, pluck(m + 12, 3.0, 0.45), finish + k * 0.06, 0.8)
        add(a, pluck(tonic[0] + 24, 3.0, 0.5), finish + 0.3, 0.6)          # 最高音的 Do
    a = reverb(a)
    a = np.tanh(a * 1.6) / np.tanh(1.6)        # 輕微壓縮，避免爆音
    pk = np.max(np.abs(a)) or 1
    return a / pk * 0.89


def label(melody):
    return MELODIES.get(melody, MELODIES["doremi"])[0]
