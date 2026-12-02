"""依手語員的動作停頓，把一段手語員片段的關鍵點切成一句一句。

訓練資料 (Data Preparation/Phase5-Pause/STT/02find_sign_pauses.py) 是用語音句子的時間當錨點，
在附近找手語員動作停下來的地方；上傳的影片沒有語音句子，所以這裡只用動作停頓：
    1. 動作能量 motion_energy() 跟訓練時完全相同 (1.0 = 這段片段一般的動作量)
    2. 頭尾手語員沒在動的部分去掉 (跟訓練時一樣，句首切在「靜止快結束時」、句尾切在「靜止開始後不久」)
    3. 能量低於 PAUSE_THR 的局部最低點都是候選切點，從最深的停頓開始切，切完兩邊都要至少 MIN_SEG_SEC 秒
    4. 還是比 MAX_SEG_SEC 長的句子，在裡面能量最低的地方再切
訓練資料的句子長度：中位數約 3 秒，90% 在 5.5 秒以內，最長約 9 秒。
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

# ========== 切句參數 ==========
PAUSE_THR = 0.5        # 動作能量低於這個才算停頓 (跟 02find_sign_pauses.py 相同)
HOLD_SEC = 0.3         # 句首 / 句尾離靜止區間邊緣多遠 (跟 02find_sign_pauses.py 的 hold 相同)
MIN_SEG_SEC = 1.5      # 每句至少幾秒
MAX_SEG_SEC = 8.0      # 每句最多幾秒

# ========== 動作能量 (跟 02find_sign_pauses.py 相同) ==========
HANDS = slice(0, 126)
HAND_FLAGS = slice(126, 128)
POSE = slice(128, 155)
POSE_FLAG = 155
POSE_SHOULDERS = (1, 2)
POSE_ELBOWS = (3, 4)
POSE_WRISTS = (5, 6)
CONF_THR = 0.3
ELBOW_WEIGHT = 0.5
SHAPE_WEIGHT = 0.5


def interp_missing(xy, ok):
    idx = np.arange(len(xy))
    return np.stack([np.interp(idx, idx[ok], xy[ok, c]) for c in range(xy.shape[1])], axis=1)


def fill_short_gaps(x, max_gap):
    nan = np.isnan(x)
    if nan.all():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    filled = np.interp(idx, idx[~nan], x[~nan])
    out = x.copy()
    edges = np.diff(np.r_[0, nan.astype(np.int8), 0])
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        short = e - s <= max_gap and s > 0 and e < len(x)
        out[s:e] = filled[s:e] if short else 0.0
    return out


def robust_scale(x):
    pos = x[x > 0]
    return float(np.median(pos)) if pos.size else 1.0


def motion_energy(arr, fps):
    T = len(arr)
    pose = arr[:, POSE].reshape(T, 9, 3)
    pose_ok = arr[:, POSE_FLAG] > 0.5

    arm = np.zeros(T)
    sh = np.linalg.norm(pose[pose_ok, POSE_SHOULDERS[0], :2] - pose[pose_ok, POSE_SHOULDERS[1], :2], axis=1)
    scale = robust_scale(sh)
    for joints, w in ((POSE_WRISTS, 1.0), (POSE_ELBOWS, ELBOW_WEIGHT)):
        for k in joints:
            ok = pose_ok & (pose[:, k, 2] > CONF_THR)
            if ok.sum() < 2:
                continue
            xy = median_filter(interp_missing(pose[:, k, :2].astype(np.float64), ok), size=(3, 1), mode="nearest")
            arm[1:] += w * np.linalg.norm(np.diff(xy, axis=0), axis=1) / scale
    arm[0] = arm[1] if T > 1 else 0.0

    hands = arr[:, HANDS].reshape(T, 2, 21, 3).astype(np.float64)
    present = arr[:, HAND_FLAGS] > 0.5
    shape = np.zeros(T)
    for h in range(2):
        d = np.full(T, np.nan)
        both = present[1:, h] & present[:-1, h]
        d[1:][both] = np.linalg.norm(hands[1:, h] - hands[:-1, h], axis=-1).mean(-1)[both]
        if np.isfinite(d).sum() >= 5:
            d = np.minimum(d, np.nanpercentile(d, 95))
        shape += fill_short_gaps(d, max(1, round(0.2 * fps)))

    energy = arm / robust_scale(arm) + SHAPE_WEIGHT * shape / robust_scale(shape)
    energy = gaussian_filter1d(energy, sigma=max(1.0, 0.1 * fps), mode="nearest")
    return energy / robust_scale(energy)


# ---------------------------------------------------------------- 切句
def low_run(energy, t):
    """以 t 為中心，能量低於停頓門檻的連續範圍。"""
    a = b = t
    while a > 0 and energy[a - 1] < PAUSE_THR:
        a -= 1
    while b < len(energy) - 1 and energy[b + 1] < PAUSE_THR:
        b += 1
    return a, b


def split_sentences(arr, fps):
    """回傳 [(起始格, 結束格), ...] (兩端都含)；整段都沒在動就回傳 []。"""
    arr = np.nan_to_num(np.asarray(arr, dtype=np.float32))
    T = len(arr)
    min_len, max_len = round(MIN_SEG_SEC * fps), round(MAX_SEG_SEC * fps)
    hold = max(1, round(HOLD_SEC * fps))
    if T < 2:
        return []
    energy = motion_energy(arr, fps)

    # 頭尾沒在動的部分去掉
    moving = np.where(energy >= PAUSE_THR)[0]
    if not len(moving):
        return []
    start = max(0, int(moving[0]) - hold)
    end = min(T - 1, int(moving[-1]) + hold)
    if end - start + 1 < min_len:
        return [(start, end)]

    # 從最深的停頓開始切
    cuts = []   # [(前一句結束, 下一句開始), ...]
    minima, _ = find_peaks(-energy[start:end + 1])
    minima = [int(m) + start for m in minima if energy[m + start] < PAUSE_THR]

    def bounds_after(cuts_):
        edges = [start] + [x for c in sorted(cuts_) for x in c] + [end]
        return list(zip(edges[0::2], edges[1::2]))

    def cut_at(t):
        """停頓 → (前一句結束, 下一句開始)。停頓夠長：前一句在靜止開始後不久結束、下一句在靜止快結束時開始；
        停頓很短：切在正中間。"""
        a, z = low_run(energy, t)
        mid = (a + z) // 2
        if z - a > 2 * hold:
            return a + hold, z - hold
        return mid, mid + 1

    def fits(new_cuts):
        return all(e - s + 1 >= min_len for s, e in bounds_after(new_cuts))

    for t in sorted(minima, key=lambda m: energy[m]):
        c = cut_at(t)
        if c[0] < c[1] and fits(cuts + [c]):
            cuts.append(c)

    # 太長的句子：在裡面能量最低的地方再切 (不要求是停頓)
    changed = True
    while changed:
        changed = False
        for s, e in bounds_after(cuts):
            if e - s + 1 <= max_len:
                continue
            lo, hi = s + min_len, e - min_len
            if hi <= lo:
                continue
            t = lo + int(np.argmin(energy[lo:hi + 1]))
            cuts.append((t, t + 1))
            changed = True
            break
    return bounds_after(cuts)
