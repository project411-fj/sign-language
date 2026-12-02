"""找出新聞影片裡手語員的時段和位置 (裁切在 video.crop_frames)。

做法跟訓練資料相同：
    Data Preparation/Phase1-filter/02signer_track.py   找手語員位置、逐格判斷手語員在哪個位置、合併成區間
    Data Preparation/Phase1-filter/03clipV3.py         依位置裁切 → 等比例縮到最長邊 640 → 補黑邊成 640×640
那邊的參數或做法改了，這裡也要跟著改。

跟訓練時不同的地方：
    - 上傳的影片可能只有幾十秒，所以「位置要累積出現多久」改成取 (訓練時的秒數, 影片長度的比例) 較小的那個
"""
import numpy as np

import video

# ========== 設定 (跟 02signer_track.py 相同) ==========
SCAN_SIZE = video.SCAN_SIZE   # 整個畫面縮到最長邊這麼大再判斷
BATCH = 32
PERSON_CONF = 0.5
REQUIRE_ARMS = True    # 要看得到至少一隻手肘或手腕才算 (排除只露出頭的人)
KPT_CONF = 0.5
MIN_PERSON = 0.3       # 找位置時，人的框至少要有畫面高度的多少
MATCH_IOU = 0.4
SWITCH_SEC = 2.0
APPEAR_SEC = 1.0
NONE_COST = 0.7

SAMPLE_SEC = 0.5       # 粗掃間隔 (秒)；前後兩個取樣點結果不同時，中間逐格判斷
DETECT_SEC = 1.0
SAME_PLACE_IOU = 0.5
MIN_PRESENCE_SEC = 30
MIN_RUN_SEC = 20
MIN_PRESENCE_RATIO = 0.5   # 短影片：累積出現影片長度的一半就算 (取這個和 MIN_PRESENCE_SEC 較小的)
MIN_RUN_RATIO = 0.3        # 短影片：連續出現影片長度的 30% 就算
MAX_POSITIONS = 5
MERGE_IOU = 0.6
MARGIN = 0.15

MIN_GAP_SEC = 1.0
MIN_LEN_SEC = 2.0
ARM_POINTS = [7, 8, 9, 10]   # 左右手肘、左右手腕


# ---------------------------------------------------------------- 小工具
def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


# ---------------------------------------------------------------- YOLO：每一格裡看得到手臂的人
def people_in(model, frames, device):
    out = []
    for r in model.predict(frames, imgsz=SCAN_SIZE, conf=PERSON_CONF, device=device, verbose=False):
        boxes = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxyn.cpu().numpy()
            if REQUIRE_ARMS:
                if r.keypoints is None or r.keypoints.conf is None:
                    xyxy = xyxy[:0]
                else:
                    xyxy = xyxy[(r.keypoints.conf[:, ARM_POINTS].cpu().numpy() >= KPT_CONF).any(1)]
            boxes = [tuple(map(float, b)) for b in xyxy]
        out.append(boxes)
    return out


# ---------------------------------------------------------------- 1. 找位置
def find_positions(samples):
    """samples = 每 DETECT_SEC 秒一格的人，依位置分群，找出手語員的位置 → [(TOP, BOTTOM, LEFT, RIGHT), ...]。"""
    duration = len(samples) * DETECT_SEC
    min_presence = min(MIN_PRESENCE_SEC, MIN_PRESENCE_RATIO * duration)
    min_run = min(MIN_RUN_SEC, MIN_RUN_RATIO * duration)

    groups = []
    for i, boxes in enumerate(samples):
        for b in boxes:
            if b[3] - b[1] < MIN_PERSON:
                continue
            scores = [iou(b, g["center"]) for g in groups]
            k = int(np.argmax(scores)) if scores else -1
            if k >= 0 and scores[k] >= SAME_PLACE_IOU:
                g = groups[k]
                g["boxes"].append(b)
                if g["seen"][-1] != i:
                    g["seen"].append(i)
                if len(g["boxes"]) % 20 == 0:
                    g["center"] = tuple(np.median(g["boxes"], 0))
            else:
                groups.append({"boxes": [b], "seen": [i], "center": b})

    def longest_run(seen):
        best = run = 1
        for a, b in zip(seen, seen[1:]):
            run = run + (b - a) if b - a <= 3 else 1
            best = max(best, run)
        return best

    def region(boxes):
        b = np.array(boxes)
        x1, y1 = np.percentile(b[:, 0], 5), np.percentile(b[:, 1], 5)
        x2, y2 = np.percentile(b[:, 2], 95), np.percentile(b[:, 3], 95)
        mw, mh = MARGIN * (x2 - x1), MARGIN * (y2 - y1)
        return max(0.0, x1 - mw), max(0.0, y1 - mh), min(1.0, x2 + mw), min(1.0, y2 + mh)

    found = []
    for g in groups:
        presence, run = len(g["seen"]) * DETECT_SEC, longest_run(g["seen"]) * DETECT_SEC
        if presence >= min_presence and run >= min_run:
            found.append({"boxes": g["boxes"], "seen": set(g["seen"]), "region": region(g["boxes"])})
    found.sort(key=lambda f: -len(f["seen"]))
    merged = []
    for f in found:
        k = next((k for k, m in enumerate(merged) if iou(f["region"], m["region"]) >= MERGE_IOU), -1)
        if k >= 0:
            merged[k]["boxes"] += f["boxes"]
            merged[k]["seen"] |= f["seen"]
            merged[k]["region"] = region(merged[k]["boxes"])
        else:
            merged.append(f)
    merged = sorted(merged, key=lambda f: -len(f["seen"]))[:MAX_POSITIONS]

    positions = []
    for f in merged:
        x1, y1, x2, y2 = f["region"]
        positions.append((float(np.floor(y1 * 100) / 100), float(np.ceil(y2 * 100) / 100),
                          float(np.floor(x1 * 100) / 100), float(np.ceil(x2 * 100) / 100)))
    return positions


# ---------------------------------------------------------------- 2. 逐格判斷
def person_box(position):
    top, bottom, left, right = position
    mw, mh = (right - left) * MARGIN / (1 + 2 * MARGIN), (bottom - top) * MARGIN / (1 + 2 * MARGIN)
    return left + mw, top + mh, right - mw, bottom - mh


def match_scores(people, positions):
    out = np.zeros(len(positions), np.float32)
    for p in people:
        for k, pos in enumerate(positions):
            v = iou(p, person_box(pos))
            if v >= MATCH_IOU:
                out[k] = max(out[k], v)
    return out


def decide(scores, fps):
    """動態規劃：整支影片一起決定每一格手語員在哪個位置 (-1 = 不在)。跟 02signer_track.py 相同。"""
    T, K = scores.shape
    if T == 0:
        return np.zeros(0, np.int8)
    cost = np.empty((T, K + 1), np.float32)
    cost[:, :K] = np.where(scores > 0, 1 - scores, 2.0)
    cost[:, K] = np.where(scores.max(1) > 0, NONE_COST, 0.0)
    trans = np.full((K + 1, K + 1), SWITCH_SEC * fps, np.float32)
    trans[K, :] = trans[:, K] = APPEAR_SEC * fps
    np.fill_diagonal(trans, 0)
    back = np.empty((T, K + 1), np.int8)
    total = cost[0].copy()
    for t in range(1, T):
        m = total[:, None] + trans
        back[t] = m.argmin(0)
        total = m.min(0) + cost[t]
    labels = np.empty(T, np.int8)
    labels[-1] = int(total.argmin())
    for t in range(T - 1, 0, -1):
        labels[t - 1] = back[t, labels[t]]
    labels[labels == K] = -1
    return labels


def to_intervals(labels, fps):
    """連續在同一個位置的格 → [(起, 迄, 位置編號), ...] (格號從 0 開始，兩端都含)。"""
    runs = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if labels[start] >= 0:
                runs.append([start, i - 1, int(labels[start])])
            start = i
    merged = []
    for s, e, k in runs:
        if merged and merged[-1][2] == k and s - merged[-1][1] - 1 < MIN_GAP_SEC * fps \
                and (labels[merged[-1][1] + 1:s] < 0).all():
            merged[-1][1] = e
        else:
            merged.append([s, e, k])
    return [(s, e, k) for s, e, k in merged if e - s + 1 >= MIN_LEN_SEC * fps]


# ---------------------------------------------------------------- 逐格判斷 (粗掃 + 細掃，跟 02signer_track.py 的 scan 相同)
def classify(model, frames, positions, device):
    """每一格每個位置的符合程度 → np.array(格數, 位置數)。"""
    if not frames:
        return np.zeros((0, len(positions)), np.float32)
    people = []
    for b in range(0, len(frames), BATCH):
        people += people_in(model, frames[b:b + BATCH], device)
    return np.array([match_scores(p, positions) for p in people], np.float32).reshape(-1, len(positions))


def scan(model, frames, positions, fps, device, progress=None):
    """每 SAMPLE_SEC 秒判斷一格；前後兩個取樣點「有人符合的位置」不同時，中間逐格判斷；其餘的格沿用前一個取樣點。"""
    step = max(1, round(fps * SAMPLE_SEC))
    K = len(positions)
    scores = []
    buf, buf_score = [], None
    count = 0

    def flush(final):
        nonlocal buf, buf_score
        pos = list(range(0, len(buf), step))
        if final and pos[-1] != len(buf) - 1:
            pos.append(len(buf) - 1)
        todo = pos[1:] if buf_score is not None else pos
        res = np.zeros((len(buf), K), np.float32)
        known = np.zeros(len(buf), bool)
        res[todo] = classify(model, [buf[i] for i in todo], positions, device)
        if buf_score is not None:
            res[0] = buf_score
        known[pos] = True
        for a, b in zip(pos, pos[1:]):
            if b - a > 1 and ((res[a] > 0) != (res[b] > 0)).any():
                res[a + 1:b] = classify(model, buf[a + 1:b], positions, device)
                known[a + 1:b] = True
        for i in range(1, len(buf)):
            if not known[i]:
                res[i] = res[i - 1]
        keep = len(buf) if final else pos[-1]
        scores.append(res[:keep])
        buf, buf_score = buf[keep:], (None if final else res[keep])

    for frame in frames:
        buf.append(frame)
        count += 1
        if len(buf) > BATCH * step:
            flush(final=False)
            if progress:
                progress(count)
    if buf:
        flush(final=True)
    return np.concatenate(scores) if scores else np.zeros((0, K), np.float32)


# ---------------------------------------------------------------- 主要入口
def find_signer(model, path, meta, device, progress=None):
    """回傳 [(起始格, 結束格, (TOP, BOTTOM, LEFT, RIGHT)), ...]；找不到手語員就回傳空 list。
    progress(0~1) 回報進度：先每 DETECT_SEC 秒讀一格找位置 (前 20%)，再整支影片粗掃 + 細掃 (後 80%)。"""
    fps, total = meta["fps"], max(1, meta["frames"])
    every = max(1, round(fps * DETECT_SEC))

    samples, batch = [], []
    for frame in video.scan_frames(path, meta, every):
        batch.append(frame)
        if len(batch) == BATCH:
            samples += people_in(model, batch, device)
            batch = []
            if progress:
                progress(min(0.2, 0.2 * len(samples) * every / total))
    if batch:
        samples += people_in(model, batch, device)
    if not samples:
        return []
    positions = find_positions(samples)
    if not positions:
        return []

    report = (lambda done: progress(0.2 + 0.8 * min(1.0, done / total))) if progress else None
    scores = scan(model, video.scan_frames(path, meta), positions, fps, device, report)
    labels = decide(scores, fps)
    return [(s, e, positions[k]) for s, e, k in to_intervals(labels, fps)]
