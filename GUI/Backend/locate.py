import numpy as np

import keypoints
import video

POSE_CONF = 0.5
KEYPOINT_CONF = 0.5
BATCH_SIZE = 32
FRAME_STRIDE = 3
SIDE_PADDING_RATIO = 0.10
BOTTOM_PADDING_RATIO = 0.05
ROI_SIZE_PERCENTILE = 99.0
REGIONS = {"left": (0.00, 0.35), "right": (0.65, 1.00)}
PRESENCE_THRESHOLD = 0.9


def region_of(box, width):
    x = (box[0] + box[2]) / 2 / width
    for name, (start, end) in REGIONS.items():
        if start <= x <= end:
            return name
    return None


def box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def hip_roi(box, kps):
    """以 hip 11、12 算出上半身 ROI (原畫面像素)；hip 信心值不足回傳 None。"""
    left_hip, right_hip = kps[11], kps[12]
    if min(left_hip[2], right_hip[2]) < KEYPOINT_CONF:
        return None
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    bottom = max(left_hip[1], right_hip[1]) + height * BOTTOM_PADDING_RATIO
    side = width * SIDE_PADDING_RATIO
    return x1 - side, y1, x2 + side, bottom


def square_roi(samples, width, height):
    """中位數中心 + 百分位邊長 → (x1, y1, 邊長)。"""
    s = np.clip(np.array(samples, dtype=float), 0, [width, height, width, height])
    cx = np.median((s[:, 0] + s[:, 2]) / 2)
    cy = np.median((s[:, 1] + s[:, 3]) / 2)
    sizes = 2 * np.max([cx - s[:, 0], s[:, 2] - cx, cy - s[:, 1], s[:, 3] - cy], axis=0)
    size = int(min(np.ceil(np.percentile(sizes, ROI_SIZE_PERCENTILE)), width, height))
    x1 = int(np.clip(round(cx - size / 2), 0, width - size))
    y1 = int(np.clip(round(cy - size / 2), 0, height - size))
    return x1, y1, size


def analyze(path, meta, start, end, on_frames=None):
    """一段片段 → 正方形 ROI (x1, y1, 邊長)；找不到手語員就回傳 None。on_frames(n) 回報又看過了幾格。"""
    width, height = meta["width"], meta["height"]
    present = {name: 0 for name in REGIONS}
    samples = {name: [] for name in REGIONS}
    sampled = 0

    def run(frames):
        nonlocal sampled
        scale = width / frames[0].shape[1]       # 縮小的畫面 → 原畫面像素
        with keypoints.POSE_LOCK:
            results = keypoints.pose_model.predict(frames, conf=POSE_CONF, device=keypoints.YOLO_DEVICE,
                                                   verbose=False, **keypoints.PRECISION)
        for r in results:
            if r.boxes is None or not len(r.boxes):
                continue
            boxes = (r.boxes.xyxy.cpu().numpy() * scale).tolist()
            kps = r.keypoints.data.cpu().numpy().copy()
            kps[..., :2] *= scale
            best = {}
            for box, k in zip(boxes, kps):
                region = region_of(box, width)
                if region and (region not in best or box_area(box) > box_area(best[region][0])):
                    best[region] = (box, k)
            for region, (box, k) in best.items():
                present[region] += 1
                roi = hip_roi(box, k)
                if roi:
                    samples[region].append(roi)
        sampled += len(frames)
        if on_frames:
            on_frames(len(frames) * FRAME_STRIDE)

    batch = []
    for frame in video.sample_frames(path, meta, start, end, FRAME_STRIDE):
        batch.append(frame)
        if len(batch) == BATCH_SIZE:
            run(batch)
            batch = []
    if batch:
        run(batch)
    if not sampled:
        return None
    ratios = {name: present[name] / sampled for name in REGIONS}
    region = max(ratios, key=ratios.get)
    if ratios[region] < PRESENCE_THRESHOLD or not samples[region]:
        return None
    return square_roi(samples[region], width, height)


def find_signers(path, meta, intervals, progress=None):
    """[(起, 迄), ...] → [(起, 迄, ROI), ...]：找不到手語員的片段去掉。progress(0~1) 回報進度。"""
    total = max(1, sum(e - s + 1 for s, e in intervals))
    done = [0]

    def on_frames(n):
        done[0] += n
        if progress:
            progress(min(1.0, done[0] / total))

    out = []
    for s, e in intervals:
        roi = analyze(path, meta, s, e, on_frames)
        if roi is not None:
            out.append((s, e, roi))
    return out
