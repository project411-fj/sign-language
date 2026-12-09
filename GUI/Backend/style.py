"""判斷每一格是不是目標節目 (看字幕條的樣式)，只有目標節目的片段才辨識，其餘忽略。

做法跟訓練資料相同：Data Preparation/Phase1-filter/02style.py
    ffmpeg 裁出字幕條 (高 80.5%~88%、寬從 27% 開始) → bicubic 放大 2 倍 → JPEG q10
    → crop_subtitle() 取左邊 3 倍高度的寬度、縮成 320×320 → 樣式模型判斷 → target 機率 >= 0.9 才算
    粗掃 + 細掃：每 SAMPLE_SEC 秒判斷一格，前後兩個取樣格結果不同時，中間每一格都再判斷。
那邊的裁切、放大、壓縮或模型改了，這裡也要跟著改，否則模型看到的畫面會和訓練時不一樣。

模型檔：GUI/Backend/models/style/ 裡唯一的 .pt (02style.py 用的 style_model/best~12.pt)
"""
import io
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

import video

# ========== 設定 (跟 02style.py 相同) ==========
WEIGHTS = next((Path(__file__).resolve().parent / "models" / "style").glob("*.pt"))
TOP, BOTTOM, LEFT = 0.805, 0.88, 0.27
SCALE = 2
JPEG_Q = 10
EDGE_PAD = 16
CROP_SIZE = 320
TARGET_THRESHOLD = 0.9
BATCH = 64
SAMPLE_SEC = 0.5
DEVICE = 0
WORKERS = 8

model = YOLO(str(WEIGHTS))
target_idx = [k for k, v in model.names.items() if v == "target"][0]
pool = ThreadPoolExecutor(WORKERS)


def crop_subtitle(img):
    """只取字幕條左邊 3 倍高度的寬度，再縮成正方形 (跟 02style.py 相同)。"""
    img = img.convert("RGB")
    w, h = img.size
    return img.crop((0, 0, min(w, 3 * h), h)).resize((CROP_SIZE, CROP_SIZE))


# ---------------------------------------------------------------- 讀字幕條 (跟 02style.py 的 read_jpegs 相同)
def ffmpeg_jpegs(cmd):
    """執行 ffmpeg (輸出 mjpeg 到 stdout)，逐格 yield JPEG bytes。"""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors = deque(maxlen=20)

    def drain():
        for line in proc.stderr:
            errors.append(line.decode("utf-8", "replace").rstrip())
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    buf, pos, count, finished = bytearray(), 0, 0, False
    try:
        while chunk := proc.stdout.read(1 << 20):
            buf += chunk
            while (end := buf.find(b"\xff\xd9", pos)) >= 0:   # JPEG 結尾
                count += 1
                yield bytes(buf[:end + 2])
                del buf[:end + 2]
                pos = 0
            pos = max(0, len(buf) - 1)
        finished = True
    finally:
        if not finished:
            proc.kill()
        proc.stdout.close()
        code = proc.wait()
        reader.join(timeout=5)
    if code != 0:
        raise video.DecodeError(f"ffmpeg 失敗 (已讀 {count} 格)：" + " | ".join(list(errors)[-3:]), count)


def read_jpegs(path, meta):
    w, h, codec = meta["width"], meta["height"], meta["codec"]

    def command(gpu):
        y1, y2, x1 = int(h * TOP), int(h * BOTTOM), int(w * LEFT)
        if gpu:
            y1, x1 = y1 // 2 * 2, x1 // 2 * 2         # NV12 要求偶數座標
            y2 = (y2 + 1) // 2 * 2
        x2 = min(w, (x1 + 3 * (y2 - y1) + EDGE_PAD + 1) // 2 * 2)
        if gpu:
            decode = [*video.gpu_decode_args(codec), "-crop", f"{y1}x{h - y2}x{x1}x{w - x2}"]
            vf = f"scale_cuda=w=iw*{SCALE}:h=ih*{SCALE}:interp_algo=bicubic,hwdownload,format=nv12"
        else:
            decode = []
            vf = f"crop={x2 - x1}:{y2 - y1}:{x1}:{y1}:exact=1,scale=iw*{SCALE}:ih*{SCALE}:flags=bicubic"
        return [video.FFMPEG, "-nostdin", "-loglevel", "error", *decode, "-i", str(path), "-an", "-vf", vf,
                "-fps_mode", "passthrough", "-c:v", "mjpeg", "-q:v", str(JPEG_Q), "-f", "image2pipe", "pipe:1"]

    yield from video.with_fallback(ffmpeg_jpegs(command(True)) if codec else None,
                                   lambda: ffmpeg_jpegs(command(False)))


# ---------------------------------------------------------------- 判斷
def classify(jpegs):
    """[JPEG bytes, ...] → np.array([是不是目標節目, ...])"""
    out = []
    for b in range(0, len(jpegs), BATCH):
        imgs = list(pool.map(lambda data: crop_subtitle(Image.open(io.BytesIO(data))), jpegs[b:b + BATCH]))
        results = model.predict(imgs, imgsz=CROP_SIZE, device=DEVICE, verbose=False)
        out += [float(r.probs.data[target_idx]) >= TARGET_THRESHOLD for r in results]
    return np.array(out, bool)


def scan(path, meta, progress=None):
    """→ np.array(格數, bool)：每一格是不是目標節目。progress(0~1) 回報進度。"""
    step = max(1, round(meta["fps"] * SAMPLE_SEC))
    total = max(1, meta["frames"])
    out = []
    buf, prev = [], None     # prev = 上一批最後一個取樣格 (也就是 buf[0]) 的結果
    count = 0

    def flush(final):
        nonlocal buf, prev
        pos = list(range(0, len(buf), step))
        if final and pos[-1] != len(buf) - 1:
            pos.append(len(buf) - 1)
        todo = pos[1:] if prev is not None else pos
        res = np.zeros(len(buf), bool)
        known = np.zeros(len(buf), bool)
        if todo:
            res[todo] = classify([buf[i] for i in todo])
        if prev is not None:
            res[0] = prev
        known[pos] = True
        for a, b in zip(pos, pos[1:]):
            if b - a > 1 and res[a] != res[b]:       # 細掃：前後兩個取樣格結果不同
                res[a + 1:b] = classify(buf[a + 1:b])
                known[a + 1:b] = True
        for i in range(1, len(buf)):                 # 其餘的格沿用前一格
            if not known[i]:
                res[i] = res[i - 1]
        keep = len(buf) if final else pos[-1]
        out.append(res[:keep])
        buf, prev = buf[keep:], (None if final else bool(res[keep]))

    for data in read_jpegs(path, meta):
        buf.append(data)
        count += 1
        if len(buf) > BATCH * step:
            flush(final=False)
            if progress:
                progress(min(1.0, count / total))
    if buf:
        flush(final=True)
    return np.concatenate(out) if out else np.zeros(0, bool)


def keep_target(intervals, target, fps, min_len_sec):
    """手語員區間 [(起, 迄, 框), ...] 只留目標節目的部分；切開後短於 min_len_sec 的丟掉。"""
    out = []
    for s, e, box in intervals:
        seg = np.r_[False, target[s:e + 1], False].astype(np.int8)
        edges = np.diff(seg)
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if b - a >= min_len_sec * fps:
                out.append((s + int(a), s + int(b) - 1, box))
    return out


def warmup():
    model.predict([Image.new("RGB", (CROP_SIZE, CROP_SIZE))], imgsz=CROP_SIZE, device=DEVICE, verbose=False)
