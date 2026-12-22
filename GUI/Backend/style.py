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


def to_intervals(target):
    """[是不是目標節目, ...] → 連續的目標節目格 [(起, 迄), ...] (格號從 0 開始，兩端都含)，跟 02style.py 相同。"""
    edges = np.diff(np.r_[0, target.astype(np.int8), 0])
    return [(int(a), int(b) - 1) for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])]


def warmup():
    model.predict([Image.new("RGB", (CROP_SIZE, CROP_SIZE))], imgsz=CROP_SIZE, device=DEVICE, verbose=False)
