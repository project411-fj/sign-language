import subprocess
import threading
from collections import deque
from fractions import Fraction

import cv2
import numpy as np

GPU = True             # True：ffmpeg 在顯卡上解碼；False：一律用 OpenCV (CPU)
FFMPEG = "ffmpeg"      # 不在 PATH 就改成 ffmpeg.exe 完整路徑
FFPROBE = "ffprobe"
ANALYZE_SIZE = 640     # 找手語員時縮到最長邊這麼大 (YOLO 預設 imgsz 也是 640，結果跟直接給原圖相同)
# 顯卡輸出的 NV12 轉 BGR 時當成 BT.709 (跟 OpenCV 讀出來的顏色相同)
COLOR = "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
OUTPUT_SIZE = 640


class DecodeError(RuntimeError):
    pass


def info(path):
    """{"codec", "width", "height", "fps", "frames"}；讀不到就回傳 None。"""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    codec = None
    try:
        out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=codec_name,r_frame_rate", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=30)
        parts = out.stdout.strip().split(",")
        if out.returncode == 0 and len(parts) >= 2:
            codec = parts[0]
            rate = Fraction(parts[1])
            if rate > 0:
                fps = float(rate)
    except (OSError, ValueError, ZeroDivisionError, subprocess.TimeoutExpired):
        pass
    if width <= 0 or height <= 0:
        return None
    return {"codec": codec, "width": width, "height": height, "fps": fps, "frames": frames}


def ffmpeg_frames(cmd, width, height):
    """執行 ffmpeg (輸出 rawvideo bgr24 到 stdout)，逐格 yield (height, width, 3)。"""
    size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=size * 4)
    errors = deque(maxlen=20)

    def drain():        # 錯誤訊息要邊跑邊讀掉，不然管道塞滿 ffmpeg 會卡住
        for line in proc.stderr:
            errors.append(line.decode("utf-8", "replace").rstrip())
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    count, finished = 0, False
    try:
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            count += 1
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        finished = True
    finally:
        if not finished:
            proc.kill()
        proc.stdout.close()
        code = proc.wait()
        reader.join(timeout=5)
    if code != 0:
        raise DecodeError(f"ffmpeg 失敗 (已讀 {count} 格)：" + " | ".join(list(errors)[-3:]), count)


def with_fallback(gpu_gen, cpu_gen_factory):
    """先用顯卡讀；一格都還沒讀到就失敗時改用 CPU。讀到一半才失敗就直接拋出錯誤。"""
    if GPU and gpu_gen is not None:
        try:
            yield from gpu_gen
            return
        except (DecodeError, OSError) as exc:
            read = exc.args[1] if isinstance(exc, DecodeError) and len(exc.args) > 1 else 0
            if read:
                raise
    yield from cpu_gen_factory()


def gpu_decode_args(codec):
    return ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-c:v", f"{codec}_cuvid"]


def fit_size(width, height, size):
    scale = min(1.0, size / max(width, height))
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def sample_frames(path, meta, start, end, every):
    """第 start~end 格 (兩端都含) 裡第 start、start+every… 格，縮到最長邊 ANALYZE_SIZE (BGR)。"""
    fps = meta["fps"]
    ow, oh = fit_size(meta["width"], meta["height"], ANALYZE_SIZE)

    def gpu():
        count = (end - start) // every + 1       # 用格數截斷 (用秒數會因為四捨五入少一格)
        select = f"select=not(mod(n\\,{every}))," if every > 1 else ""
        vf = f"{select}scale_cuda=w={ow}:h={oh}:interp_algo=bilinear,hwdownload,format=nv12,{COLOR}"
        cmd = [FFMPEG, "-nostdin", "-loglevel", "error", *gpu_decode_args(meta["codec"]),
               "-ss", f"{start / fps:.6f}", "-i", str(path), "-frames:v", str(count), "-an",
               "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        yield from ffmpeg_frames(cmd, ow, oh)

    def cpu():
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for i in range(end - start + 1):
                if not cap.grab():
                    break
                if i % every == 0:
                    yield cv2.resize(cap.retrieve()[1], (ow, oh), interpolation=cv2.INTER_AREA)
        finally:
            cap.release()

    yield from with_fallback(gpu() if meta["codec"] else None, cpu)


def crop_square(path, meta, start, end, roi):
    """第 start~end 格 (兩端都含)，裁出 roi = (x1, y1, 邊長) 的正方形 (原畫面像素) → 縮成 640×640 (BGR)。"""
    width, height, fps = meta["width"], meta["height"], meta["fps"]
    x1, y1, size = roi

    def gpu():
        # 顯卡裁切 (NV12) 要偶數座標和邊長，最多差 1 像素
        gx, gy, gs = x1 // 2 * 2, y1 // 2 * 2, min(size // 2 * 2, width - x1 // 2 * 2, height - y1 // 2 * 2)
        cmd = [FFMPEG, "-nostdin", "-loglevel", "error", *gpu_decode_args(meta["codec"]),
               "-crop", f"{gy}x{height - gy - gs}x{gx}x{width - gx - gs}",
               "-ss", f"{start / fps:.6f}", "-i", str(path), "-frames:v", str(end - start + 1), "-an",
               "-vf", f"hwdownload,format=nv12,{COLOR},scale={OUTPUT_SIZE}:{OUTPUT_SIZE}:flags=area",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        yield from ffmpeg_frames(cmd, OUTPUT_SIZE, OUTPUT_SIZE)

    def cpu():
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for _ in range(end - start + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                yield cv2.resize(frame[y1:y1 + size, x1:x1 + size], (OUTPUT_SIZE, OUTPUT_SIZE),
                                 interpolation=cv2.INTER_AREA)
        finally:
            cap.release()

    yield from with_fallback(gpu() if meta["codec"] else None, cpu)
