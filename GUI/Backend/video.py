"""讀影片：用 ffmpeg 在 NVIDIA 顯卡上解碼 (NVDEC)、縮放、裁切，只有處理好的小畫面搬回 CPU。
顯卡不支援這個影片格式 (或沒有 ffmpeg) 時，自動改用 OpenCV 在 CPU 上做，結果一樣只是比較慢。

    scan_frames()   整個畫面縮到最長邊 SCAN_SIZE (找手語員用，跟 02signer_track.py 的 read_frames 相同)
    crop_frames()   一段區間裁出手語員 → 等比例縮到 640 → 補黑邊成 640×640 (跟 03clipV3.py 的 crop_command 相同)
"""
import subprocess
import threading
from collections import deque
from fractions import Fraction

import cv2
import numpy as np

# ========== 設定 ==========
GPU = True             # True：ffmpeg 在顯卡上解碼；False：一律用 OpenCV (CPU)
FFMPEG = "ffmpeg"      # 不在 PATH 就改成 ffmpeg.exe 完整路徑
FFPROBE = "ffprobe"
SCAN_SIZE = 480
OUTPUT_SIZE = 640


class DecodeError(RuntimeError):
    pass


# ---------------------------------------------------------------- 影片資訊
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


# ---------------------------------------------------------------- ffmpeg → numpy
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


# ---------------------------------------------------------------- 找手語員用：整個畫面縮小
def scan_size(width, height):
    scale = min(1.0, SCAN_SIZE / max(width, height))
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def scan_frames(path, meta, every=1):
    """整支影片縮到最長邊 SCAN_SIZE (BGR)；every > 1 時只讀第 0、every、2×every… 格。"""
    ow, oh = scan_size(meta["width"], meta["height"])

    def gpu():
        if not meta["codec"]:
            return
        select = f"select=not(mod(n\\,{every}))," if every > 1 else ""
        vf = (f"{select}scale_cuda=w={ow}:h={oh}:interp_algo=bilinear,hwdownload,format=nv12,"
              "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
        cmd = [FFMPEG, "-nostdin", "-loglevel", "error", *gpu_decode_args(meta["codec"]), "-i", str(path), "-an",
               "-vf", vf + ",setpts=N", "-fps_mode", "passthrough", "-enc_time_base", "demux",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        yield from ffmpeg_frames(cmd, ow, oh)

    def cpu():
        cap = cv2.VideoCapture(str(path))
        try:
            i = 0
            while True:
                if every > 1 and i % every:
                    if not cap.grab():
                        break
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    yield cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                i += 1
        finally:
            cap.release()

    yield from with_fallback(gpu() if meta["codec"] else None, cpu)


# ---------------------------------------------------------------- 抽關鍵點用：裁出手語員
def crop_geometry(width, height, box):
    """(x1, y1, x2, y2, 縮放後寬, 縮放後高, 左邊補黑, 上面補黑)，跟 03clipV3.py 相同。"""
    top, bottom, left, right = box
    x1, y1 = int(width * left) // 2 * 2, int(height * top) // 2 * 2
    x2, y2 = int(width * right) // 2 * 2, int(height * bottom) // 2 * 2
    cw, ch = x2 - x1, y2 - y1
    ratio = OUTPUT_SIZE / max(cw, ch)
    sw, sh = max(2, round(cw * ratio / 2) * 2), max(2, round(ch * ratio / 2) * 2)
    return x1, y1, x2, y2, sw, sh, (OUTPUT_SIZE - sw) // 4 * 2, (OUTPUT_SIZE - sh) // 4 * 2


def pad(frame, ox, oy):
    out = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE, 3), np.uint8)
    out[oy:oy + frame.shape[0], ox:ox + frame.shape[1]] = frame
    return out


def crop(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2, sw, sh, ox, oy = crop_geometry(width, height, box)
    return pad(cv2.resize(frame[y1:y2, x1:x2], (sw, sh), interpolation=cv2.INTER_CUBIC), ox, oy)


def crop_frames(path, meta, start, end, box):
    """第 start~end 格 (兩端都含) 裁好的 640×640 (BGR)。"""
    width, height, fps = meta["width"], meta["height"], meta["fps"]
    x1, y1, x2, y2, sw, sh, ox, oy = crop_geometry(width, height, box)

    def gpu():
        t0, duration = start / fps, (end - start + 1) / fps
        cmd = [FFMPEG, "-nostdin", "-loglevel", "error", *gpu_decode_args(meta["codec"]),
               "-crop", f"{y1}x{height - y2}x{x1}x{width - x2}",
               "-ss", f"{t0:.6f}", "-i", str(path), "-t", f"{duration:.6f}", "-an",
               "-vf", f"scale_cuda=w={sw}:h={sh}:interp_algo=bicubic,hwdownload,format=nv12",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        for frame in ffmpeg_frames(cmd, sw, sh):
            yield pad(frame, ox, oy)

    def cpu():
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for _ in range(end - start + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                yield crop(frame, box)
        finally:
            cap.release()

    yield from with_fallback(gpu() if meta["codec"] else None, cpu)
