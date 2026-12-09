"""判斷每一格是不是目標節目的樣式 (字幕條)，把連續的目標畫面合併成區間。
直接讀原影片，不用先跑 01frames_crop/01crop_text.py 存一格一張 jpg。

對每一支 source_videos/<part>/<n>.mp4：
    ffmpeg 解碼原影片，裁出字幕條 (和 01crop_text.py 相同的範圍、放大、JPEG 品質，只是不寫到硬碟，
    而且只裁用得到的左邊那一塊) → 用 style_model/best~12.pt 判斷每一格 → 把連續的目標畫面合併成區間
    → 寫到 02intervals/<part>/<n>_frames.txt (每行「起始格 結束格」，03clipV2.py 會讀這個)
粗掃 + 細掃，一邊解碼一邊判斷：
    粗掃：每 SAMPLE_SEC 秒取一格判斷；細掃：前後兩個取樣格結果不同時，中間的每一格都再判斷 (這幾格先暫存在記憶體)。
    格號和 01crop_text.py 的 frame_000001.jpg 一樣從 1 開始 (= 影片的第 0 格)。
模型看到的圖和以前讀 01crop_text.py 的 jpg 完全相同 (同樣的裁切、bicubic 放大、JPEG q10，再經過 crop_subtitle())，
所以用 01crop_text.py 的輸出訓練的模型可以直接用。

執行後輸入 part：「3」、「3,5」、「1-12」或「all」(source_videos 底下所有數字名稱的 part)。
"""
import io
import queue
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

# ========== 設定 ==========
BASE = Path(__file__).resolve().parent
VIDEO_DIR = BASE.parent / "videos" / "source_videos"  # 底下是 <part>/1.mp4、2.mp4 ...
WEIGHTS = BASE / "style_model" / "best~12.pt"
OUTPUT = BASE / "02intervals"

# 裁切 (要和 01crop_text.py 相同，模型是用它的輸出訓練的)：高 80.5%~88%、寬 27%~100%，再放大 2 倍
TOP, BOTTOM, LEFT = 0.805, 0.88, 0.27
SCALE = 2
JPEG_Q = 10        # ffmpeg JPEG 品質；和 01crop_text.py 相同，模型看到的壓縮痕跡才一樣
GPU = True         # True：解碼、裁切、放大在 NVIDIA 顯卡上
EDGE_PAD = 16      # 只裁左邊 3 倍高度的寬度時，右邊多裁幾個像素 (原畫面)，放大和 JPEG 在邊緣的差異才不會影響到用到的部分

CROP_SIZE = 320
TARGET_THRESHOLD = 0.9
BATCH = 64
SAMPLE_SEC = 0.5   # 粗掃取樣間隔（秒）
DEVICE = 0         # 固定用第一張 GPU
WORKERS = 8        # 解 JPEG + 裁切的執行緒數


def crop_subtitle(img):
    """只取字幕條左邊 3 倍高度的寬度，再縮成正方形（必須和 02style_train/train_style.py 一致）。"""
    img = img.convert("RGB")
    w, h = img.size
    return img.crop((0, 0, min(w, 3 * h), h)).resize((CROP_SIZE, CROP_SIZE))


# ---------------------------------------------------------------- 影片
def probe(path):
    """→ (編碼格式, 寬, 高, fps)"""
    codec, w, h, rate = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,r_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")[:4]
    return codec, int(w), int(h), float(Fraction(rate))


def count_frames(path):
    """只解封裝、不解碼，數影像串流的封包數 = 幀數（和 01crop_text.py 輸出的張數一致）"""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.strip())


def read_jpegs(path):
    """依序產生每一格的 JPEG (bytes)：和 01crop_text.py 存成檔案的內容相同，只是右邊只裁到用得到的寬度。"""
    codec, w, h, _ = probe(path)
    y1, y2, x1 = int(h * TOP), int(h * BOTTOM), int(w * LEFT)
    if GPU:
        y1, x1 = y1 // 2 * 2, x1 // 2 * 2         # NV12 要求偶數座標 (和 01crop_text.py 相同)
        y2 = (y2 + 1) // 2 * 2
    x2 = min(w, (x1 + 3 * (y2 - y1) + EDGE_PAD + 1) // 2 * 2)   # crop_subtitle() 只用左邊 3 倍高度的寬度
    if GPU:
        decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-c:v", f"{codec}_cuvid",
                  "-crop", f"{y1}x{h - y2}x{x1}x{w - x2}"]   # 上x下x左x右 要裁掉的像素
        vf = f"scale_cuda=w=iw*{SCALE}:h=ih*{SCALE}:interp_algo=bicubic,hwdownload,format=nv12"
    else:
        decode = []
        vf = f"crop={x2 - x1}:{y2 - y1}:{x1}:{y1}:exact=1,scale=iw*{SCALE}:ih*{SCALE}:flags=bicubic"
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", *decode, "-i", str(path), "-an", "-vf", vf,
           "-fps_mode", "passthrough",                  # 每個解碼出來的幀都輸出一張，不補幀也不丟幀
           "-c:v", "mjpeg", "-q:v", str(JPEG_Q), "-f", "image2pipe", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors = []
    drain = threading.Thread(target=lambda: errors.extend(proc.stderr.read().decode("utf-8", "replace").splitlines()),
                             daemon=True)
    drain.start()
    buf, pos, finished = bytearray(), 0, False
    try:
        while chunk := proc.stdout.read(1 << 20):
            buf += chunk
            while (end := buf.find(b"\xff\xd9", pos)) >= 0:   # JPEG 結尾 (資料裡的 0xFF 都會補 0x00，不會誤判)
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
        drain.join(timeout=5)
        if finished and code != 0:
            raise RuntimeError(f"ffmpeg 讀取 {path} 失敗：\n" + "\n".join(errors[-10:]))


def prefetch(gen, size=512):
    """另一個執行緒先解碼，判斷 (GPU) 和解碼 (ffmpeg) 同時進行"""
    q, done = queue.Queue(size), object()

    def run():
        try:
            for item in gen:
                q.put(item)
            q.put(done)
        except BaseException as exc:
            q.put(exc)

    threading.Thread(target=run, daemon=True).start()
    while (item := q.get()) is not done:
        if isinstance(item, BaseException):
            raise item
        yield item


# ---------------------------------------------------------------- 判斷
def classify(jpegs):
    """[JPEG bytes, ...] → [是不是目標樣式, ...]"""
    out = []
    for b in range(0, len(jpegs), BATCH):
        imgs = list(pool.map(lambda data: crop_subtitle(Image.open(io.BytesIO(data))), jpegs[b:b + BATCH]))
        results = model.predict(imgs, imgsz=CROP_SIZE, device=DEVICE, verbose=False)
        out += [float(r.probs.data[target_idx]) >= TARGET_THRESHOLD for r in results]
    return out


def scan(video):
    """一支影片 → (每一格是不是目標樣式 [bool, ...], 實際判斷了幾格)"""
    total = count_frames(video)
    fps = probe(video)[3]
    step = max(1, round(fps * SAMPLE_SEC))
    samples = list(range(0, total, step))         # 粗掃：每 step 格取樣一次（最後一格一定取）
    if samples and samples[-1] != total - 1:
        samples.append(total - 1)
    is_sample = set(samples)
    labels = [None] * total
    pending = {}            # 還不知道要不要細掃的格 (最後一個判斷過的取樣格之後)
    batch, fine = [], []    # 等著判斷的取樣格、要細掃的格：(格, JPEG)
    state = {"last": None, "tested": 0}

    def run(items):
        for (i, _), v in zip(items, classify([d for _, d in items])):
            labels[i] = v
        state["tested"] += len(items)

    def flush_samples():
        run(batch)
        prev = state["last"]
        for i, _ in batch:
            start = 0 if prev is None else prev + 1
            if prev is not None and labels[prev] != labels[i]:   # 細掃：前後兩個取樣結果不同 → 中間逐格判斷
                fine.extend((j, pending[j]) for j in range(start, i))
            for j in range(start, i):
                pending.pop(j, None)
            prev = i
        state["last"] = prev
        batch.clear()
        if len(fine) >= BATCH:
            run(fine)
            fine.clear()

    n = 0
    with tqdm(total=total, desc=f"{video.parent.name}/{video.name}", unit="frame", leave=False) as bar:
        for n, data in enumerate(prefetch(read_jpegs(video))):
            if n >= total:
                raise RuntimeError(f"{video}：解出的格數比 ffprobe 數到的 {total} 格多，格號會跟影片時間對不上")
            if n in is_sample:
                batch.append((n, data))
                if len(batch) == BATCH:
                    flush_samples()
            else:
                pending[n] = data
            bar.update(1)
        n += 1
    if n != total:
        raise RuntimeError(f"{video}：影片有 {total} 格，只解出 {n} 格，格號會跟影片時間對不上")
    if batch:
        flush_samples()
    if fine:
        run(fine)
    for i in range(total):                        # 其餘沒測的格：前後取樣點結果相同，直接沿用
        if labels[i] is None:
            labels[i] = labels[i - 1]
    return labels, state["tested"]


def to_intervals(labels):
    """[bool, ...] → [(起始格, 結束格), ...]；格號從 1 開始 (frame_000001.jpg = 影片第 0 格)"""
    intervals, start = [], None
    for i, is_target in enumerate(labels, 1):
        if is_target and start is None:
            start = i
        elif not is_target and start is not None:
            intervals.append((start, i - 1))
            start = None
    if start is not None:
        intervals.append((start, len(labels)))
    return intervals


# ---------------------------------------------------------------- 主程式
def parse_parts(text):
    """「3」、「3,5」、「3 5」、「1-12」或混用；「all」= source_videos 裡所有 part (數字名稱的資料夾)"""
    if text.strip().lower() == "all":
        return sorted((p.name for p in VIDEO_DIR.iterdir() if p.is_dir() and p.name.isdigit()), key=int)
    parts = []
    for item in text.replace("，", ",").replace(",", " ").split():
        if "-" in item:
            a, b = (int(x) for x in item.split("-", 1))
            parts += [str(i) for i in range(a, b + 1)]
        else:
            parts.append(item)
    return list(dict.fromkeys(parts))


pool = ThreadPoolExecutor(WORKERS)
model = target_idx = None


def main():
    global model, target_idx
    parts = parse_parts(input("part (例如 3、3,5、1-12 或 all): "))
    jobs = []
    for part in parts:
        found = sorted((VIDEO_DIR / part).glob("*.mp4"), key=lambda p: (len(p.stem), p.stem))
        if not found:
            print(f"part {part}：{VIDEO_DIR / part} 裡沒有 .mp4 (跳過)")
        jobs += found
    if not jobs:
        raise SystemExit("沒有要處理的影片")
    model = YOLO(str(WEIGHTS))
    target_idx = [k for k, v in model.names.items() if v == "target"][0]

    for video in tqdm(jobs, desc="影片", unit="video"):
        labels, tested = scan(video)
        intervals = to_intervals(labels)
        out = OUTPUT / video.parent.name / f"{video.stem}_frames.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(f"{s} {e}\n" for s, e in intervals), encoding="utf-8")
        tqdm.write(f"{video.parent.name}/{video.name}：判斷了 {tested}/{len(labels)} 格，{len(intervals)} 個區間 → {out}")
    print("全部完成")


if __name__ == "__main__":
    main()
