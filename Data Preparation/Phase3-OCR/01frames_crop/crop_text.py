"""把每個片段畫面下方固定位置的字幕條裁下來 (放大 SCALE 倍)，存成一支 mp4，給 02EasOCR/01EasOCR.py 逐格 OCR。
字幕位置固定的 part 用這支 (part 1~12)；字幕位置會變的用 crop_subtitle.py。

輸入：part_videos/<part>/<n>/<start>_<end>.mp4
輸出：01frames_crop/<part>/<n>/<start>_<end>_frames.mp4   第 k 格 = 以前的 frame_00000k.jpg
      (01EasOCR.py、04pick_frames.py 都讀得懂這個 mp4，和 crop_subtitle.py 的輸出格式相同)
以前是一格存一張 jpg (<start>_<end>_frames/frame_*.jpg)；同一個片段的舊 jpg 資料夾在 mp4 做好之後會刪掉
(REMOVE_OLD_JPG)，不然 01EasOCR.py 會把同一個片段 OCR 兩次。

執行後輸入 part：「16,17,18」、「16-20」或「all」。從 repo 根目錄執行。
"""
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

INPUT_DIR = Path("Data Preparation") / "videos" / "part_videos"          # part_videos/<part>/<n>/<start>_<end>.mp4
OUTPUT_ROOT = Path("Data Preparation") / "Phase3-OCR" / "01frames_crop"    # 01frames_crop/<part>/<n>/<start>_<end>_frames.mp4

FFMPEG = "ffmpeg"    # 不在 PATH 就改成 ffmpeg.exe 完整路徑
FFPROBE = "ffprobe"
WORKERS = 3          # 同時處理幾支影片（ffmpeg 本身就是多執行緒）
GPU = True           # True：解碼、裁切、放大、編碼都在 NVIDIA 顯卡上；False：全部用 CPU
SKIP_EXISTING = True # 已經有 mp4 的片段跳過 (mp4 是寫完才改名的，有檔案就表示做完了)；要重做就改成 False
REMOVE_OLD_JPG = True  # mp4 做好之後刪掉同一個片段以前的 jpg 資料夾 (<start>_<end>_frames/)

# 字幕區域（比例），和原本 frame[int(h*0.805):int(h*0.88), int(w*0.27):w] 相同
TOP, BOTTOM, LEFT = 0.805, 0.87, 0.27
SCALE = 2            # 放大倍數；設 1 就不放大，速度更快、檔案更小

# 編碼 (和 crop_subtitle.py 相同)：NVENC 失敗時 (例如顯卡不支援這個大小) 自動改用 libx264
NVENC_ARGS = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0"]
X264_ARGS = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]


def probe(path):
    """→ (編碼格式, 寬, 高)"""
    codec, w, h = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")[:3]
    return codec, int(w), int(h)


def count_frames(path):
    """只解封裝、不解碼，數影像串流的封包數 = 幀數"""
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.strip())


def encode(input_path, temp, gpu, codec_args):
    codec, w, h = probe(input_path)
    y1, y2, x1 = int(h * TOP), int(h * BOTTOM), int(w * LEFT)
    if gpu:
        # cuvid 解碼器在 GPU 上直接裁出字幕區、scale_cuda 放大，再直接交給 NVENC (畫面不用搬回 CPU)
        # GPU 的 NV12 格式要求偶數座標，所以邊界往外擴到偶數（可能比 CPU 版多 1 pixel）
        y1, x1 = y1 // 2 * 2, x1 // 2 * 2
        y2 = (y2 + 1) // 2 * 2
        decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                  "-c:v", f"{codec}_cuvid", "-crop", f"{y1}x{h - y2}x{x1}x0"]   # 上x下x左x右 要裁掉的像素
        vf = f"scale_cuda=w=iw*{SCALE}:h=ih*{SCALE}:interp_algo=bicubic"
        if codec_args is not NVENC_ARGS:           # libx264 要在 CPU 上編碼
            vf += ",hwdownload,format=nv12"
    else:
        decode = []
        vf = f"crop={w - x1}:{y2 - y1}:{x1}:{y1}:exact=1,scale=iw*{SCALE}:ih*{SCALE}:flags=bicubic"
    cmd = [FFMPEG, "-nostdin", "-y", "-loglevel", "error", *decode,
           "-i", str(input_path), "-an", "-vf", vf + ",setpts=N",   # 依畫面順序重編時間戳記，避免丟格
           "-fps_mode", "passthrough",              # 每一幀都輸出，不補幀也不丟幀
           *codec_args, str(temp)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else f"ffmpeg 結束碼 {result.returncode}")


def crop(input_path, output_dir):
    """→ "done" / "skipped"；格數不對或失敗就丟出錯誤"""
    out_path = output_dir / f"{input_path.stem}_frames.mp4"
    old_jpg = output_dir / f"{input_path.stem}_frames"
    if SKIP_EXISTING and out_path.exists():
        if REMOVE_OLD_JPG and old_jpg.is_dir():    # 上次改名後、刪舊 jpg 前被中斷的話，這裡補刪
            shutil.rmtree(old_jpg)
        return "skipped"
    output_dir.mkdir(parents=True, exist_ok=True)
    temp = out_path.with_name(out_path.stem + ".tmp.mp4")
    try:
        try:
            encode(input_path, temp, GPU, NVENC_ARGS if GPU else X264_ARGS)
        except RuntimeError as exc:
            if not GPU:
                raise
            tqdm.write(f"  h264_nvenc 失敗，改用 libx264：{input_path.as_posix()} ({exc})")
            encode(input_path, temp, GPU, X264_ARGS)
        # 確認每一格都有輸出：格數不對的話，格號會跟影片時間錯位
        total, written = count_frames(input_path), count_frames(temp)
        if written != total:
            raise RuntimeError(f"影片有 {total} 格，輸出卻有 {written} 格，格號會跟影片時間對不上")
        temp.replace(out_path)                     # 寫完才改名：有 mp4 就表示這個片段做完了
    except Exception as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"{input_path}：{exc}") from exc
    if REMOVE_OLD_JPG and old_jpg.is_dir():
        shutil.rmtree(old_jpg)
    return "done"


def parse_parts(text, root):
    """「16,17,18」、「16 17 18」、「16-20」或混用 (「13, 16-18」)；「all」= root 裡所有 part。照輸入順序、去掉重複。"""
    if text.strip().lower() == "all":
        return sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda x: (len(x), x))
    parts = []
    for item in text.replace("，", ",").replace(",", " ").split():
        if "-" in item:
            a, b = (int(x) for x in item.split("-", 1))
            parts += [str(i) for i in range(a, b + 1)]
        else:
            parts.append(item)
    return list(dict.fromkeys(parts))


if __name__ == "__main__":
    parts = parse_parts(input("part (可一次多個，例如 16,17,18、16-20 或 all): "), INPUT_DIR)
    jobs = []   # (part, 影片)
    for num in parts:
        input_paths = sorted((INPUT_DIR / num).glob("*/*.mp4"), key=lambda p: (int(p.parent.name), p.stem))
        print(f"part {num}：{len(input_paths)} 支影片" + ("" if input_paths else f" ({INPUT_DIR / num} 裡沒有，跳過)"))
        jobs += [(num, p) for p in input_paths]
    count = {"done": 0, "skipped": 0}
    failed = []
    # 實際工作在 ffmpeg 子程序裡做，用執行緒就夠了
    executor = ThreadPoolExecutor(WORKERS)
    # 保留子目錄（1, 2, 3…），避免不同影片的片段檔名互相覆蓋
    futures = {executor.submit(crop, p, OUTPUT_ROOT / num / p.parent.name): p for num, p in jobs}
    try:
        bar = tqdm(as_completed(futures), total=len(futures), desc=f"part {','.join(parts)}", unit="video")
        for future in bar:
            try:
                count[future.result()] += 1
            except Exception as exc:
                failed.append(str(exc))
            bar.set_postfix(done=count["done"], skipped=count["skipped"], failed=len(failed))
    except KeyboardInterrupt:
        # Ctrl+C：還沒開始的片段取消；正在跑的 ffmpeg 也收到 Ctrl+C 停掉，它的 .tmp.mp4 會被刪掉
        executor.shutdown(wait=True, cancel_futures=True)
        print(f"\n中斷：這次完成 {count['done']} 個。重跑同樣的 part 會跳過已完成的片段，從沒做完的接著做")
        raise SystemExit(1)
    executor.shutdown()
    print(f"完成 {count['done']} 個、已經做過 (跳過) {count['skipped']} 個、失敗 {len(failed)} 個")
    for msg in failed:
        print(f"  失敗 {msg}")
