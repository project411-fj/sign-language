import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent                       # Phase3-OCR/01frames_crop/
sys.path.insert(0, str(HERE))
import crop_text as ct   # noqa: E402  編碼參數、數格數、GPU 設定沿用它的

INPUT_ROOT = HERE.parents[1] / "videos" / "part_videos"      # <part>/<n>/<start>_<end>.mp4
OUTPUT_ROOT = HERE                                           # <part>/<n>/<start>_<end>_frames.mp4
REGION_ROOT = HERE / "crop_regions"
OCR_OUT = HERE.parent / "OCR_output"
STALE_DIRS = ("01EasOCR_text", "04GeminiOCR_context")        # 有輸出就跳過的步驟
WORKERS = 3
SMALL_HEIGHT = 1000  # 原影片高度不到這麼多就放大 2 倍 (字太小 EasyOCR 認不好)；1080p 不放大


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)


def load_regions(part):
    return load_json(REGION_ROOT / f"{part}.json")


def save_regions(part, regions):
    save_json(REGION_ROOT / f"{part}.json", dict(sorted(regions.items(), key=lambda kv: (len(kv[0]), kv[0]))))


def load_done(part):
    return load_json(REGION_ROOT / f"{part}_done.json")


def list_videos(part):
    """→ {n: [片段, ...]}，依數字排序 (STT 路徑多一層範圍資料夾的也讀得到，同名的片段只取一個)"""
    root = INPUT_ROOT / part
    clips = {}
    for path in sorted([*root.glob("*/*.mp4"), *root.glob("*/*/*.mp4")], key=lambda p: len(p.parts)):
        if all(x.isdigit() for x in path.stem.split("_")):
            clips.setdefault(path.relative_to(root).parts[0], {}).setdefault(path.stem, path)
    return {n: [clips[n][s] for s in sorted(clips[n])] for n in sorted(clips, key=lambda n: (len(n), n))}


def out_file(part, n, stem):
    return OUTPUT_ROOT / part / n / f"{stem}_frames.mp4"


def plan(part):
    """→ (還沒設定區間的影片 [n], 要裁的片段 [(n, 片段, 區間)], 已經裁好的片段數)"""
    regions, done = load_regions(part), load_done(part)
    missing, todo, skipped = [], [], 0
    for n, clips in list_videos(part).items():
        if n not in regions:
            missing.append(n)
            continue
        for clip in clips:
            if done.get(f"{n}/{clip.stem}") == regions[n] and out_file(part, n, clip.stem).exists():
                skipped += 1
            else:
                todo.append((n, clip, regions[n]))
    return missing, todo, skipped


def pixels(region, w, h):
    """比例 → 原畫面的像素 (x1, y1, x2, y2)，邊界往外擴到偶數 (NV12 / yuv420p 要求)"""
    top, bottom, left, right = region
    x1, y1 = int(left * w) // 2 * 2, int(top * h) // 2 * 2
    x2, y2 = min(w // 2 * 2, (int(right * w) + 1) // 2 * 2), min(h // 2 * 2, (int(bottom * h) + 1) // 2 * 2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        raise RuntimeError(f"區間太小：{x2 - x1}x{y2 - y1}")
    return x1, y1, x2, y2


def encode(src, temp, region, gpu, codec_args):
    codec, w, h = ct.probe(src)
    x1, y1, x2, y2 = pixels(region, w, h)
    scale = 2 if h < SMALL_HEIGHT else 1
    ow, oh = (x2 - x1) * scale, (y2 - y1) * scale
    if gpu:
        decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                  "-c:v", f"{codec}_cuvid", "-crop", f"{y1}x{h - y2}x{x1}x{w - x2}"]   # 上x下x左x右 要裁掉的像素
        vf = f"scale_cuda=w={ow}:h={oh}:interp_algo=bicubic"
        if codec_args is not ct.NVENC_ARGS:
            vf += ",hwdownload,format=nv12"
    else:
        decode = []
        vf = f"crop={x2 - x1}:{y2 - y1}:{x1}:{y1}:exact=1,scale={ow}:{oh}:flags=bicubic"
    cmd = [ct.FFMPEG, "-nostdin", "-y", "-loglevel", "error", *decode, "-i", str(src), "-an",
           "-vf", vf + ",setpts=N", "-fps_mode", "passthrough", *codec_args, str(temp)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"ffmpeg 結束碼 {result.returncode}")


def crop(part, n, clip, region):
    out = out_file(part, n, clip.stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + ".tmp.mp4")
    # 顯示卡失敗 (例如區間太小) 依序改用 libx264、全部 CPU
    tries = ([(True, ct.NVENC_ARGS), (True, ct.X264_ARGS)] if ct.GPU else []) + [(False, ct.X264_ARGS)]
    total = ct.count_frames(clip)
    try:
        for k, (gpu, args) in enumerate(tries):
            try:
                encode(clip, temp, region, gpu, args)
                written = ct.count_frames(temp)
                if written != total:   # 格數不對的話，格號會跟影片時間錯位
                    raise RuntimeError(f"影片有 {total} 格，輸出卻有 {written} 格")
                break
            except RuntimeError:
                if k == len(tries) - 1:
                    raise
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)


def move_stale(part, n, stem, backup):
    """這個片段用舊區間辨識的結果移到 backup。→ 移了幾個檔案"""
    moved = 0
    for name in STALE_DIRS:
        old = OCR_OUT / name / part / n / f"{stem}_frames.txt"
        if old.exists():
            target = backup / name / part / n / old.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(old, target)
            moved += 1
    return moved


def run_part(part, backup):
    """→ 有沒有失敗的片段"""
    missing, todo, skipped = plan(part)
    print(f"part {part}：要裁 {len(todo)} 個片段，{skipped} 個已經用目前的區間裁好 (跳過)")
    if missing:
        print(f"  還沒設定區間的影片 (不裁)：{'、'.join(missing)}")
    done, failed, moved = load_done(part), [], 0
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(crop, part, n, clip, region): (n, clip, region) for n, clip, region in todo}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"crop part {part}", unit="clip"):
            n, clip, region = futures[future]
            try:
                future.result()
                moved += move_stale(part, n, clip.stem, backup)
                done[f"{n}/{clip.stem}"] = region      # 最後才記錄：中途中斷的片段下次會重裁
                save_json(REGION_ROOT / f"{part}_done.json", done)
            except Exception as exc:
                failed.append(f"{n}/{clip.stem}：{exc}")
    print(f"part {part} 完成：裁好 {len(todo) - len(failed)} 個，失敗 {len(failed)} 個")
    if moved:
        print(f"  {moved} 個舊區間的辨識結果移到 {backup}")
    for line in failed:
        print(f"  失敗 {line}")
    return bool(failed)


def main():
    parts = ct.parse_parts(input("part (可一次多個，例如 16,17,18、16-20 或 all): "), INPUT_ROOT)
    backup = OCR_OUT / "_old_region" / time.strftime("%Y%m%d_%H%M%S")
    if any([run_part(part, backup) for part in parts]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
