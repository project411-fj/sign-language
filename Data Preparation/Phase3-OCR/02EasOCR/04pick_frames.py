import re
import shutil

import cv2
from pathlib import Path
from tqdm import tqdm

MERGED_DIR = Path(r"Data Preparation\Phase3-OCR\OCR_output\02EasOCR_merged")   # 02EasOCR_merged/<part>/<n>/<start>_<end>_frames.txt
FRAME_DIR = Path(r"Data Preparation\Phase3-OCR\01frames_crop")                       # frames_crop/<part>/<n>/<start>_<end>_frames/*.jpg（crop_text.py 的輸出）
                                                                                     # 或 <start>_<end>_frames.mp4（crop_subtitle.py 的輸出，第 k 格 = frame_00000k.jpg）
OUTPUT_DIR = Path(r"Data Preparation\Phase3-OCR\OCR_output\03EasOCR_frame")     # 03EasOCR_frame/<part>/<n>/<start>_<end>_sXX.jpg

num = input("part: ").strip()
missing = []
srcs = sorted((MERGED_DIR / num).glob("*/*.txt"), key=lambda p: (int(p.parent.name), p.name))
for src in tqdm(srcs, desc=f"part {num}", unit="file"):
    n = src.parent.name                                             # 子目錄 1, 2, 3…
    name = src.stem.removesuffix("_frames")                      # 021794_022876_frames -> 021794_022876
    out_dir = OUTPUT_DIR / num / n
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = []                                                      # (第幾句, 取哪一格)
    for i, line in enumerate(src.read_text(encoding="utf-8").splitlines()):
        s, e = map(int, re.match(r"(\d+)-(\d+):", line).groups())
        picks.append((i, (s + e) // 2))                             # 取區間中間的 frame
    video = FRAME_DIR / num / n / f"{src.stem}.mp4"
    if video.exists():                                              # 一個片段一支 mp4：由前往後讀一次，讀到要的格就存
        cap, pos = cv2.VideoCapture(str(video)), 0
        for i, frame in sorted(picks, key=lambda x: x[1]):
            while pos < frame - 1:
                cap.grab()
                pos += 1
            ok, image = cap.read()
            pos += 1
            if not ok:
                missing.append(f"{video} 第 {frame} 格")
                continue
            cv2.imwrite(str(out_dir / f"{name}_s{i:02d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cap.release()
        continue
    for i, frame in picks:
        img = FRAME_DIR / num / n / src.stem / f"frame_{frame:06d}.jpg"
        if not img.exists():
            missing.append(img)
            continue
        shutil.copy(img, out_dir / f"{name}_s{i:02d}.jpg")

print(f"\n找不到的圖片共 {len(missing)} 張：")
for img in missing:
    print(img)