import argparse
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1]                     # Data Preparation/
VIDEO_DIR = DATA_DIR / "videos" / "keypoint_videos"
KEYPOINT_DIR = DATA_DIR / "Phase4-Keypoint" / "Keypoint_output"
PAUSE_OUT = DATA_DIR / "Phase5-Pause" / "output"
TRAIN_DATA = DATA_DIR.parent / "Data"                              # 訓練資料 (03segments、03labels)

VIDEO_SUFFIX = "_upper_body"
# keypoint_videos 裡沒有該 <part> 資料夾時 (例如影片還沒產生) 是否跳過。
# 設成 False 會把該 part 的輸出全部刪掉。
SKIP_MISSING_PART = True
REMOVE_EMPTY_DIRS = True    # 刪除後移除變空的資料夾

SEG_RE = re.compile(r"^(?P<clip>.+)_s\d+$")   # 000600_001507_s03 -> 000600_001507


def seg_clip(path):
    m = SEG_RE.match(path.stem)
    return m["clip"] if m else path.stem


# (顯示名稱, 根目錄, glob, 檔案 -> clip 名稱)
TARGETS = [
    ("01hand", KEYPOINT_DIR / "01hand", "*/*.npy", lambda p: p.stem),
    ("01pose", KEYPOINT_DIR / "01pose", "*/*.npy", lambda p: p.stem),
    ("01face", KEYPOINT_DIR / "01face", "*/*.npy", lambda p: p.stem),
    ("02combined", KEYPOINT_DIR / "02combined", "*/*.npy", lambda p: p.stem),
    ("02pause", PAUSE_OUT / "02pause", "*/*_frames.txt", lambda p: p.stem.removesuffix("_frames")),
    ("02check_plots", PAUSE_OUT / "02check_plots", "*/*.png", lambda p: p.stem),
    ("03segments", TRAIN_DATA / "03segments", "*/*.npy", seg_clip),
    ("03labels", TRAIN_DATA / "03labels", "*/*.txt", lambda p: p.stem),
]


def collect_videos(part):
    """回傳該 part 內的 {(video, clip)}。"""
    return {(mp4.parent.name, mp4.stem.removesuffix(VIDEO_SUFFIX)) for mp4 in (VIDEO_DIR / part).glob("*/*.mp4")}


def remove_empty_dirs(root):
    if not root.is_dir():
        return
    for d in list(root.iterdir()) + [root]:
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()


def filter_part(part, delete):
    """回傳 {顯示名稱: 刪除的檔案數}。"""
    if not (VIDEO_DIR / part).is_dir() and SKIP_MISSING_PART:
        print(f"[跳過] part {part}: keypoint_videos 沒有這個資料夾 (SKIP_MISSING_PART = True)")
        return {}

    keys = collect_videos(part)
    print(f"part {part}: 影片 {len(keys)} 支")
    counts = {}
    for name, root, pattern, clip_of in TARGETS:
        part_dir = root / part
        if not part_dir.is_dir():
            continue
        files = list(part_dir.glob(pattern))
        to_delete = [f for f in files if (f.parent.name, clip_of(f)) not in keys]
        counts[name] = len(to_delete)
        print(f"    {name:<14} {len(files):>6} 個，要刪 {len(to_delete)} 個")
        for p in to_delete[:5]:
            print(f"        {p.relative_to(root)}")
        if len(to_delete) > 5:
            print(f"        ... 還有 {len(to_delete) - 5} 個")

        if delete:
            for p in to_delete:
                p.unlink()
            if REMOVE_EMPTY_DIRS:
                remove_empty_dirs(part_dir)
    return counts


def main():
    ap = argparse.ArgumentParser(description="依 keypoint_videos 刪掉 Phase4 / Phase5 裡多出來的輸出")
    ap.add_argument("parts", nargs="*", help="要處理的 part，例如 14 15 13-1")
    ap.add_argument("--delete", action="store_true", help="真的刪除 (預設只列出)")
    args = ap.parse_args()

    parts = args.parts or input("輸入要處理的 part (以空白或逗號分隔): ").replace(",", " ").split()
    if not parts:
        print("沒有輸入 part，結束")
        return

    total = {}
    for p in parts:
        for name, n in filter_part(p, args.delete).items():
            total[name] = total.get(name, 0) + n
    summary = "、".join(f"{name} {n}" for name, n in total.items() if n) or "沒有"
    if args.delete:
        print(f"已刪除：{summary}")
    else:
        print(f"會刪除：{summary}；目前只列出，加上 --delete 才會真的刪除")


if __name__ == "__main__":
    main()
