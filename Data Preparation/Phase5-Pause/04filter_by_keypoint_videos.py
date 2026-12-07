"""
最終篩選：影片沒有出現在 keypoint_videos 中，就刪掉 03segments 裡對應的 .npy。

對應方式 (只在指定的 part 內比對)
    keypoint_videos/<part>/<video>/<clip>_upper_body.mp4
    03segments/<part>/<video>/<clip>_sNN.npy
    -> 用 (<video>, <clip>) 比對；不存在的 clip，其所有 _sNN.npy 都會被刪除。

用法
    python 04filter_by_keypoint_videos.py 14 15 16      # 指定 part
    python 04filter_by_keypoint_videos.py 14 --delete   # 真的刪除 (預設只列出)
    python 04filter_by_keypoint_videos.py               # 沒給 part 時會詢問
"""
import argparse
import re
from pathlib import Path

# ================================================================ 路徑設定
DATA_DIR = Path(__file__).resolve().parents[1]                     # Data Preparation/
VIDEO_DIR = DATA_DIR / "videos" / "keypoint_videos"
SEG_DIR = DATA_DIR / "Phase5-Pause" / "output" / "03segments"

# ================================================================ 參數設定
VIDEO_SUFFIX = "_upper_body"
# keypoint_videos 裡沒有該 <part> 資料夾時 (例如影片還沒產生) 是否跳過。
# 設成 False 會把該 part 的 .npy 全部刪掉。
SKIP_MISSING_PART = True
REMOVE_EMPTY_DIRS = True    # 刪除後移除變空的資料夾

SEG_RE = re.compile(r"^(?P<clip>.+)_s\d+$")   # 000600_001507_s03 -> 000600_001507


def collect_videos(part):
    """回傳該 part 內的 {(video, clip)}。"""
    keys = set()
    for mp4 in (VIDEO_DIR / part).glob("*/*.mp4"):
        clip = mp4.stem
        if clip.endswith(VIDEO_SUFFIX):
            clip = clip[: -len(VIDEO_SUFFIX)]
        keys.add((mp4.parent.name, clip))
    return keys


def filter_part(part, delete):
    seg_part = SEG_DIR / part
    if not seg_part.is_dir():
        print(f"[跳過] part {part}: 03segments 沒有這個資料夾")
        return 0
    if not (VIDEO_DIR / part).is_dir() and SKIP_MISSING_PART:
        print(f"[跳過] part {part}: keypoint_videos 沒有這個資料夾 (SKIP_MISSING_PART = True)")
        return 0

    keys = collect_videos(part)
    npys = list(seg_part.glob("*/*.npy"))
    to_delete = []
    for npy in npys:
        m = SEG_RE.match(npy.stem)
        clip = m["clip"] if m else npy.stem
        if (npy.parent.name, clip) not in keys:
            to_delete.append(npy)

    print(f"part {part}: 影片 {len(keys)} 支，.npy {len(npys)} 個，要刪除 {len(to_delete)} 個")
    for p in to_delete[:20]:
        print("   ", p.relative_to(SEG_DIR))
    if len(to_delete) > 20:
        print(f"    ... 還有 {len(to_delete) - 20} 個")

    if delete:
        for p in to_delete:
            p.unlink()
        if REMOVE_EMPTY_DIRS:
            for d in list(seg_part.iterdir()) + [seg_part]:
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
    return len(to_delete)


def main():
    ap = argparse.ArgumentParser(description="依 keypoint_videos 篩選 03segments 的 .npy")
    ap.add_argument("parts", nargs="*", help="要處理的 part，例如 14 15 13-1")
    ap.add_argument("--delete", action="store_true", help="真的刪除 (預設只列出)")
    args = ap.parse_args()

    parts = args.parts or input("輸入要處理的 part (以空白或逗號分隔): ").replace(",", " ").split()
    if not parts:
        print("沒有輸入 part，結束")
        return

    total = sum(filter_part(p, args.delete) for p in parts)
    if args.delete:
        print(f"已刪除 {total} 個 .npy")
    else:
        print(f"共 {total} 個 .npy 會被刪除；目前只列出，加上 --delete 才會真的刪除")


if __name__ == "__main__":
    main()
