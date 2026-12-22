import json
from pathlib import Path

import locate
import video

BACKEND = Path(__file__).resolve().parent
HISTORY_FILE = BACKEND / "history.json"
VIDEO_DIR = BACKEND / "videos"


def center_square(meta):
    width, height = meta["width"], meta["height"]
    size = min(width, height)
    return [(width - size) // 2, (height - size) // 2, size]


def main():
    items = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    changed = 0
    for item in items:
        result, sentences = item["result"], item["result"].get("sentences") or []
        if not sentences or all("roi" in s for s in sentences):
            continue
        path = VIDEO_DIR / (item.get("video") or "")
        meta = video.info(path) if item.get("video") and path.exists() else None
        if meta is None:
            print(f"{item['name']}：沒有影片，跳過")
            continue
        result["width"], result["height"] = meta["width"], meta["height"]
        fps, last = meta["fps"], max(0, meta["frames"] - 1)

        if result.get("mode") == "clip":
            whole = center_square(meta)
        else:
            roi = locate.analyze(path, meta, 0, last)
            whole = [int(v) for v in roi] if roi else None
        found = 0
        for s in sentences:
            roi = whole
            if roi is None:          # 整支影片找不到 (例如有很多非節目的畫面) → 這一句自己找
                r = locate.analyze(path, meta, int(s["start"] * fps), min(last, int(s["end"] * fps)))
                roi = [int(v) for v in r] if r else None
            if roi:
                s["roi"] = roi
                found += 1
        changed += 1
        print(f"{item['name']}：{found}/{len(sentences)} 句找到手語員")

    if changed:
        HISTORY_FILE.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"完成，更新了 {changed} 筆紀錄")


if __name__ == "__main__":
    main()
