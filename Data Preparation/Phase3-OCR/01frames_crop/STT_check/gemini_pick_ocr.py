"""把 subtitle_ocr.py 截下來的字幕圖送給 Gemini 重新 OCR (比 EasyOCR 準，特別是人名、地名)。

輸入：output/pick_frames/<part>/<n>/<start>_<end>_sXX.jpg   字幕截圖 (subtitle_ocr.py 的輸出)
      output/<part>/<n>/<start>_<end>.csv                  字幕 csv (EasyOCR 的文字和時間；第 XX 列對應 _sXX.jpg)
輸出：output_gemini/<part>/<n>/<start>_<end>.csv
      欄位 start, end, text, easyocr：text 是 Gemini 讀出的字幕，easyocr 是原本 EasyOCR 的結果 (方便對照)；
      start、end、句子數都跟 subtitle_ocr.py 的 csv 一樣。
      Phase2 02gemini_correct.py 要用這份字幕修正 STT 的話，把它的 OCR_ROOT 改成這個 output_gemini 資料夾。
      output_gemini/sheets/<part>/<n>.jpg：送給 Gemini 的拼接圖 (SAVE_SHEETS = True 時存，方便檢查)

送法：每個 <n> 的所有字幕截圖由上到下 (排成 COLUMNS 欄) 拼成「一張圖」，每張截圖左邊印上編號；
一次請求送 N_PER_REQUEST 個 <n> (= N_PER_REQUEST 張圖)，Gemini 依編號回傳每張截圖的文字。
一次送太多、Gemini 失敗或漏回太多時，會自動把這次的截圖切成兩半 (重新拼圖) 重送。

執行後輸入 part：「13」、「13,14」或「all」。已經有輸出的檔案會跳過；中斷後重新執行會從還沒做完的繼續。
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from google import genai
from google.genai import types

# ========== 設定 ==========
API_KEY = ""          # 在這裡貼上 Gemini API key；留空就讀環境變數 GEMINI_API_KEY
                      # 注意：填了 key 之後不要 commit / push 到 GitHub (公開的 key 會被盜用)

BASE = Path(__file__).resolve().parent
PICK_ROOT = BASE / "output" / "pick_frames"     # 字幕截圖
SUB_ROOT = BASE / "output"                      # subtitle_ocr.py 的字幕 csv
OUTPUT_ROOT = BASE / "output_gemini"            # Gemini 讀出的字幕
SAVE_SHEETS = True                              # True：把送出的拼接圖存到 output_gemini/sheets/ 方便檢查

MODEL_NAME = "gemini-3.5-flash-lite"
N_PER_REQUEST = 2      # 一次請求送幾個 <n> (一個 <n> = 一張拼接圖)
COLUMNS = 2            # 拼接圖排成幾欄 (截圖很多時圖會很長，排兩欄比較不會被 Gemini 縮得太小)
LABEL_W = 80           # 編號欄的寬度 (像素)
ROW_GAP = 6            # 截圖之間的間隔 (像素)
MEDIA_RESOLUTION = "MEDIA_RESOLUTION_HIGH"   # 圖片解析度 (字小時用 HIGH)；模型不支援時改成 None
MAX_RETRY = 3          # 單一請求失敗時最多重試幾次 (都失敗就切成兩半重送)
MAX_MISSING = 0.05     # Gemini 漏回超過這個比例的截圖，就當作這次失敗，切成兩半重送
MIN_SPLIT = 10         # 截圖少於這個數就不再切半 (失敗的檔案下次執行重做)
SLEEP_BETWEEN = 1.0    # 每次請求之間停幾秒

PROMPT = """你會收到幾張圖片，每張圖片是電視新聞的字幕截圖拼成的，每張截圖左邊有一個白底黑字的編號。
請逐字讀出每個編號那張截圖裡的字幕文字 (繁體中文，包含中文、英文、數字與標點)。
規則：
- 只讀編號右邊那一張截圖，不要讀到上下相鄰的截圖
- 不要翻譯、不要改寫、不要補字、不要加任何說明
- 截圖有兩行字時，由上到下接起來，中間空一格
- 截圖裡沒有文字或完全看不清楚時，text 填 NOWORD
- 每個編號都必須回傳一次，不可遺漏
回傳 JSON 陣列，每張截圖一個物件：{"index": 編號, "text": 文字}"""

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {"index": {"type": "INTEGER"}, "text": {"type": "STRING"}},
        "required": ["index", "text"],
        "propertyOrdering": ["index", "text"],
    },
}

client = genai.Client(api_key=API_KEY or None)   # API_KEY 留空 → 讀環境變數 GEMINI_API_KEY


# ---------------------------------------------------------------- 拼圖
def make_sheet(paths, first_index):
    """把截圖拼成一張圖 (排成 COLUMNS 欄、由上到下)，每張左邊印編號 first_index, first_index+1, ...。"""
    crops = [cv2.imread(str(p)) for p in paths]
    cell_w = LABEL_W + max(c.shape[1] for c in crops)
    per_col = -(-len(crops) // COLUMNS)                  # 每欄幾張 (無條件進位)
    columns = []
    for c0 in range(0, len(crops), per_col):
        rows = []
        for k, crop in enumerate(crops[c0:c0 + per_col]):
            h, w = crop.shape[:2]
            row = np.full((h + ROW_GAP, cell_w, 3), 60, np.uint8)     # 深灰底，截圖之間有間隔
            row[:h, :LABEL_W] = 255                                    # 白底編號欄
            text = str(first_index + c0 + k)
            scale = min(1.0, h / 40)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.putText(row, text, ((LABEL_W - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2)
            row[:h, LABEL_W:LABEL_W + w] = crop
            rows.append(row)
        columns.append(np.vstack(rows))
    height = max(c.shape[0] for c in columns)
    columns = [np.vstack([c, np.full((height - c.shape[0], cell_w, 3), 60, np.uint8)]) for c in columns]
    gap = np.full((height, 20, 3), 255, np.uint8)        # 欄與欄之間的白色分隔
    out = columns[0]
    for c in columns[1:]:
        out = np.hstack([out, gap, c])
    return out


# ---------------------------------------------------------------- Gemini
def ask_gemini(items):
    """items = [{"n", "path", ...}, ...] (依順序) → ({編號(從 1 開始): 文字}, usage, [(n, 拼接圖), ...])。
    同一個 <n> 的截圖拼成一張圖。"""
    contents, sheets = [PROMPT], []
    start = 0
    while start < len(items):
        n = items[start]["n"]
        end = start
        while end < len(items) and items[end]["n"] == n:
            end += 1
        sheet = make_sheet([it["path"] for it in items[start:end]], start + 1)
        sheets.append((n, sheet))
        contents.append(f"【圖片：<n> {n}，編號 {start + 1}~{end}】")
        contents.append(types.Part.from_bytes(data=cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(),
                                              mime_type="image/jpeg"))
        start = end
    config = dict(response_mime_type="application/json", response_schema=RESPONSE_SCHEMA, temperature=0)
    if MEDIA_RESOLUTION:
        config["media_resolution"] = MEDIA_RESOLUTION
    response = client.models.generate_content(model=MODEL_NAME, contents=contents,
                                              config=types.GenerateContentConfig(**config))
    results = {int(item["index"]): " ".join(item["text"].split()) for item in json.loads(response.text)}
    return results, response.usage_metadata, sheets


def recognize(items, stats, label, part):
    """回傳跟 items 一一對應的 list：文字、None (Gemini 漏回) 或 False (請求失敗)。失敗或漏回太多時切成兩半重送。"""
    results = None
    for attempt in range(1, MAX_RETRY + 1):
        try:
            results, usage, sheets = ask_gemini(items)
            stats["requests"] += 1
            stats["in"] += usage.prompt_token_count or 0
            stats["out"] += usage.candidates_token_count or 0
            missing = sum(1 for i in range(1, len(items) + 1) if not results.get(i))
            if missing > MAX_MISSING * len(items) and len(items) >= MIN_SPLIT:
                print(f"\n  {label}：{len(items)} 張漏回 {missing} 張，切成兩半重送")
                results = None
            elif SAVE_SHEETS:
                for n, sheet in sheets:
                    path = OUTPUT_ROOT / "sheets" / part / f"{n}.jpg"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            break
        except Exception as e:
            print(f"\n  {label}：{len(items)} 張，第 {attempt} 次失敗：{e}")
            time.sleep(2 ** attempt)
    time.sleep(SLEEP_BETWEEN)
    if results is not None:
        return [results.get(i) for i in range(1, len(items) + 1)]
    if len(items) < MIN_SPLIT:
        return [False] * len(items)
    half = len(items) // 2
    return recognize(items[:half], stats, label, part) + recognize(items[half:], stats, label, part)


# ---------------------------------------------------------------- 檔案
def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{"start": r["start"], "end": r["end"], "easyocr": (r.get("text") or "").strip()} for r in csv.DictReader(f)]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.csv")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text", "easyocr"])
        for r in rows:
            writer.writerow([r["start"], r["end"], r["text"], r["easyocr"]])
    temp.replace(path)


def parse_parts(answer, root):
    answer = answer.strip()
    if answer.lower() == "all":
        return sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda x: (len(x), x))
    return [p.strip() for p in answer.split(",") if p.strip()]


def clip_key(p):
    return [int(x) for x in p.stem.split("_") if x.isdigit()]


def run_part(part, stats):
    ns = sorted((d.name for d in (SUB_ROOT / part).iterdir() if d.is_dir() and d.name.isdigit()), key=int) \
        if (SUB_ROOT / part).is_dir() else []
    todo = {}                                          # <n> → [字幕 csv, ...] (還沒做的)
    total = 0
    for n in ns:
        files = sorted((p for p in (SUB_ROOT / part / n).glob("*.csv")
                        if not p.stem.endswith(("_title", ".tmp"))), key=clip_key)
        total += len(files)
        left = [p for p in files if not (OUTPUT_ROOT / part / n / p.name).exists()]
        if left:
            todo[n] = left
    print(f"\n===== part {part}：共 {total} 個字幕檔，這次處理 {sum(len(v) for v in todo.values())} 個 "
          f"({len(todo)} 個 <n>，每次送 {N_PER_REQUEST} 個) =====")

    order = sorted(todo, key=int)
    for k in range(0, len(order), N_PER_REQUEST):
        chunk = order[k:k + N_PER_REQUEST]
        label = f"part {part} <n> {'、'.join(chunk)}"
        tables, items, no_image = {}, [], set()
        for n in chunk:
            for src in todo[n]:
                rows = read_rows(src)
                for r in rows:
                    r["text"] = r["easyocr"]
                tables[src] = rows
                for j in range(len(rows)):
                    img = PICK_ROOT / part / n / f"{src.stem}_s{j:02d}.jpg"
                    if img.exists():
                        items.append({"n": n, "path": img, "src": src, "row": j})
                    else:
                        no_image.add(src)
        for src in no_image:
            print(f"  注意：{part}/{src.parent.name}/{src.name} 有字幕沒有截圖，請重跑 subtitle_ocr.py (這個檔案先跳過)")
        items = [it for it in items if it["src"] not in no_image]
        print(f"[{min(k + N_PER_REQUEST, len(order))}/{len(order)}] {label}：{len(tables) - len(no_image)} 個檔案、{len(items)} 張截圖",
              flush=True)

        texts = recognize(items, stats, label, part) if items else []
        failed = set(no_image)
        for it, text in zip(items, texts):
            row = tables[it["src"]][it["row"]]
            if text is False:
                failed.add(it["src"])                  # 請求失敗：這個檔案不寫出，下次重做
            elif not text:
                stats["missing"] += 1                  # Gemini 漏回：保留 EasyOCR 的結果
            else:
                row["text"] = "" if text == "NOWORD" else text
                stats["changed"] += row["text"] != row["easyocr"]
        stats["images"] += len(items)
        for src, rows in tables.items():
            if src in failed:
                if src not in no_image:
                    stats["failed"].append(f"{part}/{src.parent.name}/{src.name}")
            else:
                write_rows(OUTPUT_ROOT / part / src.parent.name / src.name, rows)


def main():
    parts = parse_parts(input("part (例如 13、13,14 或 all): "), PICK_ROOT)
    if not parts:
        print("沒有輸入 part")
        return
    stats = {"requests": 0, "images": 0, "changed": 0, "missing": 0, "in": 0, "out": 0, "failed": []}
    for part in parts:
        if not (PICK_ROOT / part).is_dir():
            print(f"part {part}：找不到 {PICK_ROOT / part}，請先跑 subtitle_ocr.py，跳過")
            continue
        run_part(part, stats)

    print("\n--- 結果 ---")
    print(f"送出 {stats['images']} 張截圖 (請求 {stats['requests']} 次)，跟 EasyOCR 不同的有 {stats['changed']} 張")
    if stats["missing"]:
        print(f"Gemini 漏回 {stats['missing']} 張 (保留 EasyOCR 的結果)")
    print(f"輸入 Token: {stats['in']}，輸出 Token: {stats['out']}，總消耗 Token: {stats['in'] + stats['out']}")
    if stats["failed"]:
        print(f"\n有 {len(stats['failed'])} 個檔案沒有成功 (沒有寫出)，重新執行程式即可只重跑這些：")
        for name in stats["failed"]:
            print(f"  {name}")


if __name__ == "__main__":
    main()
