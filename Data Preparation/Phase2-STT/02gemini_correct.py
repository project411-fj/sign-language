"""用 Gemini 修正語音轉文字 (01voice.py / Breeze) 的繁體中文錯字，而且只能用畫面字幕裡的字來改。

輸入：context_breeze/<part>/<n>/<start>_<end>.csv   (01voice.py 的輸出，欄位 start, end, text)
文字庫：OCR_ROOT/<part>/<n>/<start>_<end>.csv       (Phase3 STT_check/gemini_pick_ocr.py 讀出的畫面字幕)
輸出：context_breeze_gemini/<part>/<n>/<start>_<end>.csv
      欄位 start, end, text, original：text 是修正後的句子，original 是原本的句子 (方便對照)；
      start、end 不變，句子數不變，所以 Phase5 STT/ 的程式可以直接讀 (把 STT_DIR 改成 context_breeze_gemini)。

把 output_gemini 當成文字庫：
    1. 每個片段的 STT 句子跟「同一個片段」的整份字幕 csv (文字庫) 一起送給 Gemini。
       Gemini 在任何一句發現錯字時，從這個片段的整份文字庫裡找正確的字詞取代 (不限同一時間的那句字幕)；
       文字庫裡找不到的就不改。
    2. 程式再檢查一次：把 Gemini 的句子跟原句逐段比對，每一段被改掉的地方，換上去的字必須
       連同前或後 CONTEXT 個字，原封不動出現在這個片段的字幕裡
       (例如「首次募集」→「首次邀集」，字幕裡要有「邀集」或「次邀」)；
       不符合的那一段還原成原本的字 (其他符合的地方照改)。只補字或只刪字的修改也還原。
    3. 沒有字幕的片段沒有文字庫，不送給 Gemini，句子原樣寫出。

一次請求送 N_PER_REQUEST 個 <n> (一支影片 = 一個 <n>，裡面所有片段的句子依時間順序排好一起送)，
Gemini 看得到整支影片的上下文。一次送太多、Gemini 失敗或漏回太多句時，會自動把這次的句子切成兩半重送。

執行後輸入 part：「13」、「13,14」或「all」(context_breeze 底下所有 part)。
已經修正過的檔案 (輸出檔已存在) 會跳過；中斷後重新執行，會從還沒做完的檔案繼續。
"""
import csv
import difflib
import json
import time
from pathlib import Path

from google import genai
from google.genai import types

# ========== 設定 ==========
API_KEY = ""          # 在這裡貼上 Gemini API key；留空就讀環境變數 GEMINI_API_KEY
                      # 注意：填了 key 之後不要 commit / push 到 GitHub (公開的 key 會被盜用)

INPUT_ROOT = Path("Data Preparation/Phase2-STT/context_breeze")            # 01voice.py 的輸出
OUTPUT_ROOT = Path("Data Preparation/Phase2-STT/context_breeze_gemini")    # 修正後的輸出
OCR_ROOT = Path("Data Preparation/Phase3-OCR/01frames_crop/STT_check/output_gemini")   # 文字庫 (gemini_pick_ocr.py 的輸出)

MODEL_NAME = "gemini-3.5-flash-lite"
N_PER_REQUEST = 2      # 一次請求送幾個 <n> (一個 <n> 大約 450 句、6,500 字)
MAX_RETRY = 3          # 單一請求失敗時最多重試幾次 (都失敗就切成兩半重送)
MAX_MISSING = 0.05     # Gemini 漏回超過這個比例的句子，就當作這次失敗，切成兩半重送
MIN_SPLIT = 20         # 句子少於這個數就不再切半 (失敗的檔案下次執行重做)
SLEEP_BETWEEN = 1.0    # 每次請求之間停幾秒
MIN_SIMILARITY = 0.5   # 修正後跟原句的相似度 (0~1) 低於這個，就當作 Gemini 改太多，保留原句
CONTEXT = 1            # 檢查換上去的字時，連同前後幾個字一起要在字幕裡找得到 (0 = 只看換上去的字)

TOPIC = ""   # 影片的主題，寫了可以幫 Gemini 判斷 (可以留空)

PROMPT = """你會收到語音辨識 (STT) 的逐句結果{topic}。
句子依片段分組，同一支影片的片段依時間順序排列，每句有編號，順序就是說話的順序。
每句前面的 [開始~結束] 是這句在片段裡的時間 (秒)。
每個片段都附了「字幕文字庫」：這個片段電視畫面上的全部字幕 (用 OCR 讀出來的)。

任務：找出 STT 句子裡同音或近音的錯字，並且「只能用這個片段的字幕文字庫裡的字詞」來取代。
- 文字庫是整個片段的字幕，不用一句對一句、也不用管時間：這個片段任何一句 STT 的錯字，
  都可以到這個片段文字庫的任何一行裡找正確的字
- 錯字的正確寫法必須原封不動出現在同一個片段的字幕文字庫裡，才可以改；
  文字庫裡找不到正確寫法的錯字，保持原樣，不要憑自己的判斷改
- 只取代錯字：換上去的字數跟原本的字數差不多；不要改寫句子、不要換成同義詞、不要補字或刪字、不要加標點
- 不要把字幕裡有、STT 句子裡沒有的內容加進去；字幕可能是摘要、日期字卡，對不上的地方不要改
- 數字、英文保持原樣；不確定的地方保持原樣
- 回傳的只有 STT 句子 (修正後)，不要回傳字幕
- 回傳格式：STT 句子不要合併或拆開，每個編號都要回傳一次 (沒改的句子也要原樣回傳)

回傳 JSON 陣列，每句一個物件：{{"index": 編號, "text": 修正後的句子}}"""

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

SUBTITLES = {}   # 片段名稱 (part/n/start_end) → [(開始秒, 結束秒, 字幕), ...]
LEXICON = {}     # 片段名稱 → 這個片段所有字幕接起來 (去掉空白)，用來檢查換上去的字


# ---------------------------------------------------------------- Gemini
def ask_gemini(items):
    """items = [(片段名稱, 開始秒, 結束秒, 句子), ...] (依順序) → ({編號(從 1 開始): 修正後的句子}, usage)。"""
    lines, current = [], None
    for i, (clip, start, end, text) in enumerate(items, start=1):
        if clip != current:                       # 換片段：加標題和這個片段的字幕文字庫
            lines.append(f"【片段 {clip}】")
            lines.append("字幕文字庫：")
            lines += [f"  {t}" for _, _, t in SUBTITLES[clip]]   # 整個片段的字幕，不附時間 (整份都能找字)
            lines.append("STT 句子：")
            current = clip
        lines.append(f"{i}. [{start:.1f}~{end:.1f}] {text}")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[PROMPT.format(topic=f"，內容是{TOPIC.strip()}" if TOPIC.strip() else ""), "\n".join(lines)],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0,
        ),
    )
    results = {int(item["index"]): " ".join(item["text"].split()) for item in json.loads(response.text)}
    return results, response.usage_metadata


def correct(items, stats, label):
    """修正 items，回傳跟 items 一一對應的 list：修正後的句子、None (Gemini 漏回這句) 或 False (請求失敗)。
    失敗或漏回太多時切成兩半各自重送。"""
    results = None
    for attempt in range(1, MAX_RETRY + 1):
        try:
            results, usage = ask_gemini(items)
            stats["requests"] += 1
            stats["in"] += usage.prompt_token_count or 0
            stats["out"] += usage.candidates_token_count or 0
            missing = sum(1 for i in range(1, len(items) + 1) if not results.get(i))
            if missing > MAX_MISSING * len(items) and len(items) >= MIN_SPLIT:
                print(f"\n  {label}：{len(items)} 句漏回 {missing} 句，切成兩半重送")
                results = None
            break
        except Exception as e:
            print(f"\n  {label}：{len(items)} 句，第 {attempt} 次失敗：{e}")
            time.sleep(2 ** attempt)
    time.sleep(SLEEP_BETWEEN)
    if results is not None:
        return [results.get(i) for i in range(1, len(items) + 1)]
    if len(items) < MIN_SPLIT:
        return [False] * len(items)
    half = len(items) // 2
    return correct(items[:half], stats, label) + correct(items[half:], stats, label)


def in_lexicon(new, j1, j2, lexicon):
    """new[j1:j2] 換上去的字，連同前一個或後一個字 (CONTEXT 個) 一起出現在文字庫裡才算數，
    避免單一個字剛好在字幕別處出現就被採用 (例如「焰」要以「焰火」或「日焰」出現)。"""
    part = new[j1:j2].replace(" ", "")
    if not part:
        return False
    left = new[max(0, j1 - CONTEXT):j1].replace(" ", "")
    right = new[j2:j2 + CONTEXT].replace(" ", "")
    if not left and not right:                    # 整句都換掉了：整段要在文字庫裡
        return part in lexicon
    return (left + part in lexicon if left else False) or (part + right in lexicon if right else False)


def restrict(original, new, lexicon):
    """只留下「用文字庫裡的字取代」的修改，其他修改還原成原句的字。
    回傳 (結果句子, 採用的修改 [(原字, 新字)], 還原的修改 [(原字, 新字)])。"""
    out, kept, reverted = [], [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, original, new, autojunk=False).get_opcodes():
        old_part, new_part = original[i1:i2], new[j1:j2]
        if tag == "equal":
            out.append(old_part)
        elif tag == "replace" and in_lexicon(new, j1, j2, lexicon):
            out.append(new_part)                  # 取代，而且換上去的字在字幕裡：採用
            kept.append((old_part, new_part))
        else:
            out.append(old_part)                  # 字幕裡沒有、或只是補字 / 刪字：還原
            reverted.append((old_part, new_part))
    return "".join(out), kept, reverted


# ---------------------------------------------------------------- 檔案
def load_subtitles(part, n, stem):
    """讀這個片段的畫面字幕 (沒有就是空的)，存到 SUBTITLES / LEXICON。回傳字幕句數。"""
    clip = f"{part}/{n}/{stem}"
    path = OCR_ROOT / part / n / f"{stem}.csv"
    subs = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            subs = [(float(r["start"]), float(r["end"]), r["text"].strip())
                    for r in csv.DictReader(f) if (r.get("text") or "").strip()]
    SUBTITLES[clip] = subs
    LEXICON[clip] = "\n".join(t.replace(" ", "") for _, _, t in subs)
    return len(subs)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{"start": r["start"], "end": r["end"], "text": (r.get("text") or "").strip()} for r in csv.DictReader(f)]


def write_rows(path, rows):
    """先寫暫存檔再改名，中斷不會留下只寫一半的檔案。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.csv")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text", "original"])
        for r in rows:
            writer.writerow([r["start"], r["end"], r["text"], r["original"]])
    temp.replace(path)


def similarity(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def parse_parts(answer, root):
    """「3」→ ["3"]；「1,2,5」→ ["1", "2", "5"]；「all」→ root 底下所有 part (依數字排序)。"""
    answer = answer.strip()
    if answer.lower() == "all":
        return sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda x: (len(x), x))
    return [p.strip() for p in answer.split(",") if p.strip()]


def run_part(part, stats):
    in_dir, out_dir = INPUT_ROOT / part, OUTPUT_ROOT / part
    files = sorted((p for p in in_dir.glob("*/*.csv") if not p.stem.endswith(".tmp")),
                   key=lambda p: (int(p.parent.name), [int(x) for x in p.stem.split("_") if x.isdigit()]))
    todo = [p for p in files if not (out_dir / p.relative_to(in_dir)).exists()]
    groups = {}                                   # <n> → 還沒修正的檔案 (依時間順序)
    for p in todo:
        groups.setdefault(p.parent.name, []).append(p)
    ns = sorted(groups, key=int)
    print(f"\n===== part {part}：共 {len(files)} 個檔案，{len(files) - len(todo)} 個已經修正過 (跳過)，"
          f"這次處理 {len(todo)} 個 ({len(ns)} 個 <n>，每次送 {N_PER_REQUEST} 個) =====")

    for k in range(0, len(ns), N_PER_REQUEST):
        chunk = ns[k:k + N_PER_REQUEST]
        label = f"part {part} <n> {'、'.join(chunk)}"
        # 這次要送的句子 (依 <n>、片段、句子順序)；沒有字幕的片段沒有文字庫，不送
        tables, items, where = {}, [], []         # where[j] = (檔案, 第幾列, 片段名稱)
        with_ocr = 0
        for n in chunk:
            for src in groups[n]:
                clip = f"{part}/{n}/{src.stem}"
                has_ocr = load_subtitles(part, n, src.stem) > 0
                with_ocr += has_ocr
                rows = read_rows(src)
                for r in rows:
                    r["original"] = r["text"]
                tables[src] = rows
                if not has_ocr:
                    continue
                for i, r in enumerate(rows):
                    if r["text"]:
                        items.append((clip, float(r["start"]), float(r["end"]), r["text"]))
                        where.append((src, i, clip))
        print(f"[{min(k + N_PER_REQUEST, len(ns))}/{len(ns)}] {label}：{len(tables)} 個檔案 "
              f"({with_ocr} 個有字幕文字庫)、送出 {len(items)} 句", flush=True)
        stats["with_ocr"] += with_ocr
        stats["no_ocr"] += len(tables) - with_ocr

        news = correct(items, stats, label) if items else []
        failed_files = set()
        for (src, i, clip), new in zip(where, news):
            rows = tables[src]
            name = f"{part}/{src.parent.name}/{src.name}"
            if new is False:
                failed_files.add(src)                 # 請求失敗：這個檔案不寫出，下次重做
            elif not new:
                stats["missing"] += 1                 # Gemini 漏回這句：保留原句
            elif similarity(new, rows[i]["original"]) < MIN_SIMILARITY:
                stats["rejected"].append((name, rows[i]["original"], new))
            else:
                text, kept, reverted = restrict(rows[i]["original"], new, LEXICON[clip])
                rows[i]["text"] = text
                stats["changed"] += text != rows[i]["original"]
                stats["kept"] += len(kept)
                stats["reverted"] += [(name, old, nw) for old, nw in reverted]
        stats["sentences"] += len(items)
        for src, rows in tables.items():
            if src in failed_files:
                stats["failed"].append(f"{part}/{src.parent.name}/{src.name}")
            else:
                write_rows(out_dir / src.relative_to(in_dir), rows)


def main():
    parts = parse_parts(input("part (例如 13、13,14 或 all): "), INPUT_ROOT)
    if not parts:
        print("沒有輸入 part")
        return
    if not OCR_ROOT.is_dir():
        print(f"找不到字幕文字庫 {OCR_ROOT}，請先跑 Phase3 STT_check/subtitle_ocr.py 和 gemini_pick_ocr.py")
        return
    stats = {"requests": 0, "missing": 0, "with_ocr": 0, "no_ocr": 0, "in": 0, "out": 0, "sentences": 0,
             "changed": 0, "kept": 0, "reverted": [], "rejected": [], "failed": []}
    for part in parts:
        if not (INPUT_ROOT / part).is_dir():
            print(f"part {part}：找不到 {INPUT_ROOT / part}，跳過")
            continue
        run_part(part, stats)

    print("\n--- 結果 ---")
    print(f"{stats['with_ocr']} 個片段有字幕文字庫；{stats['no_ocr']} 個片段沒有 (句子原樣寫出)")
    print(f"送出 {stats['sentences']} 句 (請求 {stats['requests']} 次)，修改了 {stats['changed']} 句 "
          f"(採用 {stats['kept']} 處修改)")
    if stats["missing"]:
        print(f"Gemini 漏回 {stats['missing']} 句 (保留原句)")
    print(f"輸入 Token: {stats['in']}，輸出 Token: {stats['out']}，總消耗 Token: {stats['in'] + stats['out']}")
    if stats["reverted"]:
        print(f"\n有 {len(stats['reverted'])} 處修改用的字不在字幕文字庫裡，已還原：")
        for name, old, new in stats["reverted"][:20]:
            print(f"  {name}：「{old}」→「{new}」")
        if len(stats["reverted"]) > 20:
            print(f"  ...還有 {len(stats['reverted']) - 20} 處")
    if stats["rejected"]:
        print(f"\n有 {len(stats['rejected'])} 句 Gemini 改太多 (相似度 < {MIN_SIMILARITY})，保留原句：")
        for name, old, new in stats["rejected"][:20]:
            print(f"  {name}：{old} → {new}")
        if len(stats["rejected"]) > 20:
            print(f"  ...還有 {len(stats['rejected']) - 20} 句")
    if stats["failed"]:
        print(f"\n有 {len(stats['failed'])} 個檔案沒有全部修正成功 (沒有寫出)，重新執行程式即可只重跑這些：")
        for name in stats["failed"]:
            print(f"  {name}")


if __name__ == "__main__":
    main()
