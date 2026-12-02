"""造句：把每一句辨識出的關鍵詞送給 Gemini，每一句造出 N_OPTIONS 種完整的句子。

每一句送兩種詞：
    確定的詞   模型有把握的詞 (分數超過門檻)，每種句子都要用到
    不確定的詞 「其他可能」的詞 (分數沒超過門檻)，可以用也可以不用；三種句子各自挑不同的詞，呈現不同的可能意思
整支影片的句子一次送出 (依時間順序，只呼叫一次 API)。
時間上緊接著的句子 (前一句結束、下一句馬上開始) 分成同一個段落，Gemini 對每個段落從頭到尾寫出
N_OPTIONS 個版本，再拆回每一句：每一句的第 j 種句子 = 段落第 j 個版本裡的那一句，
所以「第 j 種」從頭讀到尾是這一段話的一個完整、連貫的版本。
API key：讀環境變數 GEMINI_API_KEY (跟 Data Preparation/Phase2-STT/02gemini_correct.py 相同)。
Gemini 失敗時不影響翻譯結果，只是沒有完整句子，錯誤訊息會顯示在前端。
"""
import json
import time

from google import genai
from google.genai import types

# ========== 設定 ==========
MODEL_NAME = "gemini-3.5-flash-lite"   # 跟 02gemini_correct.py 相同
MAX_RETRY = 3          # 請求失敗、或有句子漏掉確定的詞時，最多送幾次 (平常只送 1 次)
TEMPERATURE = 0.7      # 三種句子要有變化，比只造一句時高一點

N_OPTIONS = 3         # 每一句造幾種句子

PROMPT = """以下是台灣手語新聞影片的辨識結果。手語員打的每一句手語，模型只辨識出其中幾個詞，依時間順序編號。
句子分成段落：同一個段落裡的句子在影片裡是緊接著的 (前一句結束、下一句馬上開始)，是同一段連續的話。
每一句有兩種詞：
  確定：模型有把握的詞
  不確定：模型沒把握的詞，可能是手語員打的，也可能不是

任務：每個段落寫出 {n} 個不同的版本，每個版本是這個段落通順自然的繁體中文新聞內容，段落裡每個編號各寫一句。
- 「確定」的詞是硬性規定：每個版本的那一句都必須原封不動包含每一個確定的詞 (一個字都不能少、不能換成同義詞)，
  寫完每一句都要檢查確定的詞是否都在句子裡
- 「不確定」的詞可以用也可以不用，不用每個版本都出現；{n} 個版本要挑不同的不確定詞 (或都不用)，
  呈現這一段可能的不同意思，不要只是換個說法
- 用到的詞寫法不要改
- 句子通順自然最重要：可以補上讓句子完整的字詞，包括連接詞、動詞，以及跟這些詞相關、
  一般新聞常見的名詞或說法 (例如「颱風、警報」可以寫成「颱風警報發布後，各地要嚴防強風豪雨」)；
  不相關、湊不成一句的不確定詞就不要用，不要為了用到詞而寫出不通順的句子
- 每個版本要從段落的第一句依序寫到最後一句，整段讀起來是意思連貫、前後呼應的一段話
  (後一句接著前一句的內容，可以用「而」「同時」「另外」「對此」等承接)；
  同一個版本裡選用的不確定詞要是同一種解讀，前後不要矛盾
- 不同段落之間不需要互相連貫
- 沒有「確定」的詞時，就只用「不確定」的詞造句
- 不要加入詞裡沒有提到的具體資訊 (人名、地名、數字、日期、機構名稱)；
  主詞不明時就省略主詞，不要自己補上機構或人物 (例如詞是「颱風、警報」→「颱風警報已經發布」，不要寫成「氣象局發布颱風警報」)
- 每一句簡短，大約 10~25 個字
- 每個段落剛好 {n} 個版本，每個版本裡段落的每個編號都要有一句

回傳 JSON 陣列，每個段落一個物件：
[{{"paragraph": 段落編號, "versions": [{{"sentences": [{{"index": 編號, "text": 句子}}, ...]}}, ... (共 {n} 個版本)]}}, ...]""".format(n=N_OPTIONS)

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "paragraph": {"type": "INTEGER"},
            "versions": {
                "type": "ARRAY",
                "minItems": N_OPTIONS,
                "maxItems": N_OPTIONS,
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "sentences": {
                            "type": "ARRAY",
                            "items": {
                                "type": "OBJECT",
                                "properties": {"index": {"type": "INTEGER"}, "text": {"type": "STRING"}},
                                "required": ["index", "text"],
                                "propertyOrdering": ["index", "text"],
                            },
                        },
                    },
                    "required": ["sentences"],
                },
            },
        },
        "required": ["paragraph", "versions"],
        "propertyOrdering": ["paragraph", "versions"],
    },
}

_client = None


def client():
    global _client
    if _client is None:
        _client = genai.Client()     # 讀環境變數 GEMINI_API_KEY
    return _client


def line(index, sure, unsure):
    parts = [f"確定：{'、'.join(sure) if sure else '(無)'}"]
    if unsure:
        parts.append(f"不確定：{'、'.join(unsure)}")
    return f"{index}. " + "；".join(parts)


def compose(word_lists, continues=None):
    """word_lists = 每一句的 (確定的詞 [...], 不確定的詞 [...])；
    continues[i] = 第 i 句是否緊接著第 i-1 句 (同一個段落)，None 表示每一句各自一段。
    → 每一句造出的句子 [[句子, ...] (N_OPTIONS 種) 或 None, ...] (兩種詞都沒有的句子是 None)。
    Gemini 失敗時拋出例外。"""
    continues = continues or [False] * len(word_lists)
    items = [(i, sure, unsure) for i, (sure, unsure) in enumerate(word_lists, 1) if sure or unsure]
    if not items:
        return [None] * len(word_lists)

    # 分段落：緊接著上一句、而且上一句也有送出時，才接在同一個段落 (中間有沒送出的句子就斷開)
    rows, paragraph, prev = [], 0, None
    for i, sure, unsure in items:
        if not (continues[i - 1] and prev == i - 1):
            paragraph += 1
            rows.append(f"【段落 {paragraph}】")
        rows.append(line(i, sure, unsure))
        prev = i
    lines = "\n".join(rows)
    wanted = {i for i, _, _ in items}

    best, best_missing = None, None
    for attempt in range(MAX_RETRY):
        try:
            response = client().models.generate_content(
                model=MODEL_NAME,
                contents=[PROMPT, lines],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RESPONSE_SCHEMA,
                    temperature=TEMPERATURE,
                ),
            )
            # 段落的第 j 個版本 → 每一句的第 j 種句子
            result = {}
            for paragraph in json.loads(response.text):
                for version in paragraph.get("versions", [])[:N_OPTIONS]:
                    for item in version.get("sentences", []):
                        text = (item.get("text") or "").strip()
                        if text:
                            result.setdefault(int(item["index"]), []).append(text)
            out = [result.get(i) if i in wanted else None for i in range(1, len(word_lists) + 1)]
        except Exception:
            if attempt == MAX_RETRY - 1:
                if best is not None:
                    return best
                raise
            time.sleep(2 ** attempt)
            continue

        # 檢查：每種句子都要包含這一句所有確定的詞；有漏掉就重送，最後用漏得最少的那次
        missing = count_missing(out, word_lists)
        if best is None or missing < best_missing:
            best, best_missing = out, missing
        if missing == 0:
            break
    return best


def count_missing(out, word_lists):
    """漏掉確定的詞的句子數 (沒產生句子也算漏掉)。"""
    missing = 0
    for options, (sure, unsure) in zip(out, word_lists):
        if not (sure or unsure):
            continue
        if not options:
            missing += 1
            continue
        missing += sum(any(w not in o for w in sure) for o in options)
    return missing
