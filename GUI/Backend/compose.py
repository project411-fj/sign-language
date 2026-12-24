import json
import threading

import anthropic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

import api_keys

MODEL_NAME = "claude-haiku-5-5"
GEMINI_MODEL = "gemini-3.5-flash-lite"   # 沒有 Claude 的金鑰時改用 Gemini：跟 Phase3 01gemini_ocr_batch.py 同一個模型、同一個 GEMINI_API_KEY
EFFORT = "medium"      # 思考深度：low / medium / high / xhigh / max (Haiku 5.5 預設 medium)
MAX_TOKENS = 64000     # 句子多的影片輸出很長，用串流接收才不會逾時
MAX_RETRY = 3          # 回傳格式不對、被拒絕、或有句子漏掉確定的詞時，最多送幾次 (平常只送 1 次)
# 連線錯誤、429、5xx 由 SDK 自己重試 (max_retries)，這裡不用再重試

PROMPT = """以下是台灣手語新聞影片的辨識結果。手語員打的每一句手語，模型只辨識出其中幾個詞，依時間順序編號。
句子分成段落：同一個段落裡的句子在影片裡是緊接著的 (前一句結束、下一句馬上開始)，是同一段連續的話。
每一句有兩種詞：
  確定：模型有把握的詞
  不確定：模型沒把握的詞，可能是手語員打的，也可能不是

任務：把每個段落寫成通順自然的繁體中文新聞內容，段落裡每個編號只寫一句。
- 「確定」的詞是硬性規定：那一句必須原封不動包含每一個確定的詞 (一個字都不能少、不能換成同義詞)，
  寫完每一句都要檢查確定的詞是否都在句子裡
- 「不確定」的詞可以用也可以不用：只挑跟確定的詞、上下文最搭得起來的，選出最可能的意思
- 用到的詞寫法不要改
- 以新聞口吻撰寫：像電視新聞主播播報或新聞稿的語氣，客觀、正式、精簡，用陳述句報導事實；
  不要用口語、問句、感嘆句或第一人稱，不要加入評論或個人意見
- 句子通順自然最重要：可以補上讓句子完整的字詞，包括連接詞、動詞，以及跟這些詞相關、
  一般新聞常見的名詞或說法 (例如「颱風、警報」可以寫成「颱風警報發布後，各地要嚴防強風豪雨」)；
  不相關、湊不成一句的不確定詞就不要用，不要為了用到詞而寫出不通順的句子
- 從段落的第一句依序寫到最後一句，整段讀起來是意思連貫、前後呼應的一段話
  (後一句接著前一句的內容，可以用「而」「同時」「另外」「對此」等承接)；
  選用的不確定詞要是同一種解讀，前後不要矛盾
- 不同段落之間不需要互相連貫
- 沒有「確定」的詞時，就只用「不確定」的詞造句
- 不要加入詞裡沒有提到的具體資訊 (人名、地名、數字、日期、機構名稱)；
  主詞不明時就省略主詞，不要自己補上機構或人物 (例如詞是「颱風、警報」→「颱風警報已經發布」，不要寫成「氣象局發布颱風警報」)
- 每一句簡短，大約 10~25 個字
- 段落的每個編號都要剛好一句

回傳 JSON 物件：
{"paragraphs": [{"paragraph": 段落編號, "sentences": [{"index": 編號, "text": 句子}, ...]}, ...]}"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "paragraphs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "paragraph": {"type": "integer"},
                    "sentences": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"index": {"type": "integer"}, "text": {"type": "string"}},
                            "required": ["index", "text"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["paragraph", "sentences"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["paragraphs"],
    "additionalProperties": False,
}

_provider = None
_provider_lock = threading.Lock()


class BadResponse(ValueError):
    """這次的回應不能用 (被拒絕、被截斷、格式不對)，重送一次。"""


class MissingKey(RuntimeError):
    """Claude、Gemini 的金鑰都沒有設定，重送也沒用。"""


def provider():
    """→ ("Claude", client) 或 ("Gemini", client)。第一次呼叫時決定，之後都用同一個。
    只看 Data/API_KEY.txt，金鑰直接傳給 SDK (SDK 就不會去讀環境變數或其他登入資訊)：
    有填 ANTHROPIC_API_KEY 就用 Claude，否則用 GEMINI_API_KEY (跟 Phase3 相同)；兩個都沒填時拋出 MissingKey。"""
    global _provider
    with _provider_lock:
        if _provider is None:
            keys = api_keys.read_keys()
            if "ANTHROPIC_API_KEY" in keys:
                _provider = ("Claude", anthropic.Anthropic(api_key=keys["ANTHROPIC_API_KEY"]))
            elif "GEMINI_API_KEY" in keys:
                retry = genai_types.HttpRetryOptions(attempts=3)      # 連線錯誤、429、5xx 由 SDK 重試 (跟 Claude 一樣)
                _provider = ("Gemini", genai.Client(api_key=keys["GEMINI_API_KEY"],
                                                    http_options=genai_types.HttpOptions(retry_options=retry)))
            else:
                raise MissingKey("沒有填 API 金鑰，無法造句與摘要：請在 Data/API_KEY.txt 填入 ANTHROPIC_API_KEY 或 GEMINI_API_KEY")
        return _provider


def provider_name():
    """目前造句用的服務名稱 ("Claude" / "Gemini")；兩種金鑰都沒有時是 "AI"。"""
    try:
        return provider()[0]
    except MissingKey:
        return "AI"


def key_error():
    """沒有填金鑰時回傳錯誤訊息，有填時回傳 None (不檢查金鑰是否有效)。"""
    try:
        provider()
    except MissingKey as exc:
        return str(exc)
    return None


def fatal(exc):
    """金鑰、權限或請求設定錯誤：重送也沒用，直接拋出。"""
    if isinstance(exc, genai_errors.ClientError):
        return exc.code in (400, 401, 403, 404)
    return isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                            anthropic.BadRequestError, anthropic.NotFoundError))


RETRYABLE = (anthropic.APIError, genai_errors.APIError, ValueError, KeyError, TypeError)


def request(lines, system=PROMPT, schema=RESPONSE_SCHEMA):
    """送一次請求 → 解析好的 JSON。依 provider() 送給 Claude 或 Gemini。"""
    name, client = provider()
    if name == "Gemini":
        return gemini_request(client, lines, system, schema)
    return claude_request(client, lines, system, schema)


def claude_request(client, lines, system, schema):
    """送一次 Messages API (串流) → 解析好的 JSON。"""
    with client.messages.stream(
        model=MODEL_NAME,
        max_tokens=MAX_TOKENS,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
        system=system,
        messages=[{"role": "user", "content": lines}],
    ) as stream:
        message = stream.get_final_message()
    if message.stop_reason == "refusal":       # Haiku 5.5 沒有伺服器端的備援模型，被拒絕就重送
        raise BadResponse("Claude 拒絕了這次的請求")
    if message.stop_reason == "max_tokens":
        raise BadResponse(f"回應超過 MAX_TOKENS ({MAX_TOKENS})，被截斷")
    text = next((b.text for b in message.content if b.type == "text"), None)
    if text is None:
        raise BadResponse("回應裡沒有文字")
    return json.loads(text)      # 格式錯誤時是 json.JSONDecodeError (ValueError 的子類別)


def without_additional_properties(schema):
    """Gemini 的 JSON schema 不一定支援 additionalProperties，送出前拿掉 (不影響回傳的格式)。"""
    if isinstance(schema, dict):
        return {k: without_additional_properties(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [without_additional_properties(v) for v in schema]
    return schema


def gemini_request(client, lines, system, schema):
    """送一次 Gemini generate_content (JSON 輸出) → 解析好的 JSON。"""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=lines,
        config=genai_types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=without_additional_properties(schema),
        ),
    )
    if not response.candidates:
        feedback = response.prompt_feedback
        raise BadResponse(f"Gemini 拒絕了這次的請求 ({feedback.block_reason if feedback else '沒有回應'})")
    reason = response.candidates[0].finish_reason
    if reason == genai_types.FinishReason.MAX_TOKENS:
        raise BadResponse("Gemini 的回應太長，被截斷")
    text = response.text
    if not text:
        raise BadResponse(f"Gemini 的回應裡沒有文字 ({reason})")
    return json.loads(text)


def line(index, sure, unsure):
    parts = [f"確定：{'、'.join(sure) if sure else '(無)'}"]
    if unsure:
        parts.append(f"不確定：{'、'.join(unsure)}")
    return f"{index}. " + "；".join(parts)


def compose(word_lists, continues=None):
    """word_lists = 每一句的 (確定的詞 [...], 不確定的詞 [...])；
    continues[i] = 第 i 句是否緊接著第 i-1 句 (同一個段落)，None 表示每一句各自一段。
    → 每一句造出的句子 [[句子] 或 None, ...] (兩種詞都沒有的句子是 None；用 list 包一層，跟舊的歷史紀錄格式相容)。
    造句失敗時拋出例外。"""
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
            data = request(lines)
            result = {}
            for paragraph in data.get("paragraphs", []):
                for item in paragraph.get("sentences", []):
                    text = (item.get("text") or "").strip()
                    if text:
                        result.setdefault(int(item["index"]), [text])    # 同一編號重複時只取第一句
            out = [result.get(i) if i in wanted else None for i in range(1, len(word_lists) + 1)]
        except RETRYABLE as exc:
            if fatal(exc):
                raise                    # 金鑰或請求設定錯誤，重送也沒用
            if attempt == MAX_RETRY - 1:
                if best is not None:
                    return best
                raise
            continue

        # 檢查：句子都要包含這一句所有確定的詞；有漏掉就重送，最後用漏得最少的那次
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


SUMMARY_PROMPT = """以下是一段台灣手語新聞影片翻譯出來的文字：手語辨識模型辨識出關鍵詞，再由 AI 造成句子，依時間順序排列，
空一行代表段落之間在影片裡有停頓。這些句子是推測出來的，可能有錯、可能前後不連貫。

任務：寫出這段新聞的重點摘要。
- 標題：一句話概括這段新聞的主題，15 個字以內
- 重點：3~5 點，每點一句、20~40 個字，依重要性排列；內容少的時候可以少於 3 點
- 只根據文字裡有的內容，不要加入文字沒有提到的具體資訊 (人名、地名、數字、日期、機構名稱)
- 意思不明、前後矛盾、跟其他內容湊不起來的句子就略過，不要硬寫進摘要
- 以新聞口吻撰寫：客觀、正式、精簡的陳述句，不要用口語、問句、感嘆句或第一人稱，不要加入評論
- 使用繁體中文

回傳 JSON 物件：{"title": 標題, "points": [重點, ...]}"""

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "points"],
    "additionalProperties": False,
}


def summarize(paragraphs):
    """paragraphs = [[句子, ...], ...] (依時間順序，每個段落是緊接著的句子)
    → {"title": 標題, "points": [重點, ...]}；沒有句子時回傳 None。失敗時拋出例外。"""
    text = "\n\n".join("".join(p) for p in paragraphs if p)
    if not text:
        return None
    for attempt in range(MAX_RETRY):
        try:
            data = request(text, SUMMARY_PROMPT, SUMMARY_SCHEMA)
            title = str(data["title"]).strip()
            points = [str(p).strip() for p in data["points"] if str(p).strip()]
            if not title or not points:
                raise BadResponse("摘要是空的")
            return {"title": title, "points": points}
        except RETRYABLE as exc:
            if fatal(exc) or attempt == MAX_RETRY - 1:
                raise
