import base64
import binascii
import json
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import compose
import keypoints
import model as sign_model
import segment
import locate
import style
import video

HOST = "127.0.0.1"         # 只讓本機 (Caddy) 連；公開到網路上一律經過 Caddy 的 HTTPS
PORT = 8000
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "Frontend" / "dist"   # npm run build 的輸出
AUTH_USER = os.environ.get("GUI_USER", "admin")
AUTH_PASSWORD = os.environ.get("GUI_PASSWORD", "")
MIN_PASSWORD_LEN = 12
AUTH_FAIL_LIMIT = 10       # 同一個 IP 連續輸錯幾次就擋
AUTH_LOCK_SEC = 900        # 擋多久 (秒)
MAX_UPLOAD_MB = 2048       # 上傳影片大小上限
MAX_PENDING_JOBS = 3       # 排隊 + 處理中的影片最多幾支 (避免被塞爆)
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"   # 上傳的影片暫存在這裡，處理完就刪除
JOB_KEEP_SEC = 600                                          # 完成的工作保留多久 (秒) 讓前端讀結果
HISTORY_FILE = Path(__file__).resolve().parent / "history.json"   # 最近幾次的結果，重新啟動後還在
VIDEO_DIR = Path(__file__).resolve().parent / "videos"           # 紀錄裡的影片，其他裝置也能播放；掉出紀錄就刪除
HISTORY_MAX = 10
MODES = {     # 模式 → 這個模式有哪些步驟 (前端顯示的進度條)
    "raw": ["判斷節目片段", "找手語員", "抽取關鍵點", "切句與辨識", "OUTPUT"],
    "clip": ["抽取關鍵點", "切句與辨識", "OUTPUT"],
}
CONTINUOUS_GAP_SEC = 0.05  # 前一句結束到下一句開始的空隙在這個秒數以內，就算緊接著 (造句時要前後連貫)
CLIP_WORKERS = 3            # 有好幾段手語員片段時，最多同時處理幾段 (每段另外有手、臉、身體 3 個執行緒)
MODEL_FPS = 30              # 訓練資料統一成約 30 fps：59.94 fps 的影片每句每 2 格取 1 格再辨識

if len(AUTH_PASSWORD) < MIN_PASSWORD_LEN:
    raise SystemExit(f"請先設定環境變數 GUI_PASSWORD (至少 {MIN_PASSWORD_LEN} 個字元) 當作登入密碼，再啟動伺服器")

app = FastAPI(title="手語翻譯", docs_url=None, redoc_url=None, openapi_url=None)   # 不公開 API 文件
predictor = sign_model.load_model()


def warmup():
    """先跑一次每個模型，第一支影片就不用等 CUDA / MediaPipe 初始化。"""
    started = time.time()
    style.warmup()
    keypoints.warmup()
    sign_model.predict(predictor, np.zeros((8, 292), np.float32))
    print(f"模型暖機完成 ({time.time() - started:.1f} 秒)")
    print(f"造句與摘要使用：{compose.provider_name()}")


warmup()
lock = threading.Lock()        # YOLO / 模型同一時間只處理一支影片
jobs = {}                      # job_id → 狀態 (見 API 說明)
jobs_lock = threading.Lock()


history_lock = threading.Lock()


def load_history():
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))[:HISTORY_MAX]
    except (OSError, ValueError):
        return []


def add_history(job_id, name, result, video_path):
    """結果寫進紀錄，影片從 uploads/ 搬到 videos/ 保存；超過 HISTORY_MAX 筆時刪掉最舊的 (連同影片)。"""
    with history_lock:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        shutil.move(video_path, VIDEO_DIR / video_path.name)
        item = {"id": job_id, "name": name, "time": int(time.time() * 1000), "video": video_path.name, "result": result}
        items = [item] + load_history()
        HISTORY_FILE.write_text(json.dumps(items[:HISTORY_MAX], ensure_ascii=False), encoding="utf-8")
        for old in items[HISTORY_MAX:]:
            if old.get("video"):
                (VIDEO_DIR / old["video"]).unlink(missing_ok=True)


class JobError(Exception):
    """要直接顯示給使用者看的錯誤。"""


def extract_clips(video_path, meta, intervals, progress=None):
    """每段手語員區間裁切並抽關鍵點 → [(起始格, roi, 序列 (格數, 292)), ...]，依時間排序。
    好幾段時同時處理 CLIP_WORKERS 段。progress(0~1) 回報處理了多少手語員的格。"""
    total = max(1, sum(e - s + 1 for s, e, _ in intervals))
    done = [0]
    count_lock = threading.Lock()

    def on_frame():
        with count_lock:
            done[0] += 1
            n = done[0]
        if progress and n % 16 == 0:
            progress(min(1.0, n / total))

    def one(interval):
        start, end, roi = interval
        frames = video.crop_square(video_path, meta, start, end, roi)
        return start, roi, keypoints.extract_clip(frames, meta["fps"], on_frame)

    with ThreadPoolExecutor(min(CLIP_WORKERS, len(intervals))) as pool:
        clips = list(pool.map(one, intervals))
    return [(s, roi, seq) for s, roi, seq in clips if seq is not None]


def frame_step(fps):
    """每幾格取 1 格，讓送進模型的句子接近 MODEL_FPS (跟 Data Preparation 的 03split_npy.py 相同)：59.94 → 2，29.97 / 30 → 1。"""
    return max(1, round(fps / MODEL_FPS))


def pairs(words):
    return [[w, round(p, 3)] for w, p in words]


def find_intervals(video_path, meta, step):
    """RAW 模式的第 1、2 步：判斷節目片段 → 每段找手語員 → [(起始格, 結束格, roi), ...]。"""
    segments = style.to_intervals(style.scan(video_path, meta, lambda p: step(0, p)))
    if not segments:
        raise JobError("影片裡沒有目標節目的片段 (字幕條樣式不符)")
    step(0, 1.0)

    intervals = locate.find_signers(video_path, meta, segments, lambda p: step(1, p))
    if not intervals:
        raise JobError("目標節目的片段裡找不到手語員 (畫面左側或右側有人的比例都不到 90%)")
    step(1, 1.0)
    return intervals


def whole_video(meta):
    """片段模式：整支影片當成一段手語員片段，裁切範圍是畫面中間的正方形 (已經是正方形就是整個畫面)。"""
    width, height = meta["width"], meta["height"]
    size = min(width, height)
    return [(0, max(0, meta["frames"] - 1), ((width - size) // 2, (height - size) // 2, size))]


def process(video_path, mode, step):
    """step(第幾步, 0~1) 回報進度。回傳 result。"""
    started = time.time()
    meta = video.info(video_path)
    if meta is None:
        raise JobError("無法讀取影片，請確認檔案格式")
    if meta["frames"] <= 0:
        raise JobError("影片裡沒有畫面")
    fps = meta["fps"]
    stride = frame_step(fps)
    if mode == "raw":
        intervals = find_intervals(video_path, meta, step)
        first = 2                       # 抽取關鍵點是第幾步
    else:
        intervals = whole_video(meta)
        first = 0

    clips = extract_clips(video_path, meta, intervals, lambda p: step(first, p))
    if not clips:
        raise JobError("影片裡找不到手語員的關鍵點")
    step(first, 1.0)

    # 跟訓練資料一樣：在原始 fps 上找停頓、切句，切完每句再取樣成約 MODEL_FPS 才送進模型
    pieces = [(cs, roi, seq, s, e) for cs, roi, seq in clips for s, e in segment.split_sentences(seq, fps)]
    sentences = []
    for n, (clip_start, roi, sequence, s, e) in enumerate(pieces, 1):
        words, candidates = sign_model.predict(predictor, sequence[s:e + 1:stride])
        sentences.append({
            "start": round((clip_start + s) / fps, 2),
            "end": round((clip_start + e + 1) / fps, 2),
            "words": pairs(words),
            "candidates": pairs(candidates),
            "roi": [int(v) for v in roi],
        })
        step(first + 1, n / len(pieces))
    step(first + 1, 1.0)

    return {
        "mode": mode,
        "text": " / ".join(" ".join(w for w, _ in s["words"]) for s in sentences if s["words"]),
        "sentences": sentences,
        "clips": len(clips),
        "frames": sum(len(seq) for _, _, seq in clips),
        "width": meta["width"],
        "height": meta["height"],
        "fps": round(fps, 2),
        "seconds": round(time.time() - started, 2),
    }


def add_sentences(result, step):
    """最後一步：每句的詞送給 Claude (沒有金鑰時改用 Gemini) 造句，寫進 result 的 sentences[*]["options"]。失敗不影響其他結果。"""
    last = len(MODES[result["mode"]]) - 1
    step(last, 0.0)
    sentences = result["sentences"]
    result["compose_error"] = None
    try:
        words = [([w for w, _ in s["words"]], [w for w, _ in s["candidates"]]) for s in sentences]
        continues = [i > 0 and s["start"] - sentences[i - 1]["end"] <= CONTINUOUS_GAP_SEC
                     for i, s in enumerate(sentences)]
        composed = compose.compose(words, continues)
    except Exception as exc:
        composed = [None] * len(sentences)
        result["compose_error"] = f"{compose.provider_name()} 造句失敗：{type(exc).__name__}: {exc}"
        print(result["compose_error"])
    for s, options in zip(sentences, composed):
        s["options"] = options
    step(last, 0.6)
    add_summary(result)
    step(last, 1.0)


def paragraphs_of(sentences):
    """造好的句子依段落 (時間上緊接著的句子) 分組 → [[句子, ...], ...]，句子補上句號。"""
    paragraphs, prev_end = [], None
    for s in sentences:
        text = (s.get("options") or [None])[0]
        if text:
            if not paragraphs or prev_end is None or s["start"] - prev_end > CONTINUOUS_GAP_SEC:
                paragraphs.append([])
            paragraphs[-1].append(text if text[-1] in "。！？!?" else text + "。")
        prev_end = s["end"]
    return paragraphs


def add_summary(result):
    """Claude (或 Gemini) 依造好的句子寫重點摘要，寫進 result["summary"] ({"title", "points"} 或 None)。失敗不影響其他結果。"""
    result["summary"], result["summary_error"] = None, None
    try:
        result["summary"] = compose.summarize(paragraphs_of(result["sentences"]))
    except Exception as exc:
        result["summary_error"] = f"摘要失敗：{type(exc).__name__}: {exc}"
        print(result["summary_error"])


def run_job(job_id, video_path, name, mode):
    job = jobs[job_id]

    def step(index, progress):
        job["step"] = index
        job["steps"][index]["progress"] = round(float(progress), 3)

    try:
        with lock:
            job["status"] = "running"
            result = process(video_path, mode, step)
        add_sentences(result, step)      # 不用顯卡，下一支影片可以先開始
        add_history(job_id, name, result, video_path)
        job["result"] = result
        job["status"] = "done"
    except JobError as exc:
        job["status"], job["error"] = "error", str(exc)
    except Exception as exc:     # 其他錯誤也回報給前端，伺服器的終端機會印出完整訊息
        import traceback
        traceback.print_exc()
        job["status"], job["error"] = "error", f"處理失敗：{type(exc).__name__}: {exc}"
    finally:
        job["finished"] = time.time()
        video_path.unlink(missing_ok=True)   # 成功時已經搬到 videos/，這裡只刪失敗的


def drop_old_jobs():
    now = time.time()
    with jobs_lock:
        for job_id in [j for j, job in jobs.items() if job.get("finished") and now - job["finished"] > JOB_KEEP_SEC]:
            del jobs[job_id]


auth_fails = {}            # IP → (連續失敗次數, 最後一次失敗的時間)
auth_lock = threading.Lock()


def client_ip(request):
    """經過 Caddy 時，真正的來源 IP 在 X-Forwarded-For 最右邊 (Caddy 加上的)；直接連線就是連線的 IP。"""
    ip = request.client.host if request.client else ""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded and ip in ("127.0.0.1", "::1"):
        ip = forwarded.split(",")[-1].strip()
    return ip


def check_password(header):
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        user, _, password = base64.b64decode(header[6:].strip()).decode("utf-8").partition(":")
    except (binascii.Error, UnicodeDecodeError):
        return False
    user_ok = secrets.compare_digest(user.encode(), AUTH_USER.encode())
    password_ok = secrets.compare_digest(password.encode(), AUTH_PASSWORD.encode())
    return user_ok and password_ok


@app.middleware("http")
async def require_login(request: Request, call_next):
    ip = client_ip(request)
    now = time.time()
    with auth_lock:
        fails, last = auth_fails.get(ip, (0, 0.0))
        if now - last > AUTH_LOCK_SEC:
            fails = 0
        if fails >= AUTH_FAIL_LIMIT:
            return JSONResponse({"detail": "密碼錯誤太多次，請稍後再試"}, status_code=429)
    header = request.headers.get("authorization")
    if not check_password(header):
        if header:
            with auth_lock:
                auth_fails[ip] = (fails + 1, now)
            print(f"登入失敗：{ip} (第 {fails + 1} 次)")
        return JSONResponse({"detail": "需要登入"}, status_code=401,
                            headers={"WWW-Authenticate": 'Basic realm="sign-language", charset="UTF-8"'})
    with auth_lock:
        auth_fails.pop(ip, None)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/translate")
def translate(file: UploadFile = File(...), mode: str = Form("raw")):
    if mode not in MODES:
        raise HTTPException(400, f"不認得的模式：{mode[:20]}")
    drop_old_jobs()
    with jobs_lock:
        pending = sum(1 for job in jobs.values() if job["status"] in ("queued", "running"))
    if pending >= MAX_PENDING_JOBS:
        raise HTTPException(429, f"目前已經有 {pending} 支影片在排隊，請稍後再上傳")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex
    suffix = Path(file.filename or "").suffix.lower()
    suffix = suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix) else ".mp4"   # 副檔名只留英數字
    video_path = UPLOAD_DIR / f"{job_id}{suffix}"
    limit, size = MAX_UPLOAD_MB * 1024 * 1024, 0
    with open(video_path, "wb") as f:
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                break
            f.write(chunk)
    if size > limit:
        video_path.unlink(missing_ok=True)
        raise HTTPException(413, f"影片超過 {MAX_UPLOAD_MB} MB")
    name = Path((file.filename or "影片").replace("\\", "/")).name[:200] or "影片"

    with jobs_lock:
        jobs[job_id] = {"status": "queued", "step": -1, "result": None, "error": None,
                        "steps": [{"name": step, "progress": 0.0} for step in MODES[mode]]}
    threading.Thread(target=run_job, args=(job_id, video_path, name, mode), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/history")
def history():
    with history_lock:
        return [{**h, "video": bool(h.get("video"))} for h in load_history()]


@app.delete("/api/history")
def clear_history():
    with history_lock:
        HISTORY_FILE.unlink(missing_ok=True)
        if VIDEO_DIR.exists():
            for f in VIDEO_DIR.iterdir():
                f.unlink(missing_ok=True)
    return {"status": "ok"}


summary_lock = threading.Lock()   # 同一時間只幫一筆紀錄產生摘要


@app.post("/api/history/{item_id}/summary")
def make_summary(item_id: str):
    with history_lock:
        item = next((h for h in load_history() if h["id"] == item_id), None)
    if item is None:
        raise HTTPException(404, "找不到這筆紀錄 (可能已經被清除)")
    result = item["result"]
    with summary_lock:
        add_summary(result)                     # 呼叫 Claude / Gemini 時不鎖住紀錄
    with history_lock:                          # 寫回去 (這段時間紀錄可能變了，要重新讀)
        items = load_history()
        for h in items:
            if h["id"] == item_id:
                h["result"]["summary"], h["result"]["summary_error"] = result["summary"], result["summary_error"]
        HISTORY_FILE.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return {"summary": result["summary"], "summary_error": result["summary_error"]}


@app.get("/api/videos/{item_id}")
def history_video(item_id: str):
    with history_lock:
        item = next((h for h in load_history() if h["id"] == item_id), None)
    if item is None or not item.get("video") or not (VIDEO_DIR / item["video"]).exists():
        raise HTTPException(404, "這筆紀錄沒有影片 (可能已經被清除)")
    return FileResponse(VIDEO_DIR / item["video"])


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "找不到這個工作 (可能伺服器重新啟動過)")
    return {k: v for k, v in job.items() if k != "finished"}


# 網頁：npm run build 的輸出 (要放在所有 /api 路由之後，才不會蓋掉 API)
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    print(f"找不到 {FRONTEND_DIST}：請先在 GUI/Frontend 執行 npm run build，否則只有 API 沒有網頁")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, server_header=False, forwarded_allow_ips="127.0.0.1")
