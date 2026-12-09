"""手語翻譯後端：接收新聞影片 → 只留目標節目的片段 → 找手語員並裁切 → 抽關鍵點 → 依動作停頓切句 → 每句模型推論。

流程跟訓練資料相同 (見各模組開頭的說明)：
    style.py      Phase1 02style.py：看字幕條樣式，判斷哪些格是目標節目 (其餘忽略)
    signer.py     Phase1 02signer_track.py：找手語員的時段和位置 (只留跟目標節目重疊的部分)
    video.py      Phase1 03clipV3.py：用顯卡解碼，裁出手語員成 640×640
    keypoints.py  Phase4：每段手語員片段抽關鍵點 (每格 292 維)
    segment.py    Phase5：依手語員動作停頓切成一句一句 (訓練時另外用語音句子當錨點，這裡沒有)
    model.py      Data Training V2/keyword_predict.py：每句輸出關鍵詞
    compose.py    Gemini：依每句的關鍵詞造出完整句子

執行 (在任何資料夾都可以)：
    python GUI/Backend/app.py
API：
    GET  /api/health          確認伺服器是否啟動
    POST /api/translate       表單欄位 file = 影片檔 → {"job_id"}；影片在背景處理
    GET  /api/history         最近 HISTORY_MAX 次的翻譯結果 (所有裝置共用)：
        [{"id", "name" (影片檔名), "time" (完成時間，毫秒), "video" (有沒有保存影片), "result"}, ...]，新的在前面
    DELETE /api/history       清除所有紀錄 (連同影片)
    GET  /api/videos/<id>     紀錄裡的影片 (支援 Range，瀏覽器可以拖動進度條)
    GET  /api/jobs/<job_id>   處理進度：
        {"status": "queued" | "running" | "done" | "error",
         "steps": [{"name", "progress" (0~1)}, ...], "step": 目前在第幾步 (-1 = 還沒開始),
         "result": 完成時的結果, "error": 失敗時的訊息}
    result = {"text", "sentences": [{"start", "end", "words", "candidates", "options"}],
              "compose_error", "clips", "frames", "fps", "seconds"}
        start / end 是在原影片裡的秒數；words / candidates 是 [[詞, 分數], ...]
        options 是 Gemini 依 words (一定用到) 和 candidates (可用可不用) 造的 3 種句子
        (沒有詞或 Gemini 失敗時是 null)；compose_error 是 Gemini 失敗的原因
"""
import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

import compose
import keypoints
import model as sign_model
import segment
import signer
import style
import video

# ========== 設定 ==========
HOST = "127.0.0.1"
PORT = 8000
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"   # 上傳的影片暫存在這裡，處理完就刪除
JOB_KEEP_SEC = 600                                          # 完成的工作保留多久 (秒) 讓前端讀結果
HISTORY_FILE = Path(__file__).resolve().parent / "history.json"   # 最近幾次的結果，重新啟動後還在
VIDEO_DIR = Path(__file__).resolve().parent / "videos"           # 紀錄裡的影片，其他裝置也能播放；掉出紀錄就刪除
HISTORY_MAX = 5
STEPS = ["判斷節目片段", "找手語員", "抽取關鍵點", "切句與辨識", "OUTPUT"]
CONTINUOUS_GAP_SEC = 0.05  # 前一句結束到下一句開始的空隙在這個秒數以內，就算緊接著 (造句時要前後連貫)
CLIP_WORKERS = 3            # 有好幾段手語員片段時，最多同時處理幾段 (每段另外有手、臉、身體 3 個執行緒)

app = FastAPI(title="手語翻譯")
predictor = sign_model.load_model()


def warmup():
    """先跑一次每個模型，第一支影片就不用等 CUDA / MediaPipe 初始化。"""
    started = time.time()
    style.warmup()
    signer.people_in(keypoints.pose_model, [np.zeros((270, 480, 3), np.uint8)], keypoints.YOLO_DEVICE)
    keypoints.warmup()
    sign_model.predict(predictor, np.zeros((8, 292), np.float32))
    print(f"模型暖機完成 ({time.time() - started:.1f} 秒)")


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


# ---------------------------------------------------------------- 處理流程
def extract_clips(video_path, meta, intervals, progress=None):
    """每段手語員區間裁切並抽關鍵點 → [(起始格, 序列 (格數, 292)), ...]，依時間排序。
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
        start, end, box = interval
        frames = video.crop_frames(video_path, meta, start, end, box)
        return start, keypoints.extract_clip(frames, meta["fps"], on_frame)

    with ThreadPoolExecutor(min(CLIP_WORKERS, len(intervals))) as pool:
        clips = list(pool.map(one, intervals))
    return [(s, seq) for s, seq in clips if seq is not None]


def pairs(words):
    return [[w, round(p, 3)] for w, p in words]


def process(video_path, step):
    """step(第幾步, 0~1) 回報進度。回傳 result。"""
    started = time.time()
    meta = video.info(video_path)
    if meta is None:
        raise JobError("無法讀取影片，請確認檔案格式")
    fps = meta["fps"]
    target = style.scan(video_path, meta, lambda p: step(0, p))
    if not target.any():
        raise JobError("影片裡沒有目標節目的片段 (字幕條樣式不符)")
    step(0, 1.0)

    intervals = signer.find_signer(keypoints.pose_model, video_path, meta, keypoints.YOLO_DEVICE,
                                   lambda p: step(1, p))
    if not intervals:
        raise JobError("影片裡找不到固定位置的手語員")
    intervals = style.keep_target(intervals, target, fps, signer.MIN_LEN_SEC)
    if not intervals:
        raise JobError("手語員出現的時段都不是目標節目的片段")
    step(1, 1.0)

    clips = extract_clips(video_path, meta, intervals, lambda p: step(2, p))
    step(2, 1.0)

    pieces = [(cs, seq, s, e) for cs, seq in clips for s, e in segment.split_sentences(seq, fps)]
    sentences = []
    for n, (clip_start, sequence, s, e) in enumerate(pieces, 1):
        words, candidates = sign_model.predict(predictor, sequence[s:e + 1])
        sentences.append({
            "start": round((clip_start + s) / fps, 2),
            "end": round((clip_start + e + 1) / fps, 2),
            "words": pairs(words),
            "candidates": pairs(candidates),
        })
        step(3, n / len(pieces))
    step(3, 1.0)

    return {
        "text": " / ".join(" ".join(w for w, _ in s["words"]) for s in sentences if s["words"]),
        "sentences": sentences,
        "clips": len(clips),
        "frames": sum(len(seq) for _, seq in clips),
        "fps": round(fps, 2),
        "seconds": round(time.time() - started, 2),
    }


def add_sentences(result, step):
    """第 5 步：每句的詞送給 Gemini 造句，寫進 result 的 sentences[*]["options"]。失敗不影響其他結果。"""
    step(4, 0.0)
    sentences = result["sentences"]
    result["compose_error"] = None
    try:
        words = [([w for w, _ in s["words"]], [w for w, _ in s["candidates"]]) for s in sentences]
        continues = [i > 0 and s["start"] - sentences[i - 1]["end"] <= CONTINUOUS_GAP_SEC
                     for i, s in enumerate(sentences)]
        composed = compose.compose(words, continues)
    except Exception as exc:
        composed = [None] * len(sentences)
        result["compose_error"] = f"Gemini 造句失敗：{type(exc).__name__}: {exc}"
        print(result["compose_error"])
    for s, options in zip(sentences, composed):
        s["options"] = options
    step(4, 1.0)


def run_job(job_id, video_path, name):
    job = jobs[job_id]

    def step(index, progress):
        job["step"] = index
        job["steps"][index]["progress"] = round(float(progress), 3)

    try:
        with lock:
            job["status"] = "running"
            result = process(video_path, step)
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


# ---------------------------------------------------------------- API
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/translate")
def translate(file: UploadFile = File(...)):
    drop_old_jobs()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex
    video_path = UPLOAD_DIR / f"{job_id}{Path(file.filename or '').suffix}"
    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    with jobs_lock:
        jobs[job_id] = {"status": "queued", "step": -1, "result": None, "error": None,
                        "steps": [{"name": name, "progress": 0.0} for name in STEPS]}
    threading.Thread(target=run_job, args=(job_id, video_path, file.filename or "影片"), daemon=True).start()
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


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
