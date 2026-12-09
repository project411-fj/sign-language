"""手語員片段 (已裁成 640×640) 逐格抽關鍵點，組成 (格數, 292) 的序列。

做法跟訓練資料相同 (Data Preparation/Phase4-Keypoint/keypoint_workers.py + 03keypoint_combine.py)，
那邊的特徵改了，這裡也要跟著改，否則模型看到的輸入會和訓練時不一樣。

每格 292 維：
    0:128    手 (左手 0:63、右手 63:126，各 21 點 x,y,z，以手腕為原點；126/127 左右手是否偵測到)
    128:156  身體 9 點 (x, y, 信心值)，x、y 除以畫面寬高；155 是否偵測到身體
    156:208  52 個表情分數
    208:288  嘴唇 40 點 (x, y)，以嘴角中點為原點、除以兩眼外眼角距離
    288:291  頭部轉向 (pitch, yaw, roll)
    291      是否偵測到臉
"""
import os

os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import queue
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

# ========== 路徑 / 設定 ==========
MODELS = Path(__file__).resolve().parents[2] / "Data Preparation" / "models"
HAND_MODEL = MODELS / "mediapipe_models" / "hand_landmarker.task"
FACE_MODEL = MODELS / "mediapipe_models" / "face_landmarker.task"
POSE_MODEL = next((Path(__file__).resolve().parent / "models" / "pose").glob("*.pt"))   # 目錄裡唯一的 YOLO pose .pt

YOLO_DEVICE = "0"          # GPU 編號，或 "cpu"
USE_HALF = True
BATCH_SIZE = 32
IMAGE_SIZE = 640
PERSON_CONF = 0.5
KEYPOINT_CONF = 0.5
POSE_IDS = [0, 5, 6, 7, 8, 9, 10, 11, 12]   # 鼻、左右肩、左右肘、左右腕、左右髖
TARGET_CENTER = (0.5, 0.5)                  # 第一格選最靠近畫面中央的人
MAX_TRACK_DISTANCE = 0.25                   # 之後只接受離上一格不超過這個距離的人

HAND_DIM, POSE_DIM = 128, 28
N_BLENDSHAPES = 52
LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]
MOUTH_CORNERS = (61, 291)
EYE_OUTER = (33, 263)
FACE_DIM = N_BLENDSHAPES + len(LIPS) * 2 + 3 + 1   # 136
FEATURE_DIM = HAND_DIM + POSE_DIM + FACE_DIM       # 292

PRECISION = {"quantize": 16} if USE_HALF and YOLO_DEVICE != "cpu" else {}
QUEUE_SIZE = 64            # 每個模型最多先排幾格等著處理 (控制記憶體)

# YOLO 只載入一次，多段片段同時處理時輪流用 (POSE_LOCK)；
# MediaPipe 的 VIDEO 模式時間戳必須遞增，所以每段片段各開一組 (見 extract_clip)
pose_model = YOLO(str(POSE_MODEL))
POSE_LOCK = threading.Lock()


# ======================================================================== 手
def hand_frame(result):
    hands = np.zeros((2, 21, 3), dtype=np.float32)
    present = np.zeros(2, dtype=np.float32)
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        side = handedness[0].category_name
        if side not in ("Left", "Right"):
            continue
        idx = 0 if side == "Left" else 1
        points = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
        points = (points - points[0]) / (np.linalg.norm(points[9] - points[0]) + 1e-6)
        hands[idx] = points
        present[idx] = 1.0
    return np.concatenate([hands.reshape(-1), present])


# ======================================================================== 臉
def head_angles(matrix):
    rot = np.asarray(matrix, dtype=np.float64)[:3, :3]
    rot = rot / (np.linalg.norm(rot, axis=0, keepdims=True) + 1e-9)
    pitch = np.arctan2(rot[2, 1], rot[2, 2])
    yaw = np.arctan2(-rot[2, 0], np.hypot(rot[2, 1], rot[2, 2]))
    roll = np.arctan2(rot[1, 0], rot[0, 0])
    return np.array([pitch, yaw, roll], dtype=np.float32)


def face_frame(result, width, height):
    output = np.zeros(FACE_DIM, dtype=np.float32)
    if not result.face_landmarks:
        return output
    points = np.array([[p.x * width, p.y * height] for p in result.face_landmarks[0]], dtype=np.float32)
    center = (points[MOUTH_CORNERS[0]] + points[MOUTH_CORNERS[1]]) / 2
    scale = np.linalg.norm(points[EYE_OUTER[0]] - points[EYE_OUTER[1]]) + 1e-6
    if result.face_blendshapes:
        output[:N_BLENDSHAPES] = [c.score for c in result.face_blendshapes[0][:N_BLENDSHAPES]]
    output[N_BLENDSHAPES:N_BLENDSHAPES + len(LIPS) * 2] = ((points[LIPS] - center) / scale).reshape(-1)
    if result.facial_transformation_matrixes:
        output[-4:-1] = head_angles(result.facial_transformation_matrixes[0])
    output[-1] = 1.0
    return output


# ======================================================================== 身體
def pose_frame(result, width, height, previous_center):
    output = np.zeros(POSE_DIM, dtype=np.float32)
    if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
        return output, previous_center

    boxes = result.boxes.xyxy.cpu().numpy()
    keypoints = result.keypoints.data.cpu().numpy()
    n = min(len(boxes), len(keypoints))
    centers = np.column_stack(((boxes[:n, 0] + boxes[:n, 2]) / (2 * width),
                               (boxes[:n, 1] + boxes[:n, 3]) / (2 * height)))
    reference = np.array(TARGET_CENTER if previous_center is None else previous_center, dtype=np.float32)
    distances = np.linalg.norm(centers - reference, axis=1)
    person = int(np.argmin(distances))
    if previous_center is not None and distances[person] > MAX_TRACK_DISTANCE:
        return output, previous_center

    points = keypoints[person, POSE_IDS].copy()
    valid = points[:, 2] >= KEYPOINT_CONF
    points[~valid] = 0.0
    points[valid, 0] = np.clip(points[valid, 0] / width, 0.0, 1.0)
    points[valid, 1] = np.clip(points[valid, 1] / height, 0.0, 1.0)
    output[:27] = points.reshape(-1)
    output[27] = float(valid.any())
    return output, tuple(centers[person])


def pose_batch(frames, width, height, previous_center):
    with POSE_LOCK:
        results = pose_model.predict(source=frames, device=YOLO_DEVICE, imgsz=IMAGE_SIZE,
                                     conf=PERSON_CONF, verbose=False, **PRECISION)
    out = []
    for result in results:
        features, previous_center = pose_frame(result, width, height, previous_center)
        out.append(features)
    return out, previous_center


# ======================================================================== 一段片段
def extract_clip(frames, fps, on_frame=None):
    """一段手語員片段 (已經裁成 640×640 的 BGR 格) → (格數, 292) float32；沒有任何格就回傳 None。

    手、臉、身體三個模型各在一個執行緒裡同時跑 (MediaPipe / YOLO 執行時會放開 GIL，所以真的會平行)；
    呼叫端的執行緒負責讀影片、轉成 RGB，再把每一格分給三個模型。
    訓練時每個片段是一支獨立的影片，所以每段片段各開一組 MediaPipe (時間戳從 0 開始)，
    YOLO 追蹤的人也從畫面中央重新選。on_frame() 在手部 (最慢的模型) 每處理完一格時呼叫。"""
    queues = {name: queue.Queue(QUEUE_SIZE) for name in ("hand", "face", "pose")}
    results = {name: [] for name in queues}
    errors = []

    def landmark_worker(name, create, extract):
        q, out = queues[name], results[name]
        try:
            with create() as marker:
                i = 0
                while (item := q.get()) is not None:
                    image, width, height = item
                    out.append(extract(marker.detect_for_video(image, int(i * 1000 / fps)), width, height))
                    i += 1
                    if on_frame and name == "hand":
                        on_frame()
        except Exception as exc:
            errors.append(exc)
            while q.get() is not None:     # 繼續把佇列讀完，讀影片的執行緒才不會卡住
                pass

    def pose_worker():
        q, out = queues["pose"], results["pose"]
        try:
            batch, center, size = [], None, (0, 0)
            while (item := q.get()) is not None:
                frame, width, height = item
                batch.append(frame)
                size = (width, height)
                if len(batch) == BATCH_SIZE:
                    feats, center = pose_batch(batch, *size, center)
                    out += feats
                    batch = []
            if batch:
                feats, center = pose_batch(batch, *size, center)
                out += feats
        except Exception as exc:
            errors.append(exc)
            while q.get() is not None:
                pass

    workers = [
        threading.Thread(target=landmark_worker, daemon=True, args=(
            "hand", lambda: mp.tasks.vision.HandLandmarker.create_from_options(hand_options()),
            lambda r, w, h: hand_frame(r))),
        threading.Thread(target=landmark_worker, daemon=True, args=(
            "face", lambda: mp.tasks.vision.FaceLandmarker.create_from_options(face_options()), face_frame)),
        threading.Thread(target=pose_worker, daemon=True),
    ]
    for w in workers:
        w.start()
    try:
        for frame in frames:
            if errors:
                break
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            queues["hand"].put((image, width, height))
            queues["face"].put((image, width, height))
            queues["pose"].put((frame, width, height))
    finally:
        for q in queues.values():
            q.put(None)
        for w in workers:
            w.join()
    if errors:
        raise errors[0]

    hands, faces, poses = results["hand"], results["face"], results["pose"]
    if not hands:
        return None
    if not len(hands) == len(faces) == len(poses):
        raise RuntimeError(f"格數不一致 hand={len(hands)} face={len(faces)} pose={len(poses)}")
    return np.concatenate([np.stack(hands), np.stack(poses), np.stack(faces)], axis=1).astype(np.float32)


def warmup():
    """伺服器啟動時先跑一次，第一支影片就不用等 CUDA / MediaPipe 初始化。"""
    blank = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    extract_clip([blank] * 4, 30.0)


def hand_options():
    return mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def face_options():
    return mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
