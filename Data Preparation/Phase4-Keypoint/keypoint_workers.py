import os

# 關閉 MediaPipe / TFLite 的 log（必須在 import mediapipe 之前設定）
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import queue
import threading
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"
HAND_MODEL = MODELS / "mediapipe_models" / "hand_landmarker.task"
FACE_MODEL = MODELS / "mediapipe_models" / "face_landmarker.task"
POSE_MODEL = MODELS / "Yolo_models" / "yolo26n-pose.pt"


def init_mediapipe():
    """MediaPipe 子 Process：單執行緒解碼，並把 stdout / stderr 導向 devnull，擋掉 C++ 層直接印出的訊息。"""
    cv2.setNumThreads(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)


def run_landmarkers(input_path, jobs):
    """影片只解碼一次，每格同時丟給多個 MediaPipe landmarker (VIDEO 模式)。

    jobs：[(output_path, create_landmarker, extract), ...]，每格用 extract(result, width, height) 轉成向量，
    各自存成 (格數, 維度) 的 .npy。任何一個失敗就都不存，下次會整支重做。
    """
    import contextlib
    import mediapipe as mp

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"無法開啟影片：{input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0

    all_frames = [[] for _ in jobs]
    try:
        with contextlib.ExitStack() as stack:
            landmarkers = [stack.enter_context(create()) for _, create, _ in jobs]
            frame_idx = 0
            while True:
                success, frame = capture.read()
                if not success:
                    break
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                timestamp = int(frame_idx * 1000 / fps)
                for landmarker, (_, _, extract), frames in zip(landmarkers, jobs, all_frames):
                    frames.append(extract(landmarker.detect_for_video(image, timestamp), width, height))
                frame_idx += 1
    finally:
        capture.release()

    if not all_frames[0]:
        raise RuntimeError(f"影片沒有任何 frame：{input_path}")
    for (output_path, _, _), frames in zip(jobs, all_frames):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, np.stack(frames).astype(np.float32))


def run_landmarker(input_path, output_path, create_landmarker, extract):
    run_landmarkers(input_path, [(output_path, create_landmarker, extract)])


#   0:63 左手 21 點 (x, y, z)、63:126 右手、126 / 127 左右手是否偵測到
HAND_DIM = 128
NORMALIZE_HAND = True   # 以手腕為原點、除以手腕到中指根部的距離


def normalize_hand(points):
    wrist = points[0]
    scale = np.linalg.norm(points[9] - wrist) + 1e-6
    return (points - wrist) / scale


def hand_frame(result, width, height):
    hands = np.zeros((2, 21, 3), dtype=np.float32)
    present = np.zeros(2, dtype=np.float32)
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        side = handedness[0].category_name
        if side not in ("Left", "Right"):
            continue
        hand_idx = 0 if side == "Left" else 1
        points = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
        if NORMALIZE_HAND:
            points = normalize_hand(points)
        hands[hand_idx] = points
        present[hand_idx] = 1.0
    return np.concatenate([hands.reshape(-1), present])


def hand_job(output_path):
    import mediapipe as mp

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return output_path, lambda: mp.tasks.vision.HandLandmarker.create_from_options(options), hand_frame


def hand_video(input_path, output_path):
    run_landmarkers(input_path, [hand_job(output_path)])


#   0:52    52 個表情分數 (blendshapes，0~1)：眉毛、眼睛、嘴巴形狀
#   52:132  嘴唇 40 點的 (x, y)：以兩邊嘴角的中點為原點、除以兩眼外眼角的距離
#   132:135 頭部轉向 (pitch 點頭、yaw 轉頭、roll 歪頭，單位：弧度)
#   135     是否偵測到臉 (0 / 1)
N_BLENDSHAPES = 52
LIPS = [
    # 外唇
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    # 內唇
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]
MOUTH_CORNERS = (61, 291)
EYE_OUTER = (33, 263)
FACE_DIM = N_BLENDSHAPES + len(LIPS) * 2 + 3 + 1   # 136


def head_angles(matrix):
    """從 4x4 臉部轉換矩陣算出 (pitch, yaw, roll)。"""
    rot = np.asarray(matrix, dtype=np.float64)[:3, :3]
    rot = rot / (np.linalg.norm(rot, axis=0, keepdims=True) + 1e-9)   # 去掉縮放
    pitch = np.arctan2(rot[2, 1], rot[2, 2])
    yaw = np.arctan2(-rot[2, 0], np.hypot(rot[2, 1], rot[2, 2]))
    roll = np.arctan2(rot[1, 0], rot[0, 0])
    return np.array([pitch, yaw, roll], dtype=np.float32)


def face_frame(result, width, height):
    output = np.zeros(FACE_DIM, dtype=np.float32)
    if not result.face_landmarks:
        return output

    # 座標換成像素，避免畫面不是正方形時 x、y 比例不同
    points = np.array([[p.x * width, p.y * height] for p in result.face_landmarks[0]], dtype=np.float32)
    center = (points[MOUTH_CORNERS[0]] + points[MOUTH_CORNERS[1]]) / 2
    scale = np.linalg.norm(points[EYE_OUTER[0]] - points[EYE_OUTER[1]]) + 1e-6
    lips = (points[LIPS] - center) / scale

    if result.face_blendshapes:
        output[:N_BLENDSHAPES] = [c.score for c in result.face_blendshapes[0][:N_BLENDSHAPES]]
    output[N_BLENDSHAPES:N_BLENDSHAPES + len(LIPS) * 2] = lips.reshape(-1)
    if result.facial_transformation_matrixes:
        output[-4:-1] = head_angles(result.facial_transformation_matrixes[0])
    output[-1] = 1.0
    return output


def face_job(output_path):
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return output_path, lambda: mp.tasks.vision.FaceLandmarker.create_from_options(options), face_frame


def face_video(input_path, output_path):
    run_landmarkers(input_path, [face_job(output_path)])


def hand_face_video(input_path, hand_output, face_output):
    """手和臉一起跑，影片只解碼一次；不需要的那個傳 None。"""
    jobs = []
    if hand_output is not None:
        jobs.append(hand_job(hand_output))
    if face_output is not None:
        jobs.append(face_job(face_output))
    run_landmarkers(input_path, jobs)


#   0:27 九個點 (鼻、左右肩、左右肘、左右腕、左右髖) 的 (x, y, 信心值)，x、y 除以畫面寬高
#   27   是否偵測到身體
POSE_DIM = 28
YOLO_DEVICE = "0"          # GPU 編號，或 "cpu"
BATCH_SIZE = 32
PREFETCH_BATCHES = 4
USE_HALF = True

PERSON_CONF = 0.5
KEYPOINT_CONF = 0.5
IMAGE_SIZE = 640

POSE_IDS = [0, 5, 6, 7, 8, 9, 10, 11, 12]

# 選人：看完整段影片才決定誰是手語員 (體型大、在畫面中央、大部分時間都在)，再逐格挑位置和他最接近的人。
# 不能跟著「上一格」走：旁邊的新聞畫面有路人時，跟錯一格就會一直跟下去，回不到手語員身上
SIGNER_MIN_IOU = 0.35          # 和手語員平常的框重疊 (IoU) 至少這麼多才算是他；沒有的話這一格當成沒偵測到

IS_CPU = YOLO_DEVICE.lower() == "cpu"
PRECISION_KWARGS = {"quantize": 16} if (USE_HALF and not IS_CPU) else {}
_pose_model = None


def init_pose():
    global _pose_model
    cv2.setNumThreads(1)

    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1)

    _pose_model = YOLO(str(POSE_MODEL))
    dummy = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    _pose_model.predict(source=[dummy], device=YOLO_DEVICE, imgsz=IMAGE_SIZE, verbose=False, **PRECISION_KWARGS)


def people_of(result, width, height):
    """這一格的所有人 → (框 [人數, 4]，九個點 [人數, 9, 3])，座標除以畫面寬高；信心值不夠的點設成 0。"""
    if result.boxes is None or result.keypoints is None or len(result.boxes) == 0 or len(result.keypoints) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, len(POSE_IDS), 3), np.float32)
    boxes = result.boxes.xyxy.cpu().numpy() / [width, height, width, height]
    points = result.keypoints.data.cpu().numpy()
    if points.shape[2] < 3:
        raise ValueError("YOLO Pose 未輸出 Keypoint confidence")
    points = points[:, POSE_IDS].copy()
    points[points[:, :, 2] < KEYPOINT_CONF] = 0.0
    points[:, :, :2] = np.clip(points[:, :, :2] / [width, height], 0.0, 1.0)
    return boxes, points


def box_iou(boxes, box):
    """每個框和 box 的 IoU"""
    w = np.clip(np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0]), 0, None)
    h = np.clip(np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1]), 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return w * h / (area + (box[2] - box[0]) * (box[3] - box[1]) - w * h + 1e-9)


def signer_box(frames):
    """整段影片裡手語員平常的框；沒有人 → None。frames = [people_of 的結果, ...]
    每格先挑「又大又在中央」的人，取中位數 (路人只出現一部分時間，影響不到)；再只用和它重疊的人重算一次。"""
    picks = []
    for boxes, _ in frames:
        if len(boxes):
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            off = np.abs((boxes[:, 0] + boxes[:, 2]) / 2 - 0.5)      # 中心離畫面中央多遠 (左右)，0 ~ 0.5
            picks.append(boxes[int(np.argmax(area * (1 - 2 * np.clip(off, 0, 0.49))))])
    if not picks:
        return None
    picks = np.array(picks)
    box = np.median(picks, 0)
    near = picks[box_iou(picks, box) >= SIGNER_MIN_IOU]
    return np.median(near, 0) if len(near) else box


def select_signer(frames):
    """每格挑出手語員 → (格數, 28)；這一格沒有他就是 0。"""
    out = np.zeros((len(frames), POSE_DIM), dtype=np.float32)
    target = signer_box(frames)
    if target is None:
        return out
    for i, (boxes, points) in enumerate(frames):
        if len(boxes) == 0:
            continue
        overlap = box_iou(boxes, target)
        k = int(np.argmax(overlap))
        if overlap[k] >= SIGNER_MIN_IOU:
            out[i, :27] = points[k].reshape(-1)
            out[i, 27] = float(np.any(points[k][:, 2] > 0))
    return out


def frame_reader(capture, q, stop_event):
    """背景執行緒：持續讀取影片並以批次放入 queue（解碼和推論重疊）。"""
    try:
        batch = []
        while not stop_event.is_set():
            success, frame = capture.read()
            if not success:
                break
            batch.append(frame)
            if len(batch) == BATCH_SIZE:
                q.put(batch)
                batch = []
        if batch:
            q.put(batch)
    finally:
        q.put(None)


def pose_video(input_path, output_path):
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"無法開啟影片：{input_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    q = queue.Queue(maxsize=PREFETCH_BATCHES)
    stop_event = threading.Event()
    reader = threading.Thread(target=frame_reader, args=(capture, q, stop_event), daemon=True)
    reader.start()

    people = []          # 每格的所有人，讀完整段再選
    try:
        while True:
            batch = q.get()
            if batch is None:
                break
            results = _pose_model.predict(source=batch, device=YOLO_DEVICE, imgsz=IMAGE_SIZE,
                                          conf=PERSON_CONF, verbose=False, **PRECISION_KWARGS)
            people += [people_of(result, width, height) for result in results]
    finally:
        stop_event.set()
        # 清空 queue，避免 reader 卡在 put
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        reader.join(timeout=5)
        capture.release()

    if not people:
        raise RuntimeError(f"影片沒有可讀取的 Frame：{input_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, select_signer(people))
