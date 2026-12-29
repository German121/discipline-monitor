"""Проверка закрытия обоих глаз. Таймеры находятся в Tracker каждого сеанса."""

from threading import Lock

import cv2
import numpy as np

from .detector import Detection, ROOT

EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))


def eye_ratio(points, indices):
    a, b, c, d, e, f = points[list(indices)]
    width = np.linalg.norm(a - d)
    if width < 7:
        return None
    return float((np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * width))


def frontal(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return False
    rotation = matrix[:3, :3]
    if np.linalg.det(rotation) <= 1e-6:
        return False
    pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
    yaw = np.degrees(
        np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))
    )
    return abs(pitch) <= 18 and abs(yaw) <= 25


def closed_faces(result, width, height):
    detections = []
    for landmarks, blendshapes, matrix in zip(
        result.face_landmarks,
        result.face_blendshapes,
        result.facial_transformation_matrixes,
    ):
        if not frontal(matrix):
            continue
        points = np.array([(p.x * width, p.y * height) for p in landmarks])
        if len(points) < 468 or not np.isfinite(points).all():
            continue
        scores = {b.category_name: float(b.score) for b in blendshapes}
        blink = min(scores.get("eyeBlinkLeft", 0), scores.get("eyeBlinkRight", 0))
        ratios = [eye_ratio(points, ids) for ids in EYES]
        # Нужны два видимых глаза, подтверждение модели и узкая щель век.
        if blink < 0.55 or any(r is None or r > 0.20 for r in ratios):
            continue
        low, high = points.min(axis=0), points.max(axis=0)
        x, y = np.maximum(0, low).astype(int)
        x2, y2 = np.minimum((width - 1, height - 1), high).astype(int)
        if x2 - x < 45 or y2 - y < 45:
            continue
        detections.append(
            Detection("sleeping", (int(x), int(y), int(x2), int(y2)), blink, "eyes")
        )
    return detections


class EyeLandmarks:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.lock = mp, Lock()
        self.model = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(ROOT / "models" / "face_landmarker.task")
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=4,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
            )
        )

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 960 / max(width, height))
        image = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        )
        # IMAGE не переносит состояние лица между посетителями приложения.
        with self.lock:
            result = self.model.detect(image)
        return closed_faces(result, width, height)
