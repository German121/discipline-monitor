"""Положение век с выравниванием глаз. Время закрытия считает Tracker сеанса."""

from dataclasses import dataclass
from threading import Lock

import cv2
import numpy as np

from .detector import Detection, ROOT, session

EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))


def eye_crop(frame, points, indices, size=32):
    a, b = points[indices[0]], points[indices[3]]
    width = float(np.linalg.norm(b - a))
    if width < 7 or not np.isfinite((a, b)).all():
        return None
    center = (a + b) / 2
    # Оба глаза приводятся к горизонтали, включая поворот головы набок.
    direction = (b - a) / width
    normal = np.array([-direction[1], direction[0]])
    half = width * 0.8
    source = np.float32(
        [
            center - half * direction - half * normal,
            center + half * direction - half * normal,
            center - half * direction + half * normal,
        ]
    )
    h, w = frame.shape[:2]
    if not (0 <= center[0] < w and 0 <= center[1] < h):
        return None
    matrix = cv2.getAffineTransform(
        source, np.float32([[0, 0], [size - 1, 0], [0, size - 1]])
    )
    return cv2.warpAffine(frame, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)


def rotated(frame, angle):
    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
    c, s = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(np.ceil(w * c + h * s - 1e-6)), int(np.ceil(h * c + w * s - 1e-6))
    matrix[:, 2] += ((nw - w) / 2, (nh - h) / 2)
    return cv2.warpAffine(frame, matrix, (nw, nh)), cv2.invertAffineTransform(matrix)


@dataclass(frozen=True)
class EyeObservation:
    box: tuple
    probabilities: tuple
    usable: bool = True
    open_reliable: bool = True

    @property
    def closed(self):
        return (
            self.usable
            and len(self.probabilities) == 2
            and min(self.probabilities) >= 0.70
        )

    @property
    def open(self):
        return (
            self.usable
            and self.open_reliable
            and len(self.probabilities) == 2
            and max(self.probabilities) < 0.25
        )

    def detection(self):
        return Detection("sleeping", self.box, min(self.probabilities), "eyes")


class EyeLandmarks:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.lock = mp, Lock()
        self.net = session(ROOT / "models" / "eyes.onnx")
        self.model = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(ROOT / "models" / "face_landmarker.task")
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=4,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                min_face_detection_confidence=0.4,
                min_face_presence_confidence=0.4,
            )
        )

    def _infer(self, frame):
        rgb = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        with self.lock:
            return self.model.detect(rgb)

    @staticmethod
    def _read(result, width, height, inverse, scale):
        faces = []
        for landmarks, matrix in zip(
            result.face_landmarks, result.facial_transformation_matrixes
        ):
            points = np.array([(p.x * width, p.y * height) for p in landmarks])
            if inverse is not None:
                points = cv2.transform(points[None], inverse)[0]
            points /= scale
            if len(points) < 468 or not np.isfinite(points).all():
                continue
            rotation = np.asarray(matrix)[:3, :3]
            pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
            yaw = np.degrees(
                np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))
            )
            faces.append((points, abs(pitch) <= 35 and abs(yaw) <= 35))
        return faces

    def face_data(self, frame):
        h, w = frame.shape[:2]
        k = min(1.0, 960 / max(w, h))
        image = cv2.resize(frame, None, fx=k, fy=k) if k < 1 else frame
        for angle in (0, 60, -60, 90, -90):
            candidate, inverse = (image, None) if not angle else rotated(image, angle)
            ih, iw = candidate.shape[:2]
            faces = self._read(self._infer(candidate), iw, ih, inverse, k)
            if faces:
                return faces
        return []

    def landmarks(self, frame):
        return [points for points, _ in self.face_data(frame)]

    def _observe(self, frame, points, open_reliable):
        h, w = frame.shape[:2]
        crops = [eye_crop(frame, points, ids) for ids in EYES]
        if any(c is None for c in crops):
            return None
        low, high = points.min(axis=0), points.max(axis=0)
        x, y = np.maximum(0, low).astype(int)
        x2, y2 = np.minimum((w - 1, h - 1), high).astype(int)
        if min(x2 - x, y2 - y) < 45:
            return None
        tensor = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32) / 255
        probabilities = self.net.run(None, {"image": tensor})[0]
        if not np.isfinite(probabilities).all():
            return None
        usable = bool(np.all(probabilities[:, 2] < 0.4))
        widths = [np.linalg.norm(points[ids[0]] - points[ids[3]]) for ids in EYES]
        reliable = open_reliable and min(widths) / max(widths) >= 0.65
        observation = EyeObservation(
            tuple(map(int, (x, y, x2, y2))),
            tuple(map(float, probabilities[:, 1])),
            usable,
            bool(reliable),
        )
        strength = (
            float(max(probabilities[:, 0].min(), probabilities[:, 1].min()))
            if usable
            else 0.0
        )
        return observation, strength

    def analyze(self, frame):
        observations = []
        views = {}
        h, w = frame.shape[:2]
        k = min(1.0, 960 / max(w, h))
        image = cv2.resize(frame, None, fx=k, fy=k) if k < 1 else frame
        for points, reliable in self.face_data(frame):
            initial = self._observe(frame, points, reliable)
            candidates = [] if initial is None else [initial]
            axis = points[263] - points[33]
            roll = float(np.degrees(np.arctan2(axis[1], axis[0])))
            if abs(roll) > 30:
                # Сравниваем выпрямленные варианты одного и того же лица.
                # Выбирается наиболее уверенная согласованная оценка обоих глаз.
                center = points.mean(axis=0)
                span = max(np.ptp(points[:, 0]), np.ptp(points[:, 1]))
                for angle in (60, -60, 90, -90):
                    if angle not in views:
                        turned, back = rotated(image, angle)
                        th, tw = turned.shape[:2]
                        views[angle] = self._read(self._infer(turned), tw, th, back, k)
                    near = [
                        v
                        for v in views[angle]
                        if np.linalg.norm(v[0].mean(axis=0) - center) < 0.4 * span
                    ]
                    if near:
                        pts, good = min(
                            near,
                            key=lambda v: np.linalg.norm(v[0].mean(axis=0) - center),
                        )
                        result = self._observe(frame, pts, good)
                        if result is not None:
                            candidates.append(result)
            if candidates:
                observations.append(max(candidates, key=lambda item: item[1])[0])
        return observations

    def detect(self, frame):
        return [o.detection() for o in self.analyze(frame) if o.closed]
