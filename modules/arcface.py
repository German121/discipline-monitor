# По материалам проектной работы № 6, часть 2, п. 7.3.
"""Модели InsightFace (buffalo_l) без пакета insightface: те же лица и те же эмбеддинги, что у FaceAnalysis()."""

import cv2
import numpy as np

from .detector import session

# Положение пяти точек лица (глаза, нос, уголки рта) на выровненном изображении 112×112, как в insightface
ARCFACE_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def similarity_transform(src, dst):
    """Поворот, масштаб и сдвиг, переводящие точки src в dst (метод Умеямы, как в insightface)."""
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.array([1.0, -1.0 if np.linalg.det(cov) < 0 else 1.0])
    rotation = u @ np.diag(d) @ vt
    scale = (s * d).sum() / src_c.var(0).sum()
    shift = dst_mean - scale * rotation @ src_mean
    return np.hstack([scale * rotation, shift[:, None]])


class ArcFace:
    def __init__(self, detector_path, recognizer_path):
        self.detector = session(detector_path)  # SCRFD
        self.recognizer = session(recognizer_path)  # ArcFace

    def find(self, image, size=640, threshold=0.5):
        """Лица: список (рамка x1, y1, x2, y2, пять точек лица 5×2, уверенность)."""
        h, w = image.shape[:2]
        scale = size / max(h, w)
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[: int(h * scale), : int(w * scale)] = cv2.resize(image, (int(w * scale), int(h * scale)))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        out = self.detector.run(None, {self.detector.get_inputs()[0].name: blob})
        boxes, points, scores = [], [], []
        for i, stride in enumerate([8, 16, 32]):
            score = out[i].ravel()
            side = size // stride
            centers = np.stack(np.mgrid[:side, :side][::-1], axis=-1).reshape(-1, 2) * stride
            centers = np.repeat(centers, 2, axis=0).astype(np.float32)
            keep = score >= threshold
            c, d, k = centers[keep], out[i + 3][keep] * stride, out[i + 6][keep] * stride
            boxes.append(
                np.stack(
                    [c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], 1
                )
            )
            points.append(c[:, None, :] + k.reshape(-1, 5, 2))
            scores.append(score[keep])
        boxes, points, scores = (
            np.concatenate(boxes) / scale,
            np.concatenate(points) / scale,
            np.concatenate(scores),
        )
        keep = cv2.dnn.NMSBoxes(
            [[a, b, c - a, d - b] for a, b, c, d in boxes.tolist()], scores.tolist(), threshold, 0.4
        )
        return [(boxes[j], points[j], float(scores[j])) for j in np.array(keep).ravel()]

    def embedding(self, image, face):
        """Эмбеддинг ArcFace (512 чисел) — то же, что face.embedding в insightface."""
        aligned = cv2.warpAffine(
            image, similarity_transform(face[1], ARCFACE_POINTS), (112, 112), borderValue=0.0
        )
        blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        return self.recognizer.run(None, {self.recognizer.get_inputs()[0].name: blob})[0][0]
