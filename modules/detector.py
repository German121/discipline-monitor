"""YOLO26 в формате ONNX. Вход квадратный, координаты на выходе в исходном кадре."""

import ast
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ort.disable_telemetry_events()

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"phone_usage": "Телефон", "sleeping": "Сон", "drink": "Напиток", "food": "Еда"}
COLORS = {
    "phone_usage": (90, 180, 255),
    "sleeping": (244, 157, 211),
    "drink": (255, 203, 75),
    "food": (161, 227, 64),
    "person": (255, 200, 95),
}
TAGS = {"phone_usage": "Phone", "sleeping": "Sleep", "drink": "Drink", "food": "Food", "person": "Person"}
DISPLAY = {**LABELS, "person": "Человек"}


@dataclass(frozen=True)
class Detection:
    kind: str
    box: tuple
    score: float
    evidence: str = ""


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / max(1, area)


class Detector:
    def __init__(self, path=ROOT / "models" / "best.onnx", labels=LABELS):
        self.net = session(path)
        inp = self.net.get_inputs()[0]
        self.input, self.size = inp.name, inp.shape[-1]
        self.names = ast.literal_eval(self.net.get_modelmeta().custom_metadata_map["names"])
        if not set(labels).issubset(self.names.values()) or self.net.get_outputs()[0].shape[-1] != 6:
            raise ValueError("Проверьте классы и формат выхода детектора.")

    def detect(self, image, confidence, enabled):
        h, w = image.shape[:2]
        k = self.size / max(h, w)
        rw, rh = max(1, round(k * w)), max(1, round(k * h))
        left, top = (self.size - rw) // 2, (self.size - rh) // 2
        square = np.full((self.size, self.size, 3), 114, np.uint8)
        square[top : top + rh, left : left + rw] = cv2.resize(image, (rw, rh))
        blob = np.ascontiguousarray(square[:, :, ::-1].transpose(2, 0, 1)[None], np.float32)
        blob /= 255
        rows = self.net.run(None, {self.input: blob})[0][0]
        found = []
        for x1, y1, x2, y2, score, idx in rows[rows[:, 4] >= confidence]:
            kind = self.names[int(idx)]
            if kind not in enabled:
                continue
            box = (
                max(0, round((x1 - left) / k)),
                max(0, round((y1 - top) / k)),
                min(w, round((x2 - left) / k)),
                min(h, round((y2 - top) / k)),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            # Две почти одинаковые рамки не должны создавать две записи в журнале.
            if not any(d.kind == kind and overlap(box, d.box) > 0.60 for d in found):
                found.append(Detection(kind, box, float(score)))
        return found


def annotate(image, detections):
    out = image.copy()
    for d in detections:
        x, y, x2, y2 = d.box
        color = COLORS[d.kind]
        text = "Sleep" if d.kind == "sleeping" else f"{TAGS[d.kind]}  {d.score:.0%}"
        scale = max(0.45, min(0.9, image.shape[1] / 1480))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        tx = max(0, min(x, image.shape[1] - tw - 15))
        ty = y if y >= th + 16 else min(image.shape[0], y + th + 16)
        cv2.rectangle(out, (x, y), (x2, y2), color, 3, cv2.LINE_AA)
        cv2.rectangle(out, (tx, ty - th - 15), (tx + tw + 14, ty), color, -1)
        cv2.putText(
            out, text, (tx + 7, ty - 7), cv2.FONT_HERSHEY_SIMPLEX, scale, (22, 32, 30), 2, cv2.LINE_AA
        )
    return out
