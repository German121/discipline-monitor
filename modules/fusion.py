"""YOLO26s для общих объектов, YOLO26n для занятия, MobileNetV3 для уточнения класса."""

import cv2
import numpy as np

from .detector import LABELS, ROOT, Detection, Detector, overlap, session
from .eyes import EyeLandmarks

CLASSES = ("phone_usage", "drink", "food", "other")
GROUP = {
    "cell phone": "phone_usage",
    **dict.fromkeys(("cup", "wine glass", "bottle"), "drink"),
    **dict.fromkeys(
        (
            "banana",
            "apple",
            "sandwich",
            "orange",
            "broccoli",
            "carrot",
            "hot dog",
            "pizza",
            "donut",
            "cake",
        ),
        "food",
    ),
    **dict.fromkeys(("remote", "mouse", "book", "bowl", "toothbrush"), "other"),
}


def crop(image, box):
    # Такой же запас по краям и та же форма, что при обучении классификатора.
    x, y, x2, y2 = box
    w, h = x2 - x, y2 - y
    cx, cy = (x2 + x) / 2, (y2 + y) / 2
    rw, rh = 0.65 * max(w, 0.68 * h), 0.65 * max(h, 0.68 * w)
    roi = image[
        max(0, round(cy - rh)) : round(cy + rh), max(0, round(cx - rw)) : round(cx + rw)
    ]
    return cv2.resize(roi, (160, 160))[:, :, ::-1]


def nearby(box, people):
    x, y, x2, y2 = box
    cx, cy = (x + x2) / 2, (y + y2) / 2
    for p in people:
        left, top, right, bottom = p.box
        pad = 0.18 * (right - left)
        if left - pad <= cx <= right + pad and top - pad <= cy <= bottom + pad:
            return True
    return False


def duplicate(a, b):
    if overlap(a, b) > 0.38:
        return True
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    areas = [(x2 - x) * (y2 - y) for x, y, x2, y2 in (a, b)]
    return w * h > 0.8 * min(areas)


def same_person(box, face, people):
    cx, cy = (face[0]+face[2])/2, (face[1]+face[3])/2
    if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
        return True
    if not people:
        return False
    parent = max(people, key=lambda p: overlap(box, p.box))
    x, y, x2, y2 = parent.box
    return overlap(box, parent.box) > .24 and x <= cx <= x2 and y <= cy <= y2


def classify(kind, score, probs, original, supported=False):
    # Итоговый балл нужен для выбора рамки, он не измеряет вероятность нарушения.
    index = int(np.argmax(probs))
    top, label = float(probs[index]), CLASSES[index]
    support = float(probs[CLASSES.index(kind)])
    if kind == "other":
        if label == "other" or top < 0.97 or score < 0.40:
            return None
        return label, 0.60 * top + 0.18 * score
    if original:
        # На незнакомом фоне детектор занятия ошибается чаще. Для его рамки
        # требуется подтверждение классификатора или другого детектора.
        if label != kind and label != "other" and top > 0.94 and score > 0.45:
            return label, 0.60 * top + 0.20 * score
        confirmed = supported and score >= 0.50 and top < 0.90
        if not confirmed and not (
            (score >= 0.20 and support >= 0.65)
            or (score >= 0.12 and support >= 0.78)
            or (score >= 0.65 and support >= 0.35)
        ):
            return None
        return kind, 0.72 * score + 0.28 * support
    if label == "other" and top > 0.46 and (score < 0.60 or top > 0.80):
        return None
    if score < 0.24 and (score < 0.13 or support < 0.88):
        return None
    if label != kind and label != "other" and top > 0.95 and score < 0.40:
        return label, 0.60 * top + 0.20 * score
    return kind, 0.75 * score + 0.25 * max(0.48, support)


def distinguish_meal(result, pair, threshold=0.90):
    if result is None or result[0] not in ("food", "drink") or pair is None:
        return result
    if len(pair) != 3 or not np.isfinite(pair).all():
        return result
    index = int(np.argmax(pair))
    if index == 2 or pair[index] < threshold:
        return result
    # Дополнительная проверка уточняет тип уже найденного предмета.
    # Оценка рамки и количество найденных предметов сохраняются.
    return ("drink", "food")[index], result[1]


class ClassroomDetector:
    def __init__(self):
        self.eyes = EyeLandmarks()
        self.lesson = Detector()
        self.general = Detector(ROOT / "models" / "coco.onnx", ("person", *GROUP))
        self.verifier = session(ROOT / "models" / "objects.onnx")
        self.food_verifier = session(ROOT / "models" / "food.onnx")

    def detect(self, frame, confidence, enabled):
        general = self.general.detect(frame, 0.06, (*GROUP, "person"))
        lesson = self.lesson.detect(frame, 0.065, LABELS)
        detections = self.combine(frame, general, lesson, confidence, enabled)
        if "sleeping" in enabled:
            observations = self.eyes.analyze(frame)
            closed = [eye.detection() for eye in observations if eye.closed]
            people = [d for d in general if d.kind == "person" and d.score >= .25]
            detections = [
                d
                for d in detections
                if d.kind != "sleeping"
                or not any(
                    same_person(d.box, eye.box, people)
                    and (eye.closed or eye.open)
                    for eye in observations
                )
            ]
            detections.extend(closed)
            detections.extend(
                Detection("eyes_open", eye.box, 1-min(eye.probabilities), "eyes")
                for eye in observations if eye.open
            )
        return detections

    def combine(self, frame, general, lesson, confidence, enabled):
        people = [d for d in general if d.kind == "person" and d.score >= 0.25][:12]
        out = people.copy()
        if "sleeping" in enabled:
            out.extend(
                d
                for d in lesson
                if d.kind == "sleeping"
                and d.score >= max(0.49, confidence)
                and any(overlap(d.box, person.box) > 0.24 for person in people)
            )
        candidates = []
        for detections, original in ((general, False), (lesson, True)):
            for d in detections:
                kind = d.kind if original else GROUP.get(d.kind)
                if kind not in CLASSES or (kind == "other" and d.score < 0.14):
                    continue
                x, y, x2, y2 = d.box
                if min(x2 - x, y2 - y) < 9:
                    continue
                candidates.append((d, kind, original))
        if not candidates:
            return out
        # Сначала сравниваем баллы обеих моделей, потом убираем повторные рамки.
        ranked = sorted(candidates, key=lambda item: -item[0].score)
        candidates = []
        for d, kind, original in ranked:
            if any(
                kind == k and overlap(d.box, prev.box) > 0.75
                for prev, k, _ in candidates
            ):
                continue
            candidates.append((d, kind, original))
            if len(candidates) == 10:
                break
        batch = np.stack([crop(frame, d.box) for d, _, _ in candidates])
        tensor = np.ascontiguousarray(batch.transpose(0, 3, 1, 2), np.float32)
        outputs = self.verifier.run(None, {"image": tensor})
        probs = outputs[0].copy()
        pair_probs = outputs[1] if len(outputs) > 1 else None
        food_indices = [
            i for i, (_, kind, _) in enumerate(candidates) if kind == "food"
        ]
        food_model = getattr(self, "food_verifier", None)
        if food_indices and food_model is not None:
            probs[food_indices] = food_model.run(None, {"image": tensor[food_indices]})[
                0
            ]
        objects = []
        for index, ((d, kind, original), prob) in enumerate(zip(candidates, probs)):
            supported = original and any(
                alt.kind in GROUP and alt.score >= 0.25 and duplicate(d.box, alt.box)
                for alt in general
            )
            result = classify(kind, d.score, prob, original, supported)
            result = distinguish_meal(
                result, None if pair_probs is None else pair_probs[index]
            )
            if result is not None and result[1] >= confidence:
                objects.append(Detection(result[0], d.box, result[1]))
        keep = []
        for d in sorted(objects, key=lambda item: -item.score):
            if not any(duplicate(d.box, prev.box) for prev in keep):
                keep.append(d)
        return out + [d for d in keep if d.kind in enabled]
