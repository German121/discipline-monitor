"""Регистрация и поиск ближайшего лица на кадрах с подтверждённой детекцией."""

import math
import pickle
from dataclasses import dataclass
from io import BytesIO
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps

from .arcface import ArcFace
from .weights import face_paths

UNKNOWN = "Неизвестный"


def unit(vector):
    v = np.asarray(vector, dtype=np.float32).ravel()
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-7:
        raise ValueError("Некорректный вектор лица.")
    return v / length


def check_name(name):
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
        raise ValueError("Укажите имя от 1 до 60 символов.")
    name = name.strip()
    if not name.isprintable() or name[0] in "=+-@" or name == UNKNOWN:
        raise ValueError("Используйте имя или условный номер участника.")
    return name


@dataclass
class Student:
    vector: np.ndarray
    preview: bytes | None = None
    count: int = 0


# Файл преподавателя содержит словарь «имя -> numpy.ndarray».
# Восстанавливаем только числовые векторы, не объекты произвольных классов.
def from_buffer(data, dtype, shape, order="C"):
    if (
        not isinstance(data, (bytes, bytearray))
        or not isinstance(dtype, np.dtype)
        or dtype.kind != "f"
        or dtype.itemsize not in (2, 4, 8)
        or shape not in [(128,), (512,), (1, 128), (1, 512)]
    ):
        raise ValueError("Нужны векторы SFace или ArcFace.")
    return np.frombuffer(data, dtype=dtype).reshape(shape).ravel().copy()


class Array:
    def __setstate__(self, state):
        _version, shape, dtype, _, data = state
        self.value = from_buffer(data, dtype, shape)


def restore_array(subtype, shape, code):
    if subtype is not Array:
        raise ValueError("Некорректный тип массива.")
    return Array()


class GalleryReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return Array if name == "ndarray" else np.dtype
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return restore_array
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return from_buffer
        raise pickle.UnpicklingError("В базе разрешены только массивы NumPy.")


def read_db(data):
    if len(data) > 2_000_000:
        raise ValueError("Размер базы ограничен 2 МБ.")
    try:
        raw = GalleryReader(BytesIO(data)).load()
        if not isinstance(raw, dict) or not 1 <= len(raw) <= 500:
            raise ValueError
        result = {}
        for name, arr in raw.items():
            key = check_name(name)
            arr = arr.value if isinstance(arr, Array) else arr
            if not isinstance(arr, np.ndarray) or arr.size not in (128, 512) or key in result:
                raise ValueError
            result[key] = Student(unit(arr))
        if len({s.vector.size for s in result.values()}) != 1:
            raise ValueError
        return result
    except Exception as exc:
        raise ValueError("Проверьте базу. Нужен словарь имён и векторов одной модели.") from exc


def dump_db(gallery):
    return pickle.dumps({n: s.vector for n, s in gallery.items()}, protocol=4)


class SFace:
    def __init__(self, detector, recognizer):
        self.det = cv2.FaceDetectorYN.create(
            "onnx", np.fromfile(detector, np.uint8), np.empty(0, np.uint8), (640, 640), 0.65, 0.3
        )
        self.rec = cv2.FaceRecognizerSF.create(
            "onnx", np.fromfile(recognizer, np.uint8), np.empty(0, np.uint8)
        )
        self.lock = Lock()

    def find(self, image):
        h, w = image.shape[:2]
        k = min(1.0, 640 / max(h, w))
        small = cv2.resize(image, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        with self.lock:
            self.det.setInputSize(small.shape[1::-1])
            _, rows = self.det.detect(small)
        faces = []
        if rows is not None:
            for row in rows:
                row[:14] /= k
                x, y, width, height = row[:4]
                faces.append(((x, y, x + width, y + height), row, float(row[-1])))
        return faces

    def embedding(self, image, face):
        with self.lock:
            crop = self.rec.alignCrop(image, face[1])
            return self.rec.feature(crop).ravel().copy()


def face_model(dim):
    return (SFace if dim == 128 else ArcFace)(*face_paths(dim))


def crop_of(frame, face):
    x, y, r, b = map(round, face[0])
    return frame[max(0, y) : max(0, b), max(0, x) : max(0, r)]


def photo(frame):
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 91])[1].tobytes()


def register(model, images):
    if not 1 <= len(images) <= 10:
        raise ValueError("Выберите от 1 до 10 снимков одного человека.")
    vectors, preview = [], None
    for i, data in enumerate(images, 1):
        with Image.open(BytesIO(data)) as src:
            if src.width * src.height > 18_000_000 or min(src.size) < 60:
                raise ValueError("Нужен снимок до 18 Мп с хорошо видимым лицом.")
            img = ImageOps.exif_transpose(src).convert("RGB")
            img.thumbnail((1920, 1920))
            frame = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        faces = model.find(frame)
        if len(faces) != 1:
            raise ValueError(f"Снимок №{i}. Найдено лиц — {len(faces)}. Требуется ровно одно.")
        crop = crop_of(frame, faces[0])
        if min(crop.shape[:2]) < 55:
            raise ValueError(f"Снимок №{i}. Лицо слишком далеко от камеры.")
        vectors.append(unit(model.embedding(frame, faces[0])))
        if preview is None:
            preview = photo(crop)
    return Student(unit(np.mean(vectors, axis=0)), preview, len(vectors))


def nearest(faces, box, kind, width_min=55):
    x1, y1, x2, y2 = box
    px, py = (x1 + x2) / 2, y1 + (y2 - y1) * (0.25 if kind == "sleeping" else 0.5)
    candidates = []
    for face in faces:
        x, y, r, b = face[0]
        d = math.hypot(px - (x + r) / 2, py - (y + b) / 2)
        if min(r - x, b - y) >= width_min and d <= 3 * (r - x) and face[2] >= 0.60:
            candidates.append((d, face))
    candidates.sort(key=lambda pair: pair[0])
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 12):
        return None
    return candidates[0][1]


def identify(model, students, samples, kind, threshold):
    if model is None or not students:
        return UNKNOWN, None, None
    matches = []
    for jpeg, box in samples:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        face = nearest(model.find(frame), box, kind)
        if face is None:
            continue
        crop = crop_of(frame, face)
        if (
            not crop.size
            or cv2.Laplacian(
                cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (96, 96)), cv2.CV_64F
            ).var()
            < 40
        ):
            continue
        emb = unit(model.embedding(frame, face))
        scores = sorted(
            ((float(np.clip(s.vector @ emb, -1, 1)), name) for name, s in students.items()),
            reverse=True,
        )
        score, name = scores[0]
        if score < threshold or (len(scores) > 1 and score - scores[1][0] < 0.04):
            name = UNKNOWN
        matches.append((name, score, crop.copy()))
    if not matches:
        return UNKNOWN, None, None
    # Решаем по большинству подходящих кадров, при неоднозначности оставляем неизвестным.
    from collections import Counter

    name, count = Counter(m[0] for m in matches).most_common(1)[0]
    if 2 * count <= len(matches):
        return UNKNOWN, None, None
    _, score, crop = max((m for m in matches if m[0] == name), key=lambda m: m[1])
    return name, round(score, 3), photo(crop)
