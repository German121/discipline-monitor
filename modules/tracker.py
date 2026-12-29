"""Отдельный трек на объект. Время события не включает запас записи."""

import math
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from .detector import LABELS, annotate, overlap
from .faces import UNKNOWN, identify, photo


@dataclass(frozen=True)
class Settings:
    confidence: float = 0.30
    buffer: int = 2
    stride: int = 4
    minimum: float = 2.0
    similarity: float = 0.363
    classes: tuple = tuple(LABELS)
    eye_seconds: float = 2.0


@dataclass
class Event:
    id: int
    kind: str
    start: float
    end: float
    score: float
    clip: Path
    snapshot: bytes
    person: str = UNKNOWN
    similarity: float | None = None
    portrait: bytes | None = None
    state: str = "Идёт"

    @property
    def duration(self):
        return max(0.0, self.end - self.start)


class Clip:
    """PTS каждого кадра сохраняет скорость при неравномерном вводе WebRTC."""

    def __init__(self, path, size, fps, start):
        self.start, self.prev, self.size = start, -1, size
        self.file = av.open(str(path), "w", format="mp4")
        self.stream = self.file.add_stream(
            "libx264", rate=Fraction(fps).limit_denominator(1001)
        )
        self.stream.width, self.stream.height = size
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {
            "preset": "ultrafast",
            "crf": "24",
            "tune": "zerolatency",
        }
        self.stream.thread_count = 1
        self.tick = Fraction(1, 90000)
        self.stream.time_base = self.stream.codec_context.time_base = self.tick

    def write(self, frame, t):
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size)
        v = av.VideoFrame.from_ndarray(frame, format="bgr24")
        v.pts = max(self.prev + 1, round((t - self.start) * 90000))
        self.prev, v.time_base = v.pts, self.tick
        for packet in self.stream.encode(v):
            self.file.mux(packet)

    def close(self):
        try:
            for packet in self.stream.encode():
                self.file.mux(packet)
        finally:
            self.file.close()


@dataclass
class Track:
    kind: str
    box: tuple
    start: float
    last: float
    peak: float = 0.0
    snapshot: bytes = b""
    samples: list = field(default_factory=list)
    gap: float | None = None
    clip: Clip | None = None
    event: Event | None = None
    next_sample: float = 0.0
    period: float = 0.35
    evidence: str = ""
    observations: int = 0
    opening: float | None = None
    open_hits: int = 0


def match_cost(track, detection, elapsed=0.0):
    a, b = track.box, detection.box
    dist = math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2
    scale = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 15)
    iou = overlap(a, b)
    # При редких кадрах поднятая к лицу кружка может за один шаг
    # сместиться по вертикали на полторы высоты самой кружки.
    dx = abs(a[0] + a[2] - b[0] - b[2]) / 2
    lift = (
        track.kind in ("drink", "food", "phone_usage")
        and elapsed >= 0.25
        and dx < 0.70 * scale
        and dist <= min(2.0, 0.85 + 2.2 * elapsed) * scale
    )
    if iou >= 0.12 or dist <= 0.85 * scale or lift:
        return -iou, dist
    return None


class Tracker:
    def __init__(self, folder, settings, model=None, students=None):
        self.settings, self.folder = settings, Path(folder)
        self.model, self.students = model, students or {}
        self.recent = deque()
        self.tracks, self.tails, self.finished = [], [], []
        self.number = 0
        self.size = None
        self.latest = 0.0

    def _open(self, track, fps):
        self.number += 1
        path = self.folder / f"event_{self.number:03d}.mp4"
        track.event = Event(
            self.number,
            track.kind,
            track.start,
            track.last,
            track.peak,
            path,
            track.snapshot,
        )
        # Подхватываем кадры до первого срабатывания и до подтверждения события.
        before = [(t, jpg) for t, jpg in self.recent if t >= track.start - 2]
        first = before[0][0] if before else track.start
        track.clip = Clip(path, self.size, fps, first)
        for when, jpg in before:
            track.clip.write(
                cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), when
            )

    def _hit(self, tr, det, t, frame, fps):
        tr.box, tr.last, tr.gap = det.box, t, None
        tr.observations += 1
        tr.opening, tr.open_hits = None, 0
        if det.score > tr.peak:
            tr.peak = det.score
            tr.snapshot = photo(annotate(frame, [det]))
        if self.model and t >= tr.next_sample:
            tr.samples.append((photo(frame), det.box))
            tr.next_sample = t + tr.period
            if len(tr.samples) >= 24:
                tr.samples = tr.samples[::2]
                tr.period *= 2
        minimum = (
            self.settings.eye_seconds
            if tr.kind == "sleeping"
            else self.settings.minimum
        )
        enough = tr.kind != "sleeping" or tr.observations >= 3
        if tr.event is None and enough and t - tr.start >= minimum - 1e-6:
            self._open(tr, fps)
        if tr.event:
            tr.event.end, tr.event.score, tr.event.snapshot = t, tr.peak, tr.snapshot

    def _end(self, tr, when):
        if tr.event:
            tr.event.end = when
            tr.event.state = "Буфер"
            self.tails.append(tr)

    def _finalize(self, tr):
        tr.clip.close()
        e = tr.event
        e.person, e.similarity, e.portrait = identify(
            self.model, self.students, tr.samples, tr.kind, self.settings.similarity
        )
        e.state = "Готово"
        self.finished.append(e)

    def _expired(self, tr, t, fps):
        if tr.kind == "sleeping":
            cadence = self.settings.stride / max(0.5, fps)
            limit = max(1.5, min(4.0, 3.5 * cadence))
            grace = max(0.55, min(1.5, 1.1 * cadence))
            return t - tr.last > limit or (tr.gap is not None and t - tr.gap >= grace)
        if tr.gap is None:
            return False
        if tr.event:
            # На медленной камере между двумя кадрами проходит до секунды.
            # Отсчёт ведём с первого кадра без объекта.
            return t - tr.gap >= min(self.settings.buffer, 2.0) - 1e-6
        grace = max(0.30, 2.2 * self.settings.stride / fps)
        return t - tr.last >= min(self.settings.buffer, grace, 1.0) - 1e-6

    def _update(self, t, frame, detections, fps):
        pairs = []
        for i, tr in enumerate(self.tracks):
            if self._expired(tr, t, fps):
                continue
            for j, det in enumerate(detections):
                if tr.kind == det.kind and (tr.kind == "sleeping" or tr.evidence == det.evidence):
                    cost = match_cost(tr, det, t - tr.last)
                    if cost is not None:
                        pairs.append((*cost, i, j))
        assigned, used = set(), set()
        for _, _, i, j in sorted(pairs):
            if i not in assigned and j not in used:
                self._hit(self.tracks[i], detections[j], t, frame, fps)
                assigned.add(i)
                used.add(j)
        surviving = []
        for i, tr in enumerate(self.tracks):
            if i not in assigned:
                if tr.gap is None:
                    tr.gap = t
                if self._expired(tr, t, fps):
                    self._end(tr, tr.gap)
                    continue
            surviving.append(tr)
        self.tracks = surviving
        for j, det in enumerate(detections):
            if j not in used:
                tr = Track(det.kind, det.box, t, t, evidence=det.evidence)
                self.tracks.append(tr)
                self._hit(tr, det, t, frame, fps)

    def push(self, frame, t, detections, fps):
        self.latest = t
        if self.size is None:
            w, h = frame.shape[1::-1]
            self.size = (w - w % 2, h - h % 2)
        if detections is not None:
            self._update(t, frame, detections, fps)
        for tr in self.tracks:
            if tr.clip:
                tr.clip.write(frame, t)
        for tr in self.tails[:]:
            if t - tr.event.end <= self.settings.buffer + 1e-6:
                tr.clip.write(frame, t)
            else:
                self.tails.remove(tr)
                self._finalize(tr)
        self.recent.append((t, photo(frame)))
        while (
            self.recent
            and t - self.recent[0][0]
            > max(self.settings.minimum, self.settings.eye_seconds) + 2.3
        ):
            self.recent.popleft()

    def close(self, t):
        for track in self.tracks:
            self._end(track, track.gap if track.gap is not None else t)
        self.tracks.clear()
        while self.tails:
            self._finalize(self.tails.pop(0))
        self.recent.clear()

    def confirmed(self, detection):
        return any(
            tr.event is not None
            and tr.gap is None
            and tr.kind == detection.kind
            and (tr.kind == "sleeping" or tr.evidence == detection.evidence)
            and tr.box == detection.box
            for tr in self.tracks
        )

    def open_eyes(self, opened, t):
        """Открытие сбрасывает ожидание. Два наблюдения завершают начатое событие."""
        surviving = []
        for tr in self.tracks:
            if tr.kind == "sleeping" and any(match_cost(tr, d) is not None for d in opened):
                if tr.event is None:
                    continue
                if tr.opening is None:
                    tr.opening, tr.open_hits = t, 0
                tr.open_hits += 1
                tr.gap = tr.opening
                if tr.open_hits >= 2 and t-tr.opening >= .25:
                    self._end(tr, tr.opening)
                    continue
                surviving.append(tr)
            else:
                tr.opening, tr.open_hits = None, 0
                surviving.append(tr)
        self.tracks = surviving

    def events(self):
        active = [tr.event for tr in self.tracks + self.tails if tr.event]
        return sorted(self.finished + active, key=lambda e: e.id)
