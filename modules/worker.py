"""Фоновая обработка. Здесь нет вызовов Streamlit и доступа к session_state."""

import logging
import math
from collections import deque
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock, Thread
from time import monotonic

import av
import cv2
import numpy as np

from .detector import annotate
from .fusion import nearby
from .source import open_video, prepare
from .tracker import Tracker


class Monitor:
    def __init__(self, detector, settings, model=None, students=None, source="Файл"):
        self.temp = TemporaryDirectory(prefix="lesson_")
        self.folder = Path(self.temp.name)
        self.settings = settings
        self.detector, self.source = detector, source
        self.tracker = Tracker(self.folder, settings, model, dict(students or {}))
        self.lock, self.processing = RLock(), RLock()
        self.stop = Event()
        self.status, self.error = "Подключение", ""
        self.running = True
        self.fps, self.frames, self.total, self.inferences = 25.0, 0, 0, 0
        self.last, self.recent, self.first = None, deque(maxlen=40), None
        self.t, self.last_publish, self.heartbeat = 0.0, 0.0, monotonic()
        self.detections, self.events = [], []
        self.preview = self.private_preview = None
        self.shape = None
        self.worker = None

    def snapshot(self):
        with self.lock:
            self.heartbeat = monotonic()
            return {
                "events": self.events.copy(),
                "frames": self.frames,
                "total": self.total,
                "t": self.t,
                "status": self.status,
                "error": self.error,
                "running": self.running,
                "image": self.preview,
                "hidden": self.private_preview,
                "samples": self.inferences,
                "people": sum(d.kind == "person" for d in self.detections),
            }

    def _publish(self, image, raw, t, now):
        encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[
            1
        ].tobytes()
        scheme = np.full_like(raw, (48, 42, 24))
        h, w = raw.shape[:2]
        step = max(32, w // 16)
        for i in range(0, w, step):
            cv2.line(scheme, (i, 0), (i, h), (62, 55, 37))
        for j in range(0, h, step):
            cv2.line(scheme, (0, j), (w, j), (62, 55, 37))
        hidden = cv2.imencode(".jpg", annotate(scheme, self.detections))[1].tobytes()
        with self.lock:
            self.t, self.last_publish = t, now
            self.preview, self.private_preview = encoded, hidden
            self.events = [copy(e) for e in self.tracker.events()]

    def process(self, raw, t, camera=False):
        if self.shape is None:
            w, h = raw.shape[1::-1]
            scale = min(1.0, 1280 / max(h, w))
            self.shape = (
                max(2, int(w * scale) // 2 * 2),
                max(2, int(h * scale) // 2 * 2),
            )
        if raw.shape[1::-1] != self.shape:
            raw = cv2.resize(raw, self.shape, interpolation=cv2.INTER_AREA)
        current = None
        if self.frames % self.settings.stride == 0:
            current = self.detector.detect(
                raw, self.settings.confidence, self.settings.classes
            )
            opened = [d for d in current if d.kind == "eyes_open"]
            self.tracker.open_eyes(opened, t)
            self.detections = [d for d in current if d.kind != "eyes_open"]
            # Рамка человека нужна для показа и привязки предмета, это не событие.
            people = [d for d in current if d.kind == "person"]
            current = [
                d
                for d in current
                if d.kind in self.settings.classes
                and (not people or nearby(d.box, people))
            ]
            self.inferences += 1
        self.tracker.push(raw, t, current, self.fps)
        # Подпись «Сон» появляется после подтверждения длительности.
        self.detections = [
            d
            for d in self.detections
            if d.kind != "sleeping" or self.tracker.confirmed(d)
        ]
        self.frames += 1
        self.last = t
        now = monotonic()
        display = None
        if camera or now - self.last_publish > 0.16 or self.frames == self.total:
            display = annotate(raw, self.detections)
            if now - self.last_publish > 0.16 or self.frames == self.total:
                self._publish(display, raw, t, now)
        return display

    def _clock(self, now):
        if self.first is None:
            self.first = now
        self.recent.append(now)
        if len(self.recent) > 1:
            dt = (now - self.recent[0]) / (len(self.recent) - 1)
            self.fps = max(1.0, min(60.0, 1 / max(0.001, dt)))
        return now - self.first

    def callback(self, frame):
        now = monotonic()
        with self.processing:
            if not self.running or self.stop.is_set():
                return frame
            try:
                self.status = "Камера включена"
                result = self.process(
                    frame.to_ndarray(format="bgr24"), self._clock(now), True
                )
                packet = av.VideoFrame.from_ndarray(result, format="bgr24")
                packet.pts, packet.time_base = frame.pts, frame.time_base
                return packet
            except Exception as exc:
                logging.getLogger(__name__).error(
                    "Ошибка обработки (%s)", type(exc).__name__
                )
                self.error = (
                    "Ошибка обработки камеры. Проверьте подключение и доступ к моделям."
                )
                self.finish()
                return frame

    def launch(self, source):
        self.worker = Thread(
            target=self._run, args=(source,), name="video-input", daemon=True
        )
        self.worker.start()

    def _run(self, source):
        cap = None
        try:
            if self.source == "Ссылка":
                source = prepare(source, self.folder, self.stop)
            if self.stop.is_set():
                return
            attempts = 0
            while not self.stop.is_set():
                cap = open_video(source)
                if not cap.isOpened():
                    if attempts and attempts < 3:
                        attempts += 1
                        self.stop.wait(1.5)
                        continue
                    raise ValueError(
                        "Не удалось открыть видео. Проверьте формат файла или доступность потока."
                    )
                count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                self.total = int(count) if 0 < count < 1e10 else 0
                live = not isinstance(source, Path) and not self.total
                fps = cap.get(cv2.CAP_PROP_FPS)
                self.fps = fps if math.isfinite(fps) and 0 < fps <= 240 else 25.0
                self.status = "Обработка"
                while not self.stop.is_set():
                    if monotonic() - self.heartbeat > 150:
                        self.stop.set()
                        break
                    ok, raw = cap.read()
                    if not ok:
                        break
                    if live:
                        t = self._clock(monotonic())
                    else:
                        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                        if (
                            not math.isfinite(t)
                            or t < 0
                            or (self.last is not None and t <= self.last)
                        ):
                            t = (
                                self.frames / self.fps
                                if self.last is None
                                else self.last + 1 / self.fps
                            )
                    self.process(raw, t)
                cap.release()
                if not live or self.stop.is_set():
                    if not self.frames and not self.stop.is_set():
                        raise ValueError(
                            "Файл открылся, но ни одного кадра прочитать не удалось."
                        )
                    if (
                        self.total
                        and self.frames < 0.98 * self.total
                        and not self.stop.is_set()
                    ):
                        raise ValueError(
                            "Чтение остановилось до конца файла. Журнал сформирован по доступным кадрам."
                        )
                    break
                self.tracker.close((self.last or 0.0) + 1 / self.fps)
                attempts += 1
                if attempts > 3:
                    raise ValueError(
                        "Связь с потоком потеряна. Проверьте источник и запустите повторно."
                    )
                self.status = f"Восстановление связи · {attempts}/3"
                self.stop.wait(1.5)
        except ValueError as exc:
            self.error = str(exc)
        except Exception as exc:
            logging.getLogger(__name__).error(
                "Ошибка обработки (%s)", type(exc).__name__
            )
            self.error = "Не удалось обработать видео. Проверьте кодек и доступное место для записи."
        finally:
            if cap is not None:
                cap.release()
            if isinstance(source, Path) and source.parent == self.folder:
                try:
                    source.unlink(missing_ok=True)
                except OSError:
                    pass  # Файл удалится при очистке временного каталога.
            self.finish()

    def finish(self):
        with self.processing:
            if not self.running:
                return
            end = (self.last + 1 / self.fps) if self.last is not None else 0.0
            try:
                self.tracker.close(end)
            except Exception as exc:
                logging.getLogger(__name__).error(
                    "Ошибка обработки (%s)", type(exc).__name__
                )
                self.error = "Часть фрагментов не удалось сохранить."
            with self.lock:
                self.events = [copy(e) for e in self.tracker.finished]
                self.events.sort(key=lambda e: e.id)
                self.t = end
                self.status = "Остановлено" if self.stop.is_set() else "Завершено"
                if self.error:
                    self.status = "Ошибка"
                self.running = False

    def cancel(self):
        self.stop.set()
        if self.worker is None:
            self.finish()

    def clear(self):
        if self.running:
            raise RuntimeError("Сначала остановите мониторинг.")
        self.temp.cleanup()
