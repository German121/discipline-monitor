"""Проверка проекта без личных фотографий, видео, веб-камеры и доступа к сети."""

import os
import pickle
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

import av
import cv2
import numpy as np
from docx import Document
from modules.detector import LABELS, Detection, Detector
from modules.fusion import ClassroomDetector, classify, duplicate, nearby
from modules.faces import UNKNOWN, dump_db, nearest, photo, read_db, register
from modules.reports import csv_report, package, word_report
from modules.source import open_video, validate_url
from modules.tracker import Settings, Tracker
from modules.worker import Monitor

FRAME = np.full((100, 180, 3), 90, np.uint8)
PHONE = Detection("phone_usage", (20, 15, 48, 66), 0.86)


class ModelTests(TestCase):
    def test_onnx_on_cpu(self):
        model = Detector()
        self.assertEqual(model.net.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(model.size, 512)
        self.assertEqual(set(model.names.values()), set(LABELS))
        self.assertEqual(model.net.get_outputs()[0].shape, [1, 300, 6])
        self.assertEqual(model.detect(FRAME, 0.1, LABELS), [])

    def test_models_together(self):
        model = ClassroomDetector()
        self.addCleanup(model.eyes.model.close)
        self.assertEqual(model.general.size, 640)
        self.assertEqual(model.detect(FRAME, 0.30, LABELS), [])
        batch = np.zeros((2, 3, 160, 160), np.float32)
        outputs = model.verifier.run(None, {"image": batch})
        scores = outputs[0]
        self.assertEqual(outputs[1].shape, (2, 3))
        np.testing.assert_allclose(outputs[1].sum(axis=1), 1, atol=1e-5)
        self.assertEqual(scores.shape, (2, 4))
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-5)

    def test_phone_food_and_background(self):
        phone = [0.97, 0.01, 0.01, 0.01]
        blank = [0.02, 0.02, 0.01, 0.95]
        self.assertEqual(classify("food", 0.57, phone, True)[0], "phone_usage")
        self.assertIsNone(classify("drink", 0.22, blank, False))
        self.assertIsNone(classify("other", 0.88, blank, False))
        self.assertTrue(duplicate(PHONE.box, (21, 16, 45, 60)))
        self.assertFalse(duplicate(PHONE.box, (70, 16, 86, 60)))

    def test_stronger_lesson_box_not_discarded(self):
        model = ClassroomDetector.__new__(ClassroomDetector)
        model.verifier = Mock()
        model.verifier.run.return_value = [np.array([[0.01, 0.01, 0.97, 0.01]])]
        weak = Detection("apple", (20, 20, 60, 60), 0.09)
        strong = Detection("food", (20, 20, 61, 61), 0.72)
        result = model.combine(FRAME, [weak], [strong], 0.3, LABELS)
        self.assertEqual([d.box for d in result], [strong.box])

    def test_person_is_not_an_event(self):
        person = Detection("person", (5, 10, 80, 90), 0.96)
        self.assertTrue(nearby(PHONE.box, [person]))
        distant = Detection("food", (145, 5, 165, 30), 0.96)
        self.assertFalse(nearby(distant.box, [person]))
        detector = Mock()
        detector.detect.return_value = [person, distant]
        run = Monitor(detector, Settings(minimum=0, stride=1), source="Камера")
        self.addCleanup(run.clear)
        self.addCleanup(run.cancel)
        run.process(FRAME, 0, camera=True)
        run.process(FRAME, 2, camera=True)
        self.assertEqual(run.snapshot()["people"], 1)
        self.assertEqual(run.tracker.events(), [])

    def test_letterbox_and_filters(self):
        model = Detector.__new__(Detector)
        model.size, model.input, model.names = (
            200,
            "images",
            {0: "phone_usage", 1: "food"},
        )
        model.net = Mock()
        boxes = [
            [10, 60, 45, 80, 0.91, 0],
            [10, 60, 46, 80, 0.8, 0],
            [60, 70, 90, 80, 0.7, 1],
            [60, 80, 90, 90, 0.08, 0],
        ]
        model.net.run.return_value = [np.array([boxes])]
        out = model.detect(np.zeros((100, 200, 3), np.uint8), 0.1, ["phone_usage"])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].box, (10, 10, 45, 30))


class FaceTests(TestCase):
    def test_import_and_export(self):
        for dimension in (128, 512):
            for protocol in (4, 5):
                data = pickle.dumps(
                    {"P1": np.ones(dimension, np.float32)}, protocol=protocol
                )
                db = read_db(dump_db(read_db(data)))
                self.assertEqual(db["P1"].vector.size, dimension)
                self.assertAlmostEqual(np.linalg.norm(db["P1"].vector), 1.0, places=5)

    def test_reject_invalid_database(self):
        for value in [
            Path,
            {},
            {"P1": np.zeros(128)},
            {"P1": np.ones(20)},
            {"P1": np.ones(128), "P2": np.ones(512)},
            {"=1": np.ones(128)},
        ]:
            with self.subTest(value=type(value)), self.assertRaises(ValueError):
                read_db(pickle.dumps(value))

    def test_closest_and_ambiguous(self):
        close = ((10, 25, 70, 85), None, 0.98)
        far = ((85, 5, 190, 155), None, 0.97)
        box = (30, 50, 46, 70)
        self.assertIs(nearest([far, close], box, "phone_usage"), close)
        self.assertIsNone(nearest([close, close], box, "phone_usage"))

    def test_exactly_one_face(self):
        model = Mock()
        face = ((10, 5, 90, 90), None, 0.9)
        for faces in ([], [face, face]):
            model.find.return_value = faces
            with self.assertRaises(ValueError):
                register(model, [photo(FRAME)])


class EventTests(TestCase):
    def new_monitor(self, **kwargs):
        detector = Mock()
        detector.detect.return_value = [PHONE]
        run = Monitor(detector, Settings(stride=1, minimum=0.5, buffer=1), **kwargs)
        self.addCleanup(run.clear)
        self.addCleanup(run.cancel)
        return run

    def test_brief_occlusion_at_two_fps(self):
        with TemporaryDirectory() as folder:
            tracker = Tracker(folder, Settings(minimum=1.0, stride=1, buffer=2))
            for i in range(10):
                tracker.push(FRAME, i / 2, [] if i in (3, 4, 5) else [PHONE], 2.0)
            tracker.close(5.0)
            self.assertEqual(len(tracker.events()), 1)
            self.assertAlmostEqual(tracker.events()[0].duration, 5.0)

    def test_drink_moving_up_between_camera_frames(self):
        with TemporaryDirectory() as folder:
            tracker = Tracker(folder, Settings(minimum=1.0, stride=1, buffer=1))
            for i, y in enumerate([70, 40, 10]):
                drink = Detection("drink", (60, y, 76, y + 20), 0.87)
                tracker.push(FRAME, i / 2, [drink], 2.0)
            tracker.close(1.5)
            self.assertEqual(len(tracker.events()), 1)
            self.assertAlmostEqual(tracker.events()[0].start, 0)
            self.assertAlmostEqual(tracker.events()[0].duration, 1.5)

    def test_short_and_simultaneous_events(self):
        with TemporaryDirectory() as folder:
            tracker = Tracker(folder, Settings(minimum=0.5, stride=1, buffer=1))
            second = Detection(PHONE.kind, (140, 20, 170, 70), 0.9)
            for i in range(50):
                hits = [PHONE] if i < 2 else [PHONE, second] if 20 <= i < 32 else []
                tracker.push(FRAME, i / 10, hits, 10.0)
            tracker.close(5.0)
            events = tracker.events()
            self.assertEqual(len(events), 2)
            for e in events:
                self.assertAlmostEqual(e.start, 2.0)
                self.assertAlmostEqual(e.duration, 1.2)
                self.assertEqual(e.person, UNKNOWN)
                with av.open(str(e.clip)) as clip:
                    self.assertEqual(clip.streams.video[0].codec_context.name, "h264")
                    self.assertEqual(len(list(clip.decode(video=0))), 43)

    def test_camera_variable_resolution_and_stop(self):
        run = self.new_monitor(source="Камера")
        for i in range(18):
            image = FRAME if i < 7 else FRAME[::2, ::2].copy()
            packet = av.VideoFrame.from_ndarray(image, format="bgr24")
            packet.pts, packet.time_base = i, Fraction(1, 10)
            with patch("modules.worker.monotonic", return_value=50 + i / 10):
                result = run.callback(packet)
            self.assertEqual((result.width, result.height, result.pts), (180, 100, i))
        run.cancel()
        run.finish()
        self.assertFalse(run.error)
        self.assertAlmostEqual(run.fps, 10.0)
        self.assertAlmostEqual(run.t, 1.8)
        self.assertEqual(len(run.events), 1)
        with av.open(str(run.events[0].clip)) as clip:
            frames = list(clip.decode(video=0))
            self.assertEqual(len(frames), 18)
            self.assertAlmostEqual(frames[-1].time, 1.7, places=3)
        self.assertNotEqual(run.snapshot()["image"], run.snapshot()["hidden"])

    def test_reject_text_disguised_as_video(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "lesson.mp4"
            file.write_text("plain text", encoding="utf-8")
            with self.assertRaises(ValueError):
                open_video(file)

    def test_url_video_and_downloads(self):
        run = self.new_monitor(source="Ссылка")
        with TemporaryDirectory() as folder:
            file = Path(folder) / "video.avi"
            out = cv2.VideoWriter(
                str(file), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (180, 100)
            )
            for _ in range(20):
                out.write(FRAME)
            out.release()
            response = BytesIO(file.read_bytes())
            response.headers = {"Content-Type": "video/x-msvideo"}
            with patch("modules.source.build_opener") as opener:
                opener.return_value.open.return_value = response
                run.launch("https://1.1.1.1/video.avi")
                run.worker.join(10)
        self.assertFalse(run.running)
        self.assertFalse(run.error)
        self.assertEqual((run.frames, run.inferences), (20, 20))
        self.assertEqual(len(run.events), 1)
        self.assertFalse((run.folder / "input.avi").exists())
        doc = word_report(run, run.events)
        self.assertEqual(len(Document(BytesIO(doc)).tables[0].rows), 2)
        csv = csv_report(run.events)
        self.assertIn("Телефон", csv.decode("utf-8-sig"))
        with ZipFile(BytesIO(package(doc, csv, run.events))) as zip_file:
            self.assertEqual(
                set(zip_file.namelist()),
                {"journal.csv", "report.docx", "event_001.mp4"},
            )
            self.assertIsNone(zip_file.testzip())

    def test_reconnect_lost_stream(self):
        run = self.new_monitor(source="Ссылка")
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 0.0
        capture.read.return_value = (False, None)
        with (
            patch("modules.worker.open_video", return_value=capture) as connect,
            patch.object(run.stop, "wait"),
        ):
            run._run("rtsp://1.1.1.1/live")
        self.assertEqual(connect.call_count, 4)
        self.assertIn("потеряна", run.error)
        self.assertFalse(run.running)

    @patch.dict(os.environ, {"MONITOR_HOSTS": ""})
    def test_source_checks(self):
        for url in [
            "file:///tmp/video.avi",
            "http://127.0.0.1/",
            "rtsp://[::1]/live",
            "http://192.168.1.1/",
            "https://name:pw@1.1.1.1/",
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_url(url)
        with patch.dict(os.environ, {"MONITOR_HOSTS": "192.168.1.1"}):
            self.assertEqual(validate_url("rtsp://192.168.1.1/live").scheme, "rtsp")
