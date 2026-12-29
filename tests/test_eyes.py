"""Eye landmarks, continuous closure, blink rejection and independent sessions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
import numpy as np
from modules.detector import Detection
from modules.eyes import EYES, closed_faces, frontal
from modules.tracker import Settings, Tracker
from modules.worker import Monitor
from unittest.mock import Mock

FRAME = np.full((160, 240, 3), 100, np.uint8)
CLOSED = Detection("sleeping", (20, 20, 90, 110), 0.9, "eyes")


class EyeTests(TestCase):
    def tracker(self, delay=2.0):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Tracker(
            Path(tmp.name), Settings(stride=1, minimum=0.0, eye_seconds=delay)
        )

    def test_blink_rejected(self):
        tr = self.tracker()
        for t, ds in [
            (0, [CLOSED]),
            (0.1, [CLOSED]),
            (0.2, []),
            (1, [CLOSED]),
            (1.1, []),
        ]:
            tr.push(FRAME, t, ds, 10)
        tr.close(2)
        self.assertEqual(tr.events(), [])

    def test_two_seconds_and_export(self):
        tr = self.tracker()
        for t in np.arange(0, 2.01, 0.25):
            tr.push(FRAME, float(t), [CLOSED], 4)
        self.assertEqual(len(tr.events()), 1)
        self.assertAlmostEqual(tr.events()[0].duration, 2)
        tr.push(FRAME, 2.25, [], 4)
        tr.close(2.5)
        self.assertEqual(tr.finished[0].state, "Готово")
        self.assertGreater(tr.finished[0].clip.stat().st_size, 500)

    def test_opening_resets_timer(self):
        tr = self.tracker()
        for t, ds in [
            (0, [CLOSED]),
            (0.5, [CLOSED]),
            (1, [CLOSED]),
            (1.25, []),
            (1.5, [CLOSED]),
            (2, [CLOSED]),
            (2.5, [CLOSED]),
        ]:
            tr.push(FRAME, t, ds, 4)
        tr.close(3)
        self.assertEqual(tr.events(), [])

    def test_missing_face_and_time_gap_reset(self):
        tr = self.tracker()
        for t, ds in [
            (0, [CLOSED]),
            (0.5, [CLOSED]),
            (0.75, []),
            (2, [CLOSED]),
            (5, [CLOSED]),
            (5.5, [CLOSED]),
        ]:
            tr.push(FRAME, t, ds, 4)
        tr.close(6)
        self.assertEqual(tr.events(), [])

    def test_two_faces_independent(self):
        tr = self.tracker()
        other = Detection("sleeping", (150, 20, 220, 110), 0.9, "eyes")
        for t, ds in [
            (0, [CLOSED]),
            (0.5, [CLOSED]),
            (1, [other]),
            (1.5, [other]),
            (2, [other]),
        ]:
            tr.push(FRAME, t, ds, 4)
        tr.close(2.25)
        self.assertEqual(tr.events(), [])

    def test_setting_changes_delay(self):
        tr = self.tracker(1)
        for t in (0, 0.5, 1):
            tr.push(FRAME, t, [CLOSED], 2)
        tr.close(1.5)
        self.assertEqual(len(tr.finished), 1)

    def test_sessions_do_not_share_timer(self):
        a = self.tracker()
        b = self.tracker()
        for t in (0, 0.5, 1):
            a.push(FRAME, t, [CLOSED], 2)
        for t in (1, 1.5, 2):
            b.push(FRAME, t, [CLOSED], 2)
        a.close(1.5)
        b.close(2.5)
        self.assertEqual(a.events(), [])
        self.assertEqual(b.events(), [])

    def test_both_eyes_and_sufficient_resolution(self):
        def result(blink=(0.9, 0.9), opening=1.0, tiny=False):
            pts = [NS(x=0.5, y=0.5) for _ in range(478)]
            pts[0] = NS(x=0.2, y=0.2)
            pts[1] = NS(x=0.8, y=0.8)
            for side, ids in enumerate(EYES):
                x = 50 + side * 60
                w = 3 if tiny else 25
                coords = [
                    (x, 65),
                    (x + w * 0.25, 65 - opening),
                    (x + w * 0.75, 65 - opening),
                    (x + w, 65),
                    (x + w * 0.75, 65 + opening),
                    (x + w * 0.25, 65 + opening),
                ]
                for i, (a, b) in zip(ids, coords):
                    pts[i] = NS(x=a / 240, y=b / 160)
            bs = [
                NS(category_name="eyeBlink" + k, score=v)
                for k, v in zip(("Left", "Right"), blink)
            ]
            return NS(
                face_landmarks=[pts],
                face_blendshapes=[bs],
                facial_transformation_matrixes=[np.eye(4)],
            )

        self.assertEqual(len(closed_faces(result(), 240, 160)), 1)
        for r in (result(blink=(0.9, 0.1)), result(opening=8), result(tiny=True)):
            self.assertEqual(closed_faces(r, 240, 160), [])

    def test_looking_down_and_turning_do_not_confirm_closed_eyes(self):
        self.assertTrue(frontal(np.eye(4)))
        for pitch in (25, -25):
            angle = np.radians(pitch)
            matrix = np.eye(4)
            matrix[1:3, 1:3] = [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ]
            self.assertFalse(frontal(matrix))
        angle = np.radians(35)
        matrix = np.eye(4)
        matrix[0, 0], matrix[0, 2] = np.cos(angle), np.sin(angle)
        matrix[2, 0], matrix[2, 2] = -np.sin(angle), np.cos(angle)
        self.assertFalse(frontal(matrix))

    def test_sleep_overlay_requires_confirmed_duration(self):
        detector = Mock()
        detector.detect.return_value = [CLOSED]
        run = Monitor(detector, Settings(stride=1, minimum=0, eye_seconds=2))
        try:
            for t in (0, 0.5, 1, 1.5):
                run.process(FRAME, t, camera=True)
                self.assertEqual(run.detections, [])
            run.process(FRAME, 2, camera=True)
            self.assertEqual([d.kind for d in run.detections], ["sleeping"])
            self.assertEqual(len(run.tracker.events()), 1)
            detector.detect.return_value = []
            run.process(FRAME, 2.5, camera=True)
            self.assertEqual(run.detections, [])
        finally:
            run.finish()
            run.clear()
