"""Eye landmarks, continuous closure, blink rejection and independent sessions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
from modules.detector import Detection
from modules.eyes import EYES, EyeObservation, EyeLandmarks, eye_crop, rotated
from modules.tracker import Settings, Tracker
from modules.worker import Monitor
from modules.fusion import ClassroomDetector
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
            if not ds:
                tr.open_eyes([Detection("eyes_open", CLOSED.box, 0.95, "eyes")], t)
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

    def test_both_eyes_required_and_wink_rejected(self):
        self.assertTrue(EyeObservation(CLOSED.box, (0.91, 0.83)).closed)
        self.assertFalse(EyeObservation(CLOSED.box, (0.91, 0.12)).closed)
        self.assertFalse(EyeObservation(CLOSED.box, (0.91, 0.12)).open)
        self.assertFalse(EyeObservation(CLOSED.box, (0.55, 0.60)).closed)

    def test_alignment_for_head_on_its_side(self):
        import cv2

        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (180, 240, 3), dtype=np.uint8)
        points = np.zeros((478, 2), dtype=float)
        points[33], points[133] = (90, 80), (120, 80)
        reference = eye_crop(image, points, EYES[0])
        for angle in (-90, -45, 45, 90):
            turn, inverse = rotated(image, angle)
            matrix = cv2.invertAffineTransform(inverse)
            turned_points = cv2.transform(points[None], matrix)[0]
            aligned = eye_crop(turn, turned_points, EYES[0])
            self.assertEqual(aligned.shape, reference.shape)
            if abs(angle) == 90:
                np.testing.assert_allclose(aligned, reference, atol=1)

    def test_tiny_eyes_rejected(self):
        points = np.zeros((478, 2), dtype=float)
        points[33], points[133] = (90, 80), (94, 80)
        self.assertIsNone(eye_crop(FRAME, points, EYES[0]))

    def test_short_landmark_miss_does_not_restart_closure(self):
        tr = self.tracker()
        for t in np.arange(0, 2.01, 0.25):
            tr.push(FRAME, float(t), [] if t == 1 else [CLOSED], 4)
        self.assertEqual(len(tr.events()), 1)
        tr.close(2.25)

    def test_opening_immediately_ends_sleep(self):
        tr = self.tracker()
        for t in np.arange(0, 2.01, 0.25):
            tr.push(FRAME, float(t), [CLOSED], 4)
        tr.open_eyes([Detection("eyes_open", CLOSED.box, 0.95, "eyes")], 2.1)
        self.assertFalse(tr.confirmed(CLOSED))
        tr.open_eyes([Detection("eyes_open", CLOSED.box, 0.95, "eyes")], 2.4)
        self.assertAlmostEqual(tr.events()[0].end, 2.1)
        tr.close(2.5)

    def test_one_wrong_open_estimate_does_not_split_existing_event(self):
        tr = self.tracker()
        for t in np.arange(0, 2.01, 0.25):
            tr.push(FRAME, float(t), [CLOSED], 4)
        tr.open_eyes([Detection("eyes_open", CLOSED.box, 0.95, "eyes")], 2.25)
        tr.push(FRAME, 2.25, [], 4)
        tr.open_eyes([], 2.5)
        tr.push(FRAME, 2.5, [CLOSED], 4)
        self.assertEqual(len(tr.events()), 1)
        self.assertTrue(tr.confirmed(CLOSED))
        tr.close(2.75)

    def test_eye_model_batch_and_blank_frame(self):
        engine = EyeLandmarks()
        self.addCleanup(engine.model.close)
        result = engine.net.run(None, {"image": np.zeros((2, 3, 32, 32), np.float32)})[
            0
        ]
        self.assertEqual(result.shape, (2, 3))
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-5)
        self.assertEqual(engine.detect(FRAME), [])

    def test_unusable_eye_does_not_claim_open_or_closed(self):
        observation = EyeObservation(CLOSED.box, (0.99, 0.99), usable=False)
        self.assertFalse(observation.closed)
        self.assertFalse(observation.open)

    def test_profile_open_estimate_does_not_cancel_sleep_pose(self):
        observation = EyeObservation(CLOSED.box, (0.01, 0.02), open_reliable=False)
        self.assertFalse(observation.open)

    def test_slow_camera_can_confirm_sleep(self):
        tr = self.tracker()
        for t in (0, 2, 4):
            tr.push(FRAME, t, [CLOSED], 1)
        self.assertEqual(len(tr.events()), 1)
        tr.close(4.1)

    def test_two_isolated_samples_are_insufficient(self):
        tr = self.tracker()
        for t in (0, 2):
            tr.push(FRAME, t, [CLOSED], 1)
        tr.close(2.1)
        self.assertEqual(tr.events(), [])

    def test_open_eyes_of_another_person_do_not_reset_sleep(self):
        tr = self.tracker()
        for t in (0, 0.5, 1, 1.5, 2):
            tr.open_eyes([Detection("eyes_open", (155, 20, 225, 110), 0.95, "eyes")], t)
            tr.push(FRAME, t, [CLOSED], 4)
        self.assertEqual(len(tr.events()), 1)
        tr.close(2.1)

    def test_pose_and_closed_eyes_form_one_event(self):
        tr = self.tracker()
        pose = Detection("sleeping", (0, 0, 110, 150), 0.85)
        for t, det in [(0, pose), (0.5, pose), (1, CLOSED), (1.5, CLOSED), (2, CLOSED)]:
            tr.push(FRAME, t, [det], 4)
        self.assertEqual(len(tr.events()), 1)
        tr.close(2.1)

    def test_open_eyes_veto_sleep_pose(self):
        detector = ClassroomDetector.__new__(ClassroomDetector)
        detector.general = Mock()
        detector.lesson = Mock()
        detector.eyes = Mock()
        detector.general.detect.return_value = [
            Detection("person", (0, 0, 120, 150), 0.95)
        ]
        detector.lesson.detect.return_value = [
            Detection("sleeping", (5, 5, 115, 130), 0.9)
        ]
        detector.eyes.analyze.return_value = [EyeObservation(CLOSED.box, (0.05, 0.10))]
        result = detector.detect(FRAME, 0.3, ("sleeping",))
        self.assertFalse(any(d.kind == "sleeping" for d in result))
        self.assertTrue(any(d.kind == "eyes_open" for d in result))

    def test_sleep_pose_can_be_in_upper_part_of_frame(self):
        detector = ClassroomDetector.__new__(ClassroomDetector)
        detector.general = Mock()
        detector.lesson = Mock()
        detector.eyes = Mock()
        detector.general.detect.return_value = [
            Detection("person", (0, 0, 120, 150), 0.95)
        ]
        detector.lesson.detect.return_value = [
            Detection("sleeping", (5, 5, 115, 50), 0.7)
        ]
        detector.eyes.analyze.return_value = []
        result = detector.detect(FRAME, 0.3, ("sleeping",))
        self.assertTrue(any(d.kind == "sleeping" for d in result))

    def test_face_above_torso_does_not_create_duplicate_sleep(self):
        detector = ClassroomDetector.__new__(ClassroomDetector)
        detector.general = Mock()
        detector.lesson = Mock()
        detector.eyes = Mock()
        detector.general.detect.return_value = [
            Detection("person", (0, 0, 120, 160), 0.95)
        ]
        detector.lesson.detect.return_value = [
            Detection("sleeping", (5, 80, 115, 155), 0.9)
        ]
        detector.eyes.analyze.return_value = [
            EyeObservation((30, 10, 90, 60), (0.95, 0.90))
        ]
        result = detector.detect(FRAME, 0.3, ("sleeping",))
        self.assertEqual(sum(d.kind == "sleeping" for d in result), 1)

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
