"""The food model must not replace the verifier used for other classes."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from modules.detector import Detection, LABELS
from modules.fusion import ClassroomDetector


class FoodModelTests(TestCase):
    def test_each_candidate_uses_its_own_model(self):
        detector = ClassroomDetector.__new__(ClassroomDetector)
        detector.verifier = Mock()
        detector.food_verifier = Mock()
        detector.verifier.run.return_value = [
            np.array([[0.98, 0.005, 0.005, 0.01]], np.float32)
        ]
        detector.food_verifier.run.return_value = [
            np.array([[0.005, 0.005, 0.98, 0.01]], np.float32)
        ]
        frame = np.zeros((100, 180, 3), np.uint8)
        candidates = [
            Detection("apple", (50, 10, 90, 50), 0.8),
            Detection("cell phone", (5, 10, 30, 50), 0.8),
        ]
        found = detector.combine(frame, candidates, [], 0.3, LABELS)
        self.assertEqual({d.kind for d in found}, {"phone_usage", "food"})
        for model in (detector.verifier, detector.food_verifier):
            model.run.assert_called_once()
            self.assertEqual(
                model.run.call_args.args[1]["image"].shape, (1, 3, 160, 160)
            )
