"""The food model must not replace the verifier used for other classes."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from modules.detector import Detection, LABELS
from modules.fusion import ClassroomDetector, distinguish_meal


class FoodModelTests(TestCase):
    def test_each_candidate_uses_its_own_model(self):
        detector = ClassroomDetector.__new__(ClassroomDetector)
        detector.verifier = Mock()
        detector.food_verifier = Mock()
        detector.verifier.run.return_value = [
            np.array(
                [[0.01, 0.01, 0.97, 0.01], [0.98, 0.005, 0.005, 0.01]], np.float32
            ),
            np.array([[0.01, 0.98, 0.01], [0.01, 0.98, 0.01]], np.float32),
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
        for model, count in ((detector.verifier, 2), (detector.food_verifier, 1)):
            model.run.assert_called_once()
            self.assertEqual(
                model.run.call_args.args[1]["image"].shape, (count, 3, 160, 160)
            )

    def test_joint_expert_can_correct_food_to_drink(self):
        result = distinguish_meal(("food", 0.82), np.array([0.98, 0.01, 0.01]))
        self.assertEqual(result, ("drink", 0.82))

    def test_uncertain_expert_keeps_existing_result(self):
        for pair in (
            None,
            np.array([0.5, 0.49, 0.01]),
            np.array([0.01, 0.01, 0.98]),
            np.array([np.nan, 0, 1]),
        ):
            self.assertEqual(distinguish_meal(("food", 0.82), pair), ("food", 0.82))

    def test_joint_expert_does_not_add_boxes_or_change_phone(self):
        pair = np.array([0.01, 0.98, 0.01])
        self.assertIsNone(distinguish_meal(None, pair))
        self.assertEqual(
            distinguish_meal(("phone_usage", 0.91), pair), ("phone_usage", 0.91)
        )
