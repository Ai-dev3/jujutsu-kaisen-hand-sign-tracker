import csv
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import joblib

from camera_basics import csv_header, pose_row
from find_camera import labels


ROOT = Path(__file__).resolve().parents[1]


def make_hand(wrist_x):
    # Landmark 9 sits 0.1 image units below the wrist, so a 0.2 gap is two palms.
    return [
        SimpleNamespace(x=wrist_x, y=0.2 + index / 90, z=0.0)
        for index in range(21)
    ]


class PoseFeaturesTest(unittest.TestCase):
    def test_no_hands_produces_no_prediction_input(self):
        self.assertIsNone(pose_row([]))

    def test_one_hand_pads_the_second_slot_and_uses_zero_gap(self):
        row = pose_row([make_hand(0.1)])
        self.assertEqual(len(row), 129)
        self.assertEqual(row[0], 1)
        self.assertEqual(row[64:], [0.0] * 65)

    def test_two_hands_measure_the_gap_in_palm_lengths(self):
        near = pose_row([make_hand(0.3), make_hand(0.1)])
        far = pose_row([make_hand(0.5), make_hand(0.1)])
        self.assertEqual(len(near), 129)
        self.assertEqual((near[0], near[64]), (1, 1))
        self.assertAlmostEqual(near[-1], 2.0)
        self.assertAlmostEqual(far[-1], 4.0)


class BundledModelTest(unittest.TestCase):
    def test_model_accepts_the_dataset_schema(self):
        model = joblib.load(ROOT / "Models" / "sign_classifier.joblib")
        with (ROOT / "data" / "sample.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            self.assertEqual(next(reader), csv_header)
            rows = list(reader)
        self.assertTrue(rows)
        self.assertEqual(model.n_features_in_, len(csv_header) - 1)
        self.assertEqual(set(model.classes_), set(labels.values()))
        for row in rows:
            self.assertEqual(len(row), len(csv_header))
            self.assertTrue(all(math.isfinite(float(value)) for value in row[1:]))
        # Use a saved pose to smoke-test loading and prediction together.
        prediction = model.predict([[float(value) for value in rows[0][1:]]])
        self.assertIn(prediction[0], model.classes_)


if __name__ == "__main__":
    unittest.main()
