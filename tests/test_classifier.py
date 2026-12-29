import tempfile
import unittest
from pathlib import Path

import numpy as np

from pcb_defect_inspector.classifier import (
    SoftmaxClassifier,
    crop_features,
    train_softmax_classifier,
)


class ClassifierTests(unittest.TestCase):
    def test_crop_features_and_softmax_training(self):
        image = np.full((80, 80, 3), 240, dtype=np.uint8)
        template = image.copy()
        image[30:50, 30:50] = 20
        features = crop_features(
            image, template, {"x_min": 20, "y_min": 20, "x_max": 59, "y_max": 59}
        )
        self.assertGreater(len(features), 100)
        rng = np.random.default_rng(1)
        x = rng.normal(size=(210, 12)).astype(np.float32)
        y = np.repeat(np.arange(7), 30)
        x += y[:, None] * 0.8
        classifier = train_softmax_classifier(x, y, epochs=80)
        probs = classifier.predict_proba(x)
        self.assertEqual(probs.shape, (210, 7))
        self.assertGreater(float(np.mean(probs.argmax(axis=1) == y)), 0.8)
        with tempfile.TemporaryDirectory() as tmp:
            path = classifier.save(Path(tmp) / "model.npz")
            loaded = SoftmaxClassifier.load(path)
            self.assertEqual(loaded.class_names[0], "background")


if __name__ == "__main__":
    unittest.main()
