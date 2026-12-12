"""Lightweight smoke tests for the Sen2Fire segmentation pipeline.

These tests run on CPU, use synthetic tensors and a single temporary 64x64
NPZ patch, and do not require the real dataset or a GPU.

Run from the repository root:

    python -m unittest tests.test_smoke -v
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import Sen2FireDataset
from src.evaluation.metrics import PixelMetrics
from src.models.unet import UNet
from src.training.losses import WeightedCrossEntropyLoss


class TestSmokePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="sen2fire_smoke_"))
        cls.scene_dir = cls.temp_dir / "scene1"
        cls.scene_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.RandomState(0)
        image = rng.randint(0, 10001, size=(12, 64, 64), dtype=np.uint16)
        label = np.zeros((64, 64), dtype=np.uint8)
        label[16:28, 16:28] = 1

        np.savez_compressed(cls.scene_dir / "patch_1.npz", image=image, label=label)

        cls.manifest = cls.temp_dir / "manifest.txt"
        cls.manifest.write_text("scene1/patch_1.npz\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_dataset_preprocessing(self):
        dataset = Sen2FireDataset(root_dir=self.temp_dir, split_file=self.manifest)
        image, label = dataset[0]

        self.assertEqual(tuple(image.shape), (12, 64, 64))
        self.assertEqual(image.dtype, torch.float32)
        self.assertTrue(torch.all(image >= 0) and torch.all(image <= 1))
        self.assertEqual(tuple(label.shape), (64, 64))
        self.assertEqual(label.dtype, torch.long)
        self.assertTrue(set(torch.unique(label).tolist()).issubset({0, 1}))

    def test_unet_forward_shape(self):
        model = UNet(in_channels=12, num_classes=2, base_filters=8)
        model.eval()
        with torch.no_grad():
            logits = model(torch.rand(1, 12, 64, 64))
        self.assertEqual(tuple(logits.shape), (1, 2, 64, 64))
        self.assertTrue(torch.isfinite(logits).all())

    def test_loss_and_metrics_are_finite(self):
        logits = torch.randn(2, 2, 64, 64)
        targets = torch.randint(0, 2, (2, 64, 64), dtype=torch.long)

        loss = WeightedCrossEntropyLoss(weight=[1.0, 10.0])(logits, targets)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(loss.item(), 0.0)

        metrics = PixelMetrics(num_classes=2).update(logits, targets)
        for key in ("fire_iou", "fire_f1", "fire_precision", "fire_recall", "miou"):
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)


if __name__ == "__main__":
    unittest.main()
