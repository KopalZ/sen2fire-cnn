"""Unit tests for Sen2Fire baseline semantic segmentation pipeline.

Tests:
1. Sen2FireDataset loading dummy NPZ: image (12, 512, 512) float32, label (512, 512) long.
2. Label value integrity: strictly classes {0, 1}.
3. DataLoader batching: (B, 12, 512, 512) and (B, 512, 512).
4. UNet forward pass: output (B, 2, 512, 512).
5. WeightedCrossEntropyLoss computation: finite, not NaN/Inf.
6. Backward pass: gradients successfully computed on parameters.
7. PixelMetrics: confusion matrix, precision, recall, F1, IoU, mIoU.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import Sen2FireDataset
from src.models.unet import UNet
from src.training.losses import WeightedCrossEntropyLoss
from src.evaluation.metrics import PixelMetrics, calculate_batch_metrics


class TestBaselinePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Creates a temporary mock dataset with dummy NPZ files."""
        cls.temp_dir = tempfile.mkdtemp(prefix="sen2fire_test_")
        cls.temp_path = Path(cls.temp_dir)

        # Create scene folders
        (cls.temp_path / "scene1").mkdir(parents=True, exist_ok=True)
        (cls.temp_path / "scene2").mkdir(parents=True, exist_ok=True)

        cls.sample_files = []
        # Create 4 dummy NPZ files
        for i, scene in enumerate(["scene1", "scene1", "scene2", "scene2"]):
            filename = f"{scene}/patch_{i+1}.npz"
            file_path = cls.temp_path / filename

            # Image: 12 bands of int16 in range [0, 10000]
            rng = np.random.RandomState(42 + i)
            dummy_image = rng.randint(200, 8000, size=(12, 512, 512), dtype=np.int16)

            # Label: binary mask with small percentage of 1s
            dummy_label = np.zeros((512, 512), dtype=np.uint8)
            # Add some fire pixels (~3%)
            fire_coords = rng.choice(512 * 512, size=int(0.03 * 512 * 512), replace=False)
            dummy_label.flat[fire_coords] = 1

            np.savez_compressed(
                file_path,
                image=dummy_image,
                label=dummy_label,
                aerosol=rng.randn(512, 512).astype(np.float32),
            )
            cls.sample_files.append(filename)

        # Create manifest file
        cls.manifest_path = cls.temp_path / "train_manifest.txt"
        with open(cls.manifest_path, "w", encoding="utf-8") as f:
            for p in cls.sample_files:
                f.write(f"{p}\n")

    @classmethod
    def tearDownClass(cls):
        """Cleans up temporary files."""
        if Path(cls.temp_dir).exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_01_dataset_item_shape_and_dtype(self):
        """Verifies Sen2FireDataset outputs correct shapes and dtypes."""
        dataset = Sen2FireDataset(
            root_dir=self.temp_path,
            split_file=self.manifest_path,
            scale_factor=10000.0,
            check_labels=True,
        )
        self.assertEqual(len(dataset), 4)

        img, label = dataset[0]

        # Verify image
        self.assertIsInstance(img, torch.Tensor)
        self.assertEqual(img.shape, (12, 512, 512))
        self.assertEqual(img.dtype, torch.float32)
        # Check scale normalization
        self.assertGreaterEqual(img.min().item(), 0.0)
        self.assertLessEqual(img.max().item(), 1.0)

        # Verify label
        self.assertIsInstance(label, torch.Tensor)
        self.assertEqual(label.shape, (512, 512))
        self.assertEqual(label.dtype, torch.long)

        # Verify label only contains 0 and 1
        unique_labels = torch.unique(label).tolist()
        for val in unique_labels:
            self.assertIn(val, [0, 1])

    def test_02_label_validation_raises_error_on_invalid_classes(self):
        """Ensures ValueError is raised if label contains classes other than {0, 1}."""
        bad_npz_path = self.temp_path / "scene1" / "bad_patch.npz"
        bad_image = np.zeros((12, 512, 512), dtype=np.int16)
        bad_label = np.full((512, 512), 255, dtype=np.uint8)  # Invalid class 255
        np.savez_compressed(bad_npz_path, image=bad_image, label=bad_label)

        dataset = Sen2FireDataset(
            root_dir=self.temp_path,
            split_file=["scene1/bad_patch.npz"],
            check_labels=True,
        )
        with self.assertRaises(ValueError):
            _ = dataset[0]

        # Clean up bad file
        if bad_npz_path.exists():
            bad_npz_path.unlink()

    def test_03_dataloader_batch_dimensions(self):
        """Verifies DataLoader creates batches of (B, 12, 512, 512) and (B, 512, 512)."""
        dataset = Sen2FireDataset(
            root_dir=self.temp_path,
            split_file=self.manifest_path,
        )
        batch_size = 2
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        for batch_images, batch_labels in loader:
            self.assertEqual(batch_images.shape, (batch_size, 12, 512, 512))
            self.assertEqual(batch_images.dtype, torch.float32)
            self.assertEqual(batch_labels.shape, (batch_size, 512, 512))
            self.assertEqual(batch_labels.dtype, torch.long)
            break

    def test_04_unet_forward_backward_and_loss(self):
        """Verifies UNet forward pass, loss calculation, and backward pass on dummy batch."""
        model = UNet(in_channels=12, num_classes=2, base_filters=16)  # Use 16 filters for fast test
        criterion = WeightedCrossEntropyLoss(weight=[1.0, 10.0])

        batch_size = 2
        dummy_inputs = torch.rand(batch_size, 12, 512, 512, dtype=torch.float32)
        dummy_targets = torch.randint(0, 2, (batch_size, 512, 512), dtype=torch.long)

        # Forward pass
        logits = model(dummy_inputs)
        self.assertEqual(logits.shape, (batch_size, 2, 512, 512))

        # Compute loss
        loss = criterion(logits, dummy_targets)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertFalse(torch.isnan(loss).item())
        self.assertFalse(torch.isinf(loss).item())
        self.assertGreater(loss.item(), 0.0)

        # Backward pass
        loss.backward()
        # Check that gradient was computed on input conv weights
        self.assertIsNotNone(model.inc.double_conv[0].weight.grad)
        grad_norm = model.inc.double_conv[0].weight.grad.norm().item()
        self.assertTrue(torch.isfinite(torch.tensor(grad_norm)).item())

    def test_05_pixel_metrics(self):
        """Verifies pixel confusion matrix and segmentation metric computations."""
        # Create predictable dummy predictions and targets
        # Shape (1, 4, 4)
        targets = torch.tensor([[[0, 0, 1, 1],
                                 [0, 0, 1, 1],
                                 [0, 0, 0, 0],
                                 [0, 0, 0, 0]]], dtype=torch.long)
        preds = torch.tensor([[[0, 0, 1, 0],
                                [0, 1, 1, 0],
                                [0, 0, 0, 0],
                                [0, 0, 0, 0]]], dtype=torch.long)

        # Fire truth: 4 pixels. Fire pred: 3 pixels.
        # Overlap (TP): 2 pixels.
        # FP: 1 pixel.
        # FN: 2 pixels.
        # TN: 11 pixels.
        metrics = calculate_batch_metrics(preds, targets, num_classes=2)

        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 2)
        self.assertEqual(metrics["tn"], 11)

        expected_precision = 2.0 / (2 + 1)
        expected_recall = 2.0 / (2 + 2)
        expected_iou = 2.0 / (2 + 1 + 2)

        self.assertAlmostEqual(metrics["fire_precision"], expected_precision, places=4)
        self.assertAlmostEqual(metrics["fire_recall"], expected_recall, places=4)
        self.assertAlmostEqual(metrics["fire_iou"], expected_iou, places=4)
        self.assertTrue(0.0 <= metrics["miou"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
