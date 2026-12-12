"""Sen2Fire Dataset implementation for PyTorch.

Provides the Sen2FireDataset class for loading multispectral Sentinel-2 patches
and corresponding binary wildfire segmentation masks directly from disk or ZIP archive.
"""

import io
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset


class Sen2FireDataset(Dataset):
    """PyTorch Dataset for Sentinel-2 wildfire detection patches (Sen2Fire).

    Parameters
    ----------
    root_dir : Union[str, Path]
        Directory path where the patch scenes are located (e.g. containing
        'scene1/', 'scene2/', etc.) OR path to the 'Sen2Fire.zip' archive.
    split_file : Optional[Union[str, Path, List[str]]]
        Path to a split manifest text file (e.g. 'train.txt', 'val.txt', 'test.txt')
        or a list of patch relative paths (e.g. ['scene1/scene_1_patch_1_1.npz', ...]).
    transform : Optional[Callable]
        Optional callable transform applied to (image_tensor, label_tensor).
    scale_factor : float, default=10000.0
        ESA Sentinel-2 L2A BOA reflectance scaling factor. Divides integer DN
        values to obtain physical surface reflectance in range ~[0.0, 1.0].
    check_labels : bool, default=True
        Whether to enforce that label masks contain strictly classes {0, 1}.
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        split_file: Optional[Union[str, Path, List[str]]] = None,
        transform: Optional[Callable] = None,
        scale_factor: float = 10000.0,
        check_labels: bool = True,
    ):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.scale_factor = float(scale_factor)
        self.check_labels = check_labels

        # Determine if root_dir is a ZIP archive or a directory
        self.is_zip = self.root_dir.is_file() and (
            self.root_dir.suffix.lower() == ".zip" or zipfile.is_zipfile(self.root_dir)
        )
        self._zip_handle: Optional[zipfile.ZipFile] = None
        self._zip_pid: Optional[int] = None

        # Build list of relative patch paths
        self.patch_list: List[str] = self._resolve_patch_list(split_file)

        if len(self.patch_list) == 0:
            raise ValueError(
                f"No patch files found for Sen2FireDataset with root_dir='{self.root_dir}' "
                f"and split_file='{split_file}'."
            )

    def _resolve_patch_list(
        self, split_file: Optional[Union[str, Path, List[str]]]
    ) -> List[str]:
        """Resolves list of patch relative paths from split manifest or directory scan."""
        if isinstance(split_file, (list, tuple)):
            return [str(p).replace("\\", "/").strip() for p in split_file if str(p).strip()]

        if split_file is not None:
            split_path = Path(split_file)
            if not split_path.is_file():
                raise FileNotFoundError(f"Split manifest file not found: {split_path}")
            with open(split_path, "r", encoding="utf-8") as f:
                patches = [line.strip().replace("\\", "/") for line in f if line.strip()]
            return patches

        # If no split file is provided, scan directory or ZIP archive
        if self.is_zip:
            with zipfile.ZipFile(self.root_dir, "r") as zf:
                patches = [
                    name for name in zf.namelist()
                    if name.endswith(".npz") and not name.startswith("__MACOSX")
                ]
            return sorted(patches)
        else:
            if not self.root_dir.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")
            patches = [
                str(p.relative_to(self.root_dir)).replace("\\", "/")
                for p in self.root_dir.rglob("*.npz")
            ]
            return sorted(patches)

    def _get_zip_handle(self) -> zipfile.ZipFile:
        """Lazily opens and returns a process-safe ZipFile handle."""
        current_pid = os.getpid()
        if self._zip_handle is None or self._zip_pid != current_pid:
            self._zip_handle = zipfile.ZipFile(self.root_dir, "r")
            self._zip_pid = current_pid
        return self._zip_handle

    def __len__(self) -> int:
        return len(self.patch_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Loads and returns (image, label) tensors for the given index.

        Returns
        -------
        image_tensor : torch.FloatTensor
            Shape (12, 512, 512), dtype torch.float32, physical BOA reflectance.
        label_tensor : torch.LongTensor
            Shape (512, 512), dtype torch.long, binary classes {0: background, 1: fire}.
        """
        rel_path = self.patch_list[idx]

        if self.is_zip:
            zf = self._get_zip_handle()
            # Handle potential top-level directory prefix inside ZIP (e.g. 'Sen2Fire/scene1/...')
            lookup_path = rel_path
            if lookup_path not in zf.namelist():
                # Try finding with prefix
                matched = [name for name in zf.namelist() if name.endswith(rel_path)]
                if matched:
                    lookup_path = matched[0]
                else:
                    raise KeyError(f"Patch '{rel_path}' not found in archive '{self.root_dir}'.")
            
            raw_bytes = zf.read(lookup_path)
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
                raw_image = npz["image"]
                raw_label = npz["label"]
        else:
            full_path = self.root_dir / rel_path
            if not full_path.is_file():
                # Try matching by filename inside root_dir
                candidates = list(self.root_dir.rglob(Path(rel_path).name))
                if candidates:
                    full_path = candidates[0]
                else:
                    raise FileNotFoundError(f"Patch file not found: {full_path}")

            with np.load(full_path, allow_pickle=False) as npz:
                raw_image = npz["image"]
                raw_label = npz["label"]

        # Validate dimensions
        if raw_image.ndim != 3 or raw_image.shape[0] != 12:
            raise ValueError(
                f"Unexpected image shape {raw_image.shape} in '{rel_path}'. "
                f"Expected (12, H, W)."
            )
        if raw_label.ndim != 2:
            raise ValueError(
                f"Unexpected label shape {raw_label.shape} in '{rel_path}'. "
                f"Expected (H, W)."
            )

        # Normalize image to physical reflectance [0.0, 1.0] (float32)
        image = raw_image.astype(np.float32) / self.scale_factor
        image_tensor = torch.from_numpy(image)

        # Process label: convert to int64 (long) for PyTorch CrossEntropyLoss
        label_int64 = raw_label.astype(np.int64)

        if self.check_labels:
            unique_vals = np.unique(label_int64)
            invalid_vals = set(unique_vals) - {0, 1}
            if invalid_vals:
                raise ValueError(
                    f"Label mask in '{rel_path}' contains unexpected class values: {invalid_vals}. "
                    f"Expected only classes {{0, 1}}."
                )

        label_tensor = torch.from_numpy(label_int64)

        # Apply optional transforms
        if self.transform is not None:
            image_tensor, label_tensor = self.transform(image_tensor, label_tensor)

        return image_tensor, label_tensor

    def __del__(self):
        """Closes open zip handle on deletion."""
        if hasattr(self, "_zip_handle") and self._zip_handle is not None:
            try:
                self._zip_handle.close()
            except Exception:
                pass
            self._zip_handle = None
