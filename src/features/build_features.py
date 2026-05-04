"""Feature building utilities: dataset and dataloader setup."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure_logging() -> logging.Logger:
	"""Configure module logger for feature building."""
	logger = logging.getLogger(__name__)
	if logger.handlers:
		return logger

	logger.setLevel(logging.INFO)
	handler = logging.StreamHandler()
	handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
	logger.addHandler(handler)
	logger.propagate = False
	return logger


TRAIN_TRANSFORMS = T.Compose(
	[
		T.RandomHorizontalFlip(),
		T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.05),
		T.ToTensor(),
		T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	]
)

VAL_TRANSFORMS = T.Compose(
	[
		T.ToTensor(),
		T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	]
)


class DeepfakeDataset(Dataset):
	"""PyTorch dataset loading filtered face crops for one split."""

	def __init__(self, manifest_path: Path, split: str, transform=None) -> None:
		"""Initialize dataset from manifest and split."""
		self.logger = configure_logging()
		self.manifest_path = Path(manifest_path)
		self.split = split
		self.transform = transform

		if split not in {"train", "val", "test"}:
			raise ValueError("split must be one of: train, val, test")

		if not self.manifest_path.exists():
			raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

		df = pd.read_csv(self.manifest_path)
		if "rejected" in df.columns:
			rejected_series = df["rejected"]
			if rejected_series.dtype == object:
				df["rejected"] = rejected_series.astype(str).str.lower().isin(["true", "1", "yes"])
			else:
				df["rejected"] = rejected_series.astype(bool)
		else:
			df["rejected"] = False

		self.samples = df[(df["split"] == split) & (~df["rejected"])].reset_index(drop=True)
		self.logger.info("Loaded %d samples for split=%s", len(self.samples), split)

	def __len__(self) -> int:
		"""Return number of available samples."""
		return len(self.samples)

	def __getitem__(self, index: int):
		"""Return one valid (image_tensor, label), skipping unreadable images."""
		if len(self.samples) == 0:
			raise IndexError("Dataset is empty after filtering.")

		max_attempts = len(self.samples)
		current_index = index % len(self.samples)

		for _ in range(max_attempts):
			sample = self.samples.iloc[current_index]
			image_rel = sample["face_path"]
			image_path = PROJECT_ROOT / str(image_rel)
			label = int(sample["label"])

			try:
				image = Image.open(image_path).convert("RGB")
				if self.transform is not None:
					image = self.transform(image)
				return image, label
			except Exception as exc:
				self.logger.warning("Failed loading image %s: %s", image_path, exc)
				current_index = (current_index + 1) % len(self.samples)

		raise RuntimeError("Unable to load any valid image from dataset.")


def get_dataloader(
	split: str,
	manifest_path: Path,
	batch_size: int = 32,
	num_workers: int = 4,
) -> DataLoader:
	"""Create and return a DataLoader for the requested split."""
	transform = TRAIN_TRANSFORMS if split == "train" else VAL_TRANSFORMS
	dataset = DeepfakeDataset(manifest_path=manifest_path, split=split, transform=transform)
	return DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=(split == "train"),
		num_workers=num_workers,
		pin_memory=torch.cuda.is_available(),
	)


if __name__ == "__main__":
	torch.manual_seed(42)
	manifest = PROJECT_ROOT / "data" / "interim" / "manifest_faces.csv"
	train_dataset = DeepfakeDataset(manifest_path=manifest, split="train", transform=TRAIN_TRANSFORMS)
	print(f"Train samples: {len(train_dataset)}")

	train_loader = get_dataloader(split="train", manifest_path=manifest, batch_size=16, num_workers=0)
	images, labels = next(iter(train_loader))
	print(f"Batch tensor shape: {tuple(images.shape)}")
	unique_labels, counts = torch.unique(labels, return_counts=True)
	distribution = {int(k): int(v) for k, v in zip(unique_labels, counts)}
	print(f"Label distribution in first batch: {distribution}")
