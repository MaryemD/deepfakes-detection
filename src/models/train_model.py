"""Training pipeline for EfficientNet-B0 deepfake detection."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.features.build_features import get_dataloader

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure_logging() -> logging.Logger:
	"""Configure logging to console and training log file."""
	logger = logging.getLogger(__name__)
	if logger.handlers:
		return logger

	log_dir = PROJECT_ROOT / "logs"
	log_dir.mkdir(parents=True, exist_ok=True)
	log_path = log_dir / "training.log"

	logger.setLevel(logging.INFO)
	formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

	stream_handler = logging.StreamHandler()
	stream_handler.setFormatter(formatter)
	logger.addHandler(stream_handler)

	file_handler = logging.FileHandler(log_path, encoding="utf-8")
	file_handler.setFormatter(formatter)
	logger.addHandler(file_handler)

	logger.propagate = False
	return logger


def build_model() -> nn.Module:
	"""Build EfficientNet-B0 with a binary head and frozen backbone."""
	model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

	for param in model.features.parameters():
		param.requires_grad = False

	model.classifier = nn.Sequential(
		nn.Dropout(p=0.4, inplace=True),
		nn.Linear(1280, 1),
	)
	for param in model.classifier.parameters():
		param.requires_grad = True

	return model


def _get_trainable_head_params(model: nn.Module) -> list[nn.Parameter]:
	"""Return trainable parameters of classifier head."""
	return [p for p in model.classifier.parameters() if p.requires_grad]


def _get_last_mbconv_blocks(model: nn.Module, unfreeze_blocks: int) -> list[nn.Module]:
	"""Collect the last N MBConv blocks from EfficientNet features."""
	if unfreeze_blocks <= 0:
		return []

	# EfficientNet wraps MBConv blocks inside nested Sequential stages.
	all_mbconv_blocks = [
		module
		for module in model.features.modules()
		if module.__class__.__name__ == "MBConv"
	]

	if not all_mbconv_blocks:
		return []

	return all_mbconv_blocks[-unfreeze_blocks:]


def _enable_phase2_unfreeze(
	model: nn.Module,
	optimizer: torch.optim.Optimizer,
	unfreeze_blocks: int,
	lr_backbone: float,
	logger: logging.Logger,
) -> bool:
	"""Unfreeze the last MBConv blocks and add them to optimizer as a new param group."""
	target_blocks = _get_last_mbconv_blocks(model, unfreeze_blocks)
	backbone_params: list[nn.Parameter] = []
	for block in target_blocks:
		for param in block.parameters():
			param.requires_grad = True
			backbone_params.append(param)

	if not backbone_params:
		logger.warning("No MBConv backbone parameters found to unfreeze.")
		return False

	for group in optimizer.param_groups:
		if group.get("name") == "backbone":
			return False

	optimizer.add_param_group({"params": backbone_params, "lr": lr_backbone, "name": "backbone"})
	logger.info("Phase 2 enabled: unfroze last %d MBConv blocks with lr_backbone=%.1e", unfreeze_blocks, lr_backbone)
	return True


def run_epoch(
	model: nn.Module,
	dataloader,
	criterion: nn.Module,
	optimizer: torch.optim.Optimizer,
	device: torch.device,
	training: bool,
) -> tuple[float, float]:
	"""Run one train/validation epoch and return loss and accuracy."""
	model.train(mode=training)

	total_loss = 0.0
	total_correct = 0
	total_samples = 0

	for images, labels in dataloader:
		images = images.to(device, non_blocking=True)
		labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

		optimizer.zero_grad(set_to_none=True)

		with torch.set_grad_enabled(training):
			logits = model(images)
			loss = criterion(logits, labels)

			if training:
				loss.backward()
				nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
				optimizer.step()

		probs = torch.sigmoid(logits)
		preds = (probs >= 0.5).long()
		targets = labels.long()

		batch_size = labels.size(0)
		total_loss += loss.item() * batch_size
		total_correct += int((preds == targets).sum().item())
		total_samples += batch_size

	epoch_loss = total_loss / max(total_samples, 1)
	epoch_acc = total_correct / max(total_samples, 1)
	return epoch_loss, epoch_acc


def _save_checkpoint(
	path: Path,
	epoch: int,
	model: nn.Module,
	optimizer: torch.optim.Optimizer,
	val_loss: float,
	val_acc: float,
	hparams: dict,
) -> None:
	"""Save a model checkpoint with metadata."""
	path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(
		{
			"epoch": epoch,
			"model_state_dict": model.state_dict(),
			"optimizer_state_dict": optimizer.state_dict(),
			"val_loss": val_loss,
			"val_acc": val_acc,
			"hparams": hparams,
		},
		path,
	)


def train(args: argparse.Namespace) -> None:
	"""Train EfficientNet-B0 with two-phase fine-tuning."""
	torch.manual_seed(42)
	np.random.seed(42)

	logger = configure_logging()

	models_dir = PROJECT_ROOT / "models"
	models_dir.mkdir(parents=True, exist_ok=True)

	manifest_path = PROJECT_ROOT / "data" / "interim" / "manifest_faces.csv"
	if not manifest_path.exists():
		raise FileNotFoundError(f"Manifest not found: {manifest_path}")

	num_workers = 0 if (os.name == "nt" or args.debug) else args.num_workers
	epochs = 3 if args.debug else args.epochs
	batch_size = 8 if args.debug else args.batch_size

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	logger.info("Using device: %s", device)

	train_loader = get_dataloader(
		split="train",
		manifest_path=manifest_path,
		batch_size=batch_size,
		num_workers=num_workers,
	)
	val_loader = get_dataloader(
		split="val",
		manifest_path=manifest_path,
		batch_size=batch_size,
		num_workers=num_workers,
	)

	model = build_model().to(device)
	criterion = nn.BCEWithLogitsLoss()
	optimizer = Adam(
		_get_trainable_head_params(model),
		lr=args.lr_head,
		weight_decay=1e-4,
	)
	optimizer.param_groups[0]["name"] = "head"
	scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

	start_epoch = 1
	history = {
		"train_loss": [],
		"val_loss": [],
		"train_acc": [],
		"val_acc": [],
		"lr": [],
	}

	history_path = models_dir / "training_history.json"
	if args.resume:
		resume_path = Path(args.resume)
		if not resume_path.is_absolute():
			resume_path = PROJECT_ROOT / resume_path
		checkpoint = torch.load(resume_path, map_location=device)

		resume_epoch = int(checkpoint.get("epoch", 0))
		if resume_epoch >= args.freeze_epochs + 1:
			_enable_phase2_unfreeze(model, optimizer, args.unfreeze_blocks, args.lr_backbone, logger)

		model.load_state_dict(checkpoint["model_state_dict"])
		optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
		start_epoch = resume_epoch + 1

		if history_path.exists():
			try:
				history = json.loads(history_path.read_text(encoding="utf-8"))
			except Exception:
				logger.warning("Unable to parse existing training history, creating a new one.")

		logger.info("Resumed training from %s at epoch %d", resume_path, start_epoch)

	best_val_loss = min(history["val_loss"]) if history["val_loss"] else float("inf")
	early_stop_counter = 0

	hparams = {
		"architecture": "efficientnet_b0",
		"weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
		"freeze_epochs": args.freeze_epochs,
		"unfreeze_blocks": args.unfreeze_blocks,
		"lr_head": args.lr_head,
		"lr_backbone": args.lr_backbone,
		"batch_size": batch_size,
		"weight_decay": 1e-4,
		"loss": "BCEWithLogitsLoss",
	}

	for epoch in range(start_epoch, epochs + 1):
		if epoch == args.freeze_epochs + 1:
			_enable_phase2_unfreeze(model, optimizer, args.unfreeze_blocks, args.lr_backbone, logger)

		epoch_start = time.time()

		train_loss, train_acc = run_epoch(
			model=model,
			dataloader=train_loader,
			criterion=criterion,
			optimizer=optimizer,
			device=device,
			training=True,
		)
		val_loss, val_acc = run_epoch(
			model=model,
			dataloader=val_loader,
			criterion=criterion,
			optimizer=optimizer,
			device=device,
			training=False,
		)

		scheduler.step(val_loss)

		current_lr = float(optimizer.param_groups[0]["lr"])
		elapsed = time.time() - epoch_start

		history["train_loss"].append(train_loss)
		history["val_loss"].append(val_loss)
		history["train_acc"].append(train_acc)
		history["val_acc"].append(val_acc)
		history["lr"].append(current_lr)

		logger.info(
			"Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f | lr=%.2e | %.1fs",
			epoch,
			epochs,
			train_loss,
			train_acc,
			val_loss,
			val_acc,
			current_lr,
			elapsed,
		)

		if val_loss < best_val_loss:
			best_val_loss = val_loss
			early_stop_counter = 0
			_save_checkpoint(
				path=models_dir / "checkpoint_best.pt",
				epoch=epoch,
				model=model,
				optimizer=optimizer,
				val_loss=val_loss,
				val_acc=val_acc,
				hparams=hparams,
			)
			logger.info("Saved best checkpoint (val_loss=%.4f)", val_loss)
		else:
			early_stop_counter += 1

		if early_stop_counter >= 7:
			logger.info("Early stopping triggered after %d epochs without val_loss improvement.", early_stop_counter)
			break

	_save_checkpoint(
		path=models_dir / "checkpoint_last.pt",
		epoch=epoch,
		model=model,
		optimizer=optimizer,
		val_loss=val_loss,
		val_acc=val_acc,
		hparams=hparams,
	)
	history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
	logger.info("Saved last checkpoint: %s", models_dir / "checkpoint_last.pt")
	logger.info("Saved training history: %s", history_path)


def load_best_model(device: torch.device | None = None) -> nn.Module:
	"""Load best checkpointed model and return it in eval mode."""
	if device is None:
		device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	checkpoint_path = PROJECT_ROOT / "models" / "checkpoint_best.pt"
	if not checkpoint_path.exists():
		raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")

	model = build_model().to(device)
	checkpoint = torch.load(checkpoint_path, map_location=device)
	model.load_state_dict(checkpoint["model_state_dict"])
	model.eval()
	return model


def parse_args() -> argparse.Namespace:
	"""Parse CLI arguments for training."""
	parser = argparse.ArgumentParser(description="Train EfficientNet-B0 for deepfake detection")
	parser.add_argument("--epochs", type=int, default=20)
	parser.add_argument("--batch_size", type=int, default=32)
	parser.add_argument("--num_workers", type=int, default=4)
	parser.add_argument("--freeze_epochs", type=int, default=5)
	parser.add_argument("--unfreeze_blocks", type=int, default=3)
	parser.add_argument("--lr_head", type=float, default=1e-3)
	parser.add_argument("--lr_backbone", type=float, default=1e-4)
	parser.add_argument("--debug", action="store_true")
	parser.add_argument("--resume", type=str, default=None)
	return parser.parse_args()


def main() -> None:
	"""CLI entrypoint for training."""
	args = parse_args()
	train(args)


if __name__ == "__main__":
	main()
