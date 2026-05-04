"""Visualization utilities for preprocessing quality and dataset statistics."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
	from scipy.integrate import trapezoid
except ImportError:
	from scipy.integrate import trapz as trapezoid

try:
	from facenet_pytorch import MTCNN
except ImportError:  # pragma: no cover - optional dependency for specific preprocessing plots
	MTCNN = None

from src.features.build_features import DeepfakeDataset, TRAIN_TRANSFORMS, VAL_TRANSFORMS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_COLOR = "#1f77b4"
FAKE_COLOR = "#d62728"


def configure_logging() -> logging.Logger:
	"""Configure logger for visualization module."""
	logger = logging.getLogger(__name__)
	if logger.handlers:
		return logger

	logger.setLevel(logging.INFO)
	handler = logging.StreamHandler()
	handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
	logger.addHandler(handler)
	logger.propagate = False
	return logger


def _label_name(label: int) -> str:
	"""Map numeric label to class name."""
	return "real" if int(label) == 0 else "fake"


def _apply_clahe_bgr(image_bgr: np.ndarray) -> np.ndarray:
	"""Apply CLAHE on luminance channel for contrast enhancement."""
	lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
	l_channel, a_channel, b_channel = cv2.split(lab)
	clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
	l_eq = clahe.apply(l_channel)
	enhanced = cv2.merge([l_eq, a_channel, b_channel])
	return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def _apply_laplacian_sharpen(image_bgr: np.ndarray) -> np.ndarray:
	"""Apply mild sharpening to preserve subtle edge details."""
	kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
	return cv2.filter2D(image_bgr, -1, kernel)


def _align_image_demo(image_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
	"""Rotate image for alignment visualization using angle from manifest."""
	if abs(float(angle_deg)) < 1e-3:
		return image_bgr.copy()
	h, w = image_bgr.shape[:2]
	center = (w / 2.0, h / 2.0)
	matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
	return cv2.warpAffine(
		image_bgr,
		matrix,
		(w, h),
		flags=cv2.INTER_LINEAR,
		borderMode=cv2.BORDER_REPLICATE,
	)


def _pick_examples_by_reason(df: pd.DataFrame, reason: str) -> list[pd.Series]:
	"""Pick two examples for a rejection reason, preferring one per class."""
	subset = df[df["rejection_reason"] == reason]
	chosen: list[pd.Series] = []

	for label in [0, 1]:
		class_rows = subset[subset["label"] == label]
		if not class_rows.empty:
			chosen.append(class_rows.sample(1, random_state=42 + label).iloc[0])

	if len(chosen) < 2 and not subset.empty:
		remaining = subset.drop(index=[row.name for row in chosen], errors="ignore")
		if not remaining.empty:
			chosen.append(remaining.sample(1, random_state=123).iloc[0])

	return chosen[:2]


def _random_valid_rows(valid_faces: pd.DataFrame, per_class: int = 4) -> list[pd.Series]:
	"""Sample valid rows with class balance for report figures."""
	selected_rows: list[pd.Series] = []
	for label in [0, 1]:
		label_rows = valid_faces[valid_faces["label"] == label]
		video_ids = sorted(label_rows["video_id"].astype(str).unique().tolist())
		random.shuffle(video_ids)
		selected_videos = video_ids[:per_class]
		for vid in selected_videos:
			sampled = label_rows[label_rows["video_id"].astype(str) == vid].sample(1, random_state=42).iloc[0]
			selected_rows.append(sampled)
	return selected_rows


def _save_step_before_after(valid_faces: pd.DataFrame, output_dir: Path) -> None:
	"""Save before/after figures for CLAHE, sharpening, and alignment steps."""
	# Use one accepted sample from each class to keep the comparison readable.
	examples: list[pd.Series] = []
	for label in [0, 1]:
		rows = valid_faces[valid_faces["label"] == label]
		if not rows.empty:
			examples.append(rows.sample(1, random_state=42 + label).iloc[0])

	step_configs = [
		("CLAHE", "clahe_before_after.png"),
		("Laplacian sharpening", "sharpen_before_after.png"),
		("Face alignment", "alignment_before_after.png"),
	]

	for step_name, filename in step_configs:
		fig, axes = plt.subplots(nrows=max(1, len(examples)), ncols=2, figsize=(10, 5 * max(1, len(examples))))
		if len(examples) == 1:
			axes = np.array([axes])

		for idx, row in enumerate(examples):
			raw_path = PROJECT_ROOT / row["frame_path"]
			if not raw_path.exists():
				continue

			raw_bgr = cv2.imread(str(raw_path))
			if raw_bgr is None:
				continue

			# Use a central crop as a robust visual proxy for pre-face-processing stage.
			h, w = raw_bgr.shape[:2]
			y1, y2 = int(0.2 * h), int(0.8 * h)
			x1, x2 = int(0.2 * w), int(0.8 * w)
			before = raw_bgr[y1:y2, x1:x2]

			if step_name == "CLAHE":
				after = _apply_clahe_bgr(before)
			elif step_name == "Laplacian sharpening":
				after = _apply_laplacian_sharpen(_apply_clahe_bgr(before))
			else:
				angle = float(row.get("alignment_angle", 0.0))
				after = _align_image_demo(_apply_laplacian_sharpen(_apply_clahe_bgr(before)), angle)

			axes[idx, 0].imshow(cv2.cvtColor(before, cv2.COLOR_BGR2RGB))
			axes[idx, 0].set_title(f"Avant - {step_name} ({_label_name(int(row['label']))})")
			axes[idx, 0].axis("off")

			axes[idx, 1].imshow(cv2.cvtColor(after, cv2.COLOR_BGR2RGB))
			axes[idx, 1].set_title(f"Après - {step_name} ({_label_name(int(row['label']))})")
			axes[idx, 1].axis("off")

		fig.suptitle(f"Visualisation avant/après: {step_name}", fontsize=16)
		fig.tight_layout(rect=[0, 0, 1, 0.95])
		fig.savefig(output_dir / filename, dpi=150)
		plt.close(fig)


def _save_augmentation_preview(valid_faces: pd.DataFrame, output_dir: Path) -> None:
	"""Save one figure showing multiple training-time augmentations."""
	if valid_faces.empty:
		return

	sample_row = valid_faces.sample(1, random_state=123).iloc[0]
	face_path = PROJECT_ROOT / sample_row["face_path"]
	if not face_path.exists():
		return

	image = Image.open(face_path).convert("RGB")

	# Create a deterministic panel by seeding each augmentation call.
	n_aug = 8
	fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(12, 12))
	flat_axes = axes.flatten()

	flat_axes[0].imshow(image)
	flat_axes[0].set_title("Original")
	flat_axes[0].axis("off")

	for i in range(1, 9):
		random.seed(42 + i)
		np.random.seed(42 + i)
		aug_tensor = TRAIN_TRANSFORMS(image)
		aug_img = aug_tensor.permute(1, 2, 0).numpy()
		# Undo normalization for display.
		mean = np.array([0.485, 0.456, 0.406])
		std = np.array([0.229, 0.224, 0.225])
		aug_img = np.clip((aug_img * std) + mean, 0, 1)
		flat_axes[i].imshow(aug_img)
		flat_axes[i].set_title(f"Augmentation {i}")
		flat_axes[i].axis("off")

	fig.suptitle("Aperçu des augmentations (avant/après)", fontsize=16)
	fig.tight_layout(rect=[0, 0, 1, 0.95])
	fig.savefig(output_dir / "augmentation_preview.png", dpi=150)
	plt.close(fig)


def _compute_eye_angle(image_bgr: np.ndarray, mtcnn: MTCNN) -> tuple[float, tuple[int, int, int, int] | None]:
	"""Detect a face and return the eye-axis angle plus bounding box when available."""
	image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
	boxes, _, landmarks = mtcnn.detect(image_rgb, landmarks=True)
	if boxes is None or len(boxes) == 0 or boxes[0] is None:
		return 0.0, None

	x1, y1, x2, y2 = boxes[0]
	if landmarks is None or len(landmarks) == 0 or landmarks[0] is None:
		return 0.0, (int(x1), int(y1), int(x2), int(y2))

	left_eye = landmarks[0][0]
	right_eye = landmarks[0][1]
	angle = float(np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))
	return angle, (int(x1), int(y1), int(x2), int(y2))


def _draw_bbox(image_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
	"""Draw a green face bounding box on a copy of the image."""
	annotated = image_bgr.copy()
	x1, y1, x2, y2 = bbox
	cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
	return annotated


def _plot_pipeline_one_sample(valid_faces: pd.DataFrame, output_dir: Path) -> None:
	"""Generate a 7-stage preprocessing pipeline diagram for one fake sample."""
	if MTCNN is None:
		return

	random.seed(42)
	np.random.seed(42)

	fake_rows = valid_faces[valid_faces["label"] == 1]
	if fake_rows.empty:
		return

	row = fake_rows.sample(1, random_state=42).iloc[0]
	raw_path = PROJECT_ROOT / row["frame_path"]
	image_bgr = cv2.imread(str(raw_path))
	if image_bgr is None:
		return

	mtcnn = MTCNN(keep_all=False, device=torch.device("cpu"))
	angle, bbox = _compute_eye_angle(image_bgr, mtcnn)
	if bbox is None:
		return

	x1, y1, x2, y2 = bbox
	h, w = image_bgr.shape[:2]
	bw = max(0.0, float(x2 - x1))
	bh = max(0.0, float(y2 - y1))
	margin_x = int(0.30 * bw)
	margin_y = int(0.30 * bh)
	left = max(0, x1 - margin_x)
	top = max(0, y1 - margin_y)
	right = min(w, x2 + margin_x)
	bottom = min(h, y2 + margin_y)

	crop = image_bgr[top:bottom, left:right]
	if crop.size == 0:
		return

	resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
	aligned = _align_image_demo(resized, angle)
	clahe = _apply_clahe_bgr(aligned)
	final = _apply_laplacian_sharpen(clahe)

	fig, axes = plt.subplots(1, 7, figsize=(28, 4))
	stages = [
		("Image brute", image_bgr),
		("Boîte englobante", _draw_bbox(image_bgr, bbox)),
		("Rognage avec marge", crop),
		("Redimensionnement 224×224", resized),
		("Alignement oculaire", aligned),
		("CLAHE", clahe),
		("Sharpening final", final),
	]

	for idx, (title, panel) in enumerate(stages):
		axes[idx].imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
		axes[idx].set_title(title, fontsize=10)
		axes[idx].axis("off")
		if idx < len(stages) - 1:
			axes[idx].annotate(
				"",
				xy=(1.03, 0.5),
				xycoords="axes fraction",
				xytext=(0.97, 0.5),
				textcoords="axes fraction",
				arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#555555"},
			)

	fig.suptitle("Pipeline de prétraitement — exemple complet", fontsize=16)
	fig.tight_layout(rect=[0, 0, 1, 0.92])
	save_path = output_dir / "pipeline_one_sample.png"
	fig.savefig(save_path, dpi=200)
	plt.close(fig)


def _plot_rejection_analysis(faces_df: pd.DataFrame, output_dir: Path) -> None:
	"""Generate a stacked horizontal bar chart of rejection reasons by class."""
	random.seed(42)
	np.random.seed(42)

	rejected = faces_df[faces_df["rejected"]].copy()
	if rejected.empty:
		return

	counts = rejected.groupby(["rejection_reason", "label"]).size().unstack(fill_value=0)
	counts = counts.reindex(sorted(counts.index, key=lambda reason: counts.loc[reason].sum(), reverse=True))
	real_counts = counts.get(0, pd.Series(0, index=counts.index))
	fake_counts = counts.get(1, pd.Series(0, index=counts.index))

	fig, ax = plt.subplots(figsize=(12, max(6, 0.6 * len(counts))))
	ax.barh(counts.index, real_counts, color=REAL_COLOR, label="Réel")
	ax.barh(counts.index, fake_counts, left=real_counts, color=FAKE_COLOR, label="Faux")
	ax.set_xlabel("Nombre de frames rejetées")
	ax.set_ylabel("Motif de rejet")
	ax.set_title("Analyse des rejets par classe et par motif")
	ax.legend()
	fig.suptitle("Analyse des rejets par classe et par motif", fontsize=16)
	fig.tight_layout(rect=[0, 0, 1, 0.94])
	save_path = output_dir / "rejection_analysis.png"
	fig.savefig(save_path, dpi=150)
	plt.close(fig)


def _plot_quality_distributions(faces_df: pd.DataFrame, output_dir: Path) -> None:
	"""Generate KDE, scatter, and box plots for quality diagnostics."""
	random.seed(42)
	np.random.seed(42)

	accepted = faces_df[~faces_df["rejected"]].copy()
	if accepted.empty:
		return

	accepted["classe"] = accepted["label"].map({0: "Réel", 1: "Faux"})
	palette = {"Réel": REAL_COLOR, "Faux": FAKE_COLOR}

	fig, axes = plt.subplots(2, 2, figsize=(14, 10))

	sns.kdeplot(data=accepted, x="blur_score", hue="classe", fill=True, common_norm=False, palette=palette, ax=axes[0, 0])
	axes[0, 0].set_title("Distribution KDE du score de flou")
	axes[0, 0].set_xlabel("Score de flou")
	axes[0, 0].set_ylabel("Densité")

	sns.kdeplot(data=accepted, x="brightness_mean", hue="classe", fill=True, common_norm=False, palette=palette, ax=axes[0, 1])
	axes[0, 1].set_title("Distribution KDE de la luminosité moyenne")
	axes[0, 1].set_xlabel("Luminosité moyenne")
	axes[0, 1].set_ylabel("Densité")

	sns.scatterplot(data=accepted, x="blur_score", y="brightness_mean", hue="classe", palette=palette, alpha=0.7, ax=axes[1, 0])
	axes[1, 0].set_title("Relation entre netteté et luminosité")
	axes[1, 0].set_xlabel("Score de flou")
	axes[1, 0].set_ylabel("Luminosité moyenne")

	sns.boxplot(data=accepted, x="classe", y="alignment_angle", hue="classe", palette=palette, dodge=False, ax=axes[1, 1])
	if axes[1, 1].legend_ is not None:
		axes[1, 1].legend_.remove()
	axes[1, 1].set_title("Distribution des angles d'alignement")
	axes[1, 1].set_xlabel("Classe")
	axes[1, 1].set_ylabel("Angle d'alignement (degrés)")

	fig.suptitle("Distribution des indicateurs de qualité", fontsize=16)
	fig.tight_layout(rect=[0, 0, 1, 0.95])
	save_path = output_dir / "quality_distributions.png"
	fig.savefig(save_path, dpi=150)
	plt.close(fig)


def plot_train_val_curves(history_path: Path) -> None:
	"""Plot train/validation loss and accuracy curves from training history."""
	history_path = Path(history_path)
	if not history_path.is_absolute():
		history_path = PROJECT_ROOT / history_path

	if not history_path.exists():
		raise FileNotFoundError(f"Training history not found: {history_path}")

	output_dir = PROJECT_ROOT / "reports" / "figures" / "training"
	output_dir.mkdir(parents=True, exist_ok=True)

	history = json.loads(history_path.read_text(encoding="utf-8"))
	train_loss = history.get("train_loss", [])
	val_loss = history.get("val_loss", [])
	train_acc = history.get("train_acc", [])
	val_acc = history.get("val_acc", [])

	if not val_loss:
		raise ValueError("val_loss is empty in training history.")

	epochs = np.arange(1, len(val_loss) + 1)
	best_epoch = int(np.argmin(np.array(val_loss))) + 1

	fig, axes = plt.subplots(1, 2, figsize=(14, 5))

	axes[0].plot(epochs, train_loss, marker="o", color="blue", label="Train")
	axes[0].plot(epochs, val_loss, marker="o", color="red", label="Validation")
	axes[0].axvline(
		x=best_epoch,
		linestyle="--",
		color="gray",
		label=f"Meilleur modèle (ép. {best_epoch})",
	)
	axes[0].set_title("Perte")
	axes[0].set_xlabel("Époque")
	axes[0].set_ylabel("Perte (BCE)")
	axes[0].grid(alpha=0.3)
	axes[0].legend()

	axes[1].plot(epochs, np.array(train_acc) * 100.0, marker="o", color="blue", label="Train")
	axes[1].plot(epochs, np.array(val_acc) * 100.0, marker="o", color="red", label="Validation")
	axes[1].axvline(
		x=best_epoch,
		linestyle="--",
		color="gray",
		label=f"Meilleur modèle (ép. {best_epoch})",
	)
	axes[1].set_title("Précision")
	axes[1].set_xlabel("Époque")
	axes[1].set_ylabel("Précision (%)")
	axes[1].grid(alpha=0.3)
	axes[1].legend()

	fig.suptitle("Courbes d'Entraînement — EfficientNet-B0", fontsize=14)
	plt.tight_layout(rect=[0, 0, 1, 0.95])
	fig.savefig(output_dir / "train_val_curves.png", dpi=200)
	plt.close(fig)


def plot_lr_schedule(history_path: Path) -> None:
	"""Plot LR evolution from training history."""
	history_path = Path(history_path)
	if not history_path.is_absolute():
		history_path = PROJECT_ROOT / history_path

	if not history_path.exists():
		raise FileNotFoundError(f"Training history not found: {history_path}")

	output_dir = PROJECT_ROOT / "reports" / "figures" / "training"
	output_dir.mkdir(parents=True, exist_ok=True)

	history = json.loads(history_path.read_text(encoding="utf-8"))
	lr_values = history.get("lr", [])
	if not lr_values:
		raise ValueError("lr list is empty in training history.")

	epochs = np.arange(1, len(lr_values) + 1)

	fig, ax = plt.subplots(figsize=(10, 4))
	ax.plot(epochs, lr_values, marker="o", color="green")
	ax.set_yscale("log")
	ax.set_xlabel("Époque")
	ax.set_ylabel("Taux d'apprentissage")
	ax.set_title("Évolution du Learning Rate (ReduceLROnPlateau)")
	ax.grid(which="both", alpha=0.3)
	plt.tight_layout()
	fig.savefig(output_dir / "lr_schedule.png", dpi=200)
	plt.close(fig)


def plot_prediction_samples(manifest_path: Path, model: torch.nn.Module, device: torch.device, n: int = 8) -> None:
	"""Plot balanced test-split predictions with correctness-colored borders."""
	random.seed(42)
	np.random.seed(42)

	manifest_path = Path(manifest_path)
	if not manifest_path.is_absolute():
		manifest_path = PROJECT_ROOT / manifest_path

	if not manifest_path.exists():
		raise FileNotFoundError(f"Manifest not found: {manifest_path}")

	output_dir = PROJECT_ROOT / "reports" / "figures" / "training"
	output_dir.mkdir(parents=True, exist_ok=True)

	df = pd.read_csv(manifest_path)
	if "rejected" in df.columns and df["rejected"].dtype == object:
		df["rejected"] = df["rejected"].astype(str).str.lower().isin(["true", "1", "yes"])
	elif "rejected" not in df.columns:
		df["rejected"] = False

	test_df = df[(df["split"] == "test") & (~df["rejected"])].copy()
	if test_df.empty:
		raise ValueError("No accepted test samples found in manifest.")

	n_even = max(2, n if n % 2 == 0 else n - 1)
	half = n_even // 2

	real_df = test_df[test_df["label"] == 0]
	fake_df = test_df[test_df["label"] == 1]
	if real_df.empty or fake_df.empty:
		raise ValueError("Both real and fake classes are required in test split.")

	real_n = min(half, len(real_df))
	fake_n = min(half, len(fake_df))
	selected = pd.concat(
		[
			real_df.sample(real_n, random_state=42),
			fake_df.sample(fake_n, random_state=42),
		],
		ignore_index=True,
	)
	selected = selected.sample(frac=1.0, random_state=42).reset_index(drop=True)

	n_cols = max(1, selected.shape[0] // 2)
	fig, axes = plt.subplots(2, n_cols, figsize=(16, 5))
	if isinstance(axes, np.ndarray):
		flat_axes = axes.flatten()
	else:
		flat_axes = np.array([axes])

	model.eval()
	mean = np.array([0.485, 0.456, 0.406])
	std = np.array([0.229, 0.224, 0.225])

	for idx, ax in enumerate(flat_axes):
		if idx >= len(selected):
			ax.axis("off")
			continue

		row = selected.iloc[idx]
		img_path = PROJECT_ROOT / str(row["face_path"])
		if not img_path.exists():
			ax.axis("off")
			continue

		try:
			img_pil = Image.open(img_path).convert("RGB")
			img_tensor = VAL_TRANSFORMS(img_pil)
			with torch.no_grad():
				logits = model(img_tensor.unsqueeze(0).to(device, non_blocking=True))
				prob = float(torch.sigmoid(logits).squeeze().item())

			display_img = img_tensor.permute(1, 2, 0).numpy()
			display_img = np.clip((display_img * std) + mean, 0, 1)
			ax.imshow(display_img)

			true_label = int(row["label"])
			pred_label = 1 if prob >= 0.5 else 0
			true_name = "RÉEL" if true_label == 0 else "DEEPFAKE"
			border_color = "green" if pred_label == true_label else "red"
			for spine in ax.spines.values():
				spine.set_visible(True)
				spine.set_color(border_color)
				spine.set_linewidth(3)

			ax.set_title(f"Vrai: {true_name}\nScore: {prob * 100:.1f}%", fontsize=9)
			ax.axis("off")
		except Exception:
			ax.axis("off")

	fig.suptitle("Exemples de Prédictions — Split Test", fontsize=14)
	plt.tight_layout(rect=[0, 0, 1, 0.93])
	fig.savefig(output_dir / "prediction_samples.png", dpi=200)
	plt.close(fig)


def _binary_confusion_matrix(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> np.ndarray:
	"""Return a 2x2 confusion matrix for binary classification."""
	y_true = np.asarray(y_true, dtype=int)
	y_pred = (np.asarray(y_score, dtype=float) >= threshold).astype(int)
	tn = int(np.sum((y_true == 0) & (y_pred == 0)))
	fp = int(np.sum((y_true == 0) & (y_pred == 1)))
	fn = int(np.sum((y_true == 1) & (y_pred == 0)))
	tp = int(np.sum((y_true == 1) & (y_pred == 1)))
	return np.array([[tn, fp], [fn, tp]], dtype=int)


def _binary_classification_metrics(cm: np.ndarray, y_true: np.ndarray | None = None, y_score: np.ndarray | None = None) -> dict[str, float]:
	"""Compute standard binary metrics from a confusion matrix."""
	tn, fp = int(cm[0, 0]), int(cm[0, 1])
	fn, tp = int(cm[1, 0]), int(cm[1, 1])
	total = tn + fp + fn + tp
	accuracy = (tn + tp) / total if total else 0.0
	precision = tp / (tp + fp) if (tp + fp) else 0.0
	recall = tp / (tp + fn) if (tp + fn) else 0.0
	f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

	metrics = {
		"accuracy": float(accuracy),
		"precision": float(precision),
		"recall": float(recall),
		"f1": float(f1),
		"support": float(total),
	}
	if y_true is not None and y_score is not None:
		metrics["roc_auc"] = float(_binary_roc_auc_score(np.asarray(y_true, dtype=int), np.asarray(y_score, dtype=float)))
	return metrics


def _binary_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Compute FPR, TPR, and thresholds for a binary ROC curve."""
	y_true = np.asarray(y_true, dtype=int)
	y_score = np.asarray(y_score, dtype=float)
	if y_true.size == 0:
		return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([np.inf, -np.inf])

	positive_count = int(np.sum(y_true == 1))
	negative_count = int(np.sum(y_true == 0))
	if positive_count == 0 or negative_count == 0:
		return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([np.inf, -np.inf])

	order = np.argsort(-y_score, kind="mergesort")
	sorted_true = y_true[order]
	sorted_score = y_score[order]
	tps = np.cumsum(sorted_true == 1)
	fps = np.cumsum(sorted_true == 0)
	distinct_indices = np.where(np.diff(sorted_score))[0]
	threshold_indices = np.r_[distinct_indices, y_true.size - 1]
	fpr = np.r_[0.0, fps[threshold_indices] / negative_count]
	tpr = np.r_[0.0, tps[threshold_indices] / positive_count]
	thresholds = np.r_[np.inf, sorted_score[threshold_indices]]
	return fpr, tpr, thresholds


def _binary_roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
	"""Compute ROC-AUC using the trapezoidal integral of the ROC curve."""
	fpr, tpr, _ = _binary_roc_curve(y_true, y_score)
	return float(trapezoid(tpr, fpr))


def evaluate_split(
	manifest_path: Path,
	model: torch.nn.Module,
	device: torch.device,
	split: str = "test",
	batch_size: int = 32,
	num_workers: int = 0,
) -> dict[str, float | int | list[list[int]]]:
	"""Evaluate the model on a split and return metrics and confusion matrix."""
	manifest_path = Path(manifest_path)
	if not manifest_path.is_absolute():
		manifest_path = PROJECT_ROOT / manifest_path

	output_dir = PROJECT_ROOT / "reports" / "figures" / "training"
	output_dir.mkdir(parents=True, exist_ok=True)

	dataset = DeepfakeDataset(manifest_path=manifest_path, split=split, transform=VAL_TRANSFORMS)
	if len(dataset) == 0:
		raise ValueError(f"No samples available for split '{split}'.")

	dataloader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=torch.cuda.is_available(),
	)

	model.eval()
	y_true: list[int] = []
	y_score: list[float] = []

	with torch.no_grad():
		for images, labels in dataloader:
			images = images.to(device, non_blocking=True)
			logits = model(images)
			probs = torch.sigmoid(logits).squeeze(1).detach().cpu().numpy()
			y_score.extend([float(value) for value in np.atleast_1d(probs)])
			y_true.extend([int(value) for value in labels.cpu().numpy().tolist()])

	y_true_arr = np.asarray(y_true, dtype=int)
	y_score_arr = np.asarray(y_score, dtype=float)
	confusion_matrix = _binary_confusion_matrix(y_true_arr, y_score_arr)
	metrics = _binary_classification_metrics(confusion_matrix, y_true_arr, y_score_arr)
	metrics["confusion_matrix"] = confusion_matrix.tolist()
	metrics["split"] = split
	metrics["samples"] = int(y_true_arr.size)

	metrics_path = output_dir / f"evaluation_metrics_{split}.json"
	metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

	fig, ax = plt.subplots(figsize=(6.8, 5.8))
	sns.heatmap(
		confusion_matrix,
		annot=True,
		fmt="d",
		cmap="Blues",
		cbar=False,
		xticklabels=["Prédit Réel", "Prédit Faux"],
		yticklabels=["Vrai Réel", "Vrai Faux"],
		ax=ax,
	)
	ax.set_xlabel("Classe prédite")
	ax.set_ylabel("Classe réelle")
	ax.set_title(f"Matrice de confusion — Split {split.upper()}")
	plt.tight_layout()
	fig.savefig(output_dir / f"confusion_matrix_{split}.png", dpi=200)
	plt.close(fig)

	fpr, tpr, _ = _binary_roc_curve(y_true_arr, y_score_arr)
	roc_auc = float(metrics.get("roc_auc", _binary_roc_auc_score(y_true_arr, y_score_arr)))
	fig, ax = plt.subplots(figsize=(6.8, 5.8))
	ax.plot(fpr, tpr, color="#d62728", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
	ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.5, label="Hasard")
	ax.set_xlabel("Taux de faux positifs")
	ax.set_ylabel("Taux de vrais positifs")
	ax.set_title(f"Courbe ROC — Split {split.upper()}")
	ax.grid(alpha=0.3)
	ax.legend(loc="lower right")
	plt.tight_layout()
	fig.savefig(output_dir / f"roc_curve_{split}.png", dpi=200)
	plt.close(fig)

	return metrics


def plot_preprocessing_examples() -> None:
	"""Generate report figures for preprocessing quality and dataset diagnostics."""
	random.seed(42)
	np.random.seed(42)
	plt.style.use("seaborn-v0_8-whitegrid")
	sns.set_theme(style="whitegrid")
	logger = configure_logging()

	manifest_raw_path = PROJECT_ROOT / "data" / "interim" / "manifest_raw.csv"
	manifest_faces_path = PROJECT_ROOT / "data" / "interim" / "manifest_faces.csv"
	output_dir = PROJECT_ROOT / "reports" / "figures" / "preprocessing"
	output_dir.mkdir(parents=True, exist_ok=True)

	if not manifest_raw_path.exists() or not manifest_faces_path.exists():
		raise FileNotFoundError("manifest_raw.csv and manifest_faces.csv are required.")

	raw_df = pd.read_csv(manifest_raw_path)
	faces_df = pd.read_csv(manifest_faces_path)
	if "rejected" in faces_df.columns and faces_df["rejected"].dtype == object:
		faces_df["rejected"] = faces_df["rejected"].astype(str).str.lower().isin(["true", "1", "yes"])

	valid_faces = faces_df[~faces_df["rejected"]].copy()
	valid_faces["video_id"] = valid_faces["video_id"].astype(str)

	# Figure 1: Raw frame vs final face crop.
	selected_rows = _random_valid_rows(valid_faces, per_class=4)
	fig, axes = plt.subplots(nrows=8, ncols=2, figsize=(12, 28))
	if axes.ndim == 1:
		axes = axes.reshape(8, 2)

	for row_idx, row in enumerate(tqdm(selected_rows, desc="Figure 1 rows")):
		raw_path = PROJECT_ROOT / row["frame_path"]
		face_path = PROJECT_ROOT / row["face_path"]
		class_name = _label_name(int(row["label"]))

		ax_raw = axes[row_idx, 0]
		ax_face = axes[row_idx, 1]

		if raw_path.exists():
			ax_raw.imshow(Image.open(raw_path).convert("RGB"))
		ax_raw.set_title(f"Vidéo {row['video_id']} ({class_name}) - Brut")
		ax_raw.axis("off")

		if face_path.exists():
			ax_face.imshow(Image.open(face_path).convert("RGB"))
		ax_face.set_title(f"Vidéo {row['video_id']} ({class_name}) - Final")
		ax_face.axis("off")

	for idx in range(len(selected_rows), 8):
		axes[idx, 0].axis("off")
		axes[idx, 1].axis("off")

	fig.suptitle("Exemples avant/après le prétraitement global", fontsize=18)
	fig.tight_layout(rect=[0, 0, 1, 0.985])
	before_after_path = output_dir / "before_after.png"
	fig.savefig(before_after_path, dpi=150)
	plt.close(fig)

	# Additional step-level before/after figures.
	_save_step_before_after(valid_faces, output_dir)

	# Figure 2: rejection examples.
	rejected_df = faces_df[faces_df["rejected"]].copy()
	no_face_examples = _pick_examples_by_reason(rejected_df, "no_face")
	blurry_examples = _pick_examples_by_reason(rejected_df, "too_blurry")
	rejected_examples = no_face_examples + blurry_examples

	fig2, axes2 = plt.subplots(nrows=2, ncols=2, figsize=(12, 10))
	flat_axes = axes2.flatten()
	for i, ax in enumerate(tqdm(flat_axes, desc="Figure 2 slots")):
		if i < len(rejected_examples):
			row = rejected_examples[i]
			raw_path = PROJECT_ROOT / row["frame_path"]
			if raw_path.exists():
				ax.imshow(Image.open(raw_path).convert("RGB"))
			ax.text(
				0.02,
				0.95,
				f"{row['rejection_reason']} ({_label_name(int(row['label']))})",
				transform=ax.transAxes,
				fontsize=12,
				color="red",
				verticalalignment="top",
				bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "red"},
			)
		ax.axis("off")

	fig2.suptitle("Exemples de rejets (aucun visage / trop flou)", fontsize=16)
	fig2.tight_layout(rect=[0, 0, 1, 0.96])
	rejected_path = output_dir / "rejected_frames.png"
	fig2.savefig(rejected_path, dpi=150)
	plt.close(fig2)

	# Figure 3: dataset-level statistics and balance diagnostics.
	accepted_df = faces_df[~faces_df["rejected"]].copy()
	accepted_df["class_name"] = accepted_df["label"].map({0: "real", 1: "fake"})

	fig3, axes3 = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))
	splits = ["train", "val", "test"]
	x = np.arange(len(splits))
	width = 0.35

	real_counts = [
		int(accepted_df[(accepted_df["split"] == s) & (accepted_df["label"] == 0)].shape[0])
		for s in splits
	]
	fake_counts = [
		int(accepted_df[(accepted_df["split"] == s) & (accepted_df["label"] == 1)].shape[0])
		for s in splits
	]
	axes3[0, 0].bar(x - width / 2, real_counts, width=width, color=REAL_COLOR, label="Réel")
	axes3[0, 0].bar(x + width / 2, fake_counts, width=width, color=FAKE_COLOR, label="Faux")
	axes3[0, 0].set_xticks(x)
	axes3[0, 0].set_xticklabels(splits)
	axes3[0, 0].set_title("Frames acceptées par split et classe")
	axes3[0, 0].set_xlabel("Split")
	axes3[0, 0].set_ylabel("Nombre de frames")
	axes3[0, 0].legend()

	blur_stats = accepted_df.groupby("label")["blur_score"].agg(["mean", "std"]).reindex([0, 1]).fillna(0.0)
	bright_stats = accepted_df.groupby("label")["brightness_mean"].agg(["mean", "std"]).reindex([0, 1]).fillna(0.0)
	classes = ["real", "fake"]
	axes3[0, 1].bar(classes, blur_stats["mean"].tolist(), yerr=blur_stats["std"].tolist(), color=[REAL_COLOR, FAKE_COLOR])
	axes3[0, 1].set_title("Netteté (Laplacien) moyenne ± écart-type")
	axes3[0, 1].set_ylabel("Variance du Laplacien")

	axes3[1, 0].bar(classes, bright_stats["mean"].tolist(), yerr=bright_stats["std"].tolist(), color=[REAL_COLOR, FAKE_COLOR])
	axes3[1, 0].set_title("Luminosité moyenne ± écart-type")
	axes3[1, 0].set_ylabel("Intensité grayscale")

	per_video = accepted_df.groupby(["video_id", "label"], as_index=False).size().rename(columns={"size": "frame_count"})
	real_hist = per_video[per_video["label"] == 0]["frame_count"].values
	fake_hist = per_video[per_video["label"] == 1]["frame_count"].values
	bins = np.arange(0, max(31, int(per_video["frame_count"].max()) + 2), 2) if not per_video.empty else np.arange(0, 32, 2)
	axes3[1, 1].hist(real_hist, bins=bins, alpha=0.7, color=REAL_COLOR, label="Réel")
	axes3[1, 1].hist(fake_hist, bins=bins, alpha=0.7, color=FAKE_COLOR, label="Faux")
	axes3[1, 1].set_title("Distribution des frames acceptées par vidéo")
	axes3[1, 1].set_xlabel("Frames acceptées / vidéo")
	axes3[1, 1].set_ylabel("Nombre de vidéos")
	axes3[1, 1].legend()

	fig3.suptitle("Statistiques et équilibre du jeu de données", fontsize=16)
	fig3.tight_layout(rect=[0, 0, 1, 0.95])
	stats_path = output_dir / "dataset_stats.png"
	fig3.savefig(stats_path, dpi=150)
	plt.close(fig3)

	# Figure 4: augmentation visualization.
	_save_augmentation_preview(valid_faces, output_dir)

	# Figure 5: complete preprocessing pipeline for one fake sample.
	_plot_pipeline_one_sample(valid_faces, output_dir)

	# Figure 6: rejection analysis by reason and class.
	_plot_rejection_analysis(faces_df, output_dir)

	# Figure 7: quality indicator distributions.
	_plot_quality_distributions(faces_df, output_dir)

	logger.info("Saved figure: %s", before_after_path)
	logger.info("Saved figure: %s", rejected_path)
	logger.info("Saved figure: %s", stats_path)
	logger.info("Saved figure: %s", output_dir / "clahe_before_after.png")
	logger.info("Saved figure: %s", output_dir / "sharpen_before_after.png")
	logger.info("Saved figure: %s", output_dir / "alignment_before_after.png")
	logger.info("Saved figure: %s", output_dir / "augmentation_preview.png")
	logger.info("Saved figure: %s", output_dir / "pipeline_one_sample.png")
	logger.info("Saved figure: %s", output_dir / "rejection_analysis.png")
	logger.info("Saved figure: %s", output_dir / "quality_distributions.png")


if __name__ == "__main__":
	plot_preprocessing_examples()
