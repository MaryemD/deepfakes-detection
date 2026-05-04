"""Inference utilities for frame-level and video-level deepfake prediction."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from facenet_pytorch import MTCNN

from src.features.build_features import VAL_TRANSFORMS
from src.models.train_model import build_model
from src.visualization.grad_cam import GradCAM, overlay_cam_on_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure_logging() -> logging.Logger:
	"""Configure logger for prediction module."""
	logger = logging.getLogger(__name__)
	if logger.handlers:
		return logger

	logger.setLevel(logging.INFO)
	handler = logging.StreamHandler()
	handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
	logger.addHandler(handler)
	logger.propagate = False
	return logger


def load_model(model_path: Path, device: torch.device) -> nn.Module:
	"""Load model checkpoint and return model in eval mode."""
	if not model_path.exists():
		raise FileNotFoundError(f"Checkpoint not found: {model_path}")

	model = build_model().to(device)
	checkpoint = torch.load(model_path, map_location=device)
	model.load_state_dict(checkpoint["model_state_dict"])
	model.eval()
	return model


def predict_frame(model: nn.Module, image_tensor: torch.Tensor, device: torch.device) -> float:
	"""Predict deepfake probability for a single 224x224 tensor."""
	model.eval()
	with torch.no_grad():
		if image_tensor.ndim == 3:
			image_tensor = image_tensor.unsqueeze(0)
		logits = model(image_tensor.to(device, non_blocking=True))
		prob = torch.sigmoid(logits).squeeze().item()
	return float(prob)


def predict_video(
	video_path: Path,
	model: nn.Module,
	device: torch.device,
	step: int = 10,
	max_frames: int = 30,
	save_gradcam: bool = False,
	gradcam_dir: Optional[Path] = None,
	gradcam_max_samples: int = 5,
) -> dict:
	"""Predict deepfake score for a video by averaging per-frame face scores."""
	logger = configure_logging()
	frame_scores: list[float] = []
	processed = 0
	gradcam_saved = 0
	gradcam = GradCAM(model=model) if save_gradcam else None
	if save_gradcam:
		if gradcam_dir is None:
			gradcam_dir = PROJECT_ROOT / "reports" / "figures" / "deepfakedetection" / "gradcam"
		gradcam_dir.mkdir(parents=True, exist_ok=True)

	try:
		mtcnn = MTCNN(keep_all=False, device=device)
		cap = cv2.VideoCapture(str(video_path))
		if not cap.isOpened():
			logger.warning("Unable to open video: %s", video_path)
			return {
				"video_path": str(video_path),
				"score": 0.0,
				"verdict": "RÉEL",
				"n_frames_processed": 0,
				"frame_scores": [],
			}
	except Exception as exc:
		logger.warning("Failed to initialize video processing for %s: %s", video_path, exc)
		return {
			"video_path": str(video_path),
			"score": 0.0,
			"verdict": "RÉEL",
			"n_frames_processed": 0,
			"frame_scores": [],
		}

	frame_idx = 0
	try:
		while processed < max_frames:
			success, frame_bgr = cap.read()
			if not success:
				break

			if frame_idx % step != 0:
				frame_idx += 1
				continue

			try:
				frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
				boxes, _ = mtcnn.detect(frame_rgb)
				if boxes is None or len(boxes) == 0 or boxes[0] is None:
					frame_idx += 1
					continue

				x1, y1, x2, y2 = boxes[0]
				h, w = frame_rgb.shape[:2]
				x1 = max(0, min(w - 1, int(x1)))
				y1 = max(0, min(h - 1, int(y1)))
				x2 = max(1, min(w, int(x2)))
				y2 = max(1, min(h, int(y2)))

				if x2 <= x1 or y2 <= y1:
					frame_idx += 1
					continue

				face_rgb = frame_rgb[y1:y2, x1:x2]
				if face_rgb.size == 0:
					frame_idx += 1
					continue

				face_rgb = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
				face_pil = Image.fromarray(face_rgb)
				face_tensor = VAL_TRANSFORMS(face_pil)
				score = predict_frame(model=model, image_tensor=face_tensor, device=device)
				frame_scores.append(float(score))

				if gradcam is not None and gradcam_saved < max(0, gradcam_max_samples):
					try:
						cam_map = gradcam.generate(face_tensor)
						overlay_rgb = overlay_cam_on_image(face_rgb, cam_map, alpha=0.45)
						overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
						output_name = f"{video_path.stem}_frame_{frame_idx:05d}_score_{score:.3f}.jpg"
						cv2.imwrite(str(gradcam_dir / output_name), overlay_bgr)
						gradcam_saved += 1
					except Exception as exc:
						logger.warning("Grad-CAM generation failed at frame %d: %s", frame_idx, exc)

				processed += 1
			except Exception as exc:
				logger.warning("Skipping frame %d due to processing error: %s", frame_idx, exc)

			frame_idx += 1
	except Exception as exc:
		logger.warning("Video processing interrupted for %s: %s", video_path, exc)
	finally:
		if gradcam is not None:
			gradcam.close()
		cap.release()

	score = float(np.mean(frame_scores)) if frame_scores else 0.0
	verdict = "DEEPFAKE" if score >= 0.5 else "RÉEL"
	return {
		"video_path": str(video_path),
		"score": score,
		"verdict": verdict,
		"n_frames_processed": len(frame_scores),
		"gradcam_saved": gradcam_saved,
		"frame_scores": frame_scores,
	}


def parse_args() -> argparse.Namespace:
	"""Parse CLI arguments for prediction script."""
	parser = argparse.ArgumentParser(description="Predict deepfake score for a video")
	parser.add_argument("--video", type=str, required=True)
	parser.add_argument("--model", type=str, default="models/checkpoint_best.pt")
	parser.add_argument("--step", type=int, default=10)
	parser.add_argument("--max_frames", type=int, default=30)
	parser.add_argument("--save_gradcam", action="store_true", help="Save Grad-CAM overlays for sampled frames")
	parser.add_argument(
		"--gradcam_dir",
		type=str,
		default="reports/figures/deepfakedetection/gradcam",
		help="Output directory for Grad-CAM overlays",
	)
	parser.add_argument("--gradcam_max_samples", type=int, default=5)
	return parser.parse_args()


def main() -> None:
	"""CLI entrypoint for video prediction."""
	args = parse_args()

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	video_path = Path(args.video)
	model_path = Path(args.model)
	if not model_path.is_absolute():
		model_path = PROJECT_ROOT / model_path

	try:
		model = load_model(model_path=model_path, device=device)
		result = predict_video(
			video_path=video_path,
			model=model,
			device=device,
			step=args.step,
			max_frames=args.max_frames,
			save_gradcam=args.save_gradcam,
			gradcam_dir=PROJECT_ROOT / args.gradcam_dir,
			gradcam_max_samples=args.gradcam_max_samples,
		)
	except Exception as exc:
		result = {
			"video_path": str(video_path),
			"score": 0.0,
			"verdict": "RÉEL",
			"n_frames_processed": 0,
			"frame_scores": [],
			"error": str(exc),
		}

	print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
	main()
