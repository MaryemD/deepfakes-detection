"""Data preprocessing pipeline: frame extraction and face detection."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure_logging() -> logging.Logger:
    """Configure logging to both console and log file."""
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "preprocessing.log"

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def _load_split_map(split_dir: Path, logger: logging.Logger) -> dict[str, str]:
    """Load official split JSON files into a video_id -> split mapping.
    
    Handles two JSON formats:
    1. Flat list: ["001", "002", ...]
    2. Nested pairs: [["001", "002"], ["003", "004"], ...] where each pair is [original_id, deepfakes_id]
    3. Dict with 'videos' key: {"videos": ["001", "002", ...]}
    """
    split_map: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        split_file = split_dir / f"{split_name}.json"
        if not split_file.exists():
            logger.warning("Split file not found: %s", split_file)
            continue

        with split_file.open("r", encoding="utf-8") as f:
            payload: Any = json.load(f)

        ids = []
        
        if isinstance(payload, list):
            # Check if it's a list of pairs (nested) or flat list
            if payload and isinstance(payload[0], list):
                # Nested pairs format: [["001", "002"], ["003", "004"], ...]
                for pair in payload:
                    if isinstance(pair, list) and len(pair) >= 2:
                        # Add both original_id and deepfakes_id
                        ids.append(str(pair[0]))
                        ids.append(str(pair[1]))
            else:
                # Flat list format: ["001", "002", ...]
                ids = [str(vid) for vid in payload]
        elif isinstance(payload, dict):
            # Dict format: {"videos": ["001", "002", ...]}
            ids = [str(vid) for vid in payload.get("videos", [])]
        else:
            logger.warning("Unexpected split format in %s", split_file)
            ids = []

        for video_id in ids:
            split_map[str(video_id)] = split_name

    return split_map


def _extract_video_id(video_path: Path, is_fake: bool) -> str:
    """Extract canonical video ID from filename."""
    stem = video_path.stem
    return stem[:3] if is_fake else stem


def _mean_luminance(image_bgr: np.ndarray) -> float:
	"""Compute mean grayscale luminance for a BGR image."""
	return float(np.mean(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)))


def _apply_clahe_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE on luminance channel to improve local contrast."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_channel)
    enhanced = cv2.merge([l_eq, a_channel, b_channel])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def _apply_light_denoise(image_bgr: np.ndarray) -> np.ndarray:
    """Apply light Gaussian denoising to reduce sensor noise without blurring edges."""
    return cv2.GaussianBlur(image_bgr, (3, 3), 0.7)


def _apply_unsharp_mask(image_bgr: np.ndarray, amount: float = 1.5, radius: float = 1.0) -> np.ndarray:
    """Apply unsharp masking for controlled sharpening.
    
    Args:
        image_bgr: Input BGR image
        amount: Strength of sharpening (1.5 is moderate)
        radius: Gaussian blur radius for the base image (1.0 is light)
    
    Returns:
        Sharpened BGR image
    """
    blurred = cv2.GaussianBlur(image_bgr, (0, 0), radius)
    sharpened = cv2.addWeighted(image_bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _apply_laplacian_sharpen(image_bgr: np.ndarray) -> np.ndarray:
    """Apply a mild sharpening kernel to preserve high-frequency details. (Deprecated: use unsharp mask instead.)"""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image_bgr, -1, kernel)


def _align_face_from_landmarks(
    image_bgr: np.ndarray,
    left_eye: tuple[float, float],
    right_eye: tuple[float, float],
) -> tuple[np.ndarray, float]:
    """Rotate the face so the eye line becomes horizontal."""
    lx, ly = left_eye
    rx, ry = right_eye
    angle = np.degrees(np.arctan2(ry - ly, rx - lx))

    h, w = image_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned = cv2.warpAffine(
        image_bgr,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, float(angle)


def _compute_dataset_statistics(manifest_faces_df: pd.DataFrame, logger: logging.Logger) -> None:
    """Compute and log dataset-level stats useful for the report section."""
    class_names = {0: "real", 1: "fake"}
    accepted = manifest_faces_df[~manifest_faces_df["rejected"]].copy()

    stats_root = PROJECT_ROOT / "data" / "interim"
    stats_root.mkdir(parents=True, exist_ok=True)
    summary_path = stats_root / "dataset_stats_summary.csv"
    per_video_path = stats_root / "dataset_per_video_counts.csv"

    split_counts = (
        accepted.groupby(["split", "label"], as_index=False)
        .size()
        .rename(columns={"size": "accepted_frames"})
    )
    split_counts["class_name"] = split_counts["label"].map(class_names)

    blur_brightness = (
        accepted.groupby("label", as_index=False)
        .agg(
            blur_mean=("blur_score", "mean"),
            blur_std=("blur_score", "std"),
            brightness_mean=("brightness_mean", "mean"),
            brightness_std=("brightness_mean", "std"),
        )
        .fillna(0.0)
    )
    blur_brightness["class_name"] = blur_brightness["label"].map(class_names)

    per_video_counts = (
        accepted.groupby(["video_id", "label", "split"], as_index=False)
        .size()
        .rename(columns={"size": "accepted_frames"})
    )
    per_video_counts["class_name"] = per_video_counts["label"].map(class_names)

    # Persist statistics so visualization and report writing can reuse them.
    split_counts.to_csv(summary_path, index=False)
    per_video_counts.to_csv(per_video_path, index=False)

    logger.info("Accepted frames per class per split:\n%s", split_counts.to_string(index=False))
    for _, row in blur_brightness.iterrows():
        logger.info(
            "Class=%s | blur mean/std=%.2f/%.2f | brightness mean/std=%.2f/%.2f",
            row["class_name"],
            float(row["blur_mean"]),
            float(row["blur_std"]),
            float(row["brightness_mean"]),
            float(row["brightness_std"]),
        )
    logger.info("Saved dataset summary: %s", summary_path)
    logger.info("Saved per-video counts: %s", per_video_path)


def extract_frames(max_videos: int | None = None) -> Path:
    """Extract sparse frames from real/fake videos and write raw manifest."""
    logger = logging.getLogger(__name__)

    real_src = PROJECT_ROOT / "data" / "raw" / "FaceForensics++_C23" / "original"
    fake_src = PROJECT_ROOT / "data" / "raw" / "FaceForensics++_C23" / "Deepfakes"
    split_dir = PROJECT_ROOT / "data" / "raw" / "FaceForensics++_C23" / "csv"
    frames_root = PROJECT_ROOT / "data" / "interim" / "frames"
    manifest_path = PROJECT_ROOT / "data" / "interim" / "manifest_raw.csv"

    frames_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    split_map = _load_split_map(split_dir, logger)

    class_config = [
        ("real", 0, real_src, False),
        ("fake", 1, fake_src, True),
    ]

    rows: list[dict[str, Any]] = []
    video_counts: Counter[str] = Counter()
    frame_counts: Counter[str] = Counter()
    failed_videos: list[str] = []

    for class_name, label, src_dir, is_fake in class_config:
        if not src_dir.exists():
            logger.warning("Source directory not found for %s: %s", class_name, src_dir)
            continue

        video_paths = sorted(src_dir.glob("*.mp4"))
        if max_videos is not None:
            video_paths = video_paths[: max(0, max_videos)]

        logger.info("Processing %d %s videos from %s", len(video_paths), class_name, src_dir)

        for video_path in tqdm(video_paths, desc=f"Extract {class_name} videos"):
            video_id = _extract_video_id(video_path, is_fake=is_fake)
            split = split_map.get(video_id, "train")
            if video_id not in split_map:
                logger.warning("Video ID %s not found in split files. Falling back to train.", video_id)

            out_dir = frames_root / f"{video_id}_{class_name}"
            out_dir.mkdir(parents=True, exist_ok=True)

            try:
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    raise RuntimeError("Could not open video")

                extracted = 0
                frame_idx = 0
                while cap.isOpened() and extracted < 30:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_idx % 10 == 0:
                        frame_name = f"frame_{extracted:04d}.jpg"
                        frame_path = out_dir / frame_name
                        success = cv2.imwrite(str(frame_path), frame)
                        if not success:
                            logger.warning("Failed to write frame %s", frame_path)
                        else:
                            rows.append(
                                {
                                    "frame_path": frame_path.relative_to(PROJECT_ROOT).as_posix(),
                                    "video_id": video_id,
                                    "label": label,
                                    "split": split,
                                }
                            )
                            extracted += 1

                    frame_idx += 1

                cap.release()
                video_counts[class_name] += 1
                frame_counts[class_name] += extracted
            except Exception as exc:
                failed_videos.append(str(video_path))
                logger.exception("Failed processing video %s: %s", video_path, exc)

    manifest_df = pd.DataFrame(rows, columns=["frame_path", "video_id", "label", "split"])
    manifest_df.to_csv(manifest_path, index=False)

    logger.info("Raw manifest saved: %s", manifest_path)
    logger.info("Videos processed - real: %d, fake: %d", video_counts["real"], video_counts["fake"])
    logger.info("Frames extracted - real: %d, fake: %d", frame_counts["real"], frame_counts["fake"])
    if failed_videos:
        logger.warning("Failed videos (%d): %s", len(failed_videos), failed_videos)

    return manifest_path


def detect_faces() -> Path:
    """Detect and filter faces from extracted frames and write face manifest."""
    logger = logging.getLogger(__name__)

    manifest_raw_path = PROJECT_ROOT / "data" / "interim" / "manifest_raw.csv"
    manifest_faces_path = PROJECT_ROOT / "data" / "interim" / "manifest_faces.csv"
    faces_root = PROJECT_ROOT / "data" / "interim" / "faces"
    faces_root.mkdir(parents=True, exist_ok=True)

    if not manifest_raw_path.exists():
        raise FileNotFoundError(f"Missing raw manifest: {manifest_raw_path}")

    manifest_raw = pd.read_csv(manifest_raw_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mtcnn = MTCNN(keep_all=False, device=device)

    logger.info("Face detection device: %s", device)

    output_rows: list[dict[str, Any]] = []
    rejected_reasons_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    blur_scores: dict[str, list[float]] = defaultdict(list)
    last_accepted_frames: dict[str, np.ndarray] = {}
    warned_small_bbox_videos: set[str] = set()
    warned_low_conf_videos: set[str] = set()
    frames_processed = 0

    for row in tqdm(manifest_raw.itertuples(index=False), total=len(manifest_raw), desc="Detect faces"):
        row_dict = {
            "frame_path": row.frame_path,
            "video_id": str(row.video_id),
            "label": int(row.label),
            "split": row.split,
            "face_path": "",
            "rejected": False,
            "rejection_reason": "",
            "blur_score": 0.0,
            "brightness_mean": 0.0,
            "alignment_angle": 0.0,
            "bbox_width": 0.0,
            "bbox_height": 0.0,
            "detection_probability": 0.0,
            "near_duplicate_mad": 0.0,
            "eye_distance_pixels": 0.0,
        }

        class_name = "real" if int(row.label) == 0 else "fake"

        try:
            frame_abs_path = PROJECT_ROOT / row.frame_path
            img_bgr = cv2.imread(str(frame_abs_path))
            if img_bgr is None:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "read_error"
                rejected_reasons_by_class[class_name]["read_error"] += 1
                output_rows.append(row_dict)
                continue

            # Capture a baseline luminance value for every frame so rejected samples remain analyzable.
            row_dict["brightness_mean"] = _mean_luminance(img_bgr)

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            boxes, probs, landmarks = mtcnn.detect(img_rgb, landmarks=True)

            # Clear GPU cache periodically to prevent memory exhaustion
            frames_processed += 1
            if device.type == "cuda" and frames_processed % 100 == 0:
                torch.cuda.empty_cache()

            if boxes is None or len(boxes) == 0 or boxes[0] is None:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "no_face"
                rejected_reasons_by_class[class_name]["no_face"] += 1
                output_rows.append(row_dict)
                continue

            x1, y1, x2, y2 = boxes[0]
            prob = float(probs[0]) if probs is not None and len(probs) > 0 and probs[0] is not None else 0.0
            bw = max(0.0, float(x2 - x1))
            bh = max(0.0, float(y2 - y1))
            row_dict["bbox_width"] = bw
            row_dict["bbox_height"] = bh
            row_dict["detection_probability"] = prob

            # Reject tiny detections before any further processing.
            if bw < 80.0 or bh < 80.0:
                video_key = str(row.video_id)
                if video_key not in warned_small_bbox_videos:
                    logger.warning("Video %s: face bbox too small (%0.1f x %0.1f)", row.video_id, bw, bh)
                    warned_small_bbox_videos.add(video_key)
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "face_too_small"
                rejected_reasons_by_class[class_name]["face_too_small"] += 1
                output_rows.append(row_dict)
                continue

            # Reject uncertain detections to avoid partial faces and occlusions.
            if prob < 0.90:
                video_key = str(row.video_id)
                if video_key not in warned_low_conf_videos:
                    logger.warning("Video %s: low confidence detection (%0.3f)", row.video_id, prob)
                    warned_low_conf_videos.add(video_key)
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "low_confidence"
                rejected_reasons_by_class[class_name]["low_confidence"] += 1
                output_rows.append(row_dict)
                continue

            h, w = img_bgr.shape[:2]
            margin_x = int(0.30 * bw)
            margin_y = int(0.30 * bh)
            left = max(0, int(x1) - margin_x)
            top = max(0, int(y1) - margin_y)
            right = min(w, int(x2) + margin_x)
            bottom = min(h, int(y2) + margin_y)

            if right <= left or bottom <= top:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "invalid_bbox"
                rejected_reasons_by_class[class_name]["invalid_bbox"] += 1
                output_rows.append(row_dict)
                continue

            crop = img_bgr[top:bottom, left:right]
            if crop.size == 0:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "invalid_bbox"
                rejected_reasons_by_class[class_name]["invalid_bbox"] += 1
                output_rows.append(row_dict)
                continue

            # Compute crop-level diagnostics before the final save-time checks.
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            row_dict["blur_score"] = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
            blur_scores[class_name].append(row_dict["blur_score"])

            # Enhancement stage 1: local contrast enhancement on the luminance channel.
            clahe_crop = _apply_clahe_bgr(crop)
            # Enhancement stage 2: light denoising to reduce sensor noise.
            denoised_crop = _apply_light_denoise(clahe_crop)
            # Enhancement stage 3: controlled sharpening via unsharp mask.
            sharpened_crop = _apply_unsharp_mask(denoised_crop, amount=1.5, radius=1.0)

            # Quality check: eye distance (too-close eyes indicate bad detection or undersized face).
            eye_distance_pixels = 0.0
            if landmarks is not None and len(landmarks) > 0 and landmarks[0] is not None:
                left_eye_global = landmarks[0][0]
                right_eye_global = landmarks[0][1]
                eye_distance_pixels = float(np.linalg.norm(np.array(left_eye_global) - np.array(right_eye_global)))
                row_dict["eye_distance_pixels"] = eye_distance_pixels
                if eye_distance_pixels < 28.0:
                    row_dict["rejected"] = True
                    row_dict["rejection_reason"] = "eyes_too_close"
                    rejected_reasons_by_class[class_name]["eyes_too_close"] += 1
                    output_rows.append(row_dict)
                    continue

            # Stage 4: rotate the face so the eyes are horizontally aligned.
            processed_crop = sharpened_crop
            alignment_angle = 0.0
            if landmarks is not None and len(landmarks) > 0 and landmarks[0] is not None:
                left_eye_global = landmarks[0][0]
                right_eye_global = landmarks[0][1]
                left_eye_local = (float(left_eye_global[0] - left), float(left_eye_global[1] - top))
                right_eye_local = (float(right_eye_global[0] - left), float(right_eye_global[1] - top))
                processed_crop, alignment_angle = _align_face_from_landmarks(
                    sharpened_crop,
                    left_eye_local,
                    right_eye_local,
                )
            row_dict["alignment_angle"] = alignment_angle

            resized = cv2.resize(processed_crop, (224, 224), interpolation=cv2.INTER_AREA)
            gray_resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            row_dict["brightness_mean"] = float(np.mean(gray_resized))

            # Reject brightness extremes after normalization to a common 224x224 scale.
            if row_dict["brightness_mean"] < 30.0:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "too_dark"
                rejected_reasons_by_class[class_name]["too_dark"] += 1
                output_rows.append(row_dict)
                continue
            if row_dict["brightness_mean"] > 220.0:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "too_bright"
                rejected_reasons_by_class[class_name]["too_bright"] += 1
                output_rows.append(row_dict)
                continue

            # Reject redundant frames to reduce nearly identical static content.
            last_frame = last_accepted_frames.get(str(row.video_id))
            if last_frame is not None:
                mad = float(np.mean(np.abs(gray_resized.astype(np.float32) - last_frame.astype(np.float32))))
                row_dict["near_duplicate_mad"] = mad
                if mad < 5.0:
                    row_dict["rejected"] = True
                    row_dict["rejection_reason"] = "near_duplicate"
                    rejected_reasons_by_class[class_name]["near_duplicate"] += 1
                    output_rows.append(row_dict)
                    continue

            # Existing blur rejection remains as a final quality filter.
            if row_dict["blur_score"] < 100.0:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "too_blurry"
                rejected_reasons_by_class[class_name]["too_blurry"] += 1
                output_rows.append(row_dict)
                continue

            face_dir = faces_root / f"{row.video_id}_{class_name}"
            face_dir.mkdir(parents=True, exist_ok=True)
            frame_name = Path(row.frame_path).name
            face_abs_path = face_dir / frame_name

            success = cv2.imwrite(str(face_abs_path), resized)
            if not success:
                row_dict["rejected"] = True
                row_dict["rejection_reason"] = "write_error"
                rejected_reasons_by_class[class_name]["write_error"] += 1
            else:
                row_dict["face_path"] = face_abs_path.relative_to(PROJECT_ROOT).as_posix()
                last_accepted_frames[str(row.video_id)] = gray_resized.copy()

            output_rows.append(row_dict)
        except Exception as exc:
            logger.exception("Error processing frame %s: %s", row.frame_path, exc)
            row_dict["rejected"] = True
            row_dict["rejection_reason"] = "error"
            rejected_reasons_by_class[class_name]["error"] += 1
            output_rows.append(row_dict)

    manifest_faces_df = pd.DataFrame(
        output_rows,
        columns=[
            "frame_path",
            "video_id",
            "label",
            "split",
            "face_path",
            "rejected",
            "rejection_reason",
            "blur_score",
            "brightness_mean",
            "alignment_angle",
            "bbox_width",
            "bbox_height",
            "detection_probability",
            "near_duplicate_mad",
            "eye_distance_pixels",
        ],
    )
    manifest_faces_df.to_csv(manifest_faces_path, index=False)

    logger.info("Face manifest saved: %s", manifest_faces_path)
    logger.info("Total frames processed: %d", len(manifest_faces_df))
    for class_name in ("real", "fake"):
        logger.info("Rejections for %s: %s", class_name, dict(rejected_reasons_by_class[class_name]))
        scores = blur_scores[class_name]
        mean_blur = sum(scores) / len(scores) if scores else 0.0
        logger.info("Mean blur score for %s: %.2f", class_name, mean_blur)

    _compute_dataset_statistics(manifest_faces_df, logger)

    return manifest_faces_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for preprocessing steps."""
    parser = argparse.ArgumentParser(description="Frame extraction and face detection pipeline")
    parser.add_argument("--step", choices=["extract", "detect", "all"], default="all")
    parser.add_argument("--max_videos", type=int, default=None, help="Process only N videos per class")
    return parser.parse_args()


def main() -> None:
    """Run extraction and/or detection depending on requested step."""
    random.seed(42)
    torch.manual_seed(42)

    logger = configure_logging()
    args = parse_args()

    logger.info("Starting preprocessing with step=%s", args.step)
    if args.step in {"extract", "all"}:
        extract_frames(max_videos=args.max_videos)
    if args.step in {"detect", "all"}:
        detect_faces()


if __name__ == "__main__":
    main()
