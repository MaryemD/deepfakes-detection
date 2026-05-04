"""Generate Grad-CAM face, heatmap, overlay, and triplet images for one video."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

from src.features.build_features import VAL_TRANSFORMS
from src.models.predict_model import PROJECT_ROOT, load_model
from src.visualization.grad_cam import GradCAM, overlay_cam_on_image


def _to_heatmap_rgb(cam_map: np.ndarray) -> np.ndarray:
    """Convert normalized CAM map into an RGB heatmap image."""
    cam_uint8 = np.clip(cam_map * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)


def _draw_caption(image_rgb: np.ndarray, text: str) -> np.ndarray:
    """Draw probability text on top-left of an RGB image."""
    canvas = image_rgb.copy()
    cv2.rectangle(canvas, (4, 4), (215, 32), (0, 0, 0), thickness=-1)
    cv2.putText(
        canvas,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _make_triplet(face_rgb: np.ndarray, heatmap_rgb: np.ndarray, overlay_rgb: np.ndarray, score: float) -> np.ndarray:
    """Build a side-by-side face | heatmap | overlay image with score caption."""
    panel_face = _draw_caption(face_rgb, f"prob={score:.3f}")
    panel_heatmap = _draw_caption(heatmap_rgb, f"prob={score:.3f}")
    panel_overlay = _draw_caption(overlay_rgb, f"prob={score:.3f}")
    return np.hstack([panel_face, panel_heatmap, panel_overlay])


def _safe_int_box(box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Clip and validate one face box."""
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(1, min(width, int(x2)))
    y2 = max(1, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM triplet images for a video")
    parser.add_argument("--video", required=True, type=str)
    parser.add_argument("--model", default="models/checkpoint_best.pt", type=str)
    parser.add_argument("--step", default=10, type=int)
    parser.add_argument("--max_frames", default=30, type=int)
    parser.add_argument("--max_triplets", default=20, type=int)
    parser.add_argument("--label", default="unknown", type=str, choices=["real", "fake", "unknown"])
    parser.add_argument(
        "--output_dir",
        default="reports/figures/deepfakedetection/gradcam_triplets",
        type=str,
        help="Base output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_path = Path(args.video)
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    run_name = f"{video_path.stem}_{args.label}"
    run_dir = output_root / run_name
    faces_dir = run_dir / "faces"
    heatmaps_dir = run_dir / "heatmaps"
    overlays_dir = run_dir / "overlays"
    triplets_dir = run_dir / "triplets"
    for directory in [faces_dir, heatmaps_dir, overlays_dir, triplets_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    metadata_path = run_dir / "metadata.csv"

    model = load_model(model_path=model_path, device=device)
    gradcam = GradCAM(model=model)
    mtcnn = MTCNN(keep_all=False, device=device)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    rows: list[dict[str, str]] = []
    frame_idx = 0
    processed = 0

    try:
        while processed < args.max_frames and len(rows) < args.max_triplets:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % args.step != 0:
                frame_idx += 1
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            boxes, _ = mtcnn.detect(frame_rgb)
            if boxes is None or len(boxes) == 0 or boxes[0] is None:
                frame_idx += 1
                continue

            h, w = frame_rgb.shape[:2]
            clipped = _safe_int_box(boxes[0], w, h)
            if clipped is None:
                frame_idx += 1
                continue

            x1, y1, x2, y2 = clipped
            face_rgb = frame_rgb[y1:y2, x1:x2]
            if face_rgb.size == 0:
                frame_idx += 1
                continue

            face_rgb = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            face_tensor = VAL_TRANSFORMS(Image.fromarray(face_rgb))

            with torch.no_grad():
                logits = model(face_tensor.unsqueeze(0).to(device, non_blocking=True))
                score = float(torch.sigmoid(logits).squeeze().item())

            cam_map = gradcam.generate(face_tensor)
            heatmap_rgb = _to_heatmap_rgb(cam_map)
            overlay_rgb = overlay_cam_on_image(face_rgb, cam_map, alpha=0.45)
            triplet_rgb = _make_triplet(face_rgb, heatmap_rgb, overlay_rgb, score)

            base_name = f"frame_{frame_idx:05d}_score_{score:.3f}"
            face_path = faces_dir / f"{base_name}.jpg"
            heatmap_path = heatmaps_dir / f"{base_name}.jpg"
            overlay_path = overlays_dir / f"{base_name}.jpg"
            triplet_path = triplets_dir / f"{base_name}.jpg"

            cv2.imwrite(str(face_path), cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(heatmap_path), cv2.cvtColor(heatmap_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(triplet_path), cv2.cvtColor(triplet_rgb, cv2.COLOR_RGB2BGR))

            rows.append(
                {
                    "video_path": str(video_path),
                    "label": args.label,
                    "frame_idx": str(frame_idx),
                    "score": f"{score:.6f}",
                    "face_path": str(face_path.relative_to(PROJECT_ROOT)),
                    "heatmap_path": str(heatmap_path.relative_to(PROJECT_ROOT)),
                    "overlay_path": str(overlay_path.relative_to(PROJECT_ROOT)),
                    "triplet_path": str(triplet_path.relative_to(PROJECT_ROOT)),
                    "run_name": run_name,
                }
            )
            processed += 1
            frame_idx += 1
    finally:
        cap.release()
        gradcam.close()

    with metadata_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "video_path",
                "label",
                "frame_idx",
                "score",
                "face_path",
                "heatmap_path",
                "overlay_path",
                "triplet_path",
                "run_name",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} triplets to: {run_dir}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
