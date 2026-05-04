"""Generate publication-ready Grad-CAM report panels from triplet metadata files."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM report panels")
    parser.add_argument(
        "--metadata_glob",
        type=str,
        default="reports/figures/deepfakedetection/gradcam_triplets/*/metadata.csv",
        help="Glob pattern for metadata CSV files",
    )
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument(
        "--output",
        type=str,
        default="reports/figures/deepfakedetection/gradcam_publication_panel.png",
    )
    return parser.parse_args()


def _read_image(path_str: str) -> np.ndarray | None:
    path = PROJECT_ROOT / path_str
    if not path.exists():
        return None
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _select_rows(df: pd.DataFrame, label: str, top_k: int) -> pd.DataFrame:
    subset = df[df["label"] == label].copy()
    if subset.empty:
        return subset
    return subset.sort_values("score", ascending=False).head(top_k)


def main() -> None:
    args = parse_args()
    metadata_files = sorted(PROJECT_ROOT.glob(args.metadata_glob))

    if not metadata_files:
        raise FileNotFoundError(f"No metadata files found for pattern: {args.metadata_glob}")

    frames = [pd.read_csv(path) for path in metadata_files]
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows["score"] = pd.to_numeric(all_rows["score"], errors="coerce")
    all_rows = all_rows.dropna(subset=["score"])

    fake_rows = _select_rows(all_rows, "fake", args.top_k)
    real_rows = _select_rows(all_rows, "real", args.top_k)

    # Fallback if labels are unknown or one side is empty.
    if fake_rows.empty and real_rows.empty:
        fake_rows = all_rows.sort_values("score", ascending=False).head(args.top_k)
        real_rows = all_rows.sort_values("score", ascending=True).head(args.top_k)

    n_cols = max(len(fake_rows), len(real_rows), 1)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.3 * n_cols, 8.5))
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    fig.suptitle(
        "Grad-CAM Publication Panel\nTop suspicious fake samples (top) vs real baseline (bottom)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    def draw_row(row_df: pd.DataFrame, row_idx: int, row_title: str) -> None:
        for col in range(n_cols):
            ax = axes[row_idx, col]
            ax.axis("off")
            if col >= len(row_df):
                continue
            row = row_df.iloc[col]
            image = _read_image(str(row["triplet_path"]))
            if image is None:
                continue
            ax.imshow(image)
            ax.set_title(f"score={float(row['score']):.3f} | frame={int(row['frame_idx'])}", fontsize=10)
            if col == 0:
                ax.text(
                    -0.02,
                    0.5,
                    row_title,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=11,
                    fontweight="bold",
                )

    draw_row(fake_rows, 0, "FAKE")
    draw_row(real_rows, 1, "REAL")

    fig.text(
        0.5,
        0.02,
        "Each tile shows: original face | Grad-CAM heatmap | overlay with prediction probability",
        ha="center",
        fontsize=11,
    )

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout(rect=[0.01, 0.05, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved publication panel: {output_path}")


if __name__ == "__main__":
    main()
