"""Standalone comparison figures for enhancement and frequency analysis.

This script is not part of the preprocessing pipeline. It reads the accepted
face crops produced by ``manifest_faces.csv`` and generates side-by-side
comparisons for the report section.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from facenet_pytorch import MTCNN
from PIL import Image
import torch

from src.data.make_dataset import _align_face_from_landmarks, _apply_clahe_bgr, _apply_laplacian_sharpen

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure_logging() -> logging.Logger:
    """Configure logging for the enhancement comparison script."""
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "enhance_compare.log"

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


def _load_accepted_manifest() -> pd.DataFrame:
    """Load the face manifest and keep accepted samples only."""
    manifest_path = PROJECT_ROOT / "data" / "interim" / "manifest_faces.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    if "rejected" in manifest.columns and manifest["rejected"].dtype == object:
        manifest["rejected"] = manifest["rejected"].astype(str).str.lower().isin(["true", "1", "yes"])

    accepted = manifest[(~manifest["rejected"]) & manifest["face_path"].astype(str).ne("")].copy()
    accepted["video_id"] = accepted["video_id"].astype(str)
    return accepted


def _sample_balanced_rows(df: pd.DataFrame, per_class: int, seed: int = 42) -> list[pd.Series]:
    """Sample a balanced set of rows per class with a fixed seed."""
    random.seed(seed)
    selected: list[pd.Series] = []
    for label in [0, 1]:
        class_rows = df[df["label"] == label]
        if class_rows.empty:
            continue
        sample_size = min(per_class, len(class_rows))
        selected.extend(class_rows.sample(sample_size, random_state=seed + label).itertuples(index=False))
    # Convert named tuples to pandas Series for easier downstream access.
    return [pd.Series(row._asdict()) for row in selected]


def _load_bgr(row: pd.Series) -> np.ndarray:
    """Load a crop from disk as a BGR array."""
    image_path = PROJECT_ROOT / str(row["face_path"])
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise RuntimeError(f"Failed to load image: {image_path}")
    return image_bgr


def _label_name(label: int) -> str:
    """Map the numeric class label to a human-readable name."""
    return "Réel" if int(label) == 0 else "Faux"


def _save_histogram_panel(ax: plt.Axes, luminance_values: np.ndarray, title: str) -> None:
    """Render a compact histogram and simple statistics below an image panel."""
    ax_hist = ax.inset_axes([0.08, -0.42, 0.84, 0.28])
    ax_hist.hist(luminance_values.ravel(), bins=32, color="#444444", alpha=0.85)
    ax_hist.set_xticks([])
    ax_hist.set_yticks([])
    ax_hist.set_title("Histogramme L", fontsize=8)
    ax_hist.set_facecolor("white")

    ax.text(
        0.5,
        -0.16,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )


def _to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image to RGB for plotting."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _l_channel_stats(image_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return the L channel plus mean and std for display annotations."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    return l_channel, float(np.mean(l_channel)), float(np.std(l_channel))


def _equalize_l_channel(image_bgr: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization on the LAB luminance channel."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_channel)
    merged = cv2.merge([l_eq, a_channel, b_channel])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _gamma_correct(image_bgr: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction using the standard power-law mapping."""
    image_float = image_bgr.astype(np.float32) / 255.0
    corrected = np.power(np.clip(image_float, 0.0, 1.0), gamma) * 255.0
    return np.clip(corrected, 0, 255).astype(np.uint8)


def _center_patch(image_bgr: np.ndarray, center: tuple[float, float], size: int = 50) -> np.ndarray:
    """Extract a square patch around a landmark, clamped to image boundaries."""
    x_center, y_center = center
    half = size // 2
    h, w = image_bgr.shape[:2]
    left = max(0, int(round(x_center)) - half)
    top = max(0, int(round(y_center)) - half)
    right = min(w, left + size)
    bottom = min(h, top + size)
    left = max(0, right - size)
    top = max(0, bottom - size)
    return image_bgr[top:bottom, left:right]


def _eye_landmark_or_fallback(image_bgr: np.ndarray, mtcnn: MTCNN) -> tuple[float, float]:
    """Return the left-eye landmark if available, otherwise fall back to the crop center."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    _, _, landmarks = mtcnn.detect(image_rgb, landmarks=True)
    if landmarks is not None and len(landmarks) > 0 and landmarks[0] is not None:
        left_eye = landmarks[0][0]
        return float(left_eye[0]), float(left_eye[1])
    h, w = image_bgr.shape[:2]
    return float(w / 2.0), float(h / 2.0)


def _radial_profile(magnitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute a radially averaged power spectrum."""
    rows, cols = magnitude.shape
    center_y, center_x = rows // 2, cols // 2
    y, x = np.indices((rows, cols))
    radii = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2).astype(np.int32)

    max_radius = radii.max() + 1
    radial_sum = np.bincount(radii.ravel(), weights=magnitude.ravel(), minlength=max_radius)
    radial_count = np.bincount(radii.ravel(), minlength=max_radius)
    radial_mean = radial_sum / np.maximum(radial_count, 1)
    freqs = np.arange(len(radial_mean))
    return freqs, radial_mean


# -----------------------------------------------------------------------------
# Scientific rationale:
# CLAHE is preferable to global histogram equalization for deepfake detection
# because it increases local contrast in facial regions without excessively
# amplifying noise in uniform areas such as cheeks or background pixels.
# That makes subtle blending artifacts and skin-texture inconsistencies more
# visible to the downstream classifier.
# -----------------------------------------------------------------------------
def generate_clahe_vs_he_figure(df: pd.DataFrame, output_dir: Path, logger: logging.Logger) -> None:
    """Generate the CLAHE versus histogram equalization comparison figure."""
    random.seed(42)
    np.random.seed(42)

    samples = _sample_balanced_rows(df, per_class=3, seed=42)
    if not samples:
        logger.warning("No samples available for CLAHE/HE comparison.")
        return

    fig, axes = plt.subplots(nrows=len(samples), ncols=3, figsize=(16, 5 * len(samples)))
    if len(samples) == 1:
        axes = np.array([axes])

    column_titles = ["Original", "Égalisation d'histogramme", "CLAHE"]
    for col_idx, title in enumerate(column_titles):
        axes[0, col_idx].set_title(title, fontsize=13)

    for row_idx, row in enumerate(samples):
        original = _load_bgr(row)
        he = _equalize_l_channel(original)
        clahe = _apply_clahe_bgr(original)

        panels = [original, he, clahe]
        for col_idx, panel_bgr in enumerate(panels):
            ax = axes[row_idx, col_idx]
            l_channel, mean_l, std_l = _l_channel_stats(panel_bgr)
            ax.imshow(_to_rgb(panel_bgr))
            ax.axis("off")
            ax.set_title(column_titles[col_idx], fontsize=11)
            stats_text = f"L moyen: {mean_l:.1f}\nL std: {std_l:.1f}"
            ax.text(
                0.5,
                -0.08,
                stats_text,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )
            _save_histogram_panel(ax, l_channel, stats_text)

    fig.suptitle("Comparaison de l'amélioration locale: égalisation globale vs CLAHE", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = output_dir / "compare_clahe_he.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", save_path)


# -----------------------------------------------------------------------------
# Scientific rationale:
# Deepfake synthesis often blurs face boundaries and introduces weak edge
# transitions around the mouth, jawline, and eyes. Sharpening can re-amplify
# those local discontinuities, making them easier for a CNN to exploit.
# -----------------------------------------------------------------------------
def generate_sharpening_figure(df: pd.DataFrame, output_dir: Path, logger: logging.Logger) -> None:
    """Generate the sharpening comparison figure."""
    random.seed(42)
    np.random.seed(42)

    samples = _sample_balanced_rows(df, per_class=3, seed=42)
    if not samples:
        logger.warning("No samples available for sharpening comparison.")
        return

    mtcnn = MTCNN(keep_all=False, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    fig, axes = plt.subplots(nrows=len(samples), ncols=3, figsize=(16, 5 * len(samples)))
    if len(samples) == 1:
        axes = np.array([axes])

    column_titles = ["CLAHE de base", "Sharpening Laplacien", "Unsharp masking"]
    for row_idx, row in enumerate(samples):
        base = _apply_clahe_bgr(_load_bgr(row))
        gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_sharpened = np.clip(base.astype(np.float32) + 0.5 * lap[:, :, None], 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(base, (9, 9), 1.0)
        unsharp = cv2.addWeighted(base, 1.5, blurred, -0.5, 0)

        eye_center = _eye_landmark_or_fallback(base, mtcnn)
        eye_patch_base = _center_patch(base, eye_center, size=50)
        eye_patch_lap = _center_patch(lap_sharpened, eye_center, size=50)
        eye_patch_unsharp = _center_patch(unsharp, eye_center, size=50)

        panels = [base, lap_sharpened, unsharp]
        patches = [eye_patch_base, eye_patch_lap, eye_patch_unsharp]
        for col_idx, (panel_bgr, patch_bgr) in enumerate(zip(panels, patches, strict=True)):
            ax = axes[row_idx, col_idx]
            ax.imshow(_to_rgb(panel_bgr))
            ax.axis("off")
            ax.set_title(column_titles[col_idx], fontsize=11)
            ax.text(
                0.5,
                -0.07,
                f"Vidéo {row['video_id']} — {_label_name(int(row['label']))}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )
            patch_ax = ax.inset_axes([0.62, -0.35, 0.30, 0.30])
            patch_ax.imshow(_to_rgb(patch_bgr))
            patch_ax.set_title("Œil gauche", fontsize=8)
            patch_ax.axis("off")

    fig.suptitle("Comparaison des méthodes de netteté sur le visage", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = output_dir / "compare_sharpening.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", save_path)


# -----------------------------------------------------------------------------
# Scientific rationale:
# Gamma correction normalizes lighting differences between acquisitions. This
# matters because underexposed or overexposed frames suppress the exact skin
# micro-textures and blending boundaries that make deepfake artifacts visible.
# -----------------------------------------------------------------------------
def generate_gamma_figure(df: pd.DataFrame, output_dir: Path, logger: logging.Logger) -> None:
    """Generate the gamma correction comparison figure."""
    random.seed(42)
    np.random.seed(42)

    accepted = df.copy()
    dark_candidates = accepted[accepted["brightness_mean"] < 80]
    bright_candidates = accepted[accepted["brightness_mean"] > 180]

    samples: list[tuple[str, np.ndarray, float, str]] = []
    fallback_note = ""

    def _synthetic_variant(image_bgr: np.ndarray, mode: str) -> np.ndarray:
        image_float = image_bgr.astype(np.float32) / 255.0
        if mode == "dark":
            adjusted = np.power(np.clip(image_float * 0.45, 0.0, 1.0), 1.0)
        else:
            adjusted = np.power(np.clip(image_float * 1.45, 0.0, 1.0), 1.0)
        return np.clip(adjusted * 255.0, 0, 255).astype(np.uint8)

    if not dark_candidates.empty:
        row = dark_candidates.sample(1, random_state=42).iloc[0]
        samples.append(("Sombre", _load_bgr(row), 0.5, "dark"))
    else:
        logger.warning("Aucune image sombre trouvée; génération d'un exemple synthétique.")
        row = accepted.sample(1, random_state=42).iloc[0]
        samples.append(("Sombre (synthétique)", _synthetic_variant(_load_bgr(row), "dark"), 0.5, "dark"))
        fallback_note = "Exemple sombre synthétique"

    if not bright_candidates.empty:
        row = bright_candidates.sample(1, random_state=43).iloc[0]
        samples.append(("Très lumineuse", _load_bgr(row), 1.8, "bright"))
    else:
        logger.warning("Aucune image très lumineuse trouvée; génération d'un exemple synthétique.")
        row = accepted.sample(1, random_state=43).iloc[0]
        samples.append(("Très lumineuse (synthétique)", _synthetic_variant(_load_bgr(row), "bright"), 1.8, "bright"))
        fallback_note = "Exemple lumineux synthétique" if not fallback_note else fallback_note + " / lumineux synthétique"

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(15, 9))
    for row_idx, (row_title, original_bgr, gamma, mode) in enumerate(samples):
        corrected = _gamma_correct(original_bgr, gamma)
        difference = np.clip(np.abs(original_bgr.astype(np.float32) - corrected.astype(np.float32)) * 5.0, 0, 255).astype(np.uint8)

        panels = [original_bgr, corrected, difference]
        titles = ["Original", f"Gamma corrigé (γ={gamma})", "Carte de différence ×5"]
        for col_idx, (panel_bgr, title) in enumerate(zip(panels, titles, strict=True)):
            ax = axes[row_idx, col_idx]
            ax.imshow(_to_rgb(panel_bgr))
            ax.axis("off")
            ax.set_title(title, fontsize=11)
            if col_idx == 0:
                ax.text(-0.08, 0.5, row_title, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=10)

    fig.suptitle("Correction gamma pour la normalisation de l'éclairage", fontsize=16)
    if fallback_note:
        fig.text(0.5, 0.01, fallback_note, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = output_dir / "compare_gamma.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", save_path)


# -----------------------------------------------------------------------------
# Scientific rationale:
# GANs and autoencoder-style deepfakes often carry periodic artifacts in the
# frequency domain. The FFT magnitude and its radially averaged profile expose
# those structural differences in a way that spatial crops alone do not.
# -----------------------------------------------------------------------------
def generate_fft_figure(df: pd.DataFrame, output_dir: Path, logger: logging.Logger) -> None:
    """Generate the frequency-domain comparison figure."""
    random.seed(42)
    np.random.seed(42)

    real_samples = df[df["label"] == 0].sample(min(2, (df["label"] == 0).sum()), random_state=42)
    fake_samples = df[df["label"] == 1].sample(min(2, (df["label"] == 1).sum()), random_state=43)
    selected = [pd.Series(row._asdict()) for row in list(real_samples.itertuples(index=False)) + list(fake_samples.itertuples(index=False))]

    if len(selected) < 4:
        logger.warning("Nombre insuffisant d'échantillons pour la figure FFT.")
        return

    fft_data: list[tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    all_spectra: list[np.ndarray] = []

    for row in selected:
        image_bgr = _load_bgr(row)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        spectrum = np.fft.fftshift(np.fft.fft2(gray))
        magnitude = 20.0 * np.log10(np.abs(spectrum) + 1.0)
        freqs, radial = _radial_profile(magnitude)
        fft_data.append((row, image_bgr, gray, spectrum, magnitude, (freqs, radial)))
        all_spectra.append(magnitude)

    vmin = min(float(np.min(spec)) for spec in all_spectra)
    vmax = max(float(np.max(spec)) for spec in all_spectra)

    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(16, 18))
    row_labels = ["Réel 1", "Réel 2", "Faux 1", "Faux 2"]
    for row_idx, (row, image_bgr, gray, spectrum, magnitude, (freqs, radial)) in enumerate(fft_data):
        ax_img = axes[row_idx, 0]
        ax_spec = axes[row_idx, 1]
        ax_profile = axes[row_idx, 2]

        ax_img.imshow(gray, cmap="gray")
        ax_img.axis("off")
        ax_img.set_title("Image originale", fontsize=11)
        ax_img.text(-0.10, 0.5, row_labels[row_idx], transform=ax_img.transAxes, rotation=90, va="center", ha="right", fontsize=10)

        im = ax_spec.imshow(magnitude, cmap="magma", vmin=vmin, vmax=vmax)
        ax_spec.axis("off")
        ax_spec.set_title("Spectre FFT (log-magnitude)", fontsize=11)

        ax_profile.plot(freqs, radial, color="#222222")
        ax_profile.set_title("Spectre de puissance moyen radial", fontsize=11)
        ax_profile.set_xlabel("Fréquence radiale")
        ax_profile.set_ylabel("Puissance moyenne")
        ax_profile.grid(True, alpha=0.3)

    cbar = fig.colorbar(im, ax=axes[:, 1].tolist(), shrink=0.85, pad=0.02)
    cbar.ax.set_ylabel("Magnitude logarithmique", rotation=90)
    fig.suptitle("Analyse fréquentielle des empreintes visuelles", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = output_dir / "compare_fft.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", save_path)


def generate_all_comparison_figures() -> None:
    """Generate all enhancement comparison figures for the report."""
    logger = configure_logging()
    accepted = _load_accepted_manifest()
    output_dir = PROJECT_ROOT / "reports" / "figures" / "preprocessing"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure the script is deterministic for report generation.
    random.seed(42)
    np.random.seed(42)

    generate_clahe_vs_he_figure(accepted, output_dir, logger)
    generate_sharpening_figure(accepted, output_dir, logger)
    generate_gamma_figure(accepted, output_dir, logger)
    generate_fft_figure(accepted, output_dir, logger)


if __name__ == "__main__":
    generate_all_comparison_figures()
