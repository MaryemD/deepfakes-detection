"""Compute video-level metrics by aggregating frame-level predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns

from src.features.build_features import DeepfakeDataset, VAL_TRANSFORMS
from src.models.train_model import load_best_model

PROJECT_ROOT = Path(__file__).resolve().parent


def evaluate_video_level(manifest_path, model, device, split="test", batch_size=32):
    """
    Evaluate model at video level by aggregating frame predictions.
    
    CRITICAL FIX: Extract video version from frame_path (e.g., "000_real", "000_fake"),
    NOT from manifest.video_id (which groups both versions together).
    Each version is evaluated separately.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path

    # Load manifest
    manifest_df = pd.read_csv(manifest_path)
    manifest_df["rejected"] = manifest_df["rejected"].astype(str).str.lower().isin(["true", "1", "yes"])
    
    # Filter by split and non-rejected
    split_data = manifest_df[(manifest_df["split"] == split) & (~manifest_df["rejected"])].copy()
    
    if len(split_data) == 0:
        raise ValueError(f"No samples for split {split}")

    # Get frame-level predictions
    dataset = DeepfakeDataset(manifest_path=manifest_path, split=split, transform=VAL_TRANSFORMS)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    frame_data = {"video_version": [], "frame_pred": [], "true_label": []}

    with torch.no_grad():
        for idx, (images, labels) in enumerate(dataloader):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(1).detach().cpu().numpy()
            
            # Match predictions to manifest rows
            start_idx = idx * batch_size
            end_idx = min(start_idx + batch_size, len(dataset.samples))
            batch_samples = dataset.samples.iloc[start_idx:end_idx]
            
            for i, (pred_prob, (_, row)) in enumerate(zip(probs, batch_samples.iterrows())):
                # FIXED: Extract video version from frame_path, not video_id
                # Frame path format: "data/interim/frames/000_real/frame_0000.jpg"
                # We want: "000_real" or "000_fake"
                frame_path = row["frame_path"]
                parts = str(frame_path).split("/")
                video_folder = parts[3] if len(parts) > 3 else "unknown"  # "000_real" or "000_fake"
                
                frame_data["video_version"].append(video_folder)
                frame_data["frame_pred"].append(float(pred_prob))
                frame_data["true_label"].append(int(row["label"]))

    frame_df = pd.DataFrame(frame_data)

    # Aggregate to video level using ACTUAL video versions (real and fake separately)
    video_agg = frame_df.groupby("video_version").agg({
        "frame_pred": ["mean", "std", "min", "max"],
        "true_label": "first"
    }).reset_index()
    video_agg.columns = ["video_version", "video_prob_mean", "video_prob_std", "video_prob_min", "video_prob_max", "true_label"]
    
    # Sanity check: each video version should have consistent labels
    label_check = frame_df.groupby("video_version")["true_label"].nunique()
    mixed_label_videos = label_check[label_check > 1]
    if len(mixed_label_videos) > 0:
        print(f"⚠️ WARNING: {len(mixed_label_videos)} video versions have mixed labels!")
        print(f"   This should not happen if frame paths are consistent with labels")

    # Threshold at 0.5
    video_agg["pred_label"] = (video_agg["video_prob_mean"] >= 0.5).astype(int)

    # Compute metrics
    y_true = video_agg["true_label"].values
    y_pred = video_agg["pred_label"].values
    y_score = video_agg["video_prob_mean"].values

    # Confusion matrix
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    cm = np.array([[tn, fp], [fn, tp]])

    # Metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "n_videos": int(len(video_agg)),
        "split": split
    }

    return metrics, cm, y_true, y_score, video_agg


def plot_video_confusion_matrix(cm, split="test"):
    """Plot video-level confusion matrix."""
    output_dir = PROJECT_ROOT / "reports" / "figures" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    sns.heatmap(
        cm,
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
    ax.set_title(f"Matrice de confusion — Video-Level — Split {split.upper()}")
    plt.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_video_{split}.png", dpi=200)
    plt.close(fig)


def plot_video_roc_curve(y_true, y_score, split="test"):
    """Plot video-level ROC curve."""
    from scipy.integrate import trapezoid
    
    output_dir = PROJECT_ROOT / "reports" / "figures" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compute ROC curve
    sorted_indices = np.argsort(-y_score)
    sorted_y = y_true[sorted_indices]
    
    tps = np.cumsum(sorted_y == 1)
    fps = np.cumsum(sorted_y == 0)
    
    tp_count = int(np.sum(y_true == 1))
    fp_count = int(np.sum(y_true == 0))
    
    fpr = np.concatenate([[0], fps / fp_count, [1]])
    tpr = np.concatenate([[0], tps / tp_count, [1]])
    
    roc_auc = trapezoid(tpr, fpr)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    ax.plot(fpr, tpr, color="#d62728", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.5, label="Hasard")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title(f"Courbe ROC — Video-Level — Split {split.upper()}")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(output_dir / f"roc_curve_video_{split}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_best_model(device=device)
    manifest_path = PROJECT_ROOT / "data" / "interim" / "manifest_faces.csv"

    print("\n" + "="*60)
    print("Evaluating video-level test split...")
    print("="*60)
    metrics, cm, y_true, y_score, video_df = evaluate_video_level(
        manifest_path, model, device, split="test", batch_size=32
    )

    print("\nVIDEO-LEVEL TEST RESULTS")
    print("="*60)
    for k, v in sorted(metrics.items()):
        if k != "confusion_matrix":
            print(f"{k:15s}: {v}")

    # Save metrics
    output_dir = PROJECT_ROOT / "reports" / "figures" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_metrics_video_test.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # Plot visualizations
    plot_video_confusion_matrix(cm, split="test")
    plot_video_roc_curve(y_true, y_score, split="test")
    
    print(f"\nSaved video-level confusion matrix: {output_dir / 'confusion_matrix_video_test.png'}")
    print(f"Saved video-level ROC curve: {output_dir / 'roc_curve_video_test.png'}")
    print(f"Saved video-level metrics: {output_dir / 'evaluation_metrics_video_test.json'}")
