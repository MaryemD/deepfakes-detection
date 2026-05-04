"""
Evaluate model on DeepFakeDetection dataset.
Extracts frames, applies preprocessing, and tests model.
"""

import json
import logging
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torchvision import transforms as T

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from src.features.build_features import VAL_TRANSFORMS
from src.models.train_model import load_best_model

PROJECT_ROOT = Path(__file__).resolve().parent
DFD_PATH = PROJECT_ROOT / "data/raw/FaceForensics++_C23/DeepFakeDetection"
OUTPUT_DIR = PROJECT_ROOT / "data/interim/deepfakedetection_processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class SimpleDeepfakeDataset(Dataset):
    """Simple dataset that loads frames directly without face detection."""
    
    def __init__(self, manifest_path, transform=None):
        self.manifest = pd.read_csv(manifest_path)
        self.transform = transform
    
    def __len__(self):
        return len(self.manifest)
    
    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        frame_path = PROJECT_ROOT / row["frame_path"]
        
        img = Image.open(frame_path).convert("RGB")
        
        if self.transform:
            img = self.transform(img)
        
        label = int(row["label"])
        return img, label



def extract_and_preprocess_dfd():
    """Extract frames from DeepFakeDetection videos (without face detection for speed)."""
    logger.info("=" * 60)
    logger.info("DeepFakeDetection: Frame Extraction")
    logger.info("=" * 60)
    
    manifest_data = {
        "frame_path": [],
        "video_id": [],
        "label": [],
        "split": [],
    }
    
    # Get list of videos
    video_files = sorted(list(DFD_PATH.glob("*.mp4")))
    logger.info(f"Found {len(video_files)} DeepFakeDetection videos")
    
    frames_extracted = 0
    videos_processed = 0
    
    for vid_idx, video_file in enumerate(video_files):
        video_id = vid_idx
        video_name = video_file.stem
        
        if (vid_idx + 1) % 100 == 0:
            logger.info(f"Processing video {vid_idx + 1}/{len(video_files)}...")
        
        # Extract frames from video
        frames = extract_frames_from_video(str(video_file), max_frames=30)  # Sample 30 frames per video
        if frames is None or len(frames) == 0:
            logger.warning(f"  ⚠️ No frames extracted from {video_name}")
            continue
        
        frames_extracted += len(frames)
        
        # Create output directories
        frame_dir = OUTPUT_DIR / "frames" / "deepfake" / f"{video_id:04d}_deepfake"
        frame_dir.mkdir(parents=True, exist_ok=True)
        
        # Process frames - just save resized frames
        for frame_idx, frame in enumerate(frames):
            # Resize to 224x224 (what model expects)
            frame_resized = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
            
            frame_filename = f"frame_{frame_idx:04d}.jpg"
            frame_path = frame_dir / frame_filename
            
            # Save frame (OpenCV expects BGR)
            cv2.imwrite(str(frame_path), cv2.cvtColor(frame_resized, cv2.COLOR_RGB2BGR))
            
            # Record manifest entry
            manifest_data["frame_path"].append(f"data/interim/deepfakedetection_processed/frames/deepfake/{video_id:04d}_deepfake/{frame_filename}")
            manifest_data["video_id"].append(video_id)
            manifest_data["label"].append(1)  # All are deepfakes
            manifest_data["split"].append("test")  # Treat as test split
        
        videos_processed += 1
    
    # Save manifest
    manifest_df = pd.DataFrame(manifest_data)
    manifest_path = OUTPUT_DIR / "manifest_faces.csv"
    manifest_df.to_csv(manifest_path, index=False)
    
    logger.info(f"\n✅ Extraction complete:")
    logger.info(f"  Videos processed: {videos_processed}")
    logger.info(f"  Frames extracted: {frames_extracted}")
    logger.info(f"  Manifest saved: {manifest_path}")
    
    return manifest_path


def extract_frames_from_video(video_path, max_frames=None):
    """Extract frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        frame_count += 1
        
        if max_frames and frame_count >= max_frames:
            break
    
    cap.release()
    return frames if frames else None


def evaluate_on_dfd(manifest_path):
    """Run model inference on DeepFakeDetection data."""
    logger.info("\n" + "=" * 60)
    logger.info("DeepFakeDetection: Model Evaluation")
    logger.info("=" * 60)
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_best_model(device)
    logger.info(f"Model loaded on {device}")
    
    # Load manifest and create dataset
    manifest_df = pd.read_csv(manifest_path)
    logger.info(f"Loaded {len(manifest_df)} frames from manifest")
    
    # Create dataset
    dataset = SimpleDeepfakeDataset(manifest_path=str(manifest_path), transform=VAL_TRANSFORMS)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Run inference
    model.eval()
    frame_data = {"video_id": [], "frame_pred": [], "true_label": []}
    
    logger.info("Running inference...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            if (batch_idx + 1) % 20 == 0:
                logger.info(f"  Batch {batch_idx + 1}/{len(dataloader)}...")
            
            images = images.to(device, non_blocking=True)
            labels = labels.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(1).detach().cpu().numpy()
            
            # Get corresponding manifest rows for this batch
            start_idx = batch_idx * 32
            end_idx = min(start_idx + 32, len(manifest_df))
            batch_manifest = manifest_df.iloc[start_idx:end_idx]
            
            for i, (pred_prob, (_, row)) in enumerate(zip(probs, batch_manifest.iterrows())):
                frame_data["video_id"].append(int(row["video_id"]))
                frame_data["frame_pred"].append(float(pred_prob))
                frame_data["true_label"].append(int(row["label"]))
    
    logger.info(f"✓ Inference complete: {len(frame_data['frame_pred'])} frames processed")
    
    # Aggregate to video level
    frame_df = pd.DataFrame(frame_data)
    video_agg = frame_df.groupby("video_id").agg({
        "frame_pred": ["mean", "std", "min", "max", "count"],
        "true_label": "first"
    }).reset_index()
    video_agg.columns = ["video_id", "video_prob_mean", "video_prob_std", "video_prob_min", "video_prob_max", "frame_count", "true_label"]
    video_agg["pred_label"] = (video_agg["video_prob_mean"] >= 0.5).astype(int)
    
    # Compute metrics
    y_true = video_agg["true_label"].values
    y_pred = video_agg["pred_label"].values
    
    # All samples are deepfakes (label=1)
    tp = int(np.sum(y_pred == 1))  # Correctly detected as deepfake
    fn = int(np.sum(y_pred == 0))  # Missed (misclassified as real)
    
    detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    metrics = {
        "dataset": "DeepFakeDetection",
        "accuracy": float(detection_rate),
        "n_videos": int(len(video_agg)),
        "n_frames": int(len(frame_df)),
        "true_positives": int(tp),
        "false_negatives": int(fn),
        "mean_confidence": float(video_agg["video_prob_mean"].mean()),
        "std_confidence": float(video_agg["video_prob_mean"].std()),
    }
    
    logger.info(f"\n📊 DeepFakeDetection Results:")
    logger.info(f"  Videos evaluated: {metrics['n_videos']}")
    logger.info(f"  Frames processed: {metrics['n_frames']}")
    logger.info(f"  Detection rate: {metrics['accuracy']:.2%}")
    logger.info(f"  Correctly detected: {metrics['true_positives']}")
    logger.info(f"  Missed (false negatives): {metrics['false_negatives']}")
    logger.info(f"  Mean confidence: {metrics['mean_confidence']:.4f}")
    logger.info(f"  Std confidence: {metrics['std_confidence']:.4f}")
    
    # Save metrics
    metrics_path = OUTPUT_DIR / "evaluation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"  ✓ Metrics saved: {metrics_path}")
    
    return video_agg, metrics


def visualize_results(video_agg, metrics):
    """Create visualizations of DeepFakeDetection results."""
    logger.info("\n" + "=" * 60)
    logger.info("Generating Visualizations")
    logger.info("=" * 60)
    
    output_dir = PROJECT_ROOT / "reports/figures/deepfakedetection"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Prediction distribution histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(video_agg["video_prob_mean"], bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(x=0.5, color="red", linestyle="--", linewidth=2, label="Decision threshold (0.5)")
    ax.set_xlabel("Model Confidence (Probability)", fontsize=12)
    ax.set_ylabel("Number of Videos", fontsize=12)
    ax.set_title(f"DeepFakeDetection: Model Confidence Distribution\n({metrics['n_videos']} videos, {metrics['n_frames']} frames)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "confidence_distribution.png", dpi=150, bbox_inches="tight")
    logger.info(f"  ✓ Saved: confidence_distribution.png")
    plt.close()
    
    # 2. Detection rate comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    datasets = ["FF++\n(Test Set)\nFrame-Level", "FF++\n(Test Set)\nVideo-Level", "DeepFakeDetection\n(Video-Level)"]
    detection_rates = [0.9296, 0.9514, metrics["accuracy"]]  # FF++ frame vs video vs DFD
    colors = ["#3498db", "#2ecc71", "#e74c3c" if metrics["accuracy"] < 0.9514 else "#2ecc71"]
    
    bars = ax.bar(datasets, detection_rates, color=colors, alpha=0.8, edgecolor="black", linewidth=2, width=0.6)
    ax.set_ylabel("Detection Rate", fontsize=12)
    ax.set_ylim([0.8, 1.0])
    ax.set_title("Detection Performance: Cross-Dataset Generalization", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for bar, rate in zip(bars, detection_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{rate:.2%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "cross_dataset_comparison.png", dpi=150, bbox_inches="tight")
    logger.info(f"  ✓ Saved: cross_dataset_comparison.png")
    plt.close()
    
    # 3. Detection matrix (DeepFakeDetection only has deepfakes)
    fig, ax = plt.subplots(figsize=(8, 6))
    detected = metrics["true_positives"]
    missed = metrics["false_negatives"]
    
    labels = ["Detected\nDeepfakes", "Missed\nDeepfakes"]
    sizes = [detected, missed]
    colors_pie = ["#2ecc71", "#e74c3c"] if missed > 0 else ["#2ecc71"]
    explode = (0.05, 0.05) if missed > 0 else (0.05,)
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors_pie,
                                        explode=explode, startangle=90, textprops={'fontsize': 11})
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    ax.set_title(f"DeepFakeDetection: Detection Results\n({metrics['n_videos']} videos total)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "detection_pie_chart.png", dpi=150, bbox_inches="tight")
    logger.info(f"  ✓ Saved: detection_pie_chart.png")
    plt.close()
    
    # 4. Confidence distribution by detection result
    fig, ax = plt.subplots(figsize=(10, 6))
    detected_probs = video_agg[video_agg["pred_label"] == 1]["video_prob_mean"]
    missed_probs = video_agg[video_agg["pred_label"] == 0]["video_prob_mean"]
    
    ax.hist(detected_probs, bins=20, alpha=0.7, label=f"Detected (n={len(detected_probs)})", color="#2ecc71", edgecolor="black")
    if len(missed_probs) > 0:
        ax.hist(missed_probs, bins=20, alpha=0.7, label=f"Missed (n={len(missed_probs)})", color="#e74c3c", edgecolor="black")
    ax.axvline(x=0.5, color="black", linestyle="--", linewidth=2, label="Decision threshold")
    ax.set_xlabel("Video-Level Confidence", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Confidence Distribution by Detection Outcome", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "confidence_by_outcome.png", dpi=150, bbox_inches="tight")
    logger.info(f"  ✓ Saved: confidence_by_outcome.png")
    plt.close()
    
    logger.info(f"\n✅ Visualizations saved to {output_dir}")


if __name__ == "__main__":
    # Extract and preprocess
    manifest_path = extract_and_preprocess_dfd()
    
    # Evaluate
    video_agg, metrics = evaluate_on_dfd(manifest_path)
    
    # Visualize
    visualize_results(video_agg, metrics)
    
    logger.info("\n" + "=" * 60)
    logger.info("DeepFakeDetection Evaluation Complete!")
    logger.info("=" * 60)
