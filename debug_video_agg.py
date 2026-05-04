import pandas as pd
import json

# Load manifest and check video_id distribution
manifest = pd.read_csv("data/interim/manifest_faces.csv")
test_data = manifest[(manifest["split"] == "test") & (~manifest["rejected"])]

print("Frame-level test split:")
print(f"  Total frames: {len(test_data)}")
print(f"  Real frames: {len(test_data[test_data['label'] == 0])}")
print(f"  Fake frames: {len(test_data[test_data['label'] == 1])}")
print()

print("Unique videos in test split:")
unique_videos = test_data.groupby("video_id").size()
print(f"  Total unique videos: {len(unique_videos)}")
print(f"  Frames per video - mean: {unique_videos.mean():.1f}, min: {unique_videos.min()}, max: {unique_videos.max()}")
print()

# Check true label distribution by video
video_labels = test_data.groupby("video_id")["label"].first()
real_videos = len(video_labels[video_labels == 0])
fake_videos = len(video_labels[video_labels == 1])
print(f"Video-level distribution:")
print(f"  Real videos: {real_videos}")
print(f"  Fake videos: {fake_videos}")
print()

# Load video-level metrics
with open("reports/figures/training/evaluation_metrics_video_test.json") as f:
    metrics = json.load(f)

cm = metrics["confusion_matrix"]
tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
print("Model predictions (from video-level eval):")
print(f"  Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"  Predicted real videos: {tn + fn}")
print(f"  Predicted fake videos: {fp + tp}")
print()
print("ISSUE DIAGNOSIS:")
if real_videos != (tn + fp):
    print(f"  ❌ Ground truth real videos ({real_videos}) != CM real total ({tn + fp})")
if fake_videos != (fn + tp):
    print(f"  ❌ Ground truth fake videos ({fake_videos}) != CM fake total ({fn + tp})")
