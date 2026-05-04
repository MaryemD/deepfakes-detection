import pandas as pd

# Load manifest and check video_id distribution
manifest = pd.read_csv("data/interim/manifest_faces.csv")
test_data = manifest[(manifest["split"] == "test") & (~manifest["rejected"])]

print("=== INVESTIGATING VIDEO-LEVEL LABELS ===\n")

# Check if all frames in a video have the same label
video_consistency = test_data.groupby("video_id")["label"].nunique()
mixed_label_videos = video_consistency[video_consistency > 1]
print(f"Videos with MIXED labels (frame within same video has different labels):")
print(f"  Count: {len(mixed_label_videos)}")
if len(mixed_label_videos) > 0:
    print(f"  Video IDs: {mixed_label_videos.index.tolist()[:10]}")
    print(f"  First example: video {mixed_label_videos.index[0]}")
    example_vid = mixed_label_videos.index[0]
    print(test_data[test_data["video_id"] == example_vid][["video_id", "label"]].head(10))
print()

# Proper way: get the ACTUAL label of each video (all frames should be same)
print("=== CORRECT VIDEO-LEVEL LABELS ===\n")
video_true_labels = test_data.groupby("video_id")["label"].agg(['min', 'max', 'nunique'])
print("Sample of video label consistency:")
print(video_true_labels.head(10))
print()

# Get actual video-level distribution
video_labels_correct = test_data.groupby("video_id")["label"].agg(lambda x: x.iloc[0])  # or .min() or .max() since all should be same
real_videos = len(video_labels_correct[video_labels_correct == 0])
fake_videos = len(video_labels_correct[video_labels_correct == 1])

print(f"Video-level TRUE distribution:")
print(f"  Real videos: {real_videos}")
print(f"  Fake videos: {fake_videos}")
print(f"  Total: {real_videos + fake_videos}")
print()

# Verify frame counts match
print("=== FRAME COUNT VERIFICATION ===\n")
total_frames = len(test_data)
real_frames = len(test_data[test_data["label"] == 0])
fake_frames = len(test_data[test_data["label"] == 1])

print(f"Frame-level distribution:")
print(f"  Real frames: {real_frames}")
print(f"  Fake frames: {fake_frames}")
print(f"  Total frames: {total_frames}")
print()

# Per-video frame distribution
frames_per_video = test_data.groupby("video_id").size()
print(f"Frames per video (by actual video label):")
print(f"  Real videos - total frames: {test_data[test_data['video_id'].isin(video_labels_correct[video_labels_correct == 0].index)].shape[0]}")
print(f"  Fake videos - total frames: {test_data[test_data['video_id'].isin(video_labels_correct[video_labels_correct == 1].index)].shape[0]}")
print()

# Distribution check
real_frame_count = 0
fake_frame_count = 0
for vid, label in video_labels_correct.items():
    vid_frames = len(test_data[test_data["video_id"] == vid])
    if label == 0:
        real_frame_count += vid_frames
    else:
        fake_frame_count += vid_frames

print(f"RECONCILIATION:")
print(f"  Real frames (by video): {real_frame_count} (should be {real_frames})")
print(f"  Fake frames (by video): {fake_frame_count} (should be {fake_frames})")
