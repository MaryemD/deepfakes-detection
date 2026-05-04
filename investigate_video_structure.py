import pandas as pd

manifest = pd.read_csv("data/interim/manifest_faces.csv")
test_data = manifest[(manifest["split"] == "test") & (~manifest["rejected"])]

print("=== UNDERSTANDING VIDEO_ID STRUCTURE ===\n")

# Sample a mixed-label video
mixed_vid = 0
vid_0_data = test_data[test_data["video_id"] == mixed_vid]
print(f"Video ID {mixed_vid} sample (first 15 rows):")
print(vid_0_data[["frame_path", "video_id", "label", "face_path"]].head(15))
print()

# Check what distinguishes real from fake frames
print("=== FRAME PATHS WITHIN VIDEO 0 ===\n")
print("Real frames (label=0):")
real_samples = vid_0_data[vid_0_data["label"] == 0]["frame_path"].unique()
for fp in real_samples[:3]:
    print(f"  {fp}")
print()

print("Fake frames (label=1):")
fake_samples = vid_0_data[vid_0_data["label"] == 1]["frame_path"].unique()
for fp in fake_samples[:3]:
    print(f"  {fp}")
print()

# Hypothesis: frame_path might contain the "true" video identifier
print("=== EXTRACTING ACTUAL VIDEO ID FROM FRAME_PATH ===\n")
# Frame path format: data/interim/frames/XXX_real/frame_YYYY.jpg or data/interim/frames/XXX_fake/frame_YYYY.jpg
# The XXX is the actual video ID, and _real/_fake indicates the source/type

test_data["extracted_video_id"] = test_data["frame_path"].str.extract(r'frames/((\d+)_\w+)/')[1]
test_data["path_label"] = test_data["frame_path"].str.extract(r'frames/\d+_(\w+)/')[0]  # 'real' or 'fake'

print("Sample frames with extracted video_id:")
print(test_data[["frame_path", "video_id", "extracted_video_id", "label", "path_label"]].head(10))
print()

# Check consistency
print("=== COMPARING LABELS ===\n")
test_data["path_label_int"] = (test_data["path_label"] == "fake").astype(int)
label_mismatch = test_data[test_data["label"] != test_data["path_label_int"]]
print(f"Frames where manifest label != path label: {len(label_mismatch)}")
if len(label_mismatch) > 0:
    print("First few mismatches:")
    print(label_mismatch[["frame_path", "label", "path_label_int"]].head())
print()

# Now check video distribution with CORRECTED labels
print("=== CORRECT VIDEO-LEVEL DISTRIBUTION ===\n")
corrected_videos = test_data.groupby("extracted_video_id").agg({
    "label": "first",  # should all be the same per extracted_video_id
    "path_label": "first",
    "video_id": "nunique"
})
print(f"Unique extracted video IDs: {len(corrected_videos)}")
print(f"Real videos (label=0): {len(corrected_videos[corrected_videos['label'] == 0])}")
print(f"Fake videos (label=1): {len(corrected_videos[corrected_videos['label'] == 1])}")
print()

# Check frames per extracted video
frames_per_extracted_video = test_data.groupby("extracted_video_id").size()
print(f"Frames per video - mean: {frames_per_extracted_video.mean():.1f}, min: {frames_per_extracted_video.min()}, max: {frames_per_extracted_video.max()}")
