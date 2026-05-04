# Deepfakes Detection

This repository implements the data and visualization pipeline for a deepfake detection project.

Current implemented scope:

- Video frame extraction from FaceForensics++ folders.
- Face detection and quality filtering with MTCNN.
- Face enhancement and alignment.
- Manifest generation and dataset statistics export.
- PyTorch dataset and dataloader utilities.
- Rich preprocessing/report visualizations.
- Hardware diagnostics utility.

Not implemented yet:

- Model training logic in [src/models/train_model.py](src/models/train_model.py).
- Inference/prediction logic in [src/models/predict_model.py](src/models/predict_model.py).

## 1. Project structure

The code currently used in this project lives mainly in:

- [src/data/make_dataset.py](src/data/make_dataset.py): end-to-end preprocessing pipeline.
- [src/data/enhance_compare.py](src/data/enhance_compare.py): scientific comparison figures (CLAHE, sharpening, gamma, FFT).
- [src/features/build_features.py](src/features/build_features.py): PyTorch dataset and dataloader setup.
- [src/visualization/visualize.py](src/visualization/visualize.py): report-ready visual analytics.
- [check_gpu.py](check_gpu.py): local GPU/CUDA/OpenCV diagnostic script.

Key data outputs:

- [data/interim/manifest_raw.csv](data/interim/manifest_raw.csv): extracted frame index.
- [data/interim/manifest_faces.csv](data/interim/manifest_faces.csv): face-level records with acceptance/rejection metadata.
- [data/interim/dataset_stats_summary.csv](data/interim/dataset_stats_summary.csv): split/class aggregate stats.
- [data/interim/dataset_per_video_counts.csv](data/interim/dataset_per_video_counts.csv): per-video accepted frame counts.
- [reports/figures/preprocessing](reports/figures/preprocessing): generated figures for reports.

## 2. Environment and installation

### 2.1 Python setup

Recommended version: Python 3.x (validated by [test_environment.py](test_environment.py)).

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .
```

### 2.2 Validate environment

```bash
python test_environment.py
```

Optional GPU diagnostics:

```bash
python check_gpu.py
```

## 3. Libraries used and why

Main runtime libraries (from [requirements.txt](requirements.txt) and code usage):

- `torch`: tensor operations, CUDA support, deterministic seeding, dataloading.
- `torchvision`: image transforms/augmentations.
- `facenet-pytorch`: MTCNN face detector with landmarks and confidence.
- `opencv-python` (`cv2`): video reading, frame writing, color transforms, filtering, geometric transforms.
- `numpy`: numerical operations and image statistics.
- `pandas`: manifest and statistics table processing.
- `Pillow`: image IO in dataset/visualization paths.
- `matplotlib`: plotting report figures.
- `seaborn`: higher-level statistical plots.
- `tqdm`: progress bars during heavy processing.

Project/dev/tooling libraries:

- `click`: CLI utility dependency (currently not used in the shown scripts).
- `Sphinx`: documentation tooling under [docs](docs).
- `coverage`: test coverage tooling.
- `flake8`: linting.
- `python-dotenv`: environment variable management support.

## 4. Data pipeline overview

The preprocessing pipeline in [src/data/make_dataset.py](src/data/make_dataset.py) runs in two stages:

1. Frame extraction (`extract_frames`)

- Reads `.mp4` videos from `data/raw/FaceForensics++_C23/original` and `.../Deepfakes`.
- Uses split files (`train.json`, `val.json`, `test.json`) when available.
- Samples roughly every 10th frame, capped at 30 frames/video.
- Stores frames under `data/interim/frames/{video_id}_{class}`.
- Writes [data/interim/manifest_raw.csv](data/interim/manifest_raw.csv).

2. Face detection and filtering (`detect_faces`)

- Loads raw manifest.
- Detects main face with MTCNN (`keep_all=False`).
- Applies quality checks and enhancements.
- Saves accepted 224x224 face crops to `data/interim/faces/{video_id}_{class}`.
- Writes [data/interim/manifest_faces.csv](data/interim/manifest_faces.csv).
- Computes and stores dataset summary CSV files.

Filtering and quality controls currently include:

- Missing image read errors.
- No face detected.
- Face bounding box too small (`< 80x80`).
- Low detection confidence (`< 0.90`).
- Invalid/empty crop.
- Extreme brightness (`< 30` or `> 220` after normalization).
- Near-duplicate suppression (MAD threshold `< 5.0` against last accepted frame per video).
- Blur rejection (Laplacian variance `< 100`).

Enhancement sequence for accepted faces:

- CLAHE on luminance channel.
- Mild Laplacian sharpening.
- Landmark-based alignment (eye-line horizontalization).
- Resize to 224x224.

## 5. Module and function documentation

### 5.1 [src/data/make_dataset.py](src/data/make_dataset.py)

Top-level purpose: extract sparse video frames, detect/filter/enhance faces, and build manifests/stats.

Functions:

- `configure_logging()`
  Creates module logger with console + file output (`logs/preprocessing.log`).

- `_load_split_map(split_dir, logger)`
  Reads split JSON files and builds a `video_id -> split` map.

- `_extract_video_id(video_path, is_fake)`
  Canonicalizes video IDs; fake IDs use first 3 stem chars.

- `_mean_luminance(image_bgr)`
  Mean grayscale intensity from BGR frame.

- `_apply_clahe_bgr(image_bgr)`
  Contrast enhancement in LAB space using CLAHE on L channel.

- `_apply_laplacian_sharpen(image_bgr)`
  Applies sharpening kernel to preserve edges.

- `_align_face_from_landmarks(image_bgr, left_eye, right_eye)`
  Rotates crop so eye-line is horizontal; returns image and angle.

- `_compute_dataset_statistics(manifest_faces_df, logger)`
  Exports split/class counts, per-video accepted frame counts, and blur/brightness summaries.

- `extract_frames(max_videos=None)`
  Reads source videos, extracts sparse frames, stores paths and metadata in raw manifest.

- `detect_faces()`
  Runs MTCNN detection and quality pipeline over raw frames, stores accepted faces and reasons for rejected samples.

- `parse_args()`
  CLI args: `--step {extract,detect,all}` and `--max_videos`.

- `main()`
  Seeds randomness and dispatches selected pipeline steps.

CLI usage examples:

```bash
# run full pipeline
python src/data/make_dataset.py --step all

# only extract frames (limit per class)
python src/data/make_dataset.py --step extract --max_videos 20

# only detect faces from existing manifest_raw.csv
python src/data/make_dataset.py --step detect
```

### 5.2 [src/data/enhance_compare.py](src/data/enhance_compare.py)

Top-level purpose: generate standalone scientific comparison figures from accepted faces.

Core workflow function:

- `generate_all_comparison_figures()`
  Loads accepted manifest entries and generates all comparison panels to [reports/figures/preprocessing](reports/figures/preprocessing).

Figure generators:

- `generate_clahe_vs_he_figure(df, output_dir, logger)`
  Original vs global histogram equalization vs CLAHE with luminance histograms.

- `generate_sharpening_figure(df, output_dir, logger)`
  Compares CLAHE baseline, Laplacian sharpening, and unsharp masking with eye patches.

- `generate_gamma_figure(df, output_dir, logger)`
  Dark/bright normalization examples using gamma correction.

- `generate_fft_figure(df, output_dir, logger)`
  Frequency-domain visual analysis and radial power profiles.

Important helpers:

- Manifest loading and balanced sampling: `_load_accepted_manifest`, `_sample_balanced_rows`.
- Image/stat helpers: `_load_bgr`, `_to_rgb`, `_l_channel_stats`, `_gamma_correct`.
- Landmark and patch utilities: `_eye_landmark_or_fallback`, `_center_patch`.
- Frequency profiling: `_radial_profile`.

Run it:

```bash
python src/data/enhance_compare.py
```

### 5.3 [src/features/build_features.py](src/features/build_features.py)

Top-level purpose: define data transforms and robust dataset/dataloader construction for training/inference steps.

Transforms:

- `TRAIN_TRANSFORMS`
  Horizontal flip, color jitter, random rotation, tensor conversion, ImageNet normalization.

- `VAL_TRANSFORMS`
  Tensor conversion + ImageNet normalization (no random augmentation).

Class:

- `DeepfakeDataset(Dataset)`
  Loads [data/interim/manifest_faces.csv](data/interim/manifest_faces.csv), filters by split and accepted samples (`rejected == False`), and returns `(image_tensor, label)`.

  Behavior details:
  - Accepts split in `{train, val, test}`.
  - Converts string/boolean rejection fields robustly.
  - Skips unreadable images by trying subsequent samples up to one full pass.

Functions:

- `configure_logging()`
  Stream logger for this module.

- `get_dataloader(split, manifest_path, batch_size=32, num_workers=4)`
  Returns `torch.utils.data.DataLoader` with proper transform and training shuffle.

Sanity-check run:

```bash
python src/features/build_features.py
```

### 5.4 [src/visualization/visualize.py](src/visualization/visualize.py)

Top-level purpose: generate report-focused visualizations of preprocessing quality and data balance.

Main function:

- `plot_preprocessing_examples()`
  Generates multiple figures in [reports/figures/preprocessing](reports/figures/preprocessing), including before/after, rejection samples, stats, augmentation preview, full pipeline flow, and quality distributions.

Key helper groups:

- Label/enhancement/alignment utilities:
  `_label_name`, `_apply_clahe_bgr`, `_apply_laplacian_sharpen`, `_align_image_demo`.

- Sampling and panel generation:
  `_pick_examples_by_reason`, `_random_valid_rows`, `_save_step_before_after`, `_save_augmentation_preview`.

- Detection and annotation:
  `_compute_eye_angle`, `_draw_bbox`, `_plot_pipeline_one_sample`.

- Analytical figure builders:
  `_plot_rejection_analysis`, `_plot_quality_distributions`.

Run it:

```bash
python src/visualization/visualize.py
```

### 5.5 [check_gpu.py](check_gpu.py)

Utility script that prints:

- PyTorch version.
- CUDA availability/version.
- GPU name, memory, multiprocessor count (if CUDA available).
- OpenCV version and CUDA device support.
- Platform and Python version.

### 5.6 [test_environment.py](test_environment.py)

Simple environment guard that checks interpreter major version against required Python (`python3`) and exits with error if mismatched.

## 6. Generated artifacts and logs

Expected generated files after running preprocessing and visualization scripts:

- [logs/preprocessing.log](logs/preprocessing.log)
- [logs/enhance_compare.log](logs/enhance_compare.log)
- [data/interim/manifest_raw.csv](data/interim/manifest_raw.csv)
- [data/interim/manifest_faces.csv](data/interim/manifest_faces.csv)
- [data/interim/dataset_stats_summary.csv](data/interim/dataset_stats_summary.csv)
- [data/interim/dataset_per_video_counts.csv](data/interim/dataset_per_video_counts.csv)
- [reports/figures/preprocessing](reports/figures/preprocessing)

## 7. Commands summary

You can run key steps directly with Python scripts:

```bash
python src/data/make_dataset.py --step all
python src/data/enhance_compare.py
python src/visualization/visualize.py
python src/features/build_features.py
python check_gpu.py
```

Makefile helpers are also available in [Makefile](Makefile) (for example `requirements`, `data`, `lint`).

## 8. Current gaps and next implementation targets

The following modules are currently placeholders and should be the next coding focus:

- [src/models/train_model.py](src/models/train_model.py)
- [src/models/predict_model.py](src/models/predict_model.py)

Recommended next step:

1. Implement a baseline training pipeline (for example ResNet/EfficientNet binary classifier).
2. Add validation metrics (accuracy, precision/recall, F1, ROC-AUC, confusion matrix).
3. Save model checkpoints and an inference CLI in `predict_model.py`.

## 9. Notes

- The project is based on the Cookiecutter Data Science structure.
- Existing code is strongly focused on preprocessing quality and report generation, which is a good foundation for model training work.

## 10. Line-by-line walkthrough

This section explains the implemented code in reading order, with line anchors.

For a full exhaustive per-line explanation of every project Python file, see:

- [docs/LINE_BY_LINE_CODE_EXPLANATION.md](docs/LINE_BY_LINE_CODE_EXPLANATION.md)

### 10.1 make_dataset.py (main preprocessing pipeline)

File: [src/data/make_dataset.py](src/data/make_dataset.py)

1. [Lines 1-21](src/data/make_dataset.py#L1) import standard libs, CV/ML libs, and define PROJECT_ROOT.
2. [Lines 23-44](src/data/make_dataset.py#L23) configure dual logging (console + preprocessing.log).
3. [Lines 47-70](src/data/make_dataset.py#L47) parse split JSON files and build a video_id to split map.
4. [Lines 73-76](src/data/make_dataset.py#L73) normalize video IDs (special handling for fake naming).
5. [Lines 79-81](src/data/make_dataset.py#L79) compute grayscale mean luminance for diagnostics.
6. [Lines 84-91](src/data/make_dataset.py#L84) apply CLAHE on LAB luminance channel.
7. [Lines 94-97](src/data/make_dataset.py#L94) apply sharpening kernel.
8. [Lines 100-120](src/data/make_dataset.py#L100) align face by rotating according to eye angle.
9. [Lines 123-174](src/data/make_dataset.py#L123) aggregate and export dataset statistics CSVs.
10. [Lines 177-270](src/data/make_dataset.py#L177) extract sparse frames from videos and write manifest_raw.csv.
11. [Lines 272-305](src/data/make_dataset.py#L272) initialize face detection stage (load manifest, setup MTCNN, trackers).
12. [Lines 307-333](src/data/make_dataset.py#L307) read each frame and detect face boxes, probabilities, landmarks.
13. [Lines 335-364](src/data/make_dataset.py#L335) reject invalid detections (no face, small box, low confidence).
14. [Lines 366-389](src/data/make_dataset.py#L366) compute crop with margin and reject invalid crop geometry.
15. [Lines 391-401](src/data/make_dataset.py#L391) compute blur score and keep per-class blur diagnostics.
16. [Lines 403-422](src/data/make_dataset.py#L403) apply enhancement pipeline (CLAHE + sharpen + optional alignment).
17. [Lines 424-439](src/data/make_dataset.py#L424) resize to 224x224 and reject brightness extremes.
18. [Lines 441-451](src/data/make_dataset.py#L441) reject near-duplicate frames using MAD distance.
19. [Lines 453-459](src/data/make_dataset.py#L453) reject blurry frames by Laplacian variance threshold.
20. [Lines 461-477](src/data/make_dataset.py#L461) save accepted face image and update manifest row.
21. [Lines 479-486](src/data/make_dataset.py#L479) robust exception handling per frame.
22. [Lines 488-518](src/data/make_dataset.py#L488) write manifest_faces.csv and log rejection/quality summaries.
23. [Lines 520-526](src/data/make_dataset.py#L520) define CLI arguments.
24. [Lines 528-542](src/data/make_dataset.py#L528) seed randomness and run requested step(s).

### 10.2 enhance_compare.py (scientific comparison figures)

File: [src/data/enhance_compare.py](src/data/enhance_compare.py)

1. [Lines 1-26](src/data/enhance_compare.py#L1) imports and shared PROJECT_ROOT.
2. [Lines 29-49](src/data/enhance_compare.py#L29) setup logging to enhance_compare.log.
3. [Lines 52-65](src/data/enhance_compare.py#L52) load manifest_faces.csv and keep accepted rows only.
4. [Lines 67-78](src/data/enhance_compare.py#L67) balanced sampling helper per class.
5. [Lines 81-89](src/data/enhance_compare.py#L81) image loader helper.
6. [Lines 95-166](src/data/enhance_compare.py#L95) plotting/processing helpers (histograms, LAB stats, gamma, eye fallback).
7. [Lines 169-181](src/data/enhance_compare.py#L169) compute radial FFT profile.
8. [Lines 192-245](src/data/enhance_compare.py#L192) create CLAHE vs global histogram equalization figure.
9. [Lines 248-309](src/data/enhance_compare.py#L248) create sharpening comparison figure.
10. [Lines 312-378](src/data/enhance_compare.py#L312) create gamma correction figure.
11. [Lines 381-438](src/data/enhance_compare.py#L381) create FFT and radial power spectrum figure.
12. [Lines 441-454](src/data/enhance_compare.py#L441) orchestrate all comparison figure generation.

### 10.3 build_features.py (dataset and dataloader)

File: [src/features/build_features.py](src/features/build_features.py)

1. [Lines 1-14](src/features/build_features.py#L1) imports and PROJECT_ROOT.
2. [Lines 17-29](src/features/build_features.py#L17) configure logger for this module.
3. [Lines 32-47](src/features/build_features.py#L32) define train/validation transforms.
4. [Lines 49-105](src/features/build_features.py#L49) DeepfakeDataset class:
   - init: load manifest, normalize rejected flag types, filter by split.
   - len: expose sample count.
   - getitem: load image, apply transform, return (tensor, label), retry on bad files.
5. [Lines 108-124](src/features/build_features.py#L108) build DataLoader with shuffle for train and pin_memory when CUDA is on.
6. [Lines 127-138](src/features/build_features.py#L127) lightweight self-test block for local verification.

### 10.4 visualize.py (report-quality analytics)

File: [src/visualization/visualize.py](src/visualization/visualize.py)

1. [Lines 1-23](src/visualization/visualize.py#L1) imports and constants.
2. [Lines 26-38](src/visualization/visualize.py#L26) configure visualization logger.
3. [Lines 40-75](src/visualization/visualize.py#L40) helpers for label names and enhancement/alignment preview transforms.
4. [Lines 77-107](src/visualization/visualize.py#L77) sampling helpers for rejected and valid examples.
5. [Lines 109-163](src/visualization/visualize.py#L109) save per-step before/after images.
6. [Lines 166-203](src/visualization/visualize.py#L166) save augmentation preview grid using TRAIN_TRANSFORMS.
7. [Lines 206-229](src/visualization/visualize.py#L206) helpers to estimate eye angle and draw bounding boxes.
8. [Lines 231-301](src/visualization/visualize.py#L231) full 7-stage pipeline diagram for one fake sample.
9. [Lines 303-328](src/visualization/visualize.py#L303) rejection reason stacked-bar analysis.
10. [Lines 331-371](src/visualization/visualize.py#L331) quality metric distributions (KDE, scatter, boxplot).
11. [Lines 374-553](src/visualization/visualize.py#L374) orchestration function that creates all report figures.

### 10.5 Utility scripts

1. [check_gpu.py](check_gpu.py)
   - [Lines 1-4](check_gpu.py#L1) imports.
   - [Lines 6-29](check_gpu.py#L6) print torch/CUDA/OpenCV diagnostics and platform info.

2. [test_environment.py](test_environment.py)
   - [Lines 1-3](test_environment.py#L1) setup required interpreter marker.
   - [Lines 6-22](test_environment.py#L6) assert running major Python version matches required version.
   - [Lines 25-26](test_environment.py#L25) entrypoint.

### 10.6 Current model files status

1. [src/models/train_model.py](src/models/train_model.py): currently empty.
2. [src/models/predict_model.py](src/models/predict_model.py): currently empty.
