import torch
from pathlib import Path
from src.models.train_model import load_best_model, PROJECT_ROOT
from src.visualization.visualize import evaluate_split
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = load_best_model(device=device)
manifest_path = PROJECT_ROOT / "data" / "interim" / "manifest_faces.csv"

print("\n" + "="*60)
print("Evaluating validation split...")
print("="*60)
val_metrics = evaluate_split(manifest_path, model, device, split="val", batch_size=32, num_workers=0)

print("\n" + "="*60)
print("Evaluating test split...")
print("="*60)
test_metrics = evaluate_split(manifest_path, model, device, split="test", batch_size=32, num_workers=0)

print("\n" + "="*60)
print("VALIDATION RESULTS")
print("="*60)
for k, v in sorted(val_metrics.items()):
    if k != "confusion_matrix":
        print(f"{k:15s}: {v}")

print("\n" + "="*60)
print("TEST RESULTS")
print("="*60)
for k, v in sorted(test_metrics.items()):
    if k != "confusion_matrix":
        print(f"{k:15s}: {v}")
