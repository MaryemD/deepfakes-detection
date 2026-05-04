"""Quick GPU diagnostics."""
import torch
import cv2

print("=" * 60)
print("GPU & Hardware Diagnostics")
print("=" * 60)

# PyTorch/CUDA
print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")

if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"GPU memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    print(f"GPU cores: {torch.cuda.get_device_properties(0).multi_processor_count}")
else:
    print("⚠️  CUDA NOT AVAILABLE - will use CPU (slow!)")

# OpenCV
print(f"\nOpenCV version: {cv2.__version__}")
print(f"OpenCV CUDA support: {cv2.cuda.getCudaEnabledDeviceCount() > 0}")

# System info
import platform
print(f"\nPlatform: {platform.platform()}")
print(f"Python version: {platform.python_version()}")

print("\n" + "=" * 60)
