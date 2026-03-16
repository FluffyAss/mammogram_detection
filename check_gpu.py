import torch
import sys

print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Current Device: {torch.cuda.current_device()}")
else:
    print("\nWARNING: CUDA is NOT available. This is likely because you installed the CPU-only version of PyTorch.")
    print("To fix this, correct your installation using the command below:")
    print("pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
