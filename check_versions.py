import torch
import torchvision
import sys

print(f"Python: {sys.version}")
print(f"Torch: {torch.__version__}")
try:
    print(f"Torchvision: {torchvision.__version__}")
except:
    print("Torchvision: Not importable")

print(f"CUDA Available: {torch.cuda.is_available()}")
