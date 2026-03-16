from src.data.dataset import MammogramDataset
from src.utils.config import RAW_DATA_DIR
import os
import matplotlib.pyplot as plt
import torch

def main():
    print("Testing Mammogram Dataset Loading...")
    
    # Path to Info.txt
    metadata_path = os.path.join(RAW_DATA_DIR, 'Info.txt')
    # Path to images
    images_dir = os.path.join(RAW_DATA_DIR, 'all-mias')
    
    print(f"Metadata: {metadata_path}")
    print(f"Images: {images_dir}")

    if not os.path.exists(metadata_path):
        print("Error: Info.txt not found!")
        return

    dataset = MammogramDataset(metadata_path, root_dir=images_dir)
    print(f"Dataset Size: {len(dataset)}")
    
    # Test loading a few samples
    for i in range(5):
        try:
            image, mask, label = dataset[i]
            print(f"Sample {i}: Label={label.item()}, Image Shape={image.shape}, Mask Shape={mask.shape}")
            
            # Visualize the first one
            if i == 0:
                plt.figure(figsize=(10, 5))
                plt.subplot(1, 2, 1)
                plt.imshow(image.squeeze(), cmap='gray')
                plt.title("Mammogram")
                plt.subplot(1, 2, 2)
                plt.imshow(mask.squeeze(), cmap='gray')
                plt.title("Mask")
                plt.savefig("sample_visualization.png")
                print("Saved visualization to sample_visualization.png")
                
        except Exception as e:
            print(f"Error loading sample {i}: {e}")

    # Test Model Information
    print("\nInitializing U-Net...")
    from src.models.unet import UNet
    model = UNet(n_channels=1, n_classes=1)
    print(model)
    
    # Test Forward Pass
    dummy_input = torch.randn(1, 1, 224, 224)
    output = model(dummy_input)
    print(f"\nModel Output Shape: {output.shape}")
    assert output.shape == (1, 1, 224, 224), "Output shape mismatch"
    print("U-Net test passed!")

if __name__ == "__main__":
    main()
