import torch
import torch.nn as nn
from torchvision import models

class ConvNeXtClassifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super(ConvNeXtClassifier, self).__init__()
        
        # Load ConvNeXt-Tiny (closest in parameter count to ResNet50)
        if pretrained:
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT
            self.model = models.convnext_tiny(weights=weights)
        else:
            self.model = models.convnext_tiny(weights=None)
            
        # The classifier block in ConvNeXt usually ends with a Sequential(LayerNorm, Flatten, Linear)
        # We replace the final Linear layer to match our num_classes.
        # ConvNeXt-Tiny feature dimension is 768.
        in_features = self.model.classifier[2].in_features
        self.model.classifier[2] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

if __name__ == "__main__":
    # Quick Test
    model = ConvNeXtClassifier(num_classes=3)
    dummy_input = torch.randn(1, 3, 512, 512)
    output = model(dummy_input)
    print(f"ConvNeXt output shape: {output.shape}") 
    # Expected: torch.Size([1, 3])
