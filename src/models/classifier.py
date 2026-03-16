import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class MammogramClassifier(nn.Module):
    def __init__(self, num_classes=3): # Normal (Норма), Benign (Доброкачественная), Malignant (Злокачественная)
        super(MammogramClassifier, self).__init__()
        
        # Загрузка предобученной модели ResNet50
        # используем новые веса ImageNet
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # Изменение первого слоя для приема 3 каналов
        # Мы будем подавать [Image, Mask, Image] или повторять изображение, так что 3 канала - это корректно.
        # Для transfer learning лучше оставить 3 канала, чтобы сохранить работоспособность предобученных фильтров.
        
        # Изменение последнего полносвязного слоя (Fully Connected) для классификации наших классов
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5), # Добавляем Dropout для регуляризации (предотвращения переобучения)
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.model(x)
