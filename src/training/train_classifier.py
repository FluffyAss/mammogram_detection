import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import albumentations as A
import numpy as np

from src.data.factory import get_dataset
from src.models.classifier import MammogramClassifier
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, BATCH_SIZE, RANDOM_SEED

def train_classifier(epochs=100, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используемое устройство: {device} (Оптимизировано для RTX 5070)")

    # 1. Загрузка данных
    # Аугментации для классификации
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5), # Горизонтальное отражение
        A.VerticalFlip(p=0.5),   # Вертикальное отражение
        A.Rotate(limit=20, p=0.5), # Поворот
        A.Affine(shear=(-5, 5), scale=(0.9, 1.1), p=0.5), # Сдвиг и масштаб
    ])

    # Загружаем полный датасет через фабрику
    dataset = get_dataset(transform=None)
    
    # Patient-aware split (GROUP K-FOLD style split)
    val_percent = 0.2
    if hasattr(dataset, 'samples'):
        # Extract Patient IDs from samples
        patient_ids = []
        for s in dataset.samples:
            if hasattr(dataset, 'meta_df'):
                 row = dataset.meta_df.iloc[s['row_id']]
                 patient_ids.append(row['patient_id']) # DDSM has patient_id column
            else:
                 patient_ids.append(s['row_id'])

        unique_patients = sorted(list(set(patient_ids)))
        n_val_patients = int(len(unique_patients) * val_percent)
        
        # Shuffle patients
        np.random.seed(RANDOM_SEED)
        val_patients = set(np.random.choice(unique_patients, n_val_patients, replace=False))
        
        train_indices = [i for i, pid in enumerate(patient_ids) if pid not in val_patients]
        val_indices = [i for i, pid in enumerate(patient_ids) if pid in val_patients]
        
        print(f"Patient-aware split: {len(train_indices)} train samples, {len(val_indices)} val samples.")
    else:
        # Fallback
        print("Warning: Performing random split (potential data leakage).")
        generator = torch.Generator().manual_seed(RANDOM_SEED)
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        val_len = int(len(dataset) * val_percent)
        train_indices = indices[val_len:]
        val_indices = indices[:val_len]

    # Создаем датасеты (Train с аугментациями, Val без)
    train_ds = get_dataset(transform=train_transform)
    val_ds = get_dataset(transform=None)
    
    # Оптимизированный DataLoader
    train_loader = DataLoader(Subset(train_ds, train_indices), batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(Subset(val_ds, val_indices), batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True, persistent_workers=True)

    # 2. Модель
    # 3 Класса: Normal (0), Benign (1), Malignant (2)
    model = MammogramClassifier(num_classes=3).to(device)

    # 3. Оптимизация
    # Веса классов для балансировки (Пример: Malignant встречается реже всего)
    # Предполагаемые веса: [1.0, 3.0, 4.0]
    class_weights = torch.tensor([1.0, 3.0, 4.0]).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    
    # Mixed Precision Scaler (Смешанная точность)
    scaler = torch.amp.GradScaler('cuda')

    # 4. Цикл обучения
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_acc = 0 # Инициализация лучшей точности
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f'Эпоха {epoch+1}/{epochs}', unit='batch')
        for batch in loop:
            images, masks, labels = batch # Dataset возвращает (img, mask, label)
            
            # Подготовка входа для ResNet (3 канала)
            # Текущее изображение (B, 1, 224, 224), маска (B, 1, 224, 224)
            # Стратегия: Объединяем image + mask + image -> (B, 3, 224, 224)
            # Это дает визуальный контекст и область внимания
            inputs = torch.cat([images, masks, images], dim=1)
            
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass с Mixed Precision
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            # Backward pass с Mixed Precision
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            
            # Метрики
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            loop.set_postfix(loss=loss.item(), acc=correct/total)

        avg_train_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
        # Валидация
        val_loss, val_acc = eval_model(model, val_loader, criterion, device)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        scheduler.step(val_loss)
        
        print(f"Эпоха {epoch+1}: Потери Train: {avg_train_loss:.4f} | Потери Val: {val_loss:.4f} | Точность Val: {val_acc:.4f}")
        
        # Сохранение лучшей модели
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'classifier_clean_best.pth'))
            
    # Сохранение финальной модели
    torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'classifier_clean_final.pth'))
    plot_history(history)

def eval_model(model, loader, criterion, device):
    """
    Оценка модели классификации.
    """
    model.eval()
    loss_val = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            images, masks, labels = batch
            # Формирование 3-канального входа
            inputs = torch.cat([images, masks, images], dim=1)
            
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss_val += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    return loss_val / len(loader), correct / total

def plot_history(history):
    """
    Визуализация метрик обучения.
    """
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Потери обучения (Train Loss)')
    plt.plot(history['val_loss'], label='Потери валидации (Val Loss)')
    plt.title('Потери (Loss)')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], label='Точность валидации (Val Accuracy)')
    plt.title('Точность (Accuracy)')
    plt.legend()
    
    plt.savefig('classification_training_curve.png')
    print("Графики сохранены в classification_training_curve.png")

if __name__ == "__main__":
    train_classifier()
