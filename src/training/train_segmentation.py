import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torch.cuda.amp import GradScaler, autocast
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from src.data.factory import get_dataset
from src.models.attention_unet import AttentionUNet
from src.utils.losses import FocalDiceLoss
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, BATCH_SIZE, RANDOM_SEED


import albumentations as A

def train_segmentation(epochs=100, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используемое устройство: {device}")
    
    # Определение аугментаций
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5), # Горизонтальное отражение
        A.VerticalFlip(p=0.5),   # Вертикальное отражение
        A.Rotate(limit=30, p=0.5), # Поворот на +/- 30 градусов
        A.Affine(shear=(-10, 10), translate_percent=(0.1, 0.1), scale=(0.9, 1.1), p=0.5), # Аффинные преобразования
    ])

    # 1. Загрузка данных
    print("Загрузка набора данных...")
    
    # Загружаем полный датасет через фабрику
    full_dataset = get_dataset(transform=None)
    
    # Разделение на тренировочную и валидационную выборки (80/20)
    val_percent = 0.2
    n_val = int(len(full_dataset) * val_percent)
    n_train = len(full_dataset) - n_val
    
    # Patient-aware split (GROUP K-FOLD style split)
    # We need to split by patient ID to avoid data leakage
    # DDSM IDs are in metadata. We need to access the dataset's metadata.
    # We assumed get_dataset returns a dataset with .meta_df attribute for DDSM.
    
    if hasattr(full_dataset, 'samples'):
        # Extract Patient IDs from samples (assuming consistent format)
        # Sample format: 'image_path': .../Mass-Training_P_00001_LEFT_CC/...
        patient_ids = []
        for s in full_dataset.samples:
            # Simple heuristic: Patient ID is usually the 2nd component of the folder name or filename
            # But the 'image_path' is absolute. Let's rely on row_id and meta_df if available
            if hasattr(full_dataset, 'meta_df'):
                 row = full_dataset.meta_df.iloc[s['row_id']]
                 patient_ids.append(row['patient_id']) # DDSM has patient_id column
            else:
                 patient_ids.append(s['row_id']) # Fallback (shouldn't happen for DDSM)

        unique_patients = sorted(list(set(patient_ids)))
        n_val_patients = int(len(unique_patients) * val_percent)
        
        # Shuffle patients
        np.random.seed(RANDOM_SEED)
        val_patients = set(np.random.choice(unique_patients, n_val_patients, replace=False))
        
        train_indices = [i for i, pid in enumerate(patient_ids) if pid not in val_patients]
        val_indices = [i for i, pid in enumerate(patient_ids) if pid in val_patients]
        
        print(f"Patient-aware split: {len(train_indices)} train samples, {len(val_indices)} val samples.")
    else:
        # Fallback for MIAS or other datasets without patient metadata accessible
        print("Warning: Performing random split (potential data leakage if multiple images per patient).")
        generator = torch.Generator().manual_seed(RANDOM_SEED)
        indices = torch.randperm(len(full_dataset), generator=generator).tolist()
        val_len = int(len(full_dataset) * val_percent)
        train_indices = indices[val_len:]
        val_indices = indices[:val_len]

    # Создаем отдельные экземпляры датасета для применения разных трансформаций
    train_dataset = get_dataset(transform=train_transform)
    val_dataset = get_dataset(transform=None) # Без аугментации для валидации
    
    # Оптимизированный DataLoader для RTX 5070
    # "Spilled into RAM" fix: Reduce workers to 4, Disable persistent workers for Val to save RAM
    train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=False)

    # 2. Инициализация модели
    print("Инициализация модели: Attention U-Net (Updated Strategy)...")
    model = AttentionUNet(n_channels=1, n_classes=1).to(device)

    # 3. Оптимизация
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Новая стратегия потерь: Focal (убирает blob-ы фона) + Dice (максимизирует IoU)
    print("Использование Losses: FocalLoss + DiceLoss")
    criterion = FocalDiceLoss(alpha=0.5, gamma=2.0)
    scaler = torch.amp.GradScaler('cuda') # Mixed Precision (Смешанная точность) для ускорения

    # 4. Цикл обучения
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        
        with tqdm(total=len(train_loader), desc=f'Эпоха {epoch+1}/{epochs}', unit='batch') as pbar:
            for batch in train_loader:
                images, masks, labels = batch
                
                images = images.to(device)
                masks = masks.to(device)
                
                optimizer.zero_grad()
                
                # Forward pass с использованием Mixed Precision
                with torch.amp.autocast('cuda'):
                    masks_pred = model(images)
                    loss = criterion(masks_pred, masks)
                
                # Backward pass с использованием Mixed Precision
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                epoch_loss += loss.item()
                pbar.set_postfix(**{'loss': loss.item()})
                pbar.update(1)

        avg_train_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
        # Валидация
        val_loss = eval_model(model, val_loader, criterion, device)
        history['val_loss'].append(val_loss)
        
        print(f"Эпоха {epoch+1} завершена! Потери Train: {avg_train_loss:.4f}, Потери Val: {val_loss:.4f}")
        
        # Сохранение контрольной точки (Checkpoint)
        os.makedirs(os.path.join(PROCESSED_DATA_DIR, 'checkpoints'), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'checkpoints', f'unet_epoch_{epoch+1}.pth'))
        
        # Очистка памяти для предотвращения утечек
        torch.cuda.empty_cache()

    # Сохранение финальной модели
    torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'unet_final.pth'))
    print("Обучение завершено. Модель сохранена.")
    
    # Построение графика истории обучения
    plot_history(history)

def eval_model(model, loader, criterion, device):
    """
    Оценка модели на валидационном наборе данных.
    """
    model.eval()
    loss_val = 0
    with torch.no_grad():
        for batch in loader:
            images, masks, labels = batch
            images = images.to(device)
            masks = masks.to(device)
            
            masks_pred = model(images)
            loss_val += criterion(masks_pred, masks).item()
    return loss_val / len(loader)

def plot_history(history):
    """
    Визуализация кривых потерь обучения и валидации.
    """
    plt.figure()
    plt.plot(history['train_loss'], label='Потери обучения (Train Loss)')
    plt.plot(history['val_loss'], label='Потери валидации (Val Loss)')
    plt.xlabel('Эпоха')
    plt.ylabel('Потери')
    plt.legend()
    plt.title('График потерь обучения')
    plt.savefig('training_curve.png')
    print("График обучения сохранен в training_curve.png")

if __name__ == "__main__":
    train_segmentation()
