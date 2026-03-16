import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from src.utils.config import RAW_DATA_DIR, IMG_SIZE

class MammogramDataset(Dataset):
    """
    Класс Dataset для загрузки маммографических изображений Mini-MIAS.
    """
    def __init__(self, metadata_file, root_dir=RAW_DATA_DIR, transform=None):
        """
        Аргументы:
            metadata_file (string): Путь к файлу Info.txt.
            root_dir (string): Каталог со всеми изображениями (например, data/raw/all-mias).
            transform (callable, optional): Опциональное преобразование (аугментация), применяемое к образцу.
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Создаем карту имен файлов (так как файлы могут иметь суффиксы, например mdb001lm.pgm)
        self.id_to_file = {}
        if os.path.exists(root_dir):
            for fname in os.listdir(root_dir):
                if fname.endswith('.pgm') and fname.startswith('mdb'):
                     # mdbXXX... (первые 6 символов)
                     ref_id = fname[:6]
                     self.id_to_file[ref_id] = fname
        
        # Загружаем метаданные вручную из-за переменного количества столбцов (у строк NORM меньше столбцов)
        self.data = []
        with open(metadata_file, 'r') as f:
            lines = f.readlines()[1:] # Пропускаем заголовок
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 3: continue # Пропускаем поврежденные строки
                
                record = {
                    'refnum': parts[0],
                    'bg_tissue': parts[1], # Тип ткани фона
                    'class': parts[2],     # Класс (CALC, CIRC, SPIC и т.д.)
                    'severity': 'N' if len(parts) <= 3 else parts[3], # N для Нормы (Normal)
                    'x': int(parts[4]) if len(parts) > 4 else 0,
                    'y': int(parts[5]) if len(parts) > 4 else 0,
                    'radius': int(parts[6]) if len(parts) > 4 else 0
                }
                self.data.append(record)
                
        self.annotations = pd.DataFrame(self.data)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        record = self.annotations.iloc[idx]
        
        # Получаем реальное имя файла из маппинга
        filename = self.id_to_file.get(record['refnum'], record['refnum'] + '.pgm')
        img_name = os.path.join(self.root_dir, filename)
        
        # Чтение изображения в градациях серого
        image = cv2.imread(img_name, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            print(f"Warning: Image not found {img_name}")
            image = np.zeros((1024, 1024), dtype=np.uint8)

        # Применяем CLAHE (Улучшение контраста)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = clahe.apply(image)

        # Генерация маски
        mask = np.zeros_like(image, dtype=np.uint8)
        if record['class'] != 'NORM' and record['radius'] > 0:
            h, w = image.shape
            
            # 1. Зеркалим X относительно 1024
            info_x = 1024 - int(record['x'])
            info_y = int(record['y'])
            info_r = int(record['radius'])
            
            # 2. Масштабируем к текущему размеру изображения (h, w)
            scale_x = w / 1024.0
            scale_y = h / 1024.0
            
            center = (int(info_x * scale_x), int(info_y * scale_y))
            radius = int(info_r * scale_x) 
            
            cv2.circle(mask, center, radius, 255, -1)

        # Изменение размера до IMG_SIZE (224x224)
        image = cv2.resize(image, IMG_SIZE)
        mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)

        # Применение аугментаций (Albumentations)
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Нормализация значений пикселей к диапазону 0-1
        image = image.astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0
        
        # Добавление измерения канала: (1, 224, 224)
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)
        if len(mask.shape) == 2:
            mask = np.expand_dims(mask, axis=0)

        # Метки классов: 0=Normal, 1=Benign, 2=Malignant
        label_map = {'N': 0, 'B': 1, 'M': 2}
        label = label_map.get(record['severity'], 0)

        return torch.from_numpy(image), torch.from_numpy(mask), torch.tensor(label, dtype=torch.long)
