import os

from .datasets.mias import MammogramDataset
from .datasets.ddsm import CBISDDSMDataset
from src.utils.config import DATASET_NAME, RAW_DATA_DIR, META_FILE_PATH, DDSM_RAW_DIR, DDSM_META_FILE

def get_dataset(transform=None):
    """
    Фабричный метод для получения нужного Dataset класса в зависимости от конфига.
    """
    print(f"DEBUG: Factory sees DATASET_NAME = '{DATASET_NAME}'")
    if DATASET_NAME == 'MIAS':
        return MammogramDataset(metadata_file=META_FILE_PATH, root_dir=os.path.join(RAW_DATA_DIR, 'miasdb1.21'), transform=transform)
    elif DATASET_NAME == 'DDSM':
        return CBISDDSMDataset(metadata_file=DDSM_META_FILE, root_dir=DDSM_RAW_DIR, transform=transform)
    else:
        raise ValueError(f"Unknown dataset name: {DATASET_NAME}")
