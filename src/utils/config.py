import os

# Base Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Data Parameters
IMG_SIZE = (512, 512)  # Increased for better lesion detection
BATCH_SIZE = 4 # Reduced to 4 for AttentionUNet @ 512x512
RANDOM_SEED = 42

# Dataset Configuration
DATASET_NAME = 'MIAS' # Options: 'MIAS', 'DDSM'

# MIAS specific
META_FILE_PATH = os.path.join(RAW_DATA_DIR, 'Info.txt')

# DDSM specific
DDSM_RAW_DIR = os.path.join(RAW_DATA_DIR, 'cbis-ddsm')
DDSM_META_FILE = os.path.join(DDSM_RAW_DIR, 'csv', 'mass_case_description_train_set.csv')

# Create directories if they don't exist (using Python instead of shell)
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
