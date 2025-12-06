"""Configuration settings for image classification."""
import os

# Image settings
IMG_SIZE = (150, 150)
IMG_HEIGHT, IMG_WIDTH = IMG_SIZE
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)

# Training parameters
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Class names - updated for portrait vs landscape
CLASS_NAMES = ['portrait', 'landscape']
NUM_CLASSES = len(CLASS_NAMES)

# Directory settings
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
ORGANIZED_DATA_DIR = os.path.join(DATA_DIR, 'organized')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, ORGANIZED_DATA_DIR, MODEL_DIR]:
    os.makedirs(directory, exist_ok=True)
