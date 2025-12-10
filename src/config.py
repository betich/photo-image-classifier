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
CLASS_NAMES = ["portrait", "landscape"]
NUM_CLASSES = len(CLASS_NAMES)

# Directory settings
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")  # User photos - primary dataset
USER_ORGANIZED_DIR = os.path.join(DATA_DIR, "user_organized")  # Organized user photos
COCO_DATA_DIR = os.path.join(DATA_DIR, "coco")  # COCO dataset
ORGANIZED_DATA_DIR = os.path.join(
    DATA_DIR, "organized"
)  # Organized COCO data (fallback)
MODEL_DIR = os.path.join(BASE_DIR, "models")

# COCO dataset settings
COCO_ANNOTATIONS_TRAIN_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_ANNOTATIONS_VAL_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_IMAGE_BASE_URL = "http://images.cocodataset.org/train2017/"
COCO_VAL_IMAGE_BASE_URL = "http://images.cocodataset.org/val2017/"

# COCO person category ID for portrait detection
COCO_PERSON_CATEGORY_ID = 1

# Training settings
USE_STREAMING = (
    False  # Set to True to stream from API (slow), False to use local data (fast)
)
MAX_IMAGES_PER_CLASS = 1000  # Max images per class when streaming
MODEL_FORMAT = "pickle"  # 'pickle' or 'keras'

# Data source priority
# Set to 'user' to prioritize user images, 'coco' for COCO dataset, 'auto' for automatic selection
DATA_SOURCE_PRIORITY = "auto"  # Options: 'user', 'coco', 'auto'
MIN_IMAGES_PER_CLASS = 20  # Minimum images needed to use user dataset

# Training set selection
# 'classic': Use COCO dataset for training, user photos for benchmark
# 'alternative': Use user photos for training, COCO for benchmark
# 'both': Train on both datasets combined
TRAINING_SET = "alternative"  # Options: 'classic', 'alternative', 'both'

# Create directories if they don't exist
for directory in [
    DATA_DIR,
    RAW_DATA_DIR,
    USER_ORGANIZED_DIR,
    COCO_DATA_DIR,
    ORGANIZED_DATA_DIR,
    MODEL_DIR,
]:
    os.makedirs(directory, exist_ok=True)
