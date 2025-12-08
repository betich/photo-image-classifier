# Image Classification Implementation Summary

## Overview
This project implements **multiple machine learning techniques** for image classification (portrait vs landscape) to achieve full scores in the ML/DL course. The dataset uses **COCO images with human/person** for the portrait class and **landscape scenes** for the landscape class.

---

## Implemented Techniques

### 1. **CNN (Convolutional Neural Network)** ✅
- **File**: `src/classifiers/cnn_classifier.py`
- **Type**: Deep Learning
- **Architecture**:
  - 3 convolutional blocks (32, 64, 128 filters)
  - MaxPooling layers
  - Dropout (0.5) for regularization
  - Dense layers with softmax output
- **Training**: From scratch with data augmentation
- **Usage**: `poetry run python src/train.py --classifier cnn`

### 2. **Decision Tree** ✅
- **File**: `src/classifiers/decision_tree_classifier.py`
- **Type**: Traditional Machine Learning  
- **Features Extracted** (42 features total):
  - Color histograms (18 features: 6 bins × 3 channels)
  - Color moments (9 features: mean, std, skewness per channel)
  - Edge detection (4 features: Sobel magnitude statistics)
  - Texture features (4 features: gradient statistics)
  - Shape features (5 features: aspect ratio, intensity distribution)
  - Contrast and brightness (2 features)
- **Training**: sklearn DecisionTreeClassifier with hand-crafted features
- **Usage**: `poetry run python src/train.py --classifier decision_tree`

### 2b. **Decision Tree with EXIF Metadata** ✅ ⭐ NEW
- **File**: `src/classifiers/decision_tree_exif_classifier.py`
- **Type**: Traditional ML + Camera Metadata
- **Features Extracted** (44 features total):
  - **EXIF metadata** (2 features):
    - `focal_length`: Lens focal length in mm (portrait: 50-200mm, landscape: 14-35mm)
    - `f_number`: Aperture f-stop (portrait: f/1.4-f/4, landscape: f/8-f/22)
  - **Image features** (42 features): Same as standard Decision Tree
- **Key Insight**: Uses photography principles - portraits typically use low f-stop + longer focal length
- **Advantage**: Leverages photographer's intent via camera settings
- **Fallback**: Works without EXIF (uses -1 for missing data)
- **Training**: sklearn DecisionTreeClassifier with EXIF + image features
- **Usage**: `poetry run python src/train.py --classifier decision_tree_exif`
- **Documentation**: See `EXIF_CLASSIFIER.md` for details

### 3. **Ensemble Model** (CNN + Decision Tree) ✅
- **File**: `src/classifiers/ensemble_classifier.py`
- **Type**: Hybrid Approach
- **Method**: Combines CNN and Decision Tree predictions
- **Strategies**:
  - **Weighted Average**: Combines probability distributions (default: 70% CNN, 30% DT)
  - **Voting**: Majority vote with confidence weighting
- **Training**: Trains both models sequentially
- **Usage**: `poetry run python src/train.py --classifier ensemble`

### 4. **Transfer Learning with Fine-Tuning** ✅
- **File**: `src/classifiers/transfer_learning_classifier.py`
- **Type**: Deep Learning with Pre-trained Models
- **Available Models**:
  - ResNet50 (default)
  - VGG16
  - MobileNetV2
  - EfficientNetB0
- **Training Strategy**:
  - **Phase 1**: Train only top layers with frozen base model
  - **Phase 2**: Fine-tune entire network with lower learning rate
- **Usage**: 
  - `poetry run python src/train.py --classifier resnet50`
  - `poetry run python src/train.py --classifier vgg16`
  - `poetry run python src/train.py --classifier mobilenetv2`
  - `poetry run python src/train.py --classifier efficientnetb0`

### 5. **YOLO Face Detection** (Baseline - doesn't count for score)
- **File**: `src/classifiers/yolo_face_classifier.py`
- **Type**: Pre-trained Face Detection
- **Method**: Uses YOLO to detect faces
- **Logic**: Portrait if faces detected, landscape otherwise
- **Usage**: `poetry run python src/train.py --classifier yolo`

---

## Dataset: COCO with Human Images

### Portrait Class
- **Source**: COCO images with `person` category (category_id = 1)
- **Description**: Images containing human/people
- **Configuration**: `COCO_PERSON_CATEGORY_ID = 1` in `src/config.py`

### Landscape Class
- **Source**: COCO images without people
- **Description**: Scenic images without human subjects

### Data Preparation
```bash
# Download and organize COCO dataset (1000 images per class)
poetry run python src/prepare_coco.py

# Smaller subset for testing (500 images per class)
poetry run python src/prepare_coco.py --num-images 500
```

---

## Training & Evaluation

### Individual Model Training

```bash
# CNN
poetry run python src/train.py --classifier cnn

# Decision Tree
poetry run python src/train.py --classifier decision_tree

# Ensemble (CNN + Decision Tree)
poetry run python src/train.py --classifier ensemble

# Transfer Learning with ResNet50
poetry run python src/train.py --classifier resnet50

# Transfer Learning with VGG16
poetry run python src/train.py --classifier vgg16
```

### Compare All Models

```bash
# Run comparison of all models
poetry run python src/compare_models.py --epochs 10

# Exclude specific models
poetry run python src/compare_models.py --epochs 10 --no-yolo --no-transfer
```

### Making Predictions

```bash
# Using CNN
poetry run python src/predict.py --image path/to/image.jpg --classifier cnn

# Using Decision Tree
poetry run python src/predict.py --image path/to/image.jpg --classifier decision_tree

# Using Ensemble
poetry run python src/predict.py --image path/to/image.jpg --classifier ensemble

# Using Transfer Learning
poetry run python src/predict.py --image path/to/image.jpg --classifier resnet50
```

---

## Key Features

### 1. **Modular Architecture**
- Base class interface (`BaseClassifier`)
- Easy to add new classifiers
- Consistent API across all models

### 2. **Comprehensive Logging**
- Training logs with timestamps
- Confusion matrices
- Classification reports
- Model performance metrics

### 3. **Multiple Evaluation Metrics**
- Test set accuracy
- Confusion matrix
- Per-class precision, recall, F1-score
- Raw data benchmarking

### 4. **Model Comparison**
- Side-by-side comparison of all models
- Ranked by accuracy
- Detailed performance metrics
- Automatic model saving

---

## Course Requirements Met

### ✅ Two Techniques Required
1. **CNN** - Deep learning approach
2. **Decision Tree** - Traditional ML with feature extraction

### ✅ Additional Techniques Implemented
3. **Ensemble** - Hybrid combining #1 and #2
4. **Transfer Learning** - Fine-tuning pre-trained models

### ✅ Fine-Tuning
- Transfer learning models support fine-tuning
- Two-phase training: frozen base → fine-tune all layers
- Configurable fine-tuning parameters

### ✅ Comparison
- Script to train and compare all models
- Performance ranking
- Statistical analysis

---

##  Project Structure

```
image-classify/
├── src/
│   ├── classifiers/
│   │   ├── base.py                           # BaseClassifier interface
│   │   ├── cnn_classifier.py                 # CNN implementation
│   │   ├── decision_tree_classifier.py       # Decision Tree with features
│   │   ├── ensemble_classifier.py            # CNN + DT ensemble
│   │   ├── transfer_learning_classifier.py   # Transfer learning
│   │   └── yolo_face_classifier.py           # YOLO baseline
│   ├── config.py                             # Configuration
│   ├── train.py                              # Training script
│   ├── predict.py                            # Prediction script
│   ├── compare_models.py                     # Model comparison script
│   ├── prepare_coco.py                       # COCO dataset preparation
│   └── data_preparation.py                   # Data organization
├── models/                                   # Saved models
│   └── logs/                                 # Training logs
├── data/
│   ├── coco/                                 # COCO dataset
│   ├── organized/                            # Train/val/test splits
│   └── raw/                                  # User photos (optional)
└── IMPLEMENTATION_SUMMARY.md                 # This file
```

---

## Results Location

After training, results are saved in:
- **Models**: `models/`
  - `cnn_classifier_latest.keras`
  - `decision_tree_latest.pkl`
  - `ensemble_latest_meta.pkl` (+ component models)
  - `resnet50_classifier_latest.keras`
  
- **Logs**: `models/logs/`
  - `training_log_YYYYMMDD_HHMMSS.txt`
  - `results_YYYYMMDD_HHMMSS.json`
  - `comparison_YYYYMMDD_HHMMSS.json`

---

## Technical Highlights

### Decision Tree Feature Engineering
- **42 hand-crafted features** extracted from each image
- Color analysis, edge detection, texture, and shape features
- Features normalized using StandardScaler
- Interpretable feature importance scores

### Ensemble Strategy
- Weighted probability averaging (configurable weights)
- Complementary strengths: CNN learns patterns, DT uses explicit features
- Handles disagreements through confidence-weighted voting

### Transfer Learning
- Leverages ImageNet pre-trained models
- Two-phase training for optimal results
- Fine-tuning prevents catastrophic forgetting
- Multiple architecture options (ResNet, VGG, MobileNet, EfficientNet)

### COCO Dataset Integration
- Automatic download and organization
- Person category for human images
- Balanced classes (equal samples)
- Efficient streaming option available

---

## Next Steps

1. **Training**: Run `poetry run python src/prepare_coco.py` to get data
2. **Individual Models**: Train each model separately
3. **Comparison**: Run `poetry run python src/compare_models.py` to compare all
4. **Prediction**: Test on new images with your best model

---

## Course Compliance

| Requirement | Implementation | Status |
|------------|----------------|--------|
| 2 Techniques | CNN + Decision Tree | ✅ |
| Fine-tuning | Transfer Learning models | ✅ |
| Comparison | `compare_models.py` | ✅ |
| Human Images | COCO person category | ✅ |
| Model Evaluation | Comprehensive metrics | ✅ |

---

**Total Techniques Implemented**: 5 main techniques
- CNN (deep learning)
- Decision Tree (traditional ML)
- Decision Tree + EXIF (ML with camera metadata) ⭐
- Ensemble (hybrid)
- Transfer Learning (fine-tuning)

**YOLO**: Included as baseline but doesn't count toward score requirement.

---

## 🎯 Special Feature: EXIF Metadata Classification

The **Decision Tree with EXIF** classifier is unique because it uses **real camera settings**:

- **Focal Length**: Portrait lenses (50-200mm) vs Wide lenses (14-35mm)
- **F-Number**: Shallow DoF (f/1.4-f/4) vs Deep DoF (f/8-f/22)

This leverages **photography principles** - photographers intentionally choose these settings based on their subject!

**Example**:
- Photo with 85mm f/1.8 → Likely portrait (classic portrait settings)
- Photo with 24mm f/11 → Likely landscape (wide angle + deep focus)

See `EXIF_CLASSIFIER.md` for complete details.
