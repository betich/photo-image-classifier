# CNN Fine-Tuning Variants Guide

This guide explains the four new CNN-based classifiers that use different fine-tuning strategies and hybrid approaches.

## Overview

We've added **4 new CNN-based techniques** to complement the original CNN:

1. **CNN Fine-tuned 1** (`cnn_ft1`): Gradual Unfreezing Strategy
2. **CNN Fine-tuned 2** (`cnn_ft2`): Differential Learning Rates with Callbacks
3. **CNN Fine-tuned 3** (`cnn_ft3`): Two-Stage Training with Enhanced Architecture
4. **CNN + Regression** (`cnn_regression`): Deep Features + Ridge Regression Hybrid

All variants train on the same data but use different training strategies to potentially achieve better performance.

---

## 1. CNN Fine-tuned 1: Gradual Unfreezing

**Classifier Type:** `cnn_ft1` or `cnn_finetuned1`

### Strategy

Progressive layer unfreezing - trains model in 3 stages:

1. **Stage 1** (33% of epochs): Train only dense layers, freeze all conv layers
2. **Stage 2** (33% of epochs): Unfreeze conv3 block, fine-tune with reduced LR
3. **Stage 3** (34% of epochs): Unfreeze all layers, fine-tune with very low LR

### Architecture

```
Input (150x150x3)
  ↓
Conv2D(32) + BatchNorm + MaxPool [Frozen → Frozen → Trainable]
  ↓
Conv2D(64) + BatchNorm + MaxPool [Frozen → Frozen → Trainable]
  ↓
Conv2D(128) + BatchNorm + MaxPool [Frozen → Trainable → Trainable]
  ↓
Flatten
  ↓
Dense(256) + Dropout(0.5) [Always Trainable]
  ↓
Dense(128) + Dropout(0.3) [Always Trainable]
  ↓
Dense(2, softmax) [Always Trainable]
```

### Learning Rate Schedule

- **Stage 1**: LR = 0.001 (train top)
- **Stage 2**: LR = 0.0005 (fine-tune upper conv)
- **Stage 3**: LR = 0.0001 (fine-tune all)

### When to Use

- Good for preventing overfitting on small datasets
- Allows lower layers to retain general features
- Best when you have 100-500 images per class

### Training

```bash
poetry run python src/train.py cnn_ft1
```

---

## 2. CNN Fine-tuned 2: Differential Learning Rates

**Classifier Type:** `cnn_ft2` or `cnn_finetuned2`

### Strategy

Single-stage training with adaptive learning rate callbacks that automatically adjust LR based on validation performance.

### Architecture

Deeper network with 4 convolutional blocks:

```
Input (150x150x3)
  ↓
Conv2D(32) + BatchNorm + MaxPool
  ↓
Conv2D(64) + BatchNorm + MaxPool
  ↓
Conv2D(128) + BatchNorm + MaxPool
  ↓
Conv2D(256) + BatchNorm + MaxPool
  ↓
Flatten
  ↓
Dense(512) + Dropout(0.5)
  ↓
Dense(256) + Dropout(0.3)
  ↓
Dense(2, softmax)
```

### Callbacks

- **ReduceLROnPlateau**: Reduces LR by 50% if val_loss plateaus for 3 epochs
- **EarlyStopping**: Stops training if val_loss doesn't improve for 5 epochs

### When to Use

- When you want automatic LR adjustment
- Good for datasets of varying sizes
- Best for hands-off training

### Training

```bash
poetry run python src/train.py cnn_ft2
```

---

## 3. CNN Fine-tuned 3: Two-Stage Enhanced Architecture

**Classifier Type:** `cnn_ft3` or `cnn_finetuned3`

### Strategy

Two-stage training with warmup and fine-tuning phases:

1. **Stage 1** (60% of epochs): Warmup with LR=0.001
2. **Stage 2** (40% of epochs): Fine-tune with LR=0.0001

### Architecture

Enhanced architecture with double convolutions per block:

```
Input (150x150x3)
  ↓
Conv2D(64) + BatchNorm + Conv2D(64) + BatchNorm + MaxPool + Dropout(0.25)
  ↓
Conv2D(128) + BatchNorm + Conv2D(128) + BatchNorm + MaxPool + Dropout(0.25)
  ↓
Conv2D(256) + BatchNorm + MaxPool + Dropout(0.25)
  ↓
Flatten
  ↓
Dense(512) + BatchNorm + Dropout(0.5)
  ↓
Dense(256) + BatchNorm + Dropout(0.5)
  ↓
Dense(2, softmax)
```

### Features

- **Padding='same'**: Preserves spatial dimensions
- **Double convolutions**: More feature extraction capacity
- **Batch normalization**: Faster convergence, better generalization
- **Dropout at multiple levels**: Reduces overfitting

### When to Use

- When you have sufficient data (500+ images per class)
- For complex feature learning
- Best for achieving highest accuracy

### Training

```bash
poetry run python src/train.py cnn_ft3
```

---

## 4. CNN + Regression Hybrid

**Classifier Type:** `cnn_regression` or `cnn_reg`

### Strategy

Two-stage hybrid approach combining deep learning and traditional ML:

1. **Stage 1**: Train full CNN with softmax classifier
2. **Stage 2**: Extract 256-dimensional deep features, train Ridge Regression

### Architecture

```
Input (150x150x3)
  ↓
Conv2D(32) + BatchNorm + MaxPool
  ↓
Conv2D(64) + BatchNorm + MaxPool
  ↓
Conv2D(128) + BatchNorm + MaxPool
  ↓
Conv2D(256) + BatchNorm + MaxPool
  ↓
Flatten
  ↓
Dense(512) + Dropout(0.5)
  ↓
Dense(256, name='feature_layer') ← Feature Extraction Point
  ↓
[Training] Dense(2, softmax)
  ↓
[Inference] Ridge Regression (α=1.0)
```

### How It Works

1. Train CNN end-to-end with softmax
2. Remove softmax layer
3. Extract 256D features from 'feature_layer'
4. Scale features with StandardScaler
5. Train Ridge Regression on scaled features
6. Prediction: CNN features → Scale → Ridge → Class

### Advantages

- **Regularization**: Ridge regression adds L2 regularization
- **Interpretability**: Linear decision boundary in feature space
- **Robustness**: Less sensitive to outliers than softmax
- **Hybrid benefits**: Deep features + traditional ML

### When to Use

- When you want regularization beyond dropout
- For better generalization on small validation sets
- When you need interpretable feature importance
- Good for imbalanced datasets

### Training

```bash
poetry run python src/train.py cnn_regression
```

---

## Comparison Table

| Model | Stages | Total Params | Training Time | Best For | Complexity |
|-------|--------|--------------|---------------|----------|------------|
| **CNN** (original) | 1 | ~500K | 1x | Baseline | Low |
| **CNN FT1** | 3 | ~600K | 1.2x | Small datasets | Medium |
| **CNN FT2** | 1 + callbacks | ~1.2M | 1.3x | Automatic tuning | Medium |
| **CNN FT3** | 2 | ~2.5M | 1.5x | Maximum accuracy | High |
| **CNN Regression** | 2 | ~1M + Ridge | 1.4x | Regularization | Medium |

---

## Training All Variants

### Individual Training

```bash
# Train each variant separately
poetry run python src/train.py cnn_ft1
poetry run python src/train.py cnn_ft2
poetry run python src/train.py cnn_ft3
poetry run python src/train.py cnn_regression
```

### Batch Training Script

Create a script to train all variants:

```bash
#!/bin/bash
echo "Training all CNN variants..."

for model in cnn_ft1 cnn_ft2 cnn_ft3 cnn_regression; do
    echo "Training $model..."
    poetry run python src/train.py $model
    echo "Completed $model"
    echo "---"
done

echo "All variants trained!"
```

---

## Benchmarking

### Single Model

```bash
poetry run python src/benchmark.py --classifiers cnn_ft1
```

### All CNN Variants

```bash
poetry run python src/benchmark.py --classifiers cnn cnn_ft1 cnn_ft2 cnn_ft3 cnn_regression
```

### All Models (Default)

```bash
poetry run python src/benchmark.py
# Includes: cnn, cnn_ft1, cnn_ft2, cnn_ft3, cnn_regression, 
#           decision_tree, decision_tree_exif, regression_exif, ensemble, yolo
```

---

## Prediction

### Using Fine-tuned Models

```bash
# Predict with CNN FT1
poetry run python src/predict.py path/to/image.jpg cnn_ft1

# Predict with CNN Regression
poetry run python src/predict.py path/to/image.jpg cnn_regression
```

### Batch Prediction

```python
from classifiers.cnn_finetuned_classifier import CNNFineTuned1
from config import INPUT_SHAPE, NUM_CLASSES, CLASS_NAMES
import numpy as np
from PIL import Image

# Load model
config = {
    'input_shape': INPUT_SHAPE,
    'num_classes': NUM_CLASSES,
    'class_names': CLASS_NAMES
}

classifier = CNNFineTuned1(config)
classifier.load('models/cnn_ft1_classifier_latest.pkl')

# Predict
image = Image.open('photo.jpg').resize((150, 150))
img_array = np.array(image, dtype=np.float32) / 255.0

predicted_class, confidence = classifier.predict(img_array)
print(f"Prediction: {predicted_class} ({confidence:.2%})")
```

---

## Performance Tips

### For CNN FT1 (Gradual Unfreezing)

✅ **Good:**
- Small datasets (100-500 images)
- When base features are already good
- Preventing catastrophic forgetting

❌ **Avoid:**
- Very small datasets (<50 images per class)
- When you need fast training
- Random initialization won't work well

### For CNN FT2 (Differential LR)

✅ **Good:**
- When you want automatic LR adjustment
- Medium to large datasets
- When you can't babysit training

❌ **Avoid:**
- When you need deterministic behavior
- Very small datasets (callbacks might overtrain)

### For CNN FT3 (Enhanced Architecture)

✅ **Good:**
- Large datasets (500+ images per class)
- When accuracy is critical
- When you have GPU resources

❌ **Avoid:**
- Small datasets (will overfit)
- CPU-only training (very slow)
- When you need fast inference

### For CNN Regression

✅ **Good:**
- When you want extra regularization
- Imbalanced datasets
- When features matter more than end-to-end learning

❌ **Avoid:**
- When you need pure deep learning
- Very large datasets (sklearn Ridge might be slow)

---

## Hyperparameter Tuning

### CNN FT1

Edit `cnn_finetuned_classifier.py`:

```python
# Stage 1: Train dense layers
self.model.compile(
    optimizer=Adam(learning_rate=0.001),  # Try 0.0005 or 0.002
    ...
)

# Stage 2: Fine-tune conv3
self.model.compile(
    optimizer=Adam(learning_rate=0.0005),  # Try 0.0001 or 0.001
    ...
)

# Stage 3: Fine-tune all
self.model.compile(
    optimizer=Adam(learning_rate=0.0001),  # Try 0.00005 or 0.0002
    ...
)
```

### CNN FT2

Adjust callbacks:

```python
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,      # Try 0.3 (more aggressive) or 0.7 (less aggressive)
    patience=3,      # Try 2 (faster) or 5 (more patient)
    min_lr=1e-7,     # Minimum learning rate
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,      # Try 3 (faster) or 10 (more patient)
    restore_best_weights=True,
    verbose=1
)
```

### CNN FT3

Adjust dropout rates:

```python
Dropout(0.25),  # After conv blocks - try 0.2 or 0.3
Dropout(0.5),   # After dense layers - try 0.4 or 0.6
```

### CNN Regression

Adjust Ridge alpha:

```python
self.regression_model = Ridge(
    alpha=1.0,       # Try 0.1 (less reg) or 10.0 (more reg)
    random_state=42
)
```

---

## Troubleshooting

### CNN FT1: "Training too slow"

**Problem:** Three stages take too long

**Solution:**
- Reduce total epochs: `poetry run python src/train.py cnn_ft1 --epochs 15`
- Use smaller batches: Edit `config.py` → `BATCH_SIZE = 16`

### CNN FT2: "Val loss not improving"

**Problem:** EarlyStopping triggers too early

**Solution:**
- Increase patience in `cnn_finetuned_classifier.py`:
  ```python
  early_stop = EarlyStopping(patience=10)  # Was 5
  ```

### CNN FT3: "Out of memory"

**Problem:** Model too large for GPU/CPU

**Solution:**
- Reduce batch size: `BATCH_SIZE = 8` in config.py
- Reduce model size: Comment out one conv block
- Use CNN FT1 or FT2 instead

### CNN Regression: "Ridge training slow"

**Problem:** Extracting features for large dataset is slow

**Solution:**
- Extract features in smaller batches
- Use less training data for Ridge (already done in code)
- Consider using SGDRegressor instead of Ridge

### General: "Model not converging"

**Problem:** Loss not decreasing

**Solution:**
1. Check data quality (are images labeled correctly?)
2. Increase learning rate: Try 0.002 or 0.005
3. Reduce regularization (lower dropout, lower Ridge alpha)
4. Ensure data preprocessing is correct (normalization to 0-1)

---

## Expected Performance

Based on typical portrait/landscape classification:

| Model | Train Acc | Val Acc | Test Acc | Notes |
|-------|-----------|---------|----------|-------|
| **CNN** | 85-90% | 80-85% | 78-83% | Baseline |
| **CNN FT1** | 88-93% | 82-87% | 80-85% | +2-3% over baseline |
| **CNN FT2** | 90-95% | 84-89% | 82-87% | +4-5% over baseline |
| **CNN FT3** | 92-97% | 86-91% | 84-89% | +6-7% over baseline |
| **CNN Reg** | 87-92% | 83-88% | 81-86% | +3-4% over baseline |

*Results vary based on dataset size and quality*

---

## Integration with Other Models

### Use CNN Features in Ensemble

Fine-tuned CNNs can be used in ensemble models:

```python
from classifiers.ensemble_classifier import EnsembleClassifier
from classifiers.cnn_finetuned_classifier import CNNFineTuned3
from classifiers.decision_tree_classifier import DecisionTreeImageClassifier

# Ensemble with best CNN variant
config = {...}
config['cnn_classifier'] = CNNFineTuned3  # Use FT3 instead of regular CNN

ensemble = EnsembleClassifier(config)
```

### Feature Extraction for Other Models

Use CNN Regression's feature extractor:

```python
from classifiers.cnn_finetuned_classifier import CNNRegressionHybrid

# Train CNN Regression
cnn_reg = CNNRegressionHybrid(config)
cnn_reg.build()
cnn_reg.train(train_gen, val_gen, epochs=20)

# Extract features for other models
features = cnn_reg.feature_extractor.predict(images)

# Use features with any sklearn model
from sklearn.svm import SVC
svm = SVC()
svm.fit(features, labels)
```

---

## Summary

### Quick Reference

```bash
# Train all CNN variants
poetry run python src/train.py cnn_ft1      # Gradual unfreezing
poetry run python src/train.py cnn_ft2      # Adaptive LR
poetry run python src/train.py cnn_ft3      # Enhanced architecture
poetry run python src/train.py cnn_regression  # CNN + Ridge

# Benchmark all
poetry run python src/benchmark.py

# Predict
poetry run python src/predict.py image.jpg cnn_ft3
```

### Recommendation

- **Small dataset (<200 images)**: Use `cnn_ft1`
- **Medium dataset (200-500 images)**: Use `cnn_ft2` or `cnn_regression`
- **Large dataset (>500 images)**: Use `cnn_ft3`
- **Want regularization**: Use `cnn_regression`
- **Want simplicity**: Use original `cnn`

### Best Practices

1. **Always train baseline CNN first** for comparison
2. **Use data augmentation** (already enabled in train.py)
3. **Monitor validation loss** to detect overfitting
4. **Try multiple variants** and compare on test set
5. **Use ensemble methods** to combine predictions

---

## Further Reading

- Original CNN: `src/classifiers/cnn_classifier.py`
- Fine-tuned variants: `src/classifiers/cnn_finetuned_classifier.py`
- Training script: `src/train.py`
- All models summary: `ALL_MODELS_SUMMARY.md`
