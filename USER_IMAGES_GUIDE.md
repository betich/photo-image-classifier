# User Images Training Guide

This guide explains how to train models using your own images instead of the COCO dataset.

## Overview

The system now supports **automatic data source selection** that prioritizes user-provided images over the COCO dataset. This is especially beneficial for:

- **EXIF-aware classifiers**: `decision_tree_exif`, `regression_exif` (need real camera metadata)
- **Ensemble models**: Better performance with real-world portrait/landscape photos
- **Custom datasets**: Train on your specific use case

## Quick Start

### 1. Organize Your Images

Place your images in the `data/raw/` directory with this structure:

```
data/raw/
├── portrait/
│   ├── photo1.jpg
│   ├── photo2.jpg
│   └── ...
└── landscape/
    ├── photo1.jpg
    ├── photo2.jpg
    └── ...
```

**Minimum Requirements:**
- At least **20 images per class** (configurable via `MIN_IMAGES_PER_CLASS` in `config.py`)
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`

### 2. Prepare Your Dataset

Run the data preparation script to organize images into train/validation/test splits:

```bash
poetry run python src/data_preparation.py
```

This will:
- Split your images into 70% train, 15% validation, 15% test
- Resize all images to 150x150 pixels
- Copy organized images to `data/user_organized/`
- Preserve EXIF metadata (important for EXIF classifiers!)

### 3. Configure Data Source Priority

Edit `src/config.py` to set your preferred data source:

```python
# Options: 'user', 'coco', 'auto'
DATA_SOURCE_PRIORITY = "auto"  # Recommended
```

**Priority Modes:**

- **`"auto"`** (Recommended): 
  - Uses user images for EXIF classifiers (`decision_tree_exif`, `regression_exif`, `ensemble`, `meta_ensemble`)
  - Falls back to COCO for CNN and transfer learning if user images unavailable
  - Smart selection based on classifier type

- **`"user"`**: 
  - Always uses user images when available
  - Training will fail if user images don't meet minimum requirements

- **`"coco"`**: 
  - Always uses COCO dataset
  - Original behavior (backward compatible)

### 4. Train Your Model

Train any classifier - the system will automatically select the best data source:

```bash
# EXIF classifiers automatically use user images in "auto" mode
poetry run python src/train.py decision_tree_exif

# Regression with EXIF metadata
poetry run python src/train.py regression_exif

# Ensemble model
poetry run python src/train.py ensemble

# CNN (will use COCO by default, user images if specified)
poetry run python src/train.py cnn
```

You'll see a message indicating which data source is being used:

```
📁 Using data source: user_images
   Path: /path/to/data/user_organized
```

## Why Use User Images?

### 1. EXIF Metadata
COCO images **don't have EXIF data** (focal length, f-number), which means:
- `decision_tree_exif`: Gets -1 for focal_length and f_number (poor performance)
- `regression_exif`: Can't learn from camera settings (30% accuracy on COCO)

**With user images** (from real cameras):
- Full EXIF metadata preserved
- Classifiers can learn photography patterns (portrait: 50-200mm, f/1.4-f/4)
- Much better accuracy on real-world photos

### 2. Real-World Features
User photos have authentic characteristics:
- Natural lighting conditions
- Realistic compositions
- Camera-specific artifacts
- Actual portrait vs landscape framing decisions

### 3. Custom Use Cases
Train on your specific domain:
- Professional photography style
- Specific camera models
- Geographic locations
- Particular subjects

## Data Source Selection Logic

The system uses intelligent selection based on:

1. **Availability**: Does `data/user_organized/` exist with enough images?
2. **Classifier Type**: Does this classifier benefit from user images?
3. **Priority Setting**: User's preference in `config.py`

### Auto Mode Decision Tree

```
if DATA_SOURCE_PRIORITY == "auto":
    if user_images_available:
        if classifier in [decision_tree_exif, regression_exif, ensemble, meta_ensemble]:
            → Use user images (benefits from EXIF)
        elif coco_not_available:
            → Use user images (fallback)
        else:
            → Use COCO (deep learning models have enough data)
    else:
        → Use COCO (user images not ready)
```

## Tips & Best Practices

### Image Collection

✅ **DO:**
- Use real photos from cameras (not screenshots)
- Include variety: different lighting, subjects, angles
- Ensure EXIF metadata is preserved (don't edit with tools that strip it)
- Balance classes (similar number of portrait and landscape images)
- Use high-quality images (avoid blurry/corrupted files)

❌ **DON'T:**
- Use social media downloads (often strip EXIF)
- Mix portrait orientation photos in landscape class (or vice versa)
- Include heavily edited images
- Use images from different domains in the same dataset

### EXIF Preservation

**To preserve EXIF metadata:**
```bash
# Copy with EXIF
cp original.jpg data/raw/portrait/

# Transfer with rsync
rsync -av --preserve-times photos/ data/raw/

# DO NOT use tools that strip EXIF
# ❌ Some editing software removes metadata
```

**To check if images have EXIF:**
```bash
poetry run python -c "
from PIL import Image
img = Image.open('data/raw/portrait/photo1.jpg')
exif = img._getexif()
print('EXIF found!' if exif else 'No EXIF data')
"
```

### Training Recommendations

**For EXIF Classifiers** (`decision_tree_exif`, `regression_exif`):
- **MUST** use user images with EXIF metadata
- Minimum 50-100 images per class recommended
- Will perform poorly on COCO (no EXIF data)

**For Traditional ML** (`decision_tree`):
- User images work well (real-world features)
- Can also work with COCO (feature-based, not EXIF-dependent)

**For Deep Learning** (`cnn`, `transfer_learning`):
- COCO is fine (large dataset, data augmentation)
- User images work if you have 200+ per class
- Consider both: pretrain on COCO, fine-tune on user images

**For Ensemble Models** (`ensemble`, `meta_ensemble`):
- Prefer user images (combines CNN + Decision Tree/EXIF features)
- Will adapt to whatever data source is available

## Troubleshooting

### "Not enough user images"
```
Error: Need at least 20 images per class in data/raw/
```

**Solution:** 
- Add more images to `data/raw/portrait/` and `data/raw/landscape/`
- Or reduce `MIN_IMAGES_PER_CLASS` in `config.py` (not recommended)

### "No EXIF data found"
```
Warning: Image photo.jpg has no EXIF metadata
```

**Solution:**
- Use original camera photos (not edited/downloaded)
- Check EXIF: `exiftool photo.jpg`
- EXIF classifiers will fall back to -1 values (poor performance)

### "COCO dataset not found"
```
Error: COCO dataset not found!
```

**Solution:**
If you want to use COCO as fallback, prepare it:
```bash
poetry run python src/prepare_coco.py --num-images 500
```

Or set `DATA_SOURCE_PRIORITY = "user"` to use only user images.

### Model Performance Issues

**EXIF classifier showing 30% accuracy?**
- Check if images actually have EXIF metadata
- COCO dataset has no EXIF → regression_exif performs poorly
- Solution: Use real camera photos with EXIF

**Deep learning model not converging?**
- User dataset might be too small (need 200+ images)
- Consider using COCO dataset or transfer learning
- Try data augmentation (already enabled in training)

## Examples

### Example 1: Full User Images Workflow

```bash
# 1. Collect images
# Place 100 portrait images in data/raw/portrait/
# Place 100 landscape images in data/raw/landscape/

# 2. Organize dataset
poetry run python src/data_preparation.py

# 3. Set priority to user (optional, auto works too)
# Edit config.py: DATA_SOURCE_PRIORITY = "user"

# 4. Train EXIF classifier
poetry run python src/train.py decision_tree_exif

# 5. Train regression model
poetry run python src/train.py regression_exif

# 6. Train ensemble
poetry run python src/train.py ensemble

# 7. Benchmark all models
poetry run python src/benchmark.py
```

### Example 2: Hybrid Approach

```bash
# Use COCO for deep learning, user images for EXIF classifiers

# 1. Prepare COCO dataset
poetry run python src/prepare_coco.py --num-images 1000

# 2. Prepare user images
poetry run python src/data_preparation.py

# 3. Set to auto mode
# Edit config.py: DATA_SOURCE_PRIORITY = "auto"

# 4. Train CNN on COCO (large dataset)
poetry run python src/train.py cnn

# 5. Train EXIF on user images (metadata needed)
poetry run python src/train.py decision_tree_exif

# 6. Compare both
poetry run python src/compare_models.py
```

### Example 3: COCO Only (Original Behavior)

```bash
# Stay with COCO dataset only

# 1. Set priority to COCO
# Edit config.py: DATA_SOURCE_PRIORITY = "coco"

# 2. Prepare COCO
poetry run python src/prepare_coco.py

# 3. Train any model
poetry run python src/train.py cnn

# Note: EXIF classifiers will have poor performance (no metadata)
```

## Configuration Reference

In `src/config.py`:

```python
# Directory settings
RAW_DATA_DIR = "data/raw"              # Your images here
USER_ORGANIZED_DIR = "data/user_organized"  # Organized splits
ORGANIZED_DATA_DIR = "data/organized"   # COCO organized data

# Data source settings
DATA_SOURCE_PRIORITY = "auto"  # "user", "coco", or "auto"
MIN_IMAGES_PER_CLASS = 20      # Minimum images needed per class

# Training settings
TRAIN_RATIO = 0.7   # 70% for training
VAL_RATIO = 0.15    # 15% for validation
TEST_RATIO = 0.15   # 15% for testing
```

## Summary

| Classifier | Best Data Source | Why |
|-----------|-----------------|-----|
| `cnn` | COCO (auto) | Large dataset, deep learning |
| `decision_tree` | Either | Feature-based, no EXIF needed |
| `decision_tree_exif` | **User Images** | **Requires EXIF metadata** |
| `regression_exif` | **User Images** | **Requires EXIF metadata** |
| `ensemble` | User Images | Combines features + EXIF |
| `meta_ensemble` | User Images | Learns from real data |
| `transfer_learning` | Either | Pretrained, adapts to both |

**Recommendation:** Use `DATA_SOURCE_PRIORITY = "auto"` and prepare both datasets for maximum flexibility!

## Need Help?

- Check the main [README.md](README.md) for general setup
- See [ALL_MODELS_SUMMARY.md](ALL_MODELS_SUMMARY.md) for model details
- See [EXIF_CLASSIFIER.md](EXIF_CLASSIFIER.md) for EXIF-specific info
