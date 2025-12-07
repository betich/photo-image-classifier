# Updated Training Process: COCO Dataset + User Photo Benchmarking

## Changes Made

### 1. ✅ Training Data Source: COCO Dataset

**Previous:** Used user-provided photos for training  
**Current:** Uses COCO dataset for training

**Benefits:**

- **Larger dataset**: Thousands of diverse images
- **Better generalization**: Wide variety of scenes and contexts
- **Standard benchmark**: Comparable with other models
- **No data collection needed**: Pre-labeled public dataset

### 2. ✅ User Photos: Benchmark Only

**Previous:** User photos were split into train/val/test  
**Current:** User photos are used ONLY for benchmarking

**Benefits:**

- **Independent evaluation**: True test of generalization
- **Domain adaptation insights**: See how model performs on your specific data
- **Real-world validation**: Your photos represent your actual use case
- **Unbiased assessment**: No data leakage from training

## New Workflow

### Step 1: Prepare COCO Dataset

```bash
# Download and prepare COCO dataset
poetry run python src/prepare_coco.py

# Or use a smaller subset for faster setup
poetry run python src/prepare_coco.py --num-images 500
```

**What this does:**

1. Downloads COCO dataset (~19GB for full, or subset)
2. Identifies portrait images (with people) vs landscape (without people)
3. Organizes into train/validation/test splits
4. Resizes all images to 150x150

### Step 2: Add Your Photos (Optional)

```bash
# Place your photos for benchmarking
data/raw/portrait/    # Your person photos
data/raw/landscape/   # Your landscape photos
```

**Purpose:** Your photos will be used to evaluate how well the COCO-trained model works on your specific images.

### Step 3: Train Model

```bash
poetry run python src/train.py
```

**Training process:**

1. Trains on COCO dataset
2. Validates on COCO validation set
3. Tests on COCO test set
4. **Benchmarks on your user photos** (if provided)

## Directory Structure

```
data/
├── raw/                    # Your photos (benchmark only)
│   ├── portrait/          # Your person photos
│   └── landscape/         # Your landscape photos
├── coco/                  # COCO dataset (for training)
│   ├── annotations/
│   ├── train2017/
│   └── val2017/
└── organized/             # Organized COCO data
    ├── train/
    │   ├── portrait/
    │   └── landscape/
    ├── validation/
    │   ├── portrait/
    │   └── landscape/
    └── test/
        ├── portrait/
        └── landscape/
```

## Training Output

The training log now shows TWO evaluations:

### 1. COCO Test Set (Standard ML Evaluation)

```
COCO Test Set Accuracy: 96.5%
Confusion Matrix:
              portrait   landscape
     portrait       485          15
    landscape        12         488
```

### 2. User Photos Benchmark (Your Data)

```
USER PHOTOS BENCHMARK
Note: These photos were NOT used in training

PORTRAIT Class:
  Total images: 45
  Correct: 42
  Accuracy: 93.33%

LANDSCAPE Class:
  Total images: 35
  Correct: 33
  Accuracy: 94.29%

Overall Benchmark Accuracy: 93.75%
```

### 3. Comparison

```
COMPARISON SUMMARY
Training Data: COCO Dataset
Benchmark Data: User Photos (NOT used in training)

COCO Test Set Accuracy: 96.50%
User Photos Benchmark Accuracy: 93.75%

Generalization Gap: 2.75%

Note: User photos are independent benchmark data.
      Lower accuracy here indicates domain shift from COCO to your specific photos.
```

## Benefits of This Approach

### For Model Quality

✓ **Better generalization**: Trained on diverse COCO images  
✓ **More robust**: Handles various lighting, angles, contexts  
✓ **Larger training set**: More data = better performance  
✓ **Standard baseline**: Can compare with other COCO-trained models

### For Evaluation

✓ **True generalization test**: User photos never seen during training  
✓ **Domain shift detection**: Identifies if your photos differ from COCO  
✓ **Real-world performance**: Shows actual expected performance  
✓ **Unbiased metrics**: No train/test leakage

### For Development

✓ **Reproducible**: COCO is a standard dataset  
✓ **Scalable**: Easy to increase/decrease dataset size  
✓ **Fast iteration**: No need to collect/label your own training data  
✓ **Clear separation**: Training data vs benchmark data

## Understanding the Results

### Scenario 1: Similar Accuracies

```
COCO Test: 96.5%
User Photos: 95.8%
Gap: 0.7%
```

**Interpretation:** ✅ Model generalizes well to your photos

### Scenario 2: Lower User Photo Accuracy

```
COCO Test: 96.5%
User Photos: 88.2%
Gap: 8.3%
```

**Interpretation:** ⚠️ Domain shift - your photos differ from COCO
**Solutions:**

- Fine-tune model on a small set of your photos
- Add data augmentation
- Collect more diverse user photos

### Scenario 3: Higher User Photo Accuracy

```
COCO Test: 96.5%
User Photos: 98.1%
Gap: 1.6%
```

**Interpretation:** ✅ Your photos may be easier or better quality

## Quick Start Commands

```bash
# 1. Prepare COCO dataset (one-time setup)
poetry run python src/prepare_coco.py --num-images 1000

# 2. (Optional) Add your photos to data/raw/

# 3. Train model
poetry run python src/train.py

# 4. Use model for predictions
poetry run python src/predict.py --image test.jpg
```

## Configuration Options

Edit `src/config.py`:

```python
# COCO dataset settings
COCO_PERSON_CATEGORY_ID = 1  # COCO person category

# Use fewer images for faster training
# Modify in prepare_coco.py: --num-images 500
```

## Files Updated

1. **`src/config.py`** - Added COCO paths and settings
2. **`src/prepare_coco.py`** - New script to download/prepare COCO
3. **`src/train.py`** - Updated to use COCO for training, user photos for benchmark
4. **Training logs** - Now clearly distinguish COCO vs user photo results

## Migration from Old Approach

If you were using the old approach (training on user photos):

**Old workflow:**

```bash
poetry run python src/data_preparation.py  # Split user photos
poetry run python src/train.py             # Train on user photos
```

**New workflow:**

```bash
poetry run python src/prepare_coco.py      # Prepare COCO dataset
# Keep user photos in data/raw/ for benchmarking
poetry run python src/train.py             # Train on COCO, benchmark on user photos
```

**Your existing user photos:** Keep them in `data/raw/` - they're now used as a benchmark dataset instead of training data.

## FAQ

**Q: Do I need my own photos?**  
A: No! You can train using COCO only. User photos are optional for benchmarking.

**Q: How long does COCO download take?**  
A: Full dataset ~19GB takes 30-60 minutes. Use `--num-images 500` for smaller subset.

**Q: Can I still use only my photos?**  
A: Yes, use the old `data_preparation.py` script and organize your photos into `data/organized/`.

**Q: What if user photo accuracy is much lower?**  
A: This indicates domain shift. Consider fine-tuning on a small set of your photos or collecting more diverse examples.

**Q: How many COCO images should I use?**  
A: Start with 500-1000 per class for experimentation, use 5000+ for production models.

## Next Steps

1. **Run COCO preparation**: `poetry run python src/prepare_coco.py`
2. **Train model**: `poetry run python src/train.py`
3. **Check logs**: Review `models/logs/` for detailed results
4. **Analyze generalization**: Compare COCO vs user photo performance
5. **Fine-tune if needed**: If user photo accuracy is low, consider domain adaptation

This approach gives you both the power of large-scale training data (COCO) and honest evaluation on your specific use case (user photos)! 🎯
