# Image Classification: Portrait vs Landscape

A minimal, modular Python project for classifying images as either portrait (person) or landscape.

## Quick Start

### Option 1: Train with COCO Dataset (Recommended)

1. **Install dependencies:**

   ```bash
   poetry install
   ```

2. **Prepare COCO dataset:**

   ```bash
   # Full dataset (~19GB, 1000 images per class)
   poetry run python src/prepare_coco.py

   # Or smaller subset for testing (500 images per class)
   poetry run python src/prepare_coco.py --num-images 500
   ```

3. **(Optional) Add your photos for benchmarking:**

   ```bash
   mkdir -p data/raw/portrait data/raw/landscape
   # Place your images in the respective folders
   # These will be used to benchmark the model, not for training
   ```

4. **Train the model:**

   ```bash
   poetry run python src/train.py
   ```

5. **Make predictions:**
   ```bash
   poetry run python src/predict.py --image path/to/image.jpg
   ```

### Option 2: Train with Your Own Photos Only

1. **Install dependencies:**

   ```bash
   poetry install
   ```

2. **Prepare your data:**

   ```bash
   mkdir -p data/raw/portrait data/raw/landscape
   # Place your images in the respective folders
   poetry run python src/data_preparation.py
   ```

3. **Train and evaluate:**
   ```bash
   poetry run python src/train.py
   ```

## Project Structure

```
image-classify/
├── src/
│   ├── config.py              # Configuration settings
│   ├── classifiers/
│   │   ├── base.py           # Base classifier interface
│   │   └── cnn_classifier.py # CNN implementation
│   ├── data_preparation.py   # Data loading and preprocessing
│   ├── train.py              # Training script
│   └── predict.py            # Inference script
├── examples/
│   └── custom_classifiers.py # Examples of adding new classifiers
├── data/
│   ├── raw/                  # Raw images (portrait/, landscape/)
│   └── organized/            # Train/val/test splits
├── models/                   # Saved trained models
│   └── logs/                 # Training logs and detailed results
├── setup_check.py            # Setup validation script
├── pyproject.toml            # Poetry dependencies
└── README.md                 # This file
```

## Key Features

### 1. Modular Architecture

- **Pluggable classifiers**: Easy to swap between different classification methods
- **Base interface**: All classifiers inherit from `BaseClassifier`
- **Clean separation**: Data, models, and code are clearly separated

### 2. Current Classifier: CNN

- 3 convolutional blocks with max pooling
- Dropout for regularization
- Binary classification: portrait vs landscape
- Data augmentation during training

### 3. Comprehensive Logging & Evaluation

- **Automatic model saving** with timestamps and "latest" version
- **Dual evaluation**: Tests on both organized test set AND raw data
- **Detailed logs**: Confusion matrices, classification reports, per-class metrics
- **JSON results**: Machine-readable format for analysis
- **Comparison insights**: See how model performs on source vs. split data

### 4. Easy to Extend

See `examples/custom_classifiers.py` for examples of adding:

- Random Forest classifier
- SVM classifier
- Any other classification method

## Configuration

Edit `src/config.py` to customize:

- **Image size**: Default 150x150 pixels
- **Training parameters**: Batch size, epochs, learning rate
- **Data split ratios**: Train/validation/test split
- **Class names**: Currently ['portrait', 'landscape']
- **Training set selection**: Choose between COCO and user photos for training (see below)

### Training Set Selection

The system now supports dual training sets through the `TRAINING_SET` configuration in `config.py`:

#### Available Modes:

1. **`TRAINING_SET = "classic"`** (Default)
   - **Training**: COCO dataset (large, diverse)
   - **Benchmark**: Your user photos (domain-specific evaluation)
   - **Use case**: Train on large public dataset, evaluate on your specific photos

2. **`TRAINING_SET = "alternative"`**
   - **Training**: Your user photos (domain-specific)
   - **Benchmark**: COCO dataset (generalization evaluation)
   - **Use case**: Train on your specific photos, see how well it generalizes to public dataset

3. **`TRAINING_SET = "both"`** (Experimental)
   - **Training**: Combined datasets
   - **Benchmark**: Independent test set
   - **Use case**: Maximum training data

#### How to Switch Training Sets:

1. Open `src/config.py`
2. Find the `TRAINING_SET` variable
3. Change to your desired mode:
   ```python
   TRAINING_SET = "classic"      # COCO training, user benchmark
   TRAINING_SET = "alternative"  # User training, COCO benchmark
   TRAINING_SET = "both"         # Combined training
   ```

#### Examples:

**Scenario 1: You have lots of user photos and want to see how well they generalize**
```python
TRAINING_SET = "alternative"
```
Then run: `poetry run python src/train.py`
- Trains on your photos
- Benchmarks against COCO dataset
- Shows generalization to diverse images

**Scenario 2: Standard approach with large dataset training**
```python
TRAINING_SET = "classic"
```
Then run: `poetry run python src/train.py`
- Trains on COCO (1000+ images per class)
- Benchmarks on your specific photos
- Shows domain adaptation performance

## Adding a New Classifier

1. Create a new file in `src/classifiers/` (e.g., `my_classifier.py`)
2. Inherit from `BaseClassifier`:

   ```python
   from .base import BaseClassifier

   class MyClassifier(BaseClassifier):
       def build(self):
           # Initialize your model
           pass

       def train(self, train_generator, validation_generator, epochs, **kwargs):
           # Train your model
           pass

       def predict(self, image):
           # Make predictions
           pass
   ```

3. Update `src/train.py` to include your classifier
4. Run: `poetry run python src/train.py --classifier my_classifier`

## Data Format

**Expected directory structure for raw data:**

```
data/raw/
├── portrait/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── landscape/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

**After running data_preparation.py:**

```
data/organized/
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

## Training and Results

### Running Training

```bash
# Basic training with CNN
poetry run python src/train.py

# With specific classifier (when you add more)
poetry run python src/train.py --classifier cnn
```

### Training Outputs

Each training session automatically generates:

1. **Saved Models** (`models/` directory):

   - `cnn_classifier_YYYYMMDD_HHMMSS.keras` - Timestamped model file
   - `cnn_classifier_latest.keras` - Always the most recent model

2. **Training Log** (`models/logs/` directory):

   - `training_log_YYYYMMDD_HHMMSS.txt` - Complete human-readable log with:
     - Training configuration
     - Organized test set evaluation (accuracy, loss, confusion matrix)
     - Raw data evaluation (all original images)
     - Classification reports for both evaluations
     - Comparison summary

3. **Results JSON** (`models/logs/` directory):
   - `results_YYYYMMDD_HHMMSS.json` - Machine-readable metrics for analysis

### Dual Evaluation System

Training evaluates the model on **two different datasets**:

**1. Organized Test Set** (`data/organized/test/`)

- Standard machine learning test set
- 15% of your data (held out during training)
- Provides unbiased performance estimate

**2. Raw Data Evaluation** (`data/raw/portrait/` and `data/raw/landscape/`)

- Tests on **ALL** original source images
- Per-class breakdown (portrait vs landscape)
- Validates model on complete original dataset

### Why Both Evaluations?

This dual approach helps you:

- ✓ **Verify data split quality**: Compare test set vs raw data performance
- ✓ **Identify class imbalances**: See per-class accuracy on all data
- ✓ **Catch overfitting**: Large discrepancies indicate issues
- ✓ **Understand real performance**: Raw data shows how model works on source images

### Example Output

```
Organized Test Set Accuracy: 97.00%
Raw Data Accuracy: 97.22%
Difference: 0.22% ✓ Good consistency!

Per-class (Raw Data):
  portrait: 228/234 correct (97.44%)
  landscape: 192/198 correct (96.97%)
```

### Viewing Results

```bash
# View latest training log
ls -lt models/logs/training_log_*.txt | head -1 | xargs cat

# Check all models
ls -lh models/*.keras
```

## Comparison with Original Notebook

### Original (Colab notebook):

- **Classes**: single, double, group, landscape
- **Environment**: Google Colab specific
- **Structure**: Linear notebook cells
- **Reusability**: Limited

### Current (Python project):

- **Classes**: portrait, landscape (simplified)
- **Environment**: Local with Poetry
- **Structure**: Modular Python files
- **Reusability**: High - easy to extend and adapt

## Key Changes from Original

1. **Simplified classification**: From 4 classes → 2 classes (portrait vs landscape)
2. **Modular design**: Notebook → Organized Python modules
3. **Adaptability**: Easy to add new classifiers via base class
4. **Local development**: Google Drive → Local file system
5. **Dependency management**: Manual installs → Poetry
6. **Reusability**: Single-use → Repeatable workflow

## Classes

- **portrait**: Images containing people
- **landscape**: Scenic/landscape images without people focus
