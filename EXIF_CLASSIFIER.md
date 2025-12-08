# Decision Tree with EXIF Metadata Classifier

## Overview

This enhanced Decision Tree classifier uses **camera EXIF metadata** (focal length and f-number) combined with image features to classify portraits vs landscapes.

## Key Insight: Photography Principles

### Portrait Photography Characteristics:
- **Low f-stop** (f/1.4, f/1.8, f/2.8, f/4) → Shallow depth of field, blurred background
- **Longer focal length** (50mm-200mm) → Compression, subject isolation
- Examples:
  - 50mm f/1.8 (classic portrait lens)
  - 85mm f/1.4 (professional portrait)
  - 135mm f/2.0 (telephoto portrait)

### Landscape Photography Characteristics:
- **High f-stop** (f/8, f/11, f/16, f/22) → Deep depth of field, everything sharp
- **Wide focal length** (14mm-35mm) → Wider field of view
- Examples:
  - 24mm f/11 (wide landscape)
  - 16mm f/16 (ultra-wide landscape)
  - 35mm f/8 (standard landscape)

## Features Extracted

### 1. EXIF Metadata (2 features)
```python
- focal_length: Lens focal length in mm (e.g., 50, 85, 24)
- f_number: Aperture f-stop (e.g., 1.8, 2.8, 11, 16)
```

### 2. Image Features (42 features)
Same as standard Decision Tree:
- Color histograms (18)
- Color moments (9)
- Edge detection (4)
- Texture (4)
- Shape (5)
- Contrast/brightness (2)

**Total: 44 features**

## How It Works

### Feature Extraction Process

```python
# 1. Extract EXIF metadata from image file
exif = {
    'focal_length': 85.0,   # 85mm lens
    'f_number': 1.8         # f/1.8 aperture
}

# 2. Extract image features (42 features)
image_features = [color_hist..., edges..., texture...]

# 3. Combine all features
all_features = [85.0, 1.8, ...42 image features...]
```

### Decision Tree Rules Example

```
if focal_length > 50:              # Longer lens
    if f_number < 4.0:             # Low f-stop
        return "portrait"          # Likely portrait!
    else:
        if blue_histogram > 0.3:   # Lots of sky
            return "landscape"
        else:
            return "portrait"
else:                              # Wide lens
    if f_number > 8.0:             # High f-stop
        return "landscape"         # Likely landscape!
    else:
        return "portrait"
```

## Usage

### Training

```bash
# Train with EXIF metadata
poetry run python src/train.py --classifier decision_tree_exif

# Or use shorthand
poetry run python src/train.py --classifier dt_exif
```

### Prediction

```bash
# Predict with EXIF metadata
poetry run python src/predict.py --image photo.jpg --classifier decision_tree_exif

# The classifier will:
# 1. Read EXIF data from photo.jpg
# 2. Extract focal length and f-number
# 3. Extract image features
# 4. Make prediction using all 44 features
```

### Example Output

```
Loading model from models/decision_tree_exif_classifier_latest.pkl
Loading image from portrait_photo.jpg...

EXIF Data Found:
  Focal Length: 85mm
  F-Number: f/1.8
  
Making prediction...

============================================================
PREDICTION RESULTS
============================================================
Image: portrait_photo.jpg
Predicted Class: PORTRAIT
Confidence: 96.50%

Decision Path:
  ✓ focal_length (85.0) > 50.0 → Portrait lens
  ✓ f_number (1.8) < 4.0 → Shallow depth of field
  ✓ Prediction: Portrait
============================================================
```

## Advantages

### 1. **Uses Photography Expertise**
- Leverages real-world photography principles
- Camera settings directly indicate photographer's intent

### 2. **Robust to Image Quality**
- EXIF data is reliable metadata
- Works even if image is compressed or resized

### 3. **Interpretable**
- Can see exactly which EXIF values led to decision
- Photographers can understand the reasoning

### 4. **Fast Inference**
- No deep neural network computation
- Decision tree is extremely fast

## Limitations

### 1. **EXIF Dependency**
```python
# If EXIF data is missing:
metadata = {
    'focal_length': -1.0,  # Not available
    'f_number': -1.0       # Not available
}
# Falls back to using only image features (42 features)
```

### 2. **Not All Images Have EXIF**
- Downloaded images often strip EXIF
- Screenshots have no EXIF
- Some apps remove EXIF for privacy

### 3. **EXIF Can Be Misleading**
- Phone cameras often fake focal length
- Cropped images retain original EXIF
- Portrait mode on phones uses software tricks

## Training Data Considerations

⚠️ **Important**: COCO dataset images typically **don't have EXIF metadata**!

When training on COCO:
```python
# EXIF features will be -1 (not available)
features = [-1.0, -1.0, ...42 image features...]

# Model learns to use image features primarily
# EXIF becomes useful only during inference on real photos
```

**Recommendation**: 
- Train on COCO (large dataset)
- Test on your own photos with EXIF data
- The model will learn:
  - Image patterns from COCO (large, diverse)
  - EXIF patterns from your photos (when available)

## Comparison with Standard Decision Tree

| Feature | Standard DT | EXIF DT |
|---------|-------------|---------|
| Total Features | 42 | 44 |
| Uses EXIF | ❌ | ✅ |
| Focal Length | ❌ | ✅ |
| F-Number | ❌ | ✅ |
| Image Features | ✅ | ✅ |
| Works without EXIF | ✅ | ✅ (fallback) |
| Photography-aware | ❌ | ✅ |

## Best Use Cases

### ✅ Great for:
- Personal photo collections (with EXIF)
- Professional photography evaluation
- Camera club competitions
- Photo management software
- Understanding photographer intent

### ⚠️ Not ideal for:
- Web-scraped images (no EXIF)
- Screenshots
- Heavily edited images
- Social media photos (EXIF stripped)

## Feature Importance

After training, check which features matter most:

```python
Top 10 Most Important Features:
  Feature 1 (f_number): 0.2850        ← EXIF: Very important!
  Feature 0 (focal_length): 0.1920    ← EXIF: Important!
  Feature 32 (edge_mean): 0.0845      ← Image feature
  Feature 15 (B_hist_bin5): 0.0623    ← Sky detection
  Feature 42 (aspect_ratio): 0.0512   ← Portrait orientation
  ...
```

If EXIF features rank high, the model successfully learned to use camera metadata! 📸

## Technical Details

**File**: `src/classifiers/decision_tree_exif_classifier.py`

**EXIF Tags Used**:
- `FocalLength` - Lens focal length
- `FNumber` - Aperture f-stop
- `FocalLengthIn35mmFilm` - 35mm equivalent (optional)

**Fallback Behavior**:
```python
if exif_not_available:
    features = [-1.0, -1.0, ...42 image features]
    # Model trained to handle -1 as "unknown"
    # Decision tree learns rules for this case
```

## Example: Real Photo Classification

```python
# Portrait photo metadata:
# Camera: Canon 5D Mark IV
# Lens: 85mm f/1.4
# Settings: ISO 400, f/1.8, 1/200s

features = [
    85.0,      # focal_length - Portrait lens
    1.8,       # f_number - Shallow DoF
    # ...42 image features showing person, soft background
]

# Decision: Portrait (98% confidence)
# Reason: Perfect portrait settings + person detected
```

```python
# Landscape photo metadata:
# Camera: Nikon D850  
# Lens: 24-70mm f/2.8
# Settings: ISO 100, f/11, 1/60s

features = [
    24.0,      # focal_length - Wide angle
    11.0,      # f_number - Deep DoF
    # ...42 image features showing sky, mountains, sharp details
]

# Decision: Landscape (95% confidence)
# Reason: Wide lens + high f-stop + nature features
```

---

**Summary**: This classifier combines the best of both worlds - **photography expertise** (EXIF) and **computer vision** (image features) for more informed classification! 🎯📷
