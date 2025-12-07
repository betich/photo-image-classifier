"""Stream COCO images from API without downloading."""
import os
import sys
import json
import requests
import numpy as np
from pathlib import Path
from io import BytesIO
from PIL import Image
from typing import List, Tuple, Dict, Set
import tensorflow as tf

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    IMG_SIZE, CLASS_NAMES, COCO_PERSON_CATEGORY_ID,
    COCO_IMAGE_BASE_URL, COCO_VAL_IMAGE_BASE_URL,
    MAX_IMAGES_PER_CLASS
)


class COCOStreamingGenerator(tf.keras.utils.Sequence):
    """Generator that streams COCO images from API without downloading."""
    
    def __init__(self, image_urls: List[str], labels: List[int], 
                 batch_size: int = 32, shuffle: bool = True,
                 augment: bool = False):
        """Initialize streaming generator.
        
        Args:
            image_urls: List of image URLs
            labels: List of corresponding labels (0 or 1)
            batch_size: Batch size
            shuffle: Whether to shuffle data
            augment: Whether to apply data augmentation
        """
        self.image_urls = image_urls
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.samples = len(image_urls)
        self.indexes = np.arange(self.samples)
        
        if self.shuffle:
            np.random.shuffle(self.indexes)
        
        # Create augmentation layer if needed
        if self.augment:
            self.augmentation = tf.keras.Sequential([
                tf.keras.layers.RandomRotation(0.2),
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomZoom(0.2),
            ])
    
    def __len__(self):
        """Return number of batches per epoch."""
        return int(np.ceil(self.samples / self.batch_size))
    
    def __getitem__(self, index):
        """Generate one batch of data."""
        # Get batch indexes
        batch_indexes = self.indexes[
            index * self.batch_size:(index + 1) * self.batch_size
        ]
        
        # Generate data
        X, y = self._generate_batch(batch_indexes)
        return X, y
    
    def on_epoch_end(self):
        """Shuffle indexes after each epoch."""
        if self.shuffle:
            np.random.shuffle(self.indexes)
    
    def _load_image_from_url(self, url: str) -> np.ndarray:
        """Load and preprocess image from URL.
        
        Args:
            url: Image URL
            
        Returns:
            Preprocessed image array
        """
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            
            img = Image.open(BytesIO(response.content))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img = img.resize(IMG_SIZE, Image.LANCZOS)
            
            img_array = np.array(img, dtype=np.float32) / 255.0
            return img_array
        except Exception as e:
            # Return black image on error
            print(f"Error loading {url}: {e}")
            return np.zeros((*IMG_SIZE, 3), dtype=np.float32)
    
    def _generate_batch(self, batch_indexes):
        """Generate batch of images and labels.
        
        Args:
            batch_indexes: Indexes for this batch
            
        Returns:
            Tuple of (images, labels)
        """
        batch_size = len(batch_indexes)
        X = np.zeros((batch_size, *IMG_SIZE, 3), dtype=np.float32)
        y = np.zeros((batch_size, len(CLASS_NAMES)), dtype=np.float32)
        
        for i, idx in enumerate(batch_indexes):
            # Load image
            X[i] = self._load_image_from_url(self.image_urls[idx])
            
            # One-hot encode label
            y[i, self.labels[idx]] = 1.0
        
        # Apply augmentation if enabled
        if self.augment:
            X = self.augmentation(X, training=True)
        
        return X, y


def fetch_coco_annotations(split: str = 'train') -> Dict:
    """Fetch COCO annotations from API.
    
    Args:
        split: 'train' or 'val'
        
    Returns:
        Annotations dictionary
    """
    import zipfile
    
    print(f"Fetching COCO {split} annotations from API...")
    
    # Check if we have cached annotations
    cache_dir = Path.home() / '.cache' / 'coco'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"instances_{split}2017.json"
    
    if cache_file.exists():
        print(f"Using cached annotations from {cache_file}")
        with open(cache_file, 'r') as f:
            return json.load(f)
    
    # Download annotations zip file
    print(f"Downloading annotations (this may take a few minutes)...")
    url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    
    response = requests.get(url, timeout=300, stream=True)
    response.raise_for_status()
    
    # Save zip temporarily
    zip_path = cache_dir / "annotations_trainval2017.zip"
    with open(zip_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    print(f"Extracting annotations...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Extract only the needed file
        target_file = f"annotations/instances_{split}2017.json"
        zip_ref.extract(target_file, cache_dir)
        
        # Move to cache location
        extracted_path = cache_dir / target_file
        extracted_path.rename(cache_file)
        
        # Clean up
        (cache_dir / "annotations").rmdir()
    
    zip_path.unlink()  # Remove zip file
    
    print(f"✓ Cached annotations to {cache_file}")
    
    with open(cache_file, 'r') as f:
        return json.load(f)


def prepare_streaming_data(max_per_class: int = 1000) -> Tuple:
    """Prepare streaming data generators for COCO.
    
    Args:
        max_per_class: Maximum images per class
        
    Returns:
        Tuple of (train_urls, train_labels, val_urls, val_labels)
    """
    print("="*60)
    print("PREPARING COCO STREAMING DATA")
    print("="*60)
    
    # Fetch annotations
    train_ann = fetch_coco_annotations('train')
    val_ann = fetch_coco_annotations('val')
    
    # Get portrait and landscape image IDs
    print("\nAnalyzing training set...")
    train_portrait_ids = get_portrait_ids(train_ann)
    train_landscape_ids = get_landscape_ids(train_ann, train_portrait_ids)
    
    print("\nAnalyzing validation set...")
    val_portrait_ids = get_portrait_ids(val_ann)
    val_landscape_ids = get_landscape_ids(val_ann, val_portrait_ids)
    
    # Create ID to filename mapping
    train_id_to_filename = {img['id']: img['file_name'] for img in train_ann['images']}
    val_id_to_filename = {img['id']: img['file_name'] for img in val_ann['images']}
    
    # Sample images
    import random
    random.seed(42)
    
    train_portrait_sample = random.sample(
        list(train_portrait_ids), min(max_per_class, len(train_portrait_ids))
    )
    train_landscape_sample = random.sample(
        list(train_landscape_ids), min(max_per_class, len(train_landscape_ids))
    )
    
    val_portrait_sample = random.sample(
        list(val_portrait_ids), min(max_per_class // 5, len(val_portrait_ids))
    )
    val_landscape_sample = random.sample(
        list(val_landscape_ids), min(max_per_class // 5, len(val_landscape_ids))
    )
    
    # Create URLs and labels for training
    train_urls = []
    train_labels = []
    
    for img_id in train_portrait_sample:
        filename = train_id_to_filename[img_id]
        train_urls.append(COCO_IMAGE_BASE_URL + filename)
        train_labels.append(0)  # portrait
    
    for img_id in train_landscape_sample:
        filename = train_id_to_filename[img_id]
        train_urls.append(COCO_IMAGE_BASE_URL + filename)
        train_labels.append(1)  # landscape
    
    # Create URLs and labels for validation
    val_urls = []
    val_labels = []
    
    for img_id in val_portrait_sample:
        filename = val_id_to_filename[img_id]
        val_urls.append(COCO_VAL_IMAGE_BASE_URL + filename)
        val_labels.append(0)  # portrait
    
    for img_id in val_landscape_sample:
        filename = val_id_to_filename[img_id]
        val_urls.append(COCO_VAL_IMAGE_BASE_URL + filename)
        val_labels.append(1)  # landscape
    
    print(f"\n✓ Prepared {len(train_urls)} training URLs")
    print(f"  - Portrait: {len(train_portrait_sample)}")
    print(f"  - Landscape: {len(train_landscape_sample)}")
    print(f"\n✓ Prepared {len(val_urls)} validation URLs")
    print(f"  - Portrait: {len(val_portrait_sample)}")
    print(f"  - Landscape: {len(val_landscape_sample)}")
    
    return train_urls, train_labels, val_urls, val_labels


def get_portrait_ids(annotations: Dict) -> Set[int]:
    """Get image IDs containing people.
    
    Args:
        annotations: COCO annotations
        
    Returns:
        Set of image IDs
    """
    portrait_ids = set()
    for ann in annotations['annotations']:
        if ann['category_id'] == COCO_PERSON_CATEGORY_ID:
            portrait_ids.add(ann['image_id'])
    print(f"  Found {len(portrait_ids)} images with people")
    return portrait_ids


def get_landscape_ids(annotations: Dict, portrait_ids: Set[int]) -> Set[int]:
    """Get image IDs without people.
    
    Args:
        annotations: COCO annotations
        portrait_ids: Set of portrait image IDs
        
    Returns:
        Set of image IDs
    """
    all_ids = {img['id'] for img in annotations['images']}
    landscape_ids = all_ids - portrait_ids
    print(f"  Found {len(landscape_ids)} landscape images")
    return landscape_ids


if __name__ == "__main__":
    # Test streaming
    print("Testing COCO streaming...")
    train_urls, train_labels, val_urls, val_labels = prepare_streaming_data(max_per_class=100)
    
    print("\nCreating streaming generator...")
    gen = COCOStreamingGenerator(train_urls, train_labels, batch_size=4, shuffle=True)
    
    print(f"Generator has {len(gen)} batches")
    print("\nTesting first batch...")
    X, y = gen[0]
    print(f"Batch shape: {X.shape}, {y.shape}")
    print("✓ Streaming works!")
