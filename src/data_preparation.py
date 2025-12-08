"""Data preparation utilities for image classification."""

import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    CLASS_NAMES,
    IMG_SIZE,
    ORGANIZED_DATA_DIR,
    RAW_DATA_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    USER_ORGANIZED_DIR,
    VAL_RATIO,
)


def get_image_files(directory: str) -> List[str]:
    """Get all image files from a directory.

    Args:
        directory: Path to directory containing images

    Returns:
        List of image file paths
    """
    extensions = (".png", ".jpg", ".jpeg", ".bmp", ".gif")
    image_files = []

    if not os.path.exists(directory):
        print(f"Warning: Directory '{directory}' not found.")
        return image_files

    for filename in os.listdir(directory):
        if filename.lower().endswith(extensions):
            image_files.append(os.path.join(directory, filename))

    return image_files


def resize_images(directory: str, target_size: Tuple[int, int]) -> None:
    """Resize all images in a directory to target size.

    Args:
        directory: Directory containing images
        target_size: Target (width, height) for images
    """
    if not os.path.exists(directory):
        return

    resized_count = 0
    for filename in os.listdir(directory):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
            img_path = os.path.join(directory, filename)
            try:
                with Image.open(img_path) as img:
                    # Convert to RGB if necessary
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img = img.resize(target_size, Image.LANCZOS)
                    img.save(img_path)
                    resized_count += 1
            except Exception as e:
                print(f"Error resizing {img_path}: {e}")

    if resized_count > 0:
        print(f"Resized {resized_count} images in {directory}")


def organize_dataset(output_dir: str = None) -> None:
    """Organize raw dataset into train/validation/test splits.

    Args:
        output_dir: Output directory for organized data (defaults to USER_ORGANIZED_DIR)
    """
    if output_dir is None:
        output_dir = USER_ORGANIZED_DIR

    print("Starting dataset organization...")
    print(f"Raw data directory: {RAW_DATA_DIR}")
    print(f"Organized data directory: {output_dir}")
    print(f"Classes: {CLASS_NAMES}")

    # Create directory structure
    splits = ["train", "validation", "test"]
    for split in splits:
        for class_name in CLASS_NAMES:
            path = os.path.join(output_dir, split, class_name)
            os.makedirs(path, exist_ok=True)

    # Process each class
    for class_name in CLASS_NAMES:
        raw_class_path = os.path.join(RAW_DATA_DIR, class_name)
        images = get_image_files(raw_class_path)

        if not images:
            print(f"Warning: No images found in '{raw_class_path}'")
            continue

        print(f"\nProcessing {len(images)} images for class '{class_name}'")

        # Split data
        train_images, temp_images = train_test_split(
            images, test_size=(VAL_RATIO + TEST_RATIO), random_state=42
        )
        val_images, test_images = train_test_split(
            temp_images,
            test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
            random_state=42,
        )

        # Copy images to organized directories
        splits_data = {
            "train": train_images,
            "validation": val_images,
            "test": test_images,
        }

        for split_name, image_list in splits_data.items():
            destination_dir = os.path.join(output_dir, split_name, class_name)
            for img_path in image_list:
                shutil.copy(img_path, destination_dir)
            print(f"  - {split_name}: {len(image_list)} images")

    print("\nResizing all images to", IMG_SIZE)
    # Resize all images
    for split in splits:
        for class_name in CLASS_NAMES:
            class_path = os.path.join(output_dir, split, class_name)
            resize_images(class_path, IMG_SIZE)

    print("\nDataset organization complete!")
    print_dataset_summary(output_dir)


def print_dataset_summary(organized_dir: str = None) -> None:
    """Print summary of organized dataset.

    Args:
        organized_dir: Directory containing organized data (defaults to USER_ORGANIZED_DIR)
    """
    if organized_dir is None:
        organized_dir = USER_ORGANIZED_DIR
    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)

    for split in ["train", "validation", "test"]:
    for split in ['train', 'validation', 'test']:
        print(f"\n{split.upper()}:")
        split_path = os.path.join(organized_dir, split)
        if not os.path.exists(split_path):
            print("  Not found")
            continue

        for class_name in CLASS_NAMES:
            class_path = os.path.join(split_path, class_name)
            if os.path.exists(class_path):
                count = len(get_image_files(class_path))
                print(f"  {class_name}: {count} images")


if __name__ == "__main__":
    print("Image Classification Data Preparation")
    print("=" * 50)
    print("\nExpected directory structure:")
    print(f"  {RAW_DATA_DIR}/")
    for class_name in CLASS_NAMES:
        print(f"    {class_name}/")
    print("\nPlease ensure your raw images are organized in the above structure.")
    print("\nPress Enter to continue or Ctrl+C to cancel...")

    try:
        input()
        organize_dataset()
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
