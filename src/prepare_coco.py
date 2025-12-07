"""COCO dataset downloader and preparation for portrait vs landscape classification."""

import concurrent.futures
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path
from typing import List, Set, Tuple

import requests
from PIL import Image
from sklearn.model_selection import train_test_split

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    CLASS_NAMES,
    COCO_DATA_DIR,
    COCO_IMAGE_BASE_URL,
    COCO_PERSON_CATEGORY_ID,
    COCO_VAL_IMAGE_BASE_URL,
    IMG_SIZE,
    ORGANIZED_DATA_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def download_file(url: str, destination: str) -> None:
    """Download a file with progress indicator.

    Args:
        url: URL to download from
        destination: Local file path to save to
    """
    if os.path.exists(destination):
        print(f"✓ {destination} already exists, skipping download")
        return

    print(f"Downloading {url}...")
    print(f"Saving to {destination}...")

    def progress_hook(count, block_size, total_size):
        percent = min(int(count * block_size * 100 / total_size), 100)
        sys.stdout.write(f"\r  Progress: {percent}%")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, destination, progress_hook)
    print("\n✓ Download complete!")


def extract_zip(zip_path: str, extract_to: str) -> None:
    """Extract a zip file.

    Args:
        zip_path: Path to zip file
        extract_to: Directory to extract to
    """
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
    print("✓ Extraction complete!")


def download_image_from_url(args: tuple) -> bool:
    """Download a single image from URL and save it.

    Args:
        args: Tuple of (url, dest_path)

    Returns:
        True if successful, False otherwise
    """
    from io import BytesIO

    import requests

    url, dest_path = args

    if os.path.exists(dest_path):
        return True

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        img = Image.open(BytesIO(response.content))
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize(IMG_SIZE, Image.LANCZOS)
        img.save(dest_path)
        return True
    except Exception:
        return False


def download_selected_images(
    image_ids: list,
    id_to_filename: dict,
    base_url: str,
    dest_dir: str,
    class_name: str,
    max_workers: int = 8,
) -> list:
    """Download only selected images in parallel.

    Args:
        image_ids: List of image IDs to download
        id_to_filename: Mapping of ID to filename
        base_url: Base URL for images
        dest_dir: Destination directory
        class_name: Class name for logging
        max_workers: Number of parallel downloads

    Returns:
        List of successfully downloaded image paths
    """
    import concurrent.futures

    os.makedirs(dest_dir, exist_ok=True)

    # Prepare download tasks
    tasks = []
    for img_id in image_ids:
        if img_id not in id_to_filename:
            continue
        filename = id_to_filename[img_id]
        url = base_url + filename
        dest_path = os.path.join(dest_dir, filename)
        tasks.append((url, dest_path))

    print(f"  Downloading {len(tasks)} {class_name} images...")

    successful = []
    failed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(download_image_from_url, task): task for task in tasks
        }

        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            task = futures[future]
            if future.result():
                successful.append(task[1])  # dest_path
            else:
                failed += 1

            # Progress indicator
            if (i + 1) % 100 == 0 or (i + 1) == len(tasks):
                print(f"    Progress: {i + 1}/{len(tasks)} ({failed} failed)")

    print(f"  ✓ Downloaded {len(successful)} {class_name} images")
    return successful


def download_coco_dataset(num_images_per_class: int = 1000) -> None:
    """Download COCO annotations and only the images needed for training.

    This downloads only selected images instead of the full 19GB dataset.

    Args:
        num_images_per_class: Number of images to use per class (portrait/landscape)
    """
    print("=" * 60)
    print("COCO SELECTIVE IMAGE DOWNLOAD")
    print("=" * 60)
    print(f"\nTarget: {num_images_per_class} images per class")
    print(f"Estimated download size: ~{num_images_per_class * 2 * 100 // 1024}MB")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Download directory: {COCO_DATA_DIR}")

    # Create directories
    annotations_dir = os.path.join(COCO_DATA_DIR, "annotations")
    os.makedirs(annotations_dir, exist_ok=True)

    # Download annotations only
    print("\n" + "-" * 60)
    print("STEP 1: Downloading annotations (~250MB)")
    print("-" * 60)
    annotations_zip = os.path.join(COCO_DATA_DIR, "annotations_trainval2017.zip")
    annotations_url = (
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    )
    download_file(annotations_url, annotations_zip)

    if not os.path.exists(os.path.join(annotations_dir, "instances_train2017.json")):
        extract_zip(annotations_zip, COCO_DATA_DIR)

    print("\n✓ Annotations ready!")
    print("\nNote: Images will be downloaded selectively during organize step.")
    print("=" * 60)


def load_coco_annotations(annotations_path: str) -> dict:
    """Load COCO annotations JSON file.

    Args:
        annotations_path: Path to COCO annotations JSON file

    Returns:
        Parsed annotations dictionary
    """
    print(f"Loading annotations from {annotations_path}...")
    with open(annotations_path, "r") as f:
        annotations = json.load(f)
    print(f"✓ Loaded {len(annotations['images'])} images")
    return annotations


def get_portrait_image_ids(annotations: dict) -> Set[int]:
    """Get image IDs that contain people (portrait).

    Args:
        annotations: COCO annotations dictionary

    Returns:
        Set of image IDs containing people
    """
    print("Finding images with people (portrait)...")
    portrait_ids = set()

    for ann in annotations["annotations"]:
        if ann["category_id"] == COCO_PERSON_CATEGORY_ID:
            portrait_ids.add(ann["image_id"])

    print(f"✓ Found {len(portrait_ids)} images with people")
    return portrait_ids


def get_landscape_image_ids(annotations: dict, portrait_ids: Set[int]) -> Set[int]:
    """Get image IDs without people (landscape).

    Args:
        annotations: COCO annotations dictionary
        portrait_ids: Set of image IDs with people

    Returns:
        Set of image IDs without people
    """
    print("Finding images without people (landscape)...")
    all_ids = {img["id"] for img in annotations["images"]}
    landscape_ids = all_ids - portrait_ids
    print(f"✓ Found {len(landscape_ids)} landscape images")
    return landscape_ids


def organize_coco_data(num_images_per_class: int = 1000) -> None:
    """Download and organize COCO images into train/val/test splits.

    Downloads only the selected images directly from COCO API.

    Args:
        num_images_per_class: Number of images to use per class
    """
    import random

    print("\n" + "=" * 60)
    print("DOWNLOADING & ORGANIZING COCO IMAGES")
    print("=" * 60)
    print(f"Target: {num_images_per_class} images per class")
    print(f"Estimated size: ~{num_images_per_class * 2 * 100 // 1024}MB")

    # Load annotations
    train_annotations_path = os.path.join(
        COCO_DATA_DIR, "annotations", "instances_train2017.json"
    )

    if not os.path.exists(train_annotations_path):
        print(f"Error: Annotations not found at {train_annotations_path}")
        print("Please run download_coco_dataset() first")
        return

    train_annotations = load_coco_annotations(train_annotations_path)

    # Get portrait and landscape image IDs
    train_portrait_ids = get_portrait_image_ids(train_annotations)
    train_landscape_ids = get_landscape_image_ids(train_annotations, train_portrait_ids)

    # Create image ID to filename mapping
    train_id_to_filename = {
        img["id"]: img["file_name"] for img in train_annotations["images"]
    }

    # Sample images randomly
    print(f"\nSampling {num_images_per_class} images per class...")
    random.seed(42)

    portrait_ids_list = random.sample(
        list(train_portrait_ids), min(num_images_per_class, len(train_portrait_ids))
    )
    landscape_ids_list = random.sample(
        list(train_landscape_ids), min(num_images_per_class, len(train_landscape_ids))
    )

    print(f"✓ Selected {len(portrait_ids_list)} portrait images")
    print(f"✓ Selected {len(landscape_ids_list)} landscape images")

    # Create organized directory structure
    splits = ["train", "validation", "test"]
    for split in splits:
        for class_name in CLASS_NAMES:
            path = os.path.join(ORGANIZED_DATA_DIR, split, class_name)
            os.makedirs(path, exist_ok=True)

    # Download and organize portrait images
    print("\n" + "-" * 60)
    print("Downloading portrait images...")
    print("-" * 60)
    portrait_paths = download_and_split_images(
        portrait_ids_list, train_id_to_filename, COCO_IMAGE_BASE_URL, "portrait"
    )

    # Download and organize landscape images
    print("\n" + "-" * 60)
    print("Downloading landscape images...")
    print("-" * 60)
    landscape_paths = download_and_split_images(
        landscape_ids_list, train_id_to_filename, COCO_IMAGE_BASE_URL, "landscape"
    )

    print("\n" + "=" * 60)
    print("DOWNLOAD & ORGANIZATION COMPLETE!")
    print("=" * 60)
    print_dataset_summary()


def download_and_split_images(
    image_ids: list,
    id_to_filename: dict,
    base_url: str,
    class_name: str,
    max_workers: int = 8,
) -> dict:
    """Download images and split into train/val/test.

    Args:
        image_ids: List of image IDs to download
        id_to_filename: Mapping of image ID to filename
        base_url: Base URL for COCO images
        class_name: Class name (portrait or landscape)
        max_workers: Number of parallel download workers

    Returns:
        Dict with counts per split
    """
    import concurrent.futures
    from io import BytesIO

    import requests

    # Split IDs first before downloading
    train_ids, temp_ids = train_test_split(
        image_ids, test_size=(VAL_RATIO + TEST_RATIO), random_state=42
    )
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO), random_state=42
    )

    splits_data = {"train": train_ids, "validation": val_ids, "test": test_ids}

    results = {}

    for split_name, ids in splits_data.items():
        dest_dir = os.path.join(ORGANIZED_DATA_DIR, split_name, class_name)
        os.makedirs(dest_dir, exist_ok=True)

        # Prepare download tasks
        tasks = []
        for img_id in ids:
            if img_id not in id_to_filename:
                continue
            filename = id_to_filename[img_id]
            url = base_url + filename
            dest_path = os.path.join(dest_dir, filename)
            tasks.append((url, dest_path))

        print(f"  {split_name}: downloading {len(tasks)} images...")

        successful = 0
        failed = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(download_image_from_url, task): task for task in tasks
            }

            for i, future in enumerate(concurrent.futures.as_completed(futures)):
                if future.result():
                    successful += 1
                else:
                    failed += 1

                # Progress indicator every 50 images
                if (i + 1) % 50 == 0 or (i + 1) == len(tasks):
                    print(f"    {split_name}: {i + 1}/{len(tasks)} done")

        print(f"  ✓ {split_name}: {successful} images ({failed} failed)")
        results[split_name] = successful

    return results


def print_dataset_summary() -> None:
    """Print summary of organized dataset."""
    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)

    for split in ["train", "validation", "test"]:
        print(f"\n{split.upper()}:")
        split_path = os.path.join(ORGANIZED_DATA_DIR, split)
        if not os.path.exists(split_path):
            print("  Not found")
            continue

        for class_name in CLASS_NAMES:
            class_path = os.path.join(split_path, class_name)
            if os.path.exists(class_path):
                count = len(
                    [
                        f
                        for f in os.listdir(class_path)
                        if f.lower().endswith((".png", ".jpg", ".jpeg"))
                    ]
                )
                print(f"  {class_name}: {count} images")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download and prepare COCO dataset")
    parser.add_argument(
        "--num-images",
        type=int,
        default=1000,
        help="Number of images per class to use (default: 1000)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download step (if already downloaded)",
    )

    args = parser.parse_args()

    try:
        if not args.skip_download:
            download_coco_dataset(args.num_images)

        organize_coco_data(args.num_images)

        print("\n✓ COCO dataset is ready for training!")
        print("\nNext step: poetry run python src/train.py")

    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        print("\nNext step: poetry run python src/train.py")

    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
