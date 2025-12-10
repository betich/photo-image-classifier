"""Check and validate all images in the dataset."""

import os
import sys
from pathlib import Path

from PIL import Image

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import CLASS_NAMES, RAW_DATA_DIR, USER_ORGANIZED_DIR


def check_images_in_directory(directory: str, remove_invalid: bool = False) -> tuple:
    """Check all images in a directory for validity.

    Args:
        directory: Directory to check
        remove_invalid: Whether to remove invalid images

    Returns:
        Tuple of (valid_count, invalid_files)
    """
    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return 0, []

    valid_count = 0
    invalid_files = []

    image_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")

    for filename in os.listdir(directory):
        if not filename.lower().endswith(image_extensions):
            continue

        filepath = os.path.join(directory, filename)

        try:
            # Try to open and verify the image
            with Image.open(filepath) as img:
                img.verify()  # Verify it's a valid image

            # Re-open to check if it can be loaded (verify() closes the file)
            with Image.open(filepath) as img:
                img.load()  # Actually load the image data

            valid_count += 1

        except Exception as e:
            print(f"  ✗ Invalid: {filepath}")
            print(f"    Error: {e}")
            invalid_files.append(filepath)

            if remove_invalid:
                try:
                    os.remove(filepath)
                    print(f"    Removed: {filepath}")
                except Exception as remove_error:
                    print(f"    Failed to remove: {remove_error}")

    return valid_count, invalid_files


def check_all_datasets(remove_invalid: bool = False):
    """Check all datasets for invalid images.

    Args:
        remove_invalid: Whether to remove invalid images
    """
    print("=" * 80)
    print("IMAGE VALIDATION CHECK")
    print("=" * 80)

    if remove_invalid:
        print("\n⚠️  WARNING: Invalid images will be REMOVED!")
        print("Press Ctrl+C to cancel, or Enter to continue...")
        try:
            input()
        except KeyboardInterrupt:
            print("\nCancelled by user.")
            return

    total_valid = 0
    total_invalid = 0

    # Check raw data
    print("\n" + "-" * 80)
    print("CHECKING RAW DATA")
    print("-" * 80)

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(RAW_DATA_DIR, class_name)
        if os.path.exists(class_dir):
            print(f"\n{class_name.upper()}:")
            valid, invalid = check_images_in_directory(class_dir, remove_invalid)
            total_valid += valid
            total_invalid += len(invalid)
            print(f"  ✓ Valid: {valid}")
            print(f"  ✗ Invalid: {len(invalid)}")

    # Check user organized data
    if os.path.exists(USER_ORGANIZED_DIR):
        print("\n" + "-" * 80)
        print("CHECKING USER ORGANIZED DATA")
        print("-" * 80)

        for split in ["train", "validation", "test"]:
            split_dir = os.path.join(USER_ORGANIZED_DIR, split)
            if not os.path.exists(split_dir):
                continue

            print(f"\n{split.upper()}:")
            for class_name in CLASS_NAMES:
                class_dir = os.path.join(split_dir, class_name)
                if os.path.exists(class_dir):
                    print(f"  {class_name}:")
                    valid, invalid = check_images_in_directory(
                        class_dir, remove_invalid
                    )
                    total_valid += valid
                    total_invalid += len(invalid)
                    print(f"    ✓ Valid: {valid}")
                    print(f"    ✗ Invalid: {len(invalid)}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total valid images: {total_valid}")
    print(f"Total invalid images: {total_invalid}")

    if total_invalid > 0:
        if remove_invalid:
            print("\n✓ Invalid images have been removed.")
            print(
                "  You may need to re-run data_preparation.py to reorganize the dataset."
            )
        else:
            print("\n⚠️  Invalid images found!")
            print("  Run with --remove flag to delete them:")
            print("  poetry run python src/check_images.py --remove")
    else:
        print("\n✓ All images are valid!")

    print("=" * 80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check and validate images in dataset")
    parser.add_argument(
        "--remove",
        action="store_true",
        help="Remove invalid images (will prompt for confirmation)",
    )

    args = parser.parse_args()

    try:
        check_all_datasets(remove_invalid=args.remove)
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
