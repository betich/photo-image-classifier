#!/usr/bin/env python3
"""Quick setup and validation script for the image classification project."""
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import DATA_DIR, RAW_DATA_DIR, ORGANIZED_DATA_DIR, MODEL_DIR, CLASS_NAMES


def check_directory_structure():
    """Check if the required directory structure exists."""
    print("Checking directory structure...")
    
    dirs_to_check = {
        'Data directory': DATA_DIR,
        'Raw data directory': RAW_DATA_DIR,
        'Organized data directory': ORGANIZED_DATA_DIR,
        'Model directory': MODEL_DIR
    }
    
    all_exist = True
    for name, path in dirs_to_check.items():
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        print(f"  {status} {name}: {path}")
        if not exists:
            all_exist = False
    
    return all_exist


def check_raw_data():
    """Check if raw data exists for each class."""
    print(f"\nChecking raw data for classes: {CLASS_NAMES}...")
    
    has_data = {}
    for class_name in CLASS_NAMES:
        class_path = os.path.join(RAW_DATA_DIR, class_name)
        exists = os.path.exists(class_path)
        
        if exists:
            image_count = len([f for f in os.listdir(class_path) 
                             if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))])
            has_data[class_name] = image_count
            status = "✓" if image_count > 0 else "✗"
            print(f"  {status} {class_name}: {image_count} images")
        else:
            has_data[class_name] = 0
            print(f"  ✗ {class_name}: directory not found")
    
    return all(count > 0 for count in has_data.values())


def check_organized_data():
    """Check if organized data exists."""
    print("\nChecking organized data...")
    
    organized_exists = os.path.exists(ORGANIZED_DATA_DIR)
    if not organized_exists:
        print("  ✗ No organized data found")
        return False
    
    splits = ['train', 'validation', 'test']
    has_data = True
    
    for split in splits:
        split_path = os.path.join(ORGANIZED_DATA_DIR, split)
        if not os.path.exists(split_path):
            print(f"  ✗ {split}: not found")
            has_data = False
            continue
        
        total_images = 0
        for class_name in CLASS_NAMES:
            class_path = os.path.join(split_path, class_name)
            if os.path.exists(class_path):
                count = len([f for f in os.listdir(class_path) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))])
                total_images += count
        
        status = "✓" if total_images > 0 else "✗"
        print(f"  {status} {split}: {total_images} images")
    
    return has_data


def check_models():
    """Check if trained models exist."""
    print("\nChecking for trained models...")
    
    if not os.path.exists(MODEL_DIR):
        print("  ✗ No models directory")
        return False
    
    model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith(('.keras', '.h5'))]
    
    if not model_files:
        print("  ✗ No trained models found")
        return False
    
    print(f"  ✓ Found {len(model_files)} model(s):")
    for model_file in model_files:
        print(f"    - {model_file}")
    
    return True


def main():
    """Main function."""
    print("="*60)
    print("IMAGE CLASSIFICATION PROJECT - SETUP CHECK")
    print("="*60)
    print()
    
    # Check directories
    dirs_ok = check_directory_structure()
    print()
    
    # Check raw data
    raw_data_ok = check_raw_data()
    print()
    
    # Check organized data
    organized_data_ok = check_organized_data()
    print()
    
    # Check models
    models_ok = check_models()
    print()
    
    # Provide recommendations
    print("="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    if not raw_data_ok:
        print("\n1. PREPARE RAW DATA:")
        print("   Place your images in the following directories:")
        for class_name in CLASS_NAMES:
            print(f"   - {os.path.join(RAW_DATA_DIR, class_name)}/")
        print()
        print("   Then run: poetry run python src/data_preparation.py")
    
    elif not organized_data_ok:
        print("\n1. ORGANIZE DATA:")
        print("   Run: poetry run python src/data_preparation.py")
    
    elif not models_ok:
        print("\n1. TRAIN MODEL:")
        print("   Run: poetry run python src/train.py")
    
    else:
        print("\n✓ All checks passed! You're ready to:")
        print("  - Train a new model: poetry run python src/train.py")
        print("  - Make predictions: poetry run python src/predict.py --image path/to/image.jpg")
    
    print()


if __name__ == "__main__":
    main()
