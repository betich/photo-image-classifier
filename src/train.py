"""Training script for image classification."""
import os
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    ORGANIZED_DATA_DIR, MODEL_DIR, RAW_DATA_DIR, CLASS_NAMES, NUM_CLASSES,
    IMG_SIZE, INPUT_SHAPE, BATCH_SIZE, EPOCHS, LEARNING_RATE
)
from classifiers.cnn_classifier import CNNClassifier


def create_data_generators():
    """Create data generators for training, validation, and test sets.
    
    Returns:
        Tuple of (train_generator, validation_generator, test_generator)
    """
    # Training data with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Validation and test data with only rescaling
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Define paths
    train_dir = os.path.join(ORGANIZED_DATA_DIR, 'train')
    validation_dir = os.path.join(ORGANIZED_DATA_DIR, 'validation')
    test_dir = os.path.join(ORGANIZED_DATA_DIR, 'test')
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    validation_generator = val_test_datagen.flow_from_directory(
        validation_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, validation_generator, test_generator


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Load and preprocess a single image for prediction.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Preprocessed image array
    """
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    img_array = np.array(img, dtype=np.float32) / 255.0
    return img_array


def evaluate_on_raw_data(classifier, raw_data_dir: str, log_file):
    """Evaluate classifier on raw data to compare with organized test set.
    
    Args:
        classifier: Trained classifier instance
        raw_data_dir: Path to raw data directory
        log_file: Open file handle for logging
        
    Returns:
        Dictionary with evaluation results
    """
    print("\n" + "="*60)
    print("EVALUATING ON RAW DATA (ORIGINAL IMAGES)")
    print("="*60)
    log_file.write("\n" + "="*60 + "\n")
    log_file.write("RAW DATA EVALUATION\n")
    log_file.write("="*60 + "\n\n")
    
    results = {
        'per_class': {},
        'overall': {},
        'predictions': []
    }
    
    all_true_labels = []
    all_predictions = []
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(raw_data_dir, class_name)
        
        if not os.path.exists(class_dir):
            print(f"Warning: {class_dir} not found, skipping...")
            continue
        
        image_files = [f for f in os.listdir(class_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        
        if not image_files:
            print(f"Warning: No images found in {class_dir}")
            continue
        
        print(f"\nEvaluating {class_name} class ({len(image_files)} images)...")
        
        correct = 0
        predictions_detail = []
        
        for img_file in image_files:
            img_path = os.path.join(class_dir, img_file)
            try:
                img_array = load_and_preprocess_image(img_path)
                predicted_class, confidence = classifier.predict(img_array)
                
                is_correct = predicted_class == class_name
                if is_correct:
                    correct += 1
                
                all_true_labels.append(class_idx)
                all_predictions.append(CLASS_NAMES.index(predicted_class))
                
                predictions_detail.append({
                    'file': img_file,
                    'true_label': class_name,
                    'predicted': predicted_class,
                    'confidence': confidence,
                    'correct': is_correct
                })
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        accuracy = correct / len(image_files) if image_files else 0
        
        print(f"  {class_name}: {correct}/{len(image_files)} correct ({accuracy:.2%})")
        
        results['per_class'][class_name] = {
            'total': len(image_files),
            'correct': correct,
            'accuracy': accuracy,
            'predictions': predictions_detail
        }
        
        log_file.write(f"\n{class_name.upper()} Class:\n")
        log_file.write(f"  Total images: {len(image_files)}\n")
        log_file.write(f"  Correct: {correct}\n")
        log_file.write(f"  Accuracy: {accuracy:.2%}\n")
    
    # Overall statistics
    if all_true_labels:
        overall_accuracy = sum(1 for t, p in zip(all_true_labels, all_predictions) if t == p) / len(all_true_labels)
        
        print(f"\nOverall Raw Data Accuracy: {overall_accuracy:.2%}")
        log_file.write(f"\nOverall Raw Data Accuracy: {overall_accuracy:.2%}\n")
        
        # Confusion matrix
        cm = confusion_matrix(all_true_labels, all_predictions)
        print("\nConfusion Matrix (Raw Data):")
        print(f"{'':>12} " + " ".join(f"{c:>12}" for c in CLASS_NAMES))
        for i, row in enumerate(cm):
            print(f"{CLASS_NAMES[i]:>12} " + " ".join(f"{val:>12}" for val in row))
        
        log_file.write("\nConfusion Matrix:\n")
        log_file.write(f"{'':>12} " + " ".join(f"{c:>12}" for c in CLASS_NAMES) + "\n")
        for i, row in enumerate(cm):
            log_file.write(f"{CLASS_NAMES[i]:>12} " + " ".join(f"{val:>12}" for val in row) + "\n")
        
        # Classification report
        print("\nClassification Report (Raw Data):")
        report = classification_report(all_true_labels, all_predictions, 
                                      target_names=CLASS_NAMES, digits=4)
        print(report)
        
        log_file.write("\nClassification Report:\n")
        log_file.write(str(report) + "\n")
        
        results['overall'] = {
            'accuracy': overall_accuracy,
            'confusion_matrix': cm.tolist(),
            'total_samples': len(all_true_labels)
        }
    
    return results


def train_classifier(classifier_type: str = 'cnn'):
    """Train image classifier.
    
    Args:
        classifier_type: Type of classifier to use ('cnn', etc.)
    """
    print("="*60)
    print("IMAGE CLASSIFICATION TRAINING")
    print("="*60)
    print(f"\nClassifier type: {classifier_type.upper()}")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    
    # Create data generators
    print("\nCreating data generators...")
    train_gen, val_gen, test_gen = create_data_generators()
    
    print(f"\nTraining samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")
    
    # Initialize classifier
    print(f"\nInitializing {classifier_type.upper()} classifier...")
    
    config = {
        'input_shape': INPUT_SHAPE,
        'num_classes': NUM_CLASSES,
        'learning_rate': LEARNING_RATE,
        'class_names': CLASS_NAMES
    }
    
    if classifier_type.lower() == 'cnn':
        classifier = CNNClassifier(config)
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")
    
    # Build model
    print("\nBuilding model...")
    classifier.build()
    
    # Train model
    print("\nStarting training...")
    print("-"*60)
    
    history = classifier.train(
        train_generator=train_gen,
        validation_generator=val_gen,
        epochs=EPOCHS
    )
    
    print("\n" + "-"*60)
    print("Training complete!")
    
    # Generate timestamp for this training session
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create log file
    log_dir = os.path.join(MODEL_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"training_log_{timestamp}.txt")
    
    with open(log_path, 'w') as log_file:
        # Write header
        log_file.write("="*60 + "\n")
        log_file.write("IMAGE CLASSIFICATION TRAINING LOG\n")
        log_file.write("="*60 + "\n")
        log_file.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Classifier: {classifier_type.upper()}\n")
        log_file.write(f"Classes: {CLASS_NAMES}\n")
        log_file.write(f"Image Size: {IMG_SIZE}\n")
        log_file.write(f"Batch Size: {BATCH_SIZE}\n")
        log_file.write(f"Epochs: {EPOCHS}\n")
        log_file.write(f"Learning Rate: {LEARNING_RATE}\n")
        log_file.write(f"Training Samples: {train_gen.samples}\n")
        log_file.write(f"Validation Samples: {val_gen.samples}\n")
        log_file.write(f"Test Samples: {test_gen.samples}\n")
        log_file.write("\n")
        
        # Evaluate on organized test set
        print("\n" + "="*60)
        print("EVALUATING ON ORGANIZED TEST SET")
        print("="*60)
        log_file.write("="*60 + "\n")
        log_file.write("ORGANIZED TEST SET EVALUATION\n")
        log_file.write("="*60 + "\n\n")
        
        test_loss, test_accuracy = classifier.model.evaluate(test_gen, verbose=1)
        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        log_file.write(f"Test Loss: {test_loss:.4f}\n")
        log_file.write(f"Test Accuracy: {test_accuracy:.4f}\n")
        
        # Get detailed predictions on test set
        print("\nGenerating detailed predictions on test set...")
        test_gen.reset()
        predictions = classifier.model.predict(test_gen, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_gen.classes
        
        # Confusion matrix for test set
        test_cm = confusion_matrix(true_classes, predicted_classes)
        print("\nConfusion Matrix (Organized Test Set):")
        print(f"{'':>12} " + " ".join(f"{c:>12}" for c in CLASS_NAMES))
        for i, row in enumerate(test_cm):
            print(f"{CLASS_NAMES[i]:>12} " + " ".join(f"{val:>12}" for val in row))
        
        log_file.write("\nConfusion Matrix (Organized Test Set):\n")
        log_file.write(f"{'':>12} " + " ".join(f"{c:>12}" for c in CLASS_NAMES) + "\n")
        for i, row in enumerate(test_cm):
            log_file.write(f"{CLASS_NAMES[i]:>12} " + " ".join(f"{val:>12}" for val in row) + "\n")
        
        # Classification report for test set
        print("\nClassification Report (Organized Test Set):")
        test_report = classification_report(true_classes, predicted_classes,
                                           target_names=CLASS_NAMES, digits=4)
        print(test_report)
        
        log_file.write("\nClassification Report (Organized Test Set):\n")
        log_file.write(str(test_report) + "\n")
        
        # Evaluate on raw data (original images)
        raw_results = evaluate_on_raw_data(classifier, RAW_DATA_DIR, log_file)
        
        # Training history summary
        log_file.write("\n" + "="*60 + "\n")
        log_file.write("TRAINING HISTORY\n")
        log_file.write("="*60 + "\n\n")
        
        if hasattr(history, 'history'):
            final_train_acc = history.history.get('accuracy', [])[-1] if history.history.get('accuracy') else 'N/A'
            final_val_acc = history.history.get('val_accuracy', [])[-1] if history.history.get('val_accuracy') else 'N/A'
            final_train_loss = history.history.get('loss', [])[-1] if history.history.get('loss') else 'N/A'
            final_val_loss = history.history.get('val_loss', [])[-1] if history.history.get('val_loss') else 'N/A'
            
            log_file.write(f"Final Training Accuracy: {final_train_acc:.4f}\n" if isinstance(final_train_acc, float) else f"Final Training Accuracy: {final_train_acc}\n")
            log_file.write(f"Final Validation Accuracy: {final_val_acc:.4f}\n" if isinstance(final_val_acc, float) else f"Final Validation Accuracy: {final_val_acc}\n")
            log_file.write(f"Final Training Loss: {final_train_loss:.4f}\n" if isinstance(final_train_loss, float) else f"Final Training Loss: {final_train_loss}\n")
            log_file.write(f"Final Validation Loss: {final_val_loss:.4f}\n" if isinstance(final_val_loss, float) else f"Final Validation Loss: {final_val_loss}\n")
        
        # Comparison summary
        log_file.write("\n" + "="*60 + "\n")
        log_file.write("COMPARISON SUMMARY\n")
        log_file.write("="*60 + "\n\n")
        log_file.write(f"Organized Test Set Accuracy: {test_accuracy:.2%}\n")
        if raw_results['overall']:
            log_file.write(f"Raw Data Accuracy: {raw_results['overall']['accuracy']:.2%}\n")
            log_file.write(f"\nDifference: {abs(test_accuracy - raw_results['overall']['accuracy']):.2%}\n")
        
    print(f"\nTraining log saved to: {log_path}")
    
    # Save model
    model_filename = f"{classifier_type}_classifier_{timestamp}.keras"
    model_path = os.path.join(MODEL_DIR, model_filename)
    
    print(f"\nSaving model to {model_path}")
    classifier.save(model_path)
    print(f"✓ Model saved successfully!")
    
    # Also save as 'latest'
    latest_path = os.path.join(MODEL_DIR, f"{classifier_type}_classifier_latest.keras")
    classifier.save(latest_path)
    print(f"✓ Also saved as {latest_path}")
    
    # Save results as JSON
    results_path = os.path.join(log_dir, f"results_{timestamp}.json")
    results_data = {
        'timestamp': timestamp,
        'classifier': classifier_type,
        'config': {
            'classes': CLASS_NAMES,
            'image_size': IMG_SIZE,
            'batch_size': BATCH_SIZE,
            'epochs': EPOCHS,
            'learning_rate': LEARNING_RATE
        },
        'organized_test': {
            'accuracy': float(test_accuracy),
            'loss': float(test_loss),
            'confusion_matrix': test_cm.tolist()
        },
        'raw_data': raw_results,
        'model_path': model_path
    }
    
    with open(results_path, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"✓ Results saved to: {results_path}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\nSummary:")
    print(f"  Model: {model_path}")
    print(f"  Log: {log_path}")
    print(f"  Results: {results_path}")
    print(f"  Organized Test Accuracy: {test_accuracy:.2%}")
    if raw_results['overall']:
        print(f"  Raw Data Accuracy: {raw_results['overall']['accuracy']:.2%}")
    print("="*60)
    
    return classifier, history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train image classifier')
    parser.add_argument(
        '--classifier',
        type=str,
        default='cnn',
        choices=['cnn'],
        help='Type of classifier to use (default: cnn)'
    )
    
    args = parser.parse_args()
    
    try:
        train_classifier(classifier_type=args.classifier)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
