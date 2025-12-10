"""Training script for image classification."""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from classifiers.cnn_classifier import CNNClassifier
from classifiers.cnn_finetuned_classifier import (
    CNNFineTuned1,
    CNNFineTuned2,
    CNNFineTuned3,
    CNNRegressionHybrid,
)
from classifiers.decision_tree_classifier import DecisionTreeImageClassifier
from classifiers.decision_tree_exif_classifier import DecisionTreeEXIFClassifier
from classifiers.ensemble_classifier import EnsembleClassifier
from classifiers.meta_ensemble_classifier import MetaEnsembleClassifier
from classifiers.regression_exif_classifier import RegressionEXIFClassifier
from classifiers.transfer_learning_classifier import TransferLearningClassifier
from classifiers.weighted_ensemble_classifier import WeightedEnsembleClassifier
from classifiers.yolo_face_classifier import YOLOFaceClassifier
from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATA_SOURCE_PRIORITY,
    EPOCHS,
    IMG_SIZE,
    INPUT_SHAPE,
    LEARNING_RATE,
    MAX_IMAGES_PER_CLASS,
    MIN_IMAGES_PER_CLASS,
    MODEL_DIR,
    MODEL_FORMAT,
    NUM_CLASSES,
    ORGANIZED_DATA_DIR,
    RAW_DATA_DIR,
    TRAINING_SET,
    USE_STREAMING,
    USER_ORGANIZED_DIR,
)

if USE_STREAMING:
    from coco_streaming import COCOStreamingGenerator, prepare_streaming_data


def select_data_source(classifier_type: str = None) -> tuple:
    """Select the best data source based on TRAINING_SET configuration.

    Args:
        classifier_type: Type of classifier being trained (some benefit more from user images)

    Returns:
        Tuple of (train_dir, benchmark_dir, source_name) where:
            train_dir: Directory for training data
            benchmark_dir: Directory for benchmark/testing data
            source_name: Human-readable name of the configuration
    """
    # Check if user organized data exists and has enough images
    user_has_data = False
    if os.path.exists(USER_ORGANIZED_DIR):
        train_dir = os.path.join(USER_ORGANIZED_DIR, "train")
        if os.path.exists(train_dir):
            # Count images in each class
            min_count = float("inf")
            for class_name in CLASS_NAMES:
                class_dir = os.path.join(train_dir, class_name)
                if os.path.exists(class_dir):
                    image_count = len(
                        [
                            f
                            for f in os.listdir(class_dir)
                            if f.lower().endswith(
                                (".png", ".jpg", ".jpeg", ".bmp", ".gif")
                            )
                        ]
                    )
                    min_count = min(min_count, image_count)

            if min_count >= MIN_IMAGES_PER_CLASS:
                user_has_data = True

    # Check if COCO data exists
    coco_has_data = os.path.exists(os.path.join(ORGANIZED_DATA_DIR, "train"))

    # Select based on TRAINING_SET configuration
    if TRAINING_SET == "classic":
        # Classic: Train on COCO, benchmark on user photos
        if not coco_has_data:
            raise FileNotFoundError(
                "COCO dataset not found. Run 'python src/prepare_coco.py' first."
            )
        return (
            ORGANIZED_DATA_DIR,
            RAW_DATA_DIR,
            "classic (COCO training, user benchmark)",
        )

    elif TRAINING_SET == "alternative":
        # Alternative: Train on user photos, benchmark on COCO
        if not user_has_data:
            raise FileNotFoundError(
                f"User organized data not found or insufficient. "
                f"Run 'python src/data_preparation.py' to organize your photos in {RAW_DATA_DIR}, "
                f"or set TRAINING_SET='classic' in config.py"
            )
        return (
            USER_ORGANIZED_DIR,
            ORGANIZED_DATA_DIR,
            "alternative (user training, COCO benchmark)",
        )

    elif TRAINING_SET == "both":
        # Both: Combined training set (requires merging logic)
        if not coco_has_data or not user_has_data:
            raise FileNotFoundError(
                "Both COCO and user data required for 'both' mode. "
                "Prepare both datasets first or change TRAINING_SET in config.py"
            )
        # For now, we'll use COCO for training and user for benchmark
        # TODO: Implement actual merging of datasets
        return (
            ORGANIZED_DATA_DIR,
            RAW_DATA_DIR,
            "both (combined training - COCO primary)",
        )

    else:
        # Fallback to classic mode
        if coco_has_data:
            return (
                ORGANIZED_DATA_DIR,
                RAW_DATA_DIR,
                "classic (COCO training, user benchmark)",
            )
        elif user_has_data:
            return USER_ORGANIZED_DIR, RAW_DATA_DIR, "alternative (user training)"
        else:
            raise FileNotFoundError(
                "No training data available. Prepare COCO or user dataset first."
            )


def create_data_generators(classifier_type: str = None):
    """Create data generators for training, validation, and test sets.

    Args:
        classifier_type: Type of classifier to optimize data source selection

    Returns:
        Tuple of (train_generator, validation_generator, test_generator, benchmark_dir)
    """
    # Select data sources (training and benchmark)
    train_data_dir, benchmark_dir, source_name = select_data_source(classifier_type)

    print(f"\n📁 Using training set: {source_name}")
    print(f"   Training path: {train_data_dir}")
    print(f"   Benchmark path: {benchmark_dir}")

    # Training data with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    # Validation and test data with only rescaling
    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    # Define paths using selected training data source
    train_dir = os.path.join(train_data_dir, "train")
    validation_dir = os.path.join(train_data_dir, "validation")
    test_dir = os.path.join(train_data_dir, "test")

    # Create generators
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )

    validation_generator = val_test_datagen.flow_from_directory(
        validation_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    test_generator = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, validation_generator, test_generator, benchmark_dir


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Load and preprocess a single image for prediction.

    Args:
        image_path: Path to the image file

    Returns:
        Preprocessed image array
    """
    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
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
    print("\n" + "=" * 60)
    print("EVALUATING ON RAW DATA (ORIGINAL IMAGES)")
    print("=" * 60)
    log_file.write("\n" + "=" * 60 + "\n")
    log_file.write("RAW DATA EVALUATION\n")
    log_file.write("=" * 60 + "\n\n")

    results = {"per_class": {}, "overall": {}, "predictions": []}

    all_true_labels = []
    all_predictions = []

    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(raw_data_dir, class_name)

        if not os.path.exists(class_dir):
            print(f"Warning: {class_dir} not found, skipping...")
            continue

        image_files = [
            f
            for f in os.listdir(class_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif"))
        ]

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

                predictions_detail.append(
                    {
                        "file": img_file,
                        "true_label": class_name,
                        "predicted": predicted_class,
                        "confidence": confidence,
                        "correct": is_correct,
                    }
                )
            except Exception as e:
                print(f"Error processing {img_path}: {e}")

        accuracy = correct / len(image_files) if image_files else 0

        print(f"  {class_name}: {correct}/{len(image_files)} correct ({accuracy:.2%})")

        results["per_class"][class_name] = {
            "total": len(image_files),
            "correct": correct,
            "accuracy": accuracy,
            "predictions": predictions_detail,
        }

        log_file.write(f"\n{class_name.upper()} Class:\n")
        log_file.write(f"  Total images: {len(image_files)}\n")
        log_file.write(f"  Correct: {correct}\n")
        log_file.write(f"  Accuracy: {accuracy:.2%}\n")

    # Overall statistics
    if all_true_labels:
        overall_accuracy = sum(
            1 for t, p in zip(all_true_labels, all_predictions) if t == p
        ) / len(all_true_labels)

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
            log_file.write(
                f"{CLASS_NAMES[i]:>12} " + " ".join(f"{val:>12}" for val in row) + "\n"
            )

        # Classification report
        print("\nClassification Report (Raw Data):")
        report = classification_report(
            all_true_labels, all_predictions, target_names=CLASS_NAMES, digits=4
        )
        print(report)

        log_file.write("\nClassification Report:\n")
        log_file.write(str(report) + "\n")

        results["overall"] = {
            "accuracy": overall_accuracy,
            "confusion_matrix": cm.tolist(),
            "total_samples": len(all_true_labels),
        }

    return results


def train_classifier(classifier_type: str = "cnn"):
    """Train image classifier with configurable training set.

    Training set is configured via TRAINING_SET in config.py:
    - 'classic': COCO for training, user photos for benchmark
    - 'alternative': User photos for training, COCO for benchmark
    - 'both': Combined training (experimental)

    Args:
        classifier_type: Type of classifier to use ('cnn', etc.)
    """
    print("=" * 60)
    print("IMAGE CLASSIFICATION TRAINING")
    print("=" * 60)
    print(f"\nClassifier type: {classifier_type.upper()}")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Training set mode: {TRAINING_SET}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Model format: {MODEL_FORMAT}")

    # Create data generators
    if USE_STREAMING:
        print("\nPreparing streaming data from COCO API...")
        train_urls, train_labels, val_urls, val_labels = prepare_streaming_data(
            max_per_class=MAX_IMAGES_PER_CLASS
        )

        train_gen = COCOStreamingGenerator(
            train_urls, train_labels, batch_size=BATCH_SIZE, shuffle=True, augment=True
        )
        val_gen = COCOStreamingGenerator(
            val_urls, val_labels, batch_size=BATCH_SIZE, shuffle=False, augment=False
        )
        test_gen = None
        benchmark_dir = RAW_DATA_DIR  # Default benchmark directory

        print(f"\nTraining samples: {len(train_urls)}")
        print(f"Validation samples: {len(val_urls)}")
    else:
        print("\nCreating data generators...")
        try:
            train_gen, val_gen, test_gen, benchmark_dir = create_data_generators(
                classifier_type
            )

            print(f"\nTraining samples: {train_gen.samples}")
            print(f"Validation samples: {val_gen.samples}")
            print(f"Test samples: {test_gen.samples}")
        except FileNotFoundError as e:
            print("\n" + "=" * 60)
            print("ERROR: Required data not found!")
            print("=" * 60)
            print(f"\n{e}")
            print("\nPlease prepare the required dataset:")
            if TRAINING_SET == "classic":
                print("  For COCO dataset: poetry run python src/prepare_coco.py")
            elif TRAINING_SET == "alternative":
                print("  For user photos: poetry run python src/data_preparation.py")
            else:
                print("  Prepare both COCO and user datasets")
            return None, None

    # Initialize classifier
    print(f"\nInitializing {classifier_type.upper()} classifier...")

    config = {
        "input_shape": INPUT_SHAPE,
        "num_classes": NUM_CLASSES,
        "learning_rate": LEARNING_RATE,
        "class_names": CLASS_NAMES,
    }

    if classifier_type.lower() == "cnn":
        classifier = CNNClassifier(config)
    elif classifier_type.lower() in ["cnn_ft1", "cnn_finetuned1"]:
        classifier = CNNFineTuned1(config)
    elif classifier_type.lower() in ["cnn_ft2", "cnn_finetuned2"]:
        classifier = CNNFineTuned2(config)
    elif classifier_type.lower() in ["cnn_ft3", "cnn_finetuned3"]:
        classifier = CNNFineTuned3(config)
    elif classifier_type.lower() in ["cnn_regression", "cnn_reg"]:
        classifier = CNNRegressionHybrid(config)
    elif classifier_type.lower() == "yolo":
        classifier = YOLOFaceClassifier(config)
    elif classifier_type.lower() == "decision_tree" or classifier_type.lower() == "dt":
        classifier = DecisionTreeImageClassifier(config)
    elif (
        classifier_type.lower() == "decision_tree_exif"
        or classifier_type.lower() == "dt_exif"
    ):
        classifier = DecisionTreeEXIFClassifier(config)
    elif (
        classifier_type.lower() == "regression_exif"
        or classifier_type.lower() == "reg_exif"
    ):
        classifier = RegressionEXIFClassifier(config)
    elif classifier_type.lower() == "ensemble":
        classifier = EnsembleClassifier(config)
    elif (
        classifier_type.lower() == "meta_ensemble" or classifier_type.lower() == "meta"
    ):
        classifier = MetaEnsembleClassifier(config)
    elif (
        classifier_type.lower() == "weighted_ensemble"
        or classifier_type.lower() == "weighted"
    ):
        classifier = WeightedEnsembleClassifier(config)
    elif classifier_type.lower() in [
        "transfer",
        "resnet50",
        "vgg16",
        "mobilenetv2",
        "efficientnetb0",
    ]:
        # Set base model in config
        if classifier_type.lower() == "transfer":
            config["base_model"] = "resnet50"  # Default
        else:
            config["base_model"] = classifier_type.lower()
        classifier = TransferLearningClassifier(config)
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")

    # Build model
    print("\nBuilding model...")
    classifier.build()

    # Train model
    print("\nStarting training...")
    print("-" * 60)

    history = classifier.train(
        train_generator=train_gen, validation_generator=val_gen, epochs=EPOCHS
    )

    print("\n" + "-" * 60)
    print("Training complete!")

    # Generate timestamp for this training session
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create log file
    log_dir = os.path.join(MODEL_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"training_log_{timestamp}.txt")

    with open(log_path, "w") as log_file:
        # Write header
        log_file.write("=" * 60 + "\n")
        log_file.write("IMAGE CLASSIFICATION TRAINING LOG\n")
        log_file.write("=" * 60 + "\n")
        log_file.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Classifier: {classifier_type.upper()}\n")
        log_file.write(f"Classes: {CLASS_NAMES}\n")
        log_file.write(f"Image Size: {IMG_SIZE}\n")
        log_file.write(f"Batch Size: {BATCH_SIZE}\n")
        log_file.write(f"Epochs: {EPOCHS}\n")
        log_file.write(f"Learning Rate: {LEARNING_RATE}\n")
        if USE_STREAMING:
            log_file.write(f"Training Samples: {len(train_urls)}\n")
            log_file.write(f"Validation Samples: {len(val_urls)}\n")
        else:
            log_file.write(f"Training Samples: {train_gen.samples}\n")
            log_file.write(f"Validation Samples: {val_gen.samples}\n")
            log_file.write(f"Test Samples: {test_gen.samples}\n")
        log_file.write("\n")

        # Evaluate on organized test set (only if not streaming)
        if not USE_STREAMING and test_gen is not None:
            print("\n" + "=" * 60)
            print("EVALUATING ON ORGANIZED TEST SET")
            print("=" * 60)
            log_file.write("=" * 60 + "\n")
            log_file.write("ORGANIZED TEST SET EVALUATION\n")
            log_file.write("=" * 60 + "\n\n")

            # Check if classifier has evaluate method (for Decision Tree, etc.)
            if hasattr(classifier, "evaluate"):
                test_loss, test_accuracy = classifier.evaluate(test_gen)
            elif hasattr(classifier, "model") and classifier.model is not None:
                test_loss, test_accuracy = classifier.model.evaluate(
                    test_gen, verbose=1
                )
            else:
                # Fallback for classifiers without evaluate
                print("Skipping test set evaluation (not supported by this classifier)")
                test_loss, test_accuracy = None, None

            if test_loss is not None and test_accuracy is not None:
                print(f"\nTest Loss: {test_loss:.4f}")
                print(f"Test Accuracy: {test_accuracy:.4f}")

                log_file.write(f"Test Loss: {test_loss:.4f}\n")
                log_file.write(f"Test Accuracy: {test_accuracy:.4f}\n")

            # Get detailed predictions on test set
            print("\nGenerating detailed predictions on test set...")
            test_gen.reset()

            # Get predictions based on classifier type
            if hasattr(classifier, "model") and classifier.model is not None:
                predictions = classifier.model.predict(test_gen, verbose=1)
                predicted_classes = np.argmax(predictions, axis=1)
            elif hasattr(classifier, "dt_model"):
                # Decision Tree classifier
                all_predictions = []
                for i in range(len(test_gen)):
                    batch_x, batch_y = test_gen[i]
                    for img in batch_x:
                        pred_class, _ = classifier.predict(img)
                        pred_idx = CLASS_NAMES.index(pred_class)
                        all_predictions.append(pred_idx)
                predicted_classes = np.array(all_predictions)
            else:
                print("Cannot generate predictions for this classifier type")
                predicted_classes = None

            if predicted_classes is not None:
                true_classes = test_gen.classes[: len(predicted_classes)]

                # Confusion matrix for test set
                test_cm = confusion_matrix(true_classes, predicted_classes)
                print("\nConfusion Matrix (Organized Test Set):")
                print(f"{'':>12} " + " ".join(f"{c:>12}" for c in CLASS_NAMES))
                for i, row in enumerate(test_cm):
                    print(
                        f"{CLASS_NAMES[i]:>12} " + " ".join(f"{val:>12}" for val in row)
                    )

                log_file.write("\nConfusion Matrix (Organized Test Set):\n")
                log_file.write(
                    f"{'':>12} " + " ".join(f"{c:>12}" for c in CLASS_NAMES) + "\n"
                )
                for i, row in enumerate(test_cm):
                    log_file.write(
                        f"{CLASS_NAMES[i]:>12} "
                        + " ".join(f"{val:>12}" for val in row)
                        + "\n"
                    )

                # Classification report for test set
                print("\nClassification Report (Organized Test Set):")
                test_report = classification_report(
                    true_classes, predicted_classes, target_names=CLASS_NAMES, digits=4
                )
                print(test_report)

                log_file.write("\nClassification Report (Organized Test Set):\n")
                log_file.write(str(test_report) + "\n")
            else:
                test_cm = None
                test_report = None
                print("\nSkipped test set evaluation for this classifier type")

        # Benchmark on independent dataset
        print("\n" + "=" * 60)
        if TRAINING_SET == "classic":
            print("BENCHMARKING ON USER PHOTOS")
            benchmark_label = "user photos"
        elif TRAINING_SET == "alternative":
            print("BENCHMARKING ON COCO TEST SET")
            benchmark_label = "COCO dataset"
        else:
            print("BENCHMARKING ON INDEPENDENT DATA")
            benchmark_label = "benchmark dataset"
        print("=" * 60)
        print(f"Note: {benchmark_label} were NOT used in training")
        print(f"      This evaluates model generalization")
        print()

        raw_results = evaluate_on_raw_data(classifier, benchmark_dir, log_file)

        # Training history summary
        log_file.write("\n" + "=" * 60 + "\n")
        log_file.write("TRAINING HISTORY\n")
        log_file.write("=" * 60 + "\n\n")

        if hasattr(history, "history"):
            final_train_acc = (
                history.history.get("accuracy", [])[-1]
                if history.history.get("accuracy")
                else "N/A"
            )
            final_val_acc = (
                history.history.get("val_accuracy", [])[-1]
                if history.history.get("val_accuracy")
                else "N/A"
            )
            final_train_loss = (
                history.history.get("loss", [])[-1]
                if history.history.get("loss")
                else "N/A"
            )
            final_val_loss = (
                history.history.get("val_loss", [])[-1]
                if history.history.get("val_loss")
                else "N/A"
            )

            log_file.write(
                f"Final Training Accuracy: {final_train_acc:.4f}\n"
                if isinstance(final_train_acc, float)
                else f"Final Training Accuracy: {final_train_acc}\n"
            )
            log_file.write(
                f"Final Validation Accuracy: {final_val_acc:.4f}\n"
                if isinstance(final_val_acc, float)
                else f"Final Validation Accuracy: {final_val_acc}\n"
            )
            log_file.write(
                f"Final Training Loss: {final_train_loss:.4f}\n"
                if isinstance(final_train_loss, float)
                else f"Final Training Loss: {final_train_loss}\n"
            )
            log_file.write(
                f"Final Validation Loss: {final_val_loss:.4f}\n"
                if isinstance(final_val_loss, float)
                else f"Final Validation Loss: {final_val_loss}\n"
            )

        # Comparison summary
        log_file.write("\n" + "=" * 60 + "\n")
        log_file.write("COMPARISON SUMMARY\n")
        log_file.write("=" * 60 + "\n\n")

        if TRAINING_SET == "classic":
            log_file.write("Training Data: COCO Dataset")
            if USE_STREAMING:
                log_file.write(" (streamed from API)\n")
            else:
                log_file.write("\n")
            log_file.write("Benchmark Data: User Photos (NOT used in training)\n\n")
        elif TRAINING_SET == "alternative":
            log_file.write("Training Data: User Photos\n")
            log_file.write("Benchmark Data: COCO Dataset (NOT used in training)\n\n")
        else:
            log_file.write(f"Training Data: Combined ({TRAINING_SET})\n")
            log_file.write("Benchmark Data: Independent dataset\n\n")

        if not USE_STREAMING and test_gen is not None and test_accuracy is not None:
            log_file.write(f"Test Set Accuracy: {test_accuracy:.2%}\n")
            if raw_results["overall"]:
                log_file.write(
                    f"Benchmark Accuracy: {raw_results['overall']['accuracy']:.2%}\n"
                )
                log_file.write(
                    f"\nGeneralization Gap: {abs(test_accuracy - raw_results['overall']['accuracy']):.2%}\n"
                )
        elif raw_results["overall"]:
            log_file.write(
                f"Benchmark Accuracy: {raw_results['overall']['accuracy']:.2%}\n"
            )

        log_file.write("\nNote: Benchmark data is independent from training data.\n")
        if TRAINING_SET == "classic":
            log_file.write(
                "      Lower accuracy on user photos indicates domain shift from COCO to your specific photos.\n"
            )
        elif TRAINING_SET == "alternative":
            log_file.write(
                "      Lower accuracy on COCO indicates domain shift from your photos to general dataset.\n"
            )

    print(f"\nTraining log saved to: {log_path}")

    # Save model
    model_ext = ".pkl" if MODEL_FORMAT == "pickle" else ".keras"
    model_filename = f"{classifier_type}_classifier_{timestamp}{model_ext}"
    model_path = os.path.join(MODEL_DIR, model_filename)

    print(f"\nSaving model to {model_path}")
    classifier.save(model_path)
    print(f"✓ Model saved successfully!")

    # Also save as 'latest'
    latest_path = os.path.join(
        MODEL_DIR, f"{classifier_type}_classifier_latest{model_ext}"
    )
    classifier.save(latest_path)
    print(f"✓ Also saved as {latest_path}")

    # Save results as JSON
    results_path = os.path.join(log_dir, f"results_{timestamp}.json")
    results_data = {
        "timestamp": timestamp,
        "classifier": classifier_type,
        "config": {
            "classes": CLASS_NAMES,
            "image_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
        },
        "organized_test": {
            "accuracy": float(test_accuracy)
            if not USE_STREAMING and test_gen is not None and test_accuracy is not None
            else None,
            "loss": float(test_loss)
            if not USE_STREAMING and test_gen is not None and test_loss is not None
            else None,
            "confusion_matrix": test_cm.tolist() if test_cm is not None else None,
        },
        "raw_data": raw_results,
        "model_path": model_path,
    }

    with open(results_path, "w") as f:
        json.dump(results_data, f, indent=2)

    print(f"✓ Results saved to: {results_path}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\nSummary:")
    print(f"  Model: {model_path}")
    print(f"  Log: {log_path}")
    print(f"  Results: {results_path}")
    print(f"  Training Set: {TRAINING_SET}")
    print(f"\nPerformance:")
    if not USE_STREAMING and test_gen is not None and test_accuracy is not None:
        print(f"  Test Set Accuracy: {test_accuracy:.2%}")
    if raw_results["overall"]:
        if TRAINING_SET == "classic":
            print(f"  User Photos Benchmark: {raw_results['overall']['accuracy']:.2%}")
            print(f"\n  Note: User photos were NOT used in training")
        elif TRAINING_SET == "alternative":
            print(f"  COCO Benchmark: {raw_results['overall']['accuracy']:.2%}")
            print(f"\n  Note: COCO data was NOT used in training")
        else:
            print(f"  Benchmark: {raw_results['overall']['accuracy']:.2%}")
        print(f"        Independent benchmark evaluates generalization")
    print("=" * 60)

    return classifier, history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train image classifier")
    parser.add_argument(
        "--classifier",
        type=str,
        default="cnn",
        choices=[
            "cnn",
            "yolo",
            "decision_tree",
            "dt",
            "decision_tree_exif",
            "dt_exif",
            "regression_exif",
            "reg_exif",
            "ensemble",
            "meta_ensemble",
            "meta",
            "weighted_ensemble",
            "weighted",
            "transfer",
            "resnet50",
            "vgg16",
            "mobilenetv2",
            "efficientnetb0",
        ],
        help="Type of classifier to use: 'cnn', 'decision_tree'/'dt', 'decision_tree_exif'/'dt_exif', 'regression_exif'/'reg_exif' (regression with EXIF), 'ensemble' (fixed), 'meta_ensemble'/'meta' (learned), 'weighted_ensemble'/'weighted' (CNN+YOLO+RegEXIF), 'transfer'/model name, or 'yolo' (default: cnn)",
    )

    args = parser.parse_args()

    try:
        train_classifier(classifier_type=args.classifier)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback

        traceback.print_exc()
