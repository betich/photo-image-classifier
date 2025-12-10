"""Benchmark script to evaluate trained models on test images."""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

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
from classifiers.regression_exif_classifier import RegressionEXIFClassifier
from classifiers.transfer_learning_classifier import TransferLearningClassifier
from classifiers.weighted_ensemble_classifier import WeightedEnsembleClassifier
from classifiers.yolo_face_classifier import YOLOFaceClassifier
from config import (
    CLASS_NAMES,
    IMG_SIZE,
    INPUT_SHAPE,
    MODEL_DIR,
    NUM_CLASSES,
    TRAINING_SET,
)


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Load and preprocess an image for prediction.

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


def load_classifier(classifier_type: str, model_path: str = None):
    """Load a trained classifier.

    Args:
        classifier_type: Type of classifier
        model_path: Path to model file (optional)

    Returns:
        Loaded classifier instance
    """
    config = {
        "input_shape": INPUT_SHAPE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }

    # YOLO doesn't need a saved model
    if classifier_type.lower() == "yolo":
        classifier = YOLOFaceClassifier(config)
        classifier.build()
        return classifier

    # Find model if not specified
    if model_path is None:
        pkl_path = os.path.join(MODEL_DIR, f"{classifier_type}_classifier_latest.pkl")
        keras_path = os.path.join(
            MODEL_DIR, f"{classifier_type}_classifier_latest.keras"
        )

        if os.path.exists(pkl_path):
            model_path = pkl_path
        elif os.path.exists(keras_path):
            model_path = keras_path
        else:
            raise FileNotFoundError(
                f"No model found for {classifier_type}. Please train the model first."
            )

    # Load appropriate classifier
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
    elif classifier_type.lower() in ["decision_tree", "dt"]:
        classifier = DecisionTreeImageClassifier(config)
    elif classifier_type.lower() in ["decision_tree_exif", "dt_exif"]:
        classifier = DecisionTreeEXIFClassifier(config)
    elif classifier_type.lower() in ["regression_exif", "reg_exif"]:
        classifier = RegressionEXIFClassifier(config)
    elif classifier_type.lower() == "ensemble":
        classifier = EnsembleClassifier(config)
    elif classifier_type.lower() in ["weighted_ensemble", "weighted"]:
        classifier = WeightedEnsembleClassifier(config)
        # Weighted ensemble needs to build its sub-classifiers before loading
        classifier.build()
    elif classifier_type.lower() in [
        "transfer",
        "resnet50",
        "vgg16",
        "mobilenetv2",
        "efficientnetb0",
    ]:
        if classifier_type.lower() == "transfer":
            config["base_model"] = "resnet50"
        else:
            config["base_model"] = classifier_type.lower()
        classifier = TransferLearningClassifier(config)
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")

    classifier.load(model_path)
    return classifier


def benchmark_classifier(
    classifier, classifier_name: str, test_images: dict, verbose: bool = True
):
    """Benchmark a single classifier on test images.

    Args:
        classifier: Classifier instance
        classifier_name: Name of the classifier
        test_images: Dict of {image_path: true_label}
        verbose: Whether to print detailed results

    Returns:
        Dictionary with benchmark results
    """
    if verbose:
        print(f"\n{'=' * 80}")
        print(f"BENCHMARKING: {classifier_name.upper()}")
        print(f"{'=' * 80}")

    predictions = []
    true_labels = []
    confidences = []
    inference_times = []

    correct = 0
    total = len(test_images)

    for i, (image_path, true_label) in enumerate(test_images.items(), 1):
        try:
            # Load and preprocess image
            img_array = load_and_preprocess_image(image_path)

            # Measure inference time
            start_time = time.time()
            # Pass image path for EXIF-aware classifiers
            if hasattr(classifier, "extract_exif_metadata"):
                predicted_class, confidence = classifier.predict(img_array, image_path)
            else:
                predicted_class, confidence = classifier.predict(img_array)
            inference_time = (time.time() - start_time) * 1000  # Convert to ms

            # Store results
            predictions.append(predicted_class)
            true_labels.append(true_label)
            confidences.append(confidence)
            inference_times.append(inference_time)

            is_correct = predicted_class == true_label
            if is_correct:
                correct += 1

            if verbose and (i % 10 == 0 or i == total):
                print(
                    f"  Progress: {i}/{total} | Accuracy: {correct / i:.2%} | "
                    f"Avg Time: {np.mean(inference_times):.2f}ms"
                )

        except Exception as e:
            print(f"  Error processing {image_path}: {e}")
            continue

    # Calculate metrics
    accuracy = correct / total
    avg_inference_time = np.mean(inference_times)
    avg_confidence = np.mean(confidences)

    # Confusion matrix
    label_to_idx = {label: idx for idx, label in enumerate(CLASS_NAMES)}
    true_indices = [label_to_idx[label] for label in true_labels]
    pred_indices = [label_to_idx[pred] for pred in predictions]

    cm = confusion_matrix(true_indices, pred_indices)

    # Per-class metrics
    report = classification_report(
        true_indices,
        pred_indices,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    # Detailed results
    results = {
        "classifier": classifier_name,
        "total_images": total,
        "correct": correct,
        "accuracy": accuracy,
        "avg_confidence": avg_confidence,
        "avg_inference_time_ms": avg_inference_time,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "per_image_results": [
            {
                "image": img_path,
                "true_label": true_label,
                "predicted": pred,
                "confidence": conf,
                "correct": pred == true_label,
                "inference_time_ms": inf_time,
            }
            for img_path, true_label, pred, conf, inf_time in zip(
                test_images.keys(),
                true_labels,
                predictions,
                confidences,
                inference_times,
            )
        ],
    }

    if verbose:
        print(f"\n{classifier_name} Results:")
        print(f"  Accuracy: {accuracy:.2%} ({correct}/{total})")
        print(f"  Avg Confidence: {avg_confidence:.2%}")
        print(f"  Avg Inference Time: {avg_inference_time:.2f}ms")
        print(f"\nConfusion Matrix:")
        print(f"  {'':>12} " + " ".join(f"{c:>12}" for c in CLASS_NAMES))
        for i, row in enumerate(cm):
            print(f"  {CLASS_NAMES[i]:>12} " + " ".join(f"{val:>12}" for val in row))

        print(f"\nPer-Class Metrics:")
        for class_name in CLASS_NAMES:
            if class_name in report:
                metrics = report[class_name]
                print(f"  {class_name}:")
                print(f"    Precision: {metrics['precision']:.2%}")
                print(f"    Recall: {metrics['recall']:.2%}")
                print(f"    F1-Score: {metrics['f1-score']:.2%}")

    return results


def collect_test_images(test_dir: str = None):
    """Collect test images from directory.

    Args:
        test_dir: Directory containing test images (default: data/raw)

    Returns:
        Dict of {image_path: true_label}
    """
    if test_dir is None:
        from config import RAW_DATA_DIR

        test_dir = RAW_DATA_DIR

    test_images = {}

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(test_dir, class_name)

        if not os.path.exists(class_dir):
            print(f"Warning: Directory not found: {class_dir}")
            continue

        image_files = [
            f
            for f in os.listdir(class_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif"))
        ]

        for img_file in image_files:
            img_path = os.path.join(class_dir, img_file)
            test_images[img_path] = class_name

    return test_images


def benchmark_all_models(
    test_dir: str = None, classifiers: list = None, save_results: bool = True
):
    """Benchmark all available models.

    Args:
        test_dir: Directory containing test images
        classifiers: List of classifier types to benchmark (None = all)
        save_results: Whether to save results to JSON

    Returns:
        Dictionary with all benchmark results
    """
    print("=" * 80)
    print("MODEL BENCHMARKING")
    print("=" * 80)
    print(f"\nTraining Set Mode: {TRAINING_SET}")
    if TRAINING_SET == "classic":
        print("  (Models trained on COCO, benchmarking on user photos)")
    elif TRAINING_SET == "alternative":
        print("  (Models trained on user photos, benchmarking on COCO)")
    else:
        print(f"  (Models trained on {TRAINING_SET})")

    # Collect test images
    test_images = collect_test_images(test_dir)

    if not test_images:
        print("ERROR: No test images found!")
        print(f"Please add images to data/raw/portrait and data/raw/landscape")
        return None

    print(f"\nTest Images: {len(test_images)}")
    for class_name in CLASS_NAMES:
        count = sum(1 for label in test_images.values() if label == class_name)
        print(f"  {class_name}: {count}")

    # Default classifiers to benchmark
    if classifiers is None:
        classifiers = [
            "cnn",
            "cnn_ft1",
            "cnn_ft2",
            "cnn_ft3",
            "cnn_regression",
            "decision_tree",
            "decision_tree_exif",
            "regression_exif",
            "ensemble",
            "weighted_ensemble",
            "yolo",
        ]

    all_results = {}

    # Benchmark each classifier
    for classifier_type in classifiers:
        try:
            # Check if model exists
            if classifier_type.lower() != "yolo":
                pkl_path = os.path.join(
                    MODEL_DIR, f"{classifier_type}_classifier_latest.pkl"
                )
                keras_path = os.path.join(
                    MODEL_DIR, f"{classifier_type}_classifier_latest.keras"
                )

                if not os.path.exists(pkl_path) and not os.path.exists(keras_path):
                    print(f"\n⚠ Skipping {classifier_type}: No trained model found")
                    continue

            # Load classifier
            print(f"\nLoading {classifier_type} classifier...")
            classifier = load_classifier(classifier_type)

            # Benchmark
            results = benchmark_classifier(
                classifier, classifier_type, test_images, verbose=True
            )

            all_results[classifier_type] = results

        except Exception as e:
            print(f"\n❌ Error benchmarking {classifier_type}: {e}")
            import traceback

            traceback.print_exc()
            continue

    # Generate comparison summary
    if len(all_results) > 1:
        print("\n" + "=" * 80)
        print("COMPARISON SUMMARY")
        print("=" * 80)

        sorted_results = sorted(
            all_results.items(), key=lambda x: x[1]["accuracy"], reverse=True
        )

        print(
            f"\n{'Rank':<6} {'Model':<20} {'Accuracy':<12} {'Avg Conf':<12} {'Avg Time (ms)':<15}"
        )
        print("-" * 80)

        for rank, (name, results) in enumerate(sorted_results, 1):
            print(
                f"{rank:<6} {results['classifier']:<20} "
                f"{results['accuracy']:<12.2%} "
                f"{results['avg_confidence']:<12.2%} "
                f"{results['avg_inference_time_ms']:<15.2f}"
            )

        # Best model
        best_model = sorted_results[0]
        print(f"\n🏆 Best Model: {best_model[0].upper()}")
        print(f"   Accuracy: {best_model[1]['accuracy']:.2%}")
        print(f"   Speed: {best_model[1]['avg_inference_time_ms']:.2f}ms per image")

    # Save results
    if save_results and all_results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = os.path.join(MODEL_DIR, "logs", f"benchmark_{timestamp}.json")

        os.makedirs(os.path.join(MODEL_DIR, "logs"), exist_ok=True)

        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"\n✓ Results saved to: {results_path}")

    print("\n" + "=" * 80)
    print("BENCHMARKING COMPLETE!")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark trained models")
    parser.add_argument(
        "--test-dir",
        type=str,
        default=None,
        help="Directory containing test images (default: data/raw)",
    )
    parser.add_argument(
        "--classifiers",
        type=str,
        nargs="+",
        default=None,
        help="Specific classifiers to benchmark (default: all available)",
    )
    parser.add_argument(
        "--no-save", action="store_true", help="Don't save results to JSON file"
    )

    args = parser.parse_args()

    try:
        benchmark_all_models(
            test_dir=args.test_dir,
            classifiers=args.classifiers,
            save_results=not args.no_save,
        )
    except Exception as e:
        print(f"\n❌ Error during benchmarking: {e}")
        import traceback

        traceback.print_exc()
