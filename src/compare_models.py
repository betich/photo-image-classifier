"""Script to train and compare all classification models."""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from train import (
    create_data_generators,
    evaluate_on_raw_data,
    load_and_preprocess_image,
)
from classifiers.cnn_classifier import CNNClassifier
from classifiers.cnn_finetuned_classifier import CNNFineTuned1, CNNFineTuned2, CNNFineTuned3, CNNRegressionHybrid
from classifiers.decision_tree_classifier import DecisionTreeImageClassifier
from classifiers.ensemble_classifier import EnsembleClassifier
from classifiers.yolo_face_classifier import YOLOFaceClassifier
from classifiers.transfer_learning_classifier import TransferLearningClassifier
from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    IMG_SIZE,
    INPUT_SHAPE,
    LEARNING_RATE,
    MODEL_DIR,
    NUM_CLASSES,
    ORGANIZED_DATA_DIR,
    RAW_DATA_DIR,
)


def train_and_evaluate_model(
    classifier_name, classifier, train_gen, val_gen, test_gen, epochs
):
    """Train and evaluate a single model.

    Args:
        classifier_name: Name of the classifier
        classifier: Classifier instance
        train_gen: Training data generator
        val_gen: Validation data generator
        test_gen: Test data generator
        epochs: Number of training epochs

    Returns:
        Dictionary with evaluation results
    """
    print("\n" + "=" * 80)
    print(f"TRAINING: {classifier_name.upper()}")
    print("=" * 80)

    # Build model
    classifier.build()

    # Train model
    history = classifier.train(train_gen, val_gen, epochs)

    # Evaluate on test set
    print(f"\nEvaluating {classifier_name} on test set...")
    test_loss, test_accuracy = (
        classifier.evaluate(test_gen)
        if hasattr(classifier, "evaluate")
        else (None, None)
    )

    if test_loss is None:
        # Fallback for models without evaluate method
        test_gen.reset()
        test_loss, test_accuracy = classifier.model.evaluate(test_gen, verbose=1)

    # Get predictions for confusion matrix
    test_gen.reset()
    predictions = classifier.model.predict(test_gen, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_gen.classes[: len(predicted_classes)]

    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)

    # Classification report
    report = classification_report(
        true_classes, predicted_classes, target_names=CLASS_NAMES, output_dict=True
    )

    results = {
        "classifier": classifier_name,
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "training_history": {
            "final_train_acc": history.history["accuracy"][-1]
            if hasattr(history, "history")
            else history.get("accuracy", [0])[-1],
            "final_val_acc": history.history["val_accuracy"][-1]
            if hasattr(history, "history")
            else history.get("val_accuracy", [0])[-1],
        },
    }

    print(f"\n{classifier_name} Results:")
    print(f"  Test Accuracy: {test_accuracy:.4f}")
    print(f"  Test Loss: {test_loss:.4f}")

    return results, classifier


def compare_all_models(
    epochs=10, include_yolo=True, include_ensemble=True, include_transfer=True
):
    """Train and compare all available models.

    Args:
        epochs: Number of training epochs
        include_yolo: Whether to include YOLO (doesn't require training)
        include_ensemble: Whether to include ensemble model (trains both CNN and DT)
        include_transfer: Whether to include transfer learning model

    Returns:
        Dictionary with comparison results
    """
    print("=" * 80)
    print("MULTI-MODEL COMPARISON")
    print("=" * 80)
    print(f"Epochs: {epochs}")
    print(f"Image Size: {IMG_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Classes: {CLASS_NAMES}")
    print()

    # Check data availability
    if not os.path.exists(os.path.join(ORGANIZED_DATA_DIR, "train")):
        print("ERROR: COCO dataset not found!")
        print("Please run: poetry run python src/prepare_coco.py")
        return None

    # Create data generators
    print("Creating data generators...")
    train_gen, val_gen, test_gen = create_data_generators()

    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")

    # Configuration for all models
    config = {
        "input_shape": INPUT_SHAPE,
        "num_classes": NUM_CLASSES,
        "learning_rate": LEARNING_RATE,
        "class_names": CLASS_NAMES,
    }

    all_results = {}
    trained_models = {}

    # 1. Train CNN
    train_gen.reset()
    val_gen.reset()
    test_gen.reset()

    cnn = CNNClassifier(config)
    cnn_results, cnn_model = train_and_evaluate_model(
        "CNN", cnn, train_gen, val_gen, test_gen, epochs
    )
    all_results["cnn"] = cnn_results
    trained_models["cnn"] = cnn_model

    # 2. Train Decision Tree
    train_gen.reset()
    val_gen.reset()
    test_gen.reset()

    dt = DecisionTreeImageClassifier(config)
    dt_results, dt_model = train_and_evaluate_model(
        "Decision_Tree", dt, train_gen, val_gen, test_gen, epochs
    )
    all_results["decision_tree"] = dt_results
    trained_models["decision_tree"] = dt_model

    # 3. Train Ensemble (if requested)
    if include_ensemble:
        train_gen.reset()
        val_gen.reset()
        test_gen.reset()

        ensemble = EnsembleClassifier(config)
        ensemble_results, ensemble_model = train_and_evaluate_model(
            "Ensemble", ensemble, train_gen, val_gen, test_gen, epochs
        )
        all_results["ensemble"] = ensemble_results
        trained_models["ensemble"] = ensemble_model

    # 4. Train Transfer Learning (if requested)
    if include_transfer:
        train_gen.reset()
        val_gen.reset()
        test_gen.reset()

        transfer_config = config.copy()
        transfer_config["base_model"] = "resnet50"
        transfer_config["fine_tune"] = True
        transfer_config["fine_tune_at"] = 100

        transfer = TransferLearningClassifier(transfer_config)
        transfer_results, transfer_model = train_and_evaluate_model(
            "Transfer_Learning_ResNet50", transfer, train_gen, val_gen, test_gen, epochs
        )
        all_results["transfer_learning"] = transfer_results
        trained_models["transfer_learning"] = transfer_model

    # 5. Evaluate YOLO (if requested - no training needed)
    if include_yolo:
        print("\n" + "=" * 80)
        print("EVALUATING: YOLO (Face Detection - No Training Required)")
        print("=" * 80)

        yolo = YOLOFaceClassifier(config)
        yolo.build()

        # Evaluate on test set
        test_gen.reset()
        correct = 0
        total = 0
        predictions_list = []
        true_list = []

        for i in range(len(test_gen)):
            batch_x, batch_y = test_gen[i]
            batch_labels = np.argmax(batch_y, axis=1)

            for img, label in zip(batch_x, batch_labels):
                pred_class, conf = yolo.predict(img)
                pred_idx = CLASS_NAMES.index(pred_class)

                predictions_list.append(pred_idx)
                true_list.append(label)

                if pred_idx == label:
                    correct += 1
                total += 1

        yolo_accuracy = correct / total

        cm = confusion_matrix(true_list, predictions_list)
        report = classification_report(
            true_list, predictions_list, target_names=CLASS_NAMES, output_dict=True
        )

        yolo_results = {
            "classifier": "YOLO_Face_Detection",
            "test_accuracy": yolo_accuracy,
            "test_loss": 1 - yolo_accuracy,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "training_history": {
                "note": "No training required - uses pre-trained face detection"
            },
        }

        all_results["yolo"] = yolo_results

        print(f"\nYOLO Results:")
        print(f"  Test Accuracy: {yolo_accuracy:.4f}")

    # Generate comparison summary
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    sorted_results = sorted(
        all_results.items(), key=lambda x: x[1]["test_accuracy"], reverse=True
    )

    print(f"\n{'Rank':<6} {'Model':<30} {'Accuracy':<12} {'Loss':<12}")
    print("-" * 80)

    for rank, (name, results) in enumerate(sorted_results, 1):
        print(
            f"{rank:<6} {results['classifier']:<30} {results['test_accuracy']:<12.4f} {results['test_loss']:<12.4f}"
        )

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(MODEL_DIR, "logs", f"comparison_{timestamp}.json")

    os.makedirs(os.path.join(MODEL_DIR, "logs"), exist_ok=True)

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✓ Comparison results saved to: {results_path}")

    # Save all models
    print("\nSaving trained models...")
    for name, model in trained_models.items():
        model_path = os.path.join(MODEL_DIR, f"{name}_comparison_{timestamp}.pkl")
        model.save(model_path)
        print(f"  ✓ Saved {name} to {model_path}")

    print("\n" + "=" * 80)
    print("COMPARISON COMPLETE!")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare all classification models")
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs (default: 10)"
    )
    parser.add_argument(
        "--no-yolo", action="store_true", help="Exclude YOLO from comparison"
    )
    parser.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Exclude ensemble model from comparison",
    )
    parser.add_argument(
        "--no-transfer",
        action="store_true",
        help="Exclude transfer learning from comparison",
    )

    args = parser.parse_args()

    try:
        compare_all_models(
            epochs=args.epochs,
            include_yolo=not args.no_yolo,
            include_ensemble=not args.no_ensemble,
            include_transfer=not args.no_transfer,
        )
    except Exception as e:
        print(f"\nError during comparison: {e}")
        import traceback

        )
    except Exception as e:
        print(f"\nError during comparison: {e}")
        import traceback
        traceback.print_exc()
