"""Prediction script for image classification."""

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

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
from classifiers.yolo_face_classifier import YOLOFaceClassifier
from config import CLASS_NAMES, IMG_SIZE, INPUT_SHAPE, MODEL_DIR, NUM_CLASSES


def load_and_preprocess_image(
    image_path: str, target_size: tuple = IMG_SIZE
) -> np.ndarray:
    """Load and preprocess an image for prediction.

    Args:
        image_path: Path to the image file
        target_size: Target size (width, height) for the image

    Returns:
        Preprocessed image array
    """
    try:
        # Load image
        img = Image.open(image_path)

        # Convert to RGB if necessary
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize
        img = img.resize(target_size, Image.LANCZOS)

        # Convert to array and normalize
        img_array = np.array(img, dtype=np.float32)
        img_array = img_array / 255.0

        return img_array

    except Exception as e:
        raise ValueError(f"Error loading image {image_path}: {e}")


def predict_image(
    image_path: str, model_path: Optional[str] = None, classifier_type: str = "cnn"
) -> tuple:
    """Predict class of an image.

    Args:
        image_path: Path to the image to classify
        model_path: Path to the trained model (optional, uses latest if not provided)
        classifier_type: Type of classifier ('cnn', 'yolo')

    Returns:
        Tuple of (predicted_class, confidence)
    """
    config = {
        "input_shape": INPUT_SHAPE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }

    # YOLO classifier doesn't need a saved model - it uses pre-trained face detection
    if classifier_type.lower() == "yolo":
        print("Using YOLO face detection classifier (no training required)...")
        classifier = YOLOFaceClassifier(config)
        classifier.build()
    else:
        # CNN and other classifiers need a saved model
        if model_path is None:
            # Try pickle first, then Keras
            pkl_path = os.path.join(
                MODEL_DIR, f"{classifier_type}_classifier_latest.pkl"
            )
            keras_path = os.path.join(
                MODEL_DIR, f"{classifier_type}_classifier_latest.keras"
            )

            if os.path.exists(pkl_path):
                model_path = pkl_path
            elif os.path.exists(keras_path):
                model_path = keras_path
            else:
                raise FileNotFoundError(
                    f"No model found in {MODEL_DIR}. "
                    f"Please train a model first using train.py"
                )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                f"Please train a model first using train.py"
            )

        print(f"Loading model from {model_path}...")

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
        elif (
            classifier_type.lower() == "decision_tree"
            or classifier_type.lower() == "dt"
        ):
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
            classifier_type.lower() == "meta_ensemble"
            or classifier_type.lower() == "meta"
        ):
            classifier = MetaEnsembleClassifier(config)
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

    # Load and preprocess image
    print(f"Loading image from {image_path}...")
    img_array = load_and_preprocess_image(image_path)

    # Make prediction (pass image path for EXIF classifiers)
    print("Making prediction...")
    if hasattr(classifier, "extract_exif_metadata"):
        # EXIF-aware classifier
        predicted_class, confidence = classifier.predict(img_array, image_path)
    else:
        predicted_class, confidence = classifier.predict(img_array)

    return predicted_class, confidence


def main():
    """Main function for command-line interface."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Predict image class (portrait vs landscape)"
    )
    parser.add_argument(
        "--image", type=str, required=True, help="Path to the image file to classify"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to the trained model (optional, uses latest if not provided)",
    )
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
            "transfer",
            "resnet50",
            "vgg16",
            "mobilenetv2",
            "efficientnetb0",
        ],
        help="Type of classifier: 'cnn', 'decision_tree'/'dt', 'decision_tree_exif'/'dt_exif', 'regression_exif'/'reg_exif' (regression), 'ensemble' (fixed), 'meta_ensemble'/'meta' (learned), 'transfer'/model, or 'yolo' (default: cnn)",
    )

    args = parser.parse_args()

    # Check if image exists
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        sys.exit(1)

    try:
        # Make prediction
        predicted_class, confidence = predict_image(
            image_path=args.image,
            model_path=args.model,
            classifier_type=args.classifier,
        )

        # Display results
        print("\n" + "=" * 60)
        print("PREDICTION RESULTS")
        print("=" * 60)
        print(f"Image: {args.image}")
        print(f"Predicted Class: {predicted_class.upper()}")
        print(f"Confidence: {confidence:.2%}")
        print("=" * 60)

        # Show all class probabilities if using CNN
        if args.classifier.lower() == "cnn":
            config = {
                "input_shape": INPUT_SHAPE,
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
            }
            classifier = CNNClassifier(config)

            model_path = args.model or os.path.join(
                MODEL_DIR, f"{args.classifier}_classifier_latest.keras"
            )
            classifier.load(model_path)

            img_array = load_and_preprocess_image(args.image)
            img_array = np.expand_dims(img_array, axis=0)
            predictions = classifier.model.predict(img_array, verbose=0)

            print("\nAll class probabilities:")
            for i, class_name in enumerate(CLASS_NAMES):
                prob = predictions[0][i]
                print(f"  {class_name}: {prob:.2%}")

    except Exception as e:
        print(f"\nError during prediction: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
