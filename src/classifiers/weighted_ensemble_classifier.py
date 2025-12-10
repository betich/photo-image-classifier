"""Weighted Ensemble Classifier combining CNN, YOLO, and Regression EXIF."""

import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier
from classifiers.cnn_classifier import CNNClassifier
from classifiers.regression_exif_classifier import RegressionEXIFClassifier
from classifiers.yolo_face_classifier import YOLOFaceClassifier


class WeightedEnsembleClassifier(BaseClassifier):
    """Ensemble that combines CNN, YOLO, and Regression EXIF with learnable weights.

    This meta-ensemble learns optimal weights for combining predictions from:
    - CNN: General image features
    - YOLO: Face detection-based classification
    - Regression EXIF: EXIF metadata + image features

    Weights are learned during training to optimize ensemble performance.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize weighted ensemble classifier.

        Args:
            config: Configuration dictionary with keys:
                - input_shape: Input image shape
                - num_classes: Number of classes
                - class_names: List of class names
        """
        super().__init__(config)

        # Store config attributes
        self.class_names = config.get("class_names", ["portrait", "landscape"])
        self.num_classes = config.get("num_classes", 2)
        self.input_shape = config.get("input_shape", (150, 150, 3))

        # Initialize base classifiers
        self.cnn_classifier = CNNClassifier(config)
        self.yolo_classifier = YOLOFaceClassifier(config)
        self.regression_exif_classifier = RegressionEXIFClassifier(config)

        # Learnable weights (will be optimized during training)
        self.weights = {"cnn": 1.0, "yolo": 1.0, "regression_exif": 1.0}

        # Track which models are actually available
        self.available_models = []

    def build(self):
        """Build all ensemble models."""
        print("\nBuilding Weighted Ensemble Classifier...")
        print("=" * 60)

        # Build CNN
        try:
            print("\n1. Building CNN...")
            self.cnn_classifier.build()
            self.available_models.append("cnn")
            print("✓ CNN ready")
        except Exception as e:
            print(f"✗ CNN failed: {e}")

        # Build YOLO
        try:
            print("\n2. Building YOLO...")
            self.yolo_classifier.build()
            self.available_models.append("yolo")
            print("✓ YOLO ready")
        except Exception as e:
            print(f"✗ YOLO failed: {e}")

        # Build Regression EXIF
        try:
            print("\n3. Building Regression EXIF...")
            self.regression_exif_classifier.build()
            self.available_models.append("regression_exif")
            print("✓ Regression EXIF ready")
        except Exception as e:
            print(f"✗ Regression EXIF failed: {e}")

        print("\n" + "=" * 60)
        print(f"Ensemble initialized with {len(self.available_models)} models:")
        for model in self.available_models:
            print(f"  - {model}")
        print("=" * 60)

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train all ensemble models and learn optimal weights.

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs
            **kwargs: Additional training parameters

        Returns:
            Training history
        """
        print("\n" + "=" * 60)
        print("TRAINING WEIGHTED ENSEMBLE")
        print("=" * 60)

        histories = {}

        # Train CNN
        if "cnn" in self.available_models:
            print("\n" + "-" * 60)
            print("Training CNN...")
            print("-" * 60)
            try:
                history = self.cnn_classifier.train(
                    train_generator, validation_generator, epochs, **kwargs
                )
                histories["cnn"] = history
                print("✓ CNN training complete")
            except Exception as e:
                print(f"✗ CNN training failed: {e}")
                self.available_models.remove("cnn")

        # Train YOLO (doesn't need training, just initialize)
        if "yolo" in self.available_models:
            print("\n" + "-" * 60)
            print("YOLO (pre-trained, no training needed)")
            print("-" * 60)
            print("✓ YOLO ready")

        # Train Regression EXIF
        if "regression_exif" in self.available_models:
            print("\n" + "-" * 60)
            print("Training Regression EXIF...")
            print("-" * 60)
            try:
                history = self.regression_exif_classifier.train(
                    train_generator, validation_generator, epochs, **kwargs
                )
                histories["regression_exif"] = history
                print("✓ Regression EXIF training complete")
            except Exception as e:
                print(f"✗ Regression EXIF training failed: {e}")
                self.available_models.remove("regression_exif")

        # Learn optimal weights on validation data
        print("\n" + "=" * 60)
        print("LEARNING OPTIMAL ENSEMBLE WEIGHTS")
        print("=" * 60)
        self._learn_weights(validation_generator)

        return histories

    def _learn_weights(self, validation_generator: Any):
        """Learn optimal weights for ensemble using validation data.

        Args:
            validation_generator: Validation data generator
        """
        if len(self.available_models) == 0:
            print("No models available for weight learning")
            return

        print("\nCollecting predictions from all models...")

        # Collect predictions from all models
        predictions = {model: [] for model in self.available_models}
        true_labels = []

        validation_generator.reset()
        steps = min(10, validation_generator.samples // validation_generator.batch_size)

        for i in range(steps):
            try:
                batch_x, batch_y = next(validation_generator)
                true_labels.extend(np.argmax(batch_y, axis=1))

                for img in batch_x:
                    # Get predictions from each model
                    if "cnn" in self.available_models:
                        _, conf = self.cnn_classifier.predict(img)
                        predictions["cnn"].append(conf)

                    if "yolo" in self.available_models:
                        _, conf = self.yolo_classifier.predict(img)
                        predictions["yolo"].append(conf)

                    if "regression_exif" in self.available_models:
                        _, conf = self.regression_exif_classifier.predict(img)
                        predictions["regression_exif"].append(conf)

            except Exception as e:
                print(f"Warning: Error in batch {i}: {e}")
                continue

        if len(true_labels) == 0:
            print("Warning: No validation data available, using equal weights")
            return

        # Try different weight combinations using grid search
        print("\nOptimizing weights...")
        best_accuracy = 0
        best_weights = self.weights.copy()

        # Grid search over weights (simplified)
        weight_options = [0.5, 1.0, 1.5, 2.0]

        for w_cnn in weight_options if "cnn" in self.available_models else [0]:
            for w_yolo in weight_options if "yolo" in self.available_models else [0]:
                for w_reg in (
                    weight_options
                    if "regression_exif" in self.available_models
                    else [0]
                ):
                    # Test this weight combination
                    test_weights = {
                        "cnn": w_cnn,
                        "yolo": w_yolo,
                        "regression_exif": w_reg,
                    }

                    # Calculate ensemble predictions
                    ensemble_preds = []
                    for i in range(len(true_labels)):
                        weighted_sum = 0
                        total_weight = 0

                        if "cnn" in self.available_models:
                            weighted_sum += predictions["cnn"][i] * w_cnn
                            total_weight += w_cnn
                        if "yolo" in self.available_models:
                            weighted_sum += predictions["yolo"][i] * w_yolo
                            total_weight += w_yolo
                        if "regression_exif" in self.available_models:
                            weighted_sum += predictions["regression_exif"][i] * w_reg
                            total_weight += w_reg

                        ensemble_conf = (
                            weighted_sum / total_weight if total_weight > 0 else 0.5
                        )
                        ensemble_preds.append(1 if ensemble_conf > 0.5 else 0)

                    # Calculate accuracy
                    accuracy = np.mean(
                        np.array(ensemble_preds) == np.array(true_labels)
                    )

                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_weights = test_weights.copy()

        self.weights = best_weights

        print(f"\n✓ Optimal weights found (validation accuracy: {best_accuracy:.2%}):")
        for model, weight in self.weights.items():
            if model in self.available_models:
                print(f"  {model}: {weight:.2f}")

    def predict(self, image: np.ndarray, image_path: str = None) -> Tuple[str, float]:
        """Make prediction using weighted ensemble.

        Args:
            image: Preprocessed image array
            image_path: Optional path to original image (for EXIF data)

        Returns:
            Tuple of (predicted_class_name, confidence)
        """
        if len(self.available_models) == 0:
            raise ValueError("No models available in ensemble")

        weighted_sum = 0
        total_weight = 0

        # Get predictions from each model
        if "cnn" in self.available_models:
            _, conf = self.cnn_classifier.predict(image)
            weighted_sum += conf * self.weights["cnn"]
            total_weight += self.weights["cnn"]

        if "yolo" in self.available_models:
            _, conf = self.yolo_classifier.predict(image)
            weighted_sum += conf * self.weights["yolo"]
            total_weight += self.weights["yolo"]

        if "regression_exif" in self.available_models:
            _, conf = self.regression_exif_classifier.predict(image, image_path)
            weighted_sum += conf * self.weights["regression_exif"]
            total_weight += self.weights["regression_exif"]

        # Calculate weighted average
        ensemble_confidence = weighted_sum / total_weight if total_weight > 0 else 0.5

        # Map to class
        predicted_class = (
            self.class_names[1] if ensemble_confidence > 0.5 else self.class_names[0]
        )

        return predicted_class, ensemble_confidence

    def save(self, filepath: str):
        """Save the ensemble model.

        Args:
            filepath: Path to save the model
        """
        # Create directory if needed
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Save each model separately
        base_path = filepath.rsplit(".", 1)[0]

        if "cnn" in self.available_models:
            cnn_path = f"{base_path}_cnn.keras"
            self.cnn_classifier.save(cnn_path)

        if "regression_exif" in self.available_models:
            reg_path = f"{base_path}_regression.pkl"
            self.regression_exif_classifier.save(reg_path)

        # Save weights and metadata
        metadata = {
            "weights": self.weights,
            "available_models": self.available_models,
            "class_names": self.class_names,
        }

        with open(filepath, "wb") as f:
            pickle.dump(metadata, f)

        print(f"Weighted ensemble saved to {filepath}")

    def load(self, filepath: str):
        """Load the ensemble model.

        Args:
            filepath: Path to load the model from
        """
        # Load metadata
        with open(filepath, "rb") as f:
            metadata = pickle.load(f)

        self.weights = metadata["weights"]
        self.available_models = metadata["available_models"]
        self.class_names = metadata.get("class_names", self.class_names)

        # Load each model
        base_path = filepath.rsplit(".", 1)[0]

        if "cnn" in self.available_models:
            cnn_path = f"{base_path}_cnn.keras"
            if os.path.exists(cnn_path):
                self.cnn_classifier.build()
                self.cnn_classifier.load(cnn_path)

        if "yolo" in self.available_models:
            self.yolo_classifier.build()

        if "regression_exif" in self.available_models:
            reg_path = f"{base_path}_regression.pkl"
            if os.path.exists(reg_path):
                self.regression_exif_classifier.build()
                self.regression_exif_classifier.load(reg_path)

        print(f"Weighted ensemble loaded from {filepath}")
