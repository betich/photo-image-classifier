"""Ensemble classifier combining CNN and Decision Tree."""

import numpy as np
import pickle
from typing import Any, Tuple, List
import os

import sys
from pathlib import Path

# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier
from classifiers.cnn_classifier import CNNClassifier
from classifiers.decision_tree_classifier import DecisionTreeImageClassifier


class EnsembleClassifier(BaseClassifier):
    """Ensemble classifier combining CNN and Decision Tree using voting or averaging.

    This ensemble uses:
    1. CNN for deep feature learning
    2. Decision Tree for hand-crafted feature classification
    3. Weighted voting or probability averaging for final prediction
    """

    def __init__(self, config: dict):
        """Initialize the ensemble classifier.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.cnn_classifier = None
        self.dt_classifier = None
        self.ensemble_method = config.get(
            "ensemble_method", "weighted_average"
        )  # 'weighted_average' or 'voting'
        self.cnn_weight = config.get("cnn_weight", 0.7)  # Weight for CNN predictions
        self.dt_weight = config.get("dt_weight", 0.3)  # Weight for DT predictions

    def build(self) -> None:
        """Build both CNN and Decision Tree models."""
        print("=" * 60)
        print("BUILDING ENSEMBLE CLASSIFIER")
        print("=" * 60)
        print(f"Ensemble method: {self.ensemble_method}")
        print(f"CNN weight: {self.cnn_weight}")
        print(f"Decision Tree weight: {self.dt_weight}")
        print()

        # Build CNN
        print("Building CNN component...")
        print("-" * 60)
        self.cnn_classifier = CNNClassifier(self.config)
        self.cnn_classifier.build()

        print()

        # Build Decision Tree
        print("Building Decision Tree component...")
        print("-" * 60)
        self.dt_classifier = DecisionTreeImageClassifier(self.config)
        self.dt_classifier.build()

        print()
        print("✓ Ensemble model built successfully!")
        print("=" * 60)

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train both CNN and Decision Tree models.

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs (for CNN)
            **kwargs: Additional training parameters

        Returns:
            Combined training history
        """
        if self.cnn_classifier is None or self.dt_classifier is None:
            raise ValueError(
                "Models must be built before training. Call build() first."
            )

        print("\n" + "=" * 60)
        print("TRAINING ENSEMBLE CLASSIFIER")
        print("=" * 60)

        # Train CNN
        print("\n" + "=" * 60)
        print("STEP 1/2: TRAINING CNN")
        print("=" * 60)
        cnn_history = self.cnn_classifier.train(
            train_generator, validation_generator, epochs, **kwargs
        )

        # Reset generators for Decision Tree training
        train_generator.reset()
        validation_generator.reset()

        # Train Decision Tree
        print("\n" + "=" * 60)
        print("STEP 2/2: TRAINING DECISION TREE")
        print("=" * 60)
        dt_history = self.dt_classifier.train(
            train_generator,
            validation_generator,
            epochs=1,
            **kwargs,  # DT doesn't use epochs
        )

        # Combine histories
        self.history = {
            "cnn": cnn_history,
            "decision_tree": dt_history,
            "ensemble_method": self.ensemble_method,
            "cnn_weight": self.cnn_weight,
            "dt_weight": self.dt_weight,
        }

        print("\n" + "=" * 60)
        print("ENSEMBLE TRAINING COMPLETE!")
        print("=" * 60)

        if hasattr(cnn_history, "history"):
            print(
                f"\nCNN Final Validation Accuracy: {cnn_history.history['val_accuracy'][-1]:.4f}"
            )
        if "val_accuracy" in dt_history:
            print(
                f"Decision Tree Validation Accuracy: {dt_history['val_accuracy'][0]:.4f}"
            )

        return self.history

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Make prediction using ensemble of CNN and Decision Tree.

        Args:
            image: Preprocessed image array of shape (height, width, 3), values in [0, 1]

        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.cnn_classifier is None or self.dt_classifier is None:
            raise ValueError("Models must be built and trained before prediction")

        # Get predictions from both models
        cnn_class, cnn_conf = self.cnn_classifier.predict(image)
        dt_class, dt_conf = self.dt_classifier.predict(image)

        class_names = self.config.get("class_names", ["portrait", "landscape"])

        if self.ensemble_method == "voting":
            # Simple majority voting
            if cnn_class == dt_class:
                # Both agree
                final_class = cnn_class
                final_conf = (cnn_conf + dt_conf) / 2
            else:
                # Disagreement - use weighted voting
                cnn_weighted = cnn_conf * self.cnn_weight
                dt_weighted = dt_conf * self.dt_weight

                if cnn_weighted > dt_weighted:
                    final_class = cnn_class
                    final_conf = cnn_conf
                else:
                    final_class = dt_class
                    final_conf = dt_conf

        elif self.ensemble_method == "weighted_average":
            # Get probability distributions from both models
            # CNN probabilities
            if len(image.shape) == 3:
                image_batch = np.expand_dims(image, axis=0)
            else:
                image_batch = image

            cnn_probs = self.cnn_classifier.model.predict(image_batch, verbose=0)[0]

            # DT probabilities
            features = self.dt_classifier.extract_features(
                image if len(image.shape) == 3 else image[0]
            )
            features = features.reshape(1, -1)
            if self.dt_classifier.feature_scaler is not None:
                features = self.dt_classifier.feature_scaler.transform(features)
            dt_probs = self.dt_classifier.dt_model.predict_proba(features)[0]

            # Weighted average
            ensemble_probs = cnn_probs * self.cnn_weight + dt_probs * self.dt_weight
            ensemble_probs = ensemble_probs / ensemble_probs.sum()  # Normalize

            final_class_idx = np.argmax(ensemble_probs)
            final_class = class_names[final_class_idx]
            final_conf = float(ensemble_probs[final_class_idx])

        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

        return final_class, final_conf

    def predict_with_details(self, image: np.ndarray) -> dict:
        """Make prediction and return detailed results from all models.

        Args:
            image: Preprocessed image array

        Returns:
            Dictionary with predictions from each model and ensemble
        """
        cnn_class, cnn_conf = self.cnn_classifier.predict(image)
        dt_class, dt_conf = self.dt_classifier.predict(image)
        ensemble_class, ensemble_conf = self.predict(image)

        return {
            "cnn": {"class": cnn_class, "confidence": cnn_conf},
            "decision_tree": {"class": dt_class, "confidence": dt_conf},
            "ensemble": {"class": ensemble_class, "confidence": ensemble_conf},
            "agreement": cnn_class == dt_class,
        }

    def save(self, filepath: str) -> None:
        """Save the trained ensemble model.

        Args:
            filepath: Path to save the model (will create separate files for components)
        """
        if self.cnn_classifier is None or self.dt_classifier is None:
            raise ValueError("No model to save. Train the model first.")

        # Determine base path
        base_path = filepath.rsplit(".", 1)[0]

        # Save CNN component
        cnn_path = f"{base_path}_cnn.keras"
        self.cnn_classifier.save(cnn_path)

        # Save Decision Tree component
        dt_path = f"{base_path}_dt.pkl"
        self.dt_classifier.save(dt_path)

        # Save ensemble metadata
        ensemble_meta = {
            "ensemble_method": self.ensemble_method,
            "cnn_weight": self.cnn_weight,
            "dt_weight": self.dt_weight,
            "config": self.config,
            "history": self.history if hasattr(self, "history") else None,
            "cnn_path": cnn_path,
            "dt_path": dt_path,
        }

        meta_path = f"{base_path}_meta.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump(ensemble_meta, f)

        print(f"Ensemble model saved:")
        print(f"  CNN component: {cnn_path}")
        print(f"  Decision Tree component: {dt_path}")
        print(f"  Metadata: {meta_path}")

    def load(self, filepath: str) -> None:
        """Load a trained ensemble model.

        Args:
            filepath: Path to the saved ensemble metadata file
        """
        # Load metadata
        base_path = filepath.rsplit(".", 1)[0]
        meta_path = f"{base_path}_meta.pkl"

        if not os.path.exists(meta_path):
            # Try using filepath directly as meta path
            meta_path = filepath

        with open(meta_path, "rb") as f:
            ensemble_meta = pickle.load(f)

        self.ensemble_method = ensemble_meta["ensemble_method"]
        self.cnn_weight = ensemble_meta["cnn_weight"]
        self.dt_weight = ensemble_meta["dt_weight"]
        self.config = ensemble_meta["config"]

        if "history" in ensemble_meta:
            self.history = ensemble_meta["history"]

        # Load CNN component
        self.cnn_classifier = CNNClassifier(self.config)
        cnn_path = ensemble_meta.get("cnn_path", f"{base_path}_cnn.keras")
        self.cnn_classifier.load(cnn_path)

        # Load Decision Tree component
        self.dt_classifier = DecisionTreeImageClassifier(self.config)
        dt_path = ensemble_meta.get("dt_path", f"{base_path}_dt.pkl")
        self.dt_classifier.load(dt_path)

        print(f"Ensemble model loaded from {meta_path}")

    def evaluate(self, test_generator: Any) -> Tuple[float, float]:
        """Evaluate the ensemble model on test data.

        Args:
            test_generator: Test data generator

        Returns:
            Tuple of (loss, accuracy)
        """
        if self.cnn_classifier is None or self.dt_classifier is None:
            raise ValueError("Models must be built and trained before evaluation")

        print("\nEvaluating ensemble model on test data...")

        test_generator.reset()
        steps = test_generator.samples // test_generator.batch_size

        all_predictions = []
        all_labels = []

        for i in range(steps):
            batch_x, batch_y = next(test_generator)
            batch_labels = np.argmax(batch_y, axis=1)

            # Make predictions for each image in batch
            for img, label in zip(batch_x, batch_labels):
                predicted_class, confidence = self.predict(img)
                class_names = self.config.get("class_names", ["portrait", "landscape"])
                class_names = self.config.get('class_names', ['portrait', 'landscape'])
                predicted_idx = class_names.index(predicted_class)

                all_predictions.append(predicted_idx)
                all_labels.append(label)

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{steps} batches")

        # Calculate accuracy
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)

        accuracy = np.mean(all_predictions == all_labels)
        loss = 1 - accuracy  # Approximate loss

        print(f"\n✓ Ensemble Test Accuracy: {accuracy:.4f}")
        print(f"  Ensemble Test Loss: {loss:.4f}")

        return loss, accuracy
