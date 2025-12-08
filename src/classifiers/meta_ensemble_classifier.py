"""Meta-learning ensemble that learns optimal weights to combine CNN and Decision Tree predictions."""

import os
import pickle
import sys
from pathlib import Path
from typing import Any, Tuple

import numpy as np

# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier
from classifiers.cnn_classifier import CNNClassifier
from classifiers.decision_tree_classifier import DecisionTreeImageClassifier


class MetaEnsembleClassifier(BaseClassifier):
    """Meta-learning ensemble that learns weights to combine CNN and Decision Tree.

    Instead of fixed weights (e.g., 0.7 CNN + 0.3 DT), this classifier trains
    a small neural network to learn the optimal combination based on:
    - CNN predictions (probabilities)
    - Decision Tree predictions (probabilities)
    - CNN confidence
    - DT confidence

    The meta-learner decides how to weight each model dynamically per prediction.
    """

    def __init__(self, config: dict):
        """Initialize the meta-ensemble classifier.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.cnn_classifier = None
        self.dt_classifier = None
        self.meta_model = None  # Small NN to learn combination weights

    def build(self) -> None:
        """Build CNN, Decision Tree, and meta-learning model."""
        print("=" * 60)
        print("BUILDING META-LEARNING ENSEMBLE CLASSIFIER")
        print("=" * 60)
        print("This ensemble learns optimal combination weights")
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

        # Build meta-learner (small neural network)
        print("Building meta-learner (weight optimizer)...")
        print("-" * 60)
        self._build_meta_model()

        print()
        print("✓ Meta-ensemble model built successfully!")
        print("=" * 60)

    def _build_meta_model(self) -> None:
        """Build the meta-learning model that combines base predictions.

        Meta-model input features:
        - CNN probabilities (2 values)
        - DT probabilities (2 values)
        - CNN max confidence (1 value)
        - DT max confidence (1 value)
        Total: 6 input features

        Output: Final class probabilities (2 values)
        """
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.optimizers import Adam

        num_classes = self.config.get("num_classes", 2)

        self.meta_model = Sequential(
            [
                Dense(16, activation="relu", input_shape=(6,)),  # 6 input features
                Dropout(0.3),
                Dense(8, activation="relu"),
                Dense(num_classes, activation="softmax"),
            ]
        )

        learning_rate = self.config.get("meta_learning_rate", 0.001)
        self.meta_model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        print("Meta-learner architecture:")
        print("  Input: 6 features (CNN probs + DT probs + confidences)")
        print("  Hidden: 16 → 8 neurons")
        print("  Output: 2 classes (softmax)")
        print(f"  Learning rate: {learning_rate}")

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train the meta-ensemble classifier.

        Training happens in 3 phases:
        1. Train CNN
        2. Train Decision Tree
        3. Train meta-learner to combine them optimally

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs (for CNN and meta-learner)
            **kwargs: Additional training parameters

        Returns:
            Combined training history
        """
        if self.cnn_classifier is None or self.dt_classifier is None:
            raise ValueError(
                "Models must be built before training. Call build() first."
            )

        print("\n" + "=" * 60)
        print("TRAINING META-LEARNING ENSEMBLE")
        print("=" * 60)

        # Phase 1: Train CNN
        print("\n" + "=" * 60)
        print("PHASE 1/3: TRAINING CNN")
        print("=" * 60)
        cnn_history = self.cnn_classifier.train(
            train_generator, validation_generator, epochs, **kwargs
        )

        # Reset generators
        train_generator.reset()
        validation_generator.reset()

        # Phase 2: Train Decision Tree
        print("\n" + "=" * 60)
        print("PHASE 2/3: TRAINING DECISION TREE")
        print("=" * 60)
        dt_history = self.dt_classifier.train(
            train_generator, validation_generator, epochs=1, **kwargs
        )

        # Reset generators
        train_generator.reset()
        validation_generator.reset()

        # Phase 3: Train meta-learner
        print("\n" + "=" * 60)
        print("PHASE 3/3: TRAINING META-LEARNER (WEIGHT OPTIMIZER)")
        print("=" * 60)
        print("Generating meta-features from base classifiers...")

        # Generate meta-training data
        X_meta_train, y_meta_train = self._generate_meta_features(train_generator)
        X_meta_val, y_meta_val = self._generate_meta_features(validation_generator)

        print(f"\nMeta-training samples: {len(X_meta_train)}")
        print(f"Meta-validation samples: {len(X_meta_val)}")
        print("\nTraining meta-learner to find optimal combination weights...")

        meta_epochs = max(10, epochs // 2)  # Fewer epochs for meta-learner
        meta_history = self.meta_model.fit(
            X_meta_train,
            y_meta_train,
            validation_data=(X_meta_val, y_meta_val),
            epochs=meta_epochs,
            batch_size=32,
            verbose=1,
        )

        # Combine histories
        self.history = {
            "cnn": cnn_history,
            "decision_tree": dt_history,
            "meta_learner": meta_history.history,
        }

        print("\n" + "=" * 60)
        print("META-ENSEMBLE TRAINING COMPLETE!")
        print("=" * 60)

        if hasattr(cnn_history, "history"):
            print(
                f"\nCNN Final Validation Accuracy: {cnn_history.history['val_accuracy'][-1]:.4f}"
            )
        if "val_accuracy" in dt_history:
            print(
                f"Decision Tree Validation Accuracy: {dt_history['val_accuracy'][0]:.4f}"
            )
        print(
            f"Meta-learner Final Validation Accuracy: {meta_history.history['val_accuracy'][-1]:.4f}"
        )

        return self.history

    def _generate_meta_features(
        self, data_generator: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate meta-features from base classifier predictions.

        For each sample, create features:
        - CNN probability for class 0
        - CNN probability for class 1
        - DT probability for class 0
        - DT probability for class 1
        - CNN max confidence
        - DT max confidence

        Args:
            data_generator: Data generator

        Returns:
            Tuple of (meta_features, true_labels)
        """
        data_generator.reset()
        steps = min(
            data_generator.samples // data_generator.batch_size, 50
        )  # Limit samples

        meta_features = []
        true_labels = []

        for i in range(steps):
            batch_x, batch_y = next(data_generator)

            for img, label in zip(batch_x, batch_y):
                # Get CNN predictions
                img_batch = np.expand_dims(img, axis=0)
                cnn_probs = self.cnn_classifier.model.predict(img_batch, verbose=0)[0]
                cnn_confidence = np.max(cnn_probs)

                # Get DT predictions
                features = self.dt_classifier.extract_features(img)
                features = features.reshape(1, -1)
                if self.dt_classifier.feature_scaler is not None:
                    features = self.dt_classifier.feature_scaler.transform(features)
                dt_probs = self.dt_classifier.dt_model.predict_proba(features)[0]
                dt_confidence = np.max(dt_probs)

                # Combine into meta-features
                meta_feat = np.concatenate(
                    [
                        cnn_probs,  # 2 values
                        dt_probs,  # 2 values
                        [cnn_confidence],  # 1 value
                        [dt_confidence],  # 1 value
                    ]
                )

                meta_features.append(meta_feat)
                true_labels.append(label)

            if (i + 1) % 10 == 0:
                print(f"  Generated {i + 1}/{steps} batches")

        return np.array(meta_features), np.array(true_labels)

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Make prediction using meta-learned ensemble.

        Args:
            image: Preprocessed image array of shape (height, width, 3), values in [0, 1]

        Returns:
            Tuple of (predicted_class, confidence)
        """
        if (
            self.cnn_classifier is None
            or self.dt_classifier is None
            or self.meta_model is None
        ):
            raise ValueError("Models must be built and trained before prediction")

        # Get CNN predictions
        if len(image.shape) == 3:
            image_batch = np.expand_dims(image, axis=0)
        else:
            image_batch = image

        cnn_probs = self.cnn_classifier.model.predict(image_batch, verbose=0)[0]
        cnn_confidence = np.max(cnn_probs)

        # Get DT predictions
        img = image if len(image.shape) == 3 else image[0]
        features = self.dt_classifier.extract_features(img)
        features = features.reshape(1, -1)
        if self.dt_classifier.feature_scaler is not None:
            features = self.dt_classifier.feature_scaler.transform(features)
        dt_probs = self.dt_classifier.dt_model.predict_proba(features)[0]
        dt_confidence = np.max(dt_probs)

        # Create meta-features
        meta_features = np.array(
            [
                [
                    cnn_probs[0],
                    cnn_probs[1],
                    dt_probs[0],
                    dt_probs[1],
                    cnn_confidence,
                    dt_confidence,
                ]
            ]
        )

        # Meta-learner combines them
        final_probs = self.meta_model.predict(meta_features, verbose=0)[0]

        final_class_idx = np.argmax(final_probs)
        final_confidence = float(final_probs[final_class_idx])

        class_names = self.config.get("class_names", ["portrait", "landscape"])
        final_class = class_names[final_class_idx]

        return final_class, final_confidence

    def predict_with_details(self, image: np.ndarray) -> dict:
        """Make prediction and return detailed results from all models.

        Args:
            image: Preprocessed image array

        Returns:
            Dictionary with predictions from each model and meta-ensemble
        """
        cnn_class, cnn_conf = self.cnn_classifier.predict(image)
        dt_class, dt_conf = self.dt_classifier.predict(image)
        meta_class, meta_conf = self.predict(image)

        return {
            "cnn": {"class": cnn_class, "confidence": cnn_conf},
            "decision_tree": {"class": dt_class, "confidence": dt_conf},
            "meta_ensemble": {"class": meta_class, "confidence": meta_conf},
            "base_agreement": cnn_class == dt_class,
        }

    def save(self, filepath: str) -> None:
        """Save the trained meta-ensemble model.

        Args:
            filepath: Path to save the model
        """
        if (
            self.cnn_classifier is None
            or self.dt_classifier is None
            or self.meta_model is None
        ):
            raise ValueError("No model to save. Train the model first.")

        base_path = filepath.rsplit(".", 1)[0]

        # Save CNN component
        cnn_path = f"{base_path}_cnn.keras"
        self.cnn_classifier.save(cnn_path)

        # Save DT component
        dt_path = f"{base_path}_dt.pkl"
        self.dt_classifier.save(dt_path)

        # Save meta-learner
        meta_path = f"{base_path}_meta.keras"
        self.meta_model.save(meta_path)

        # Save metadata
        meta_data = {
            "config": self.config,
            "history": self.history if hasattr(self, "history") else None,
            "cnn_path": cnn_path,
            "dt_path": dt_path,
            "meta_path": meta_path,
        }

        metadata_path = f"{base_path}_metadata.pkl"
        with open(metadata_path, "wb") as f:
            pickle.dump(meta_data, f)

        print(f"Meta-ensemble model saved:")
        print(f"  CNN: {cnn_path}")
        print(f"  Decision Tree: {dt_path}")
        print(f"  Meta-learner: {meta_path}")
        print(f"  Metadata: {metadata_path}")

    def load(self, filepath: str) -> None:
        """Load a trained meta-ensemble model.

        Args:
            filepath: Path to the saved metadata file
        """
        from tensorflow.keras.models import load_model as keras_load_model

        base_path = filepath.rsplit(".", 1)[0]
        metadata_path = f"{base_path}_metadata.pkl"

        if not os.path.exists(metadata_path):
            metadata_path = filepath

        with open(metadata_path, "rb") as f:
            meta_data = pickle.load(f)

        self.config = meta_data["config"]
        if "history" in meta_data:
            self.history = meta_data["history"]

        # Load CNN
        self.cnn_classifier = CNNClassifier(self.config)
        cnn_path = meta_data.get("cnn_path", f"{base_path}_cnn.keras")
        self.cnn_classifier.load(cnn_path)

        # Load DT
        self.dt_classifier = DecisionTreeImageClassifier(self.config)
        dt_path = meta_data.get("dt_path", f"{base_path}_dt.pkl")
        self.dt_classifier.load(dt_path)

        # Load meta-learner
        meta_path = meta_data.get("meta_path", f"{base_path}_meta.keras")
        self.meta_model = keras_load_model(meta_path)

        print(f"Meta-ensemble model loaded from {metadata_path}")
