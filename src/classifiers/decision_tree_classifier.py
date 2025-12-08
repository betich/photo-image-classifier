"""Decision Tree classifier implementation for image classification with feature extraction."""

import pickle
import sys
from pathlib import Path
from typing import Any, Tuple

import cv2
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier


class DecisionTreeImageClassifier(BaseClassifier):
    """Decision Tree classifier with manual feature extraction for image classification."""

    def __init__(self, config: dict):
        """Initialize the Decision Tree classifier.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.dt_model = None
        self.feature_scaler = None

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract hand-crafted features from an image.

        Features extracted:
        1. Color histogram features (RGB channels)
        2. Edge detection features (Sobel)
        3. Texture features (Gabor filters)
        4. Shape features (aspect ratio, intensity distribution)

        Args:
            image: Image array of shape (height, width, 3), values in [0, 1]

        Returns:
            1D feature vector
        """
        # Convert to uint8 for OpenCV operations
        img_uint8 = (image * 255).astype(np.uint8)

        features = []

        # 1. Color histogram features (18 features: 6 bins per channel)
        for channel in range(3):
            hist = cv2.calcHist([img_uint8], [channel], None, [6], [0, 256])
            hist = hist.flatten() / hist.sum()  # Normalize
            features.extend(hist)

        # 2. Color moments (9 features: mean, std, skewness per channel)
        for channel in range(3):
            channel_data = img_uint8[:, :, channel].flatten()
            mean = np.mean(channel_data)
            std = np.std(channel_data)
            skewness = np.mean(((channel_data - mean) / (std + 1e-7)) ** 3)
            features.extend([mean, std, skewness])

        # 3. Edge detection features (4 features)
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

        # Sobel edges
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_magnitude = np.sqrt(sobelx**2 + sobely**2)

        features.append(np.mean(edge_magnitude))  # Average edge strength
        features.append(np.std(edge_magnitude))  # Edge variance
        features.append(np.max(edge_magnitude))  # Max edge strength
        features.append(np.percentile(edge_magnitude, 90))  # 90th percentile

        # 4. Texture features using simple gradient statistics (4 features)
        gradient_x = np.abs(np.gradient(gray, axis=1))
        gradient_y = np.abs(np.gradient(gray, axis=0))

        features.append(np.mean(gradient_x))
        features.append(np.std(gradient_x))
        features.append(np.mean(gradient_y))
        features.append(np.std(gradient_y))

        # 5. Shape and spatial features (5 features)
        height, width = gray.shape
        aspect_ratio = width / height
        features.append(aspect_ratio)

        # Intensity distribution
        features.append(np.mean(gray))
        features.append(np.std(gray))
        features.append(np.median(gray))
        features.append(np.percentile(gray, 75) - np.percentile(gray, 25))  # IQR

        # 6. Contrast and brightness (2 features)
        features.append(gray.max() - gray.min())  # Contrast
        features.append(np.mean(gray))  # Brightness

        return np.array(features, dtype=np.float32)

    def extract_features_batch(self, images: np.ndarray) -> np.ndarray:
        """Extract features from a batch of images.

        Args:
            images: Batch of images, shape (batch_size, height, width, 3)

        Returns:
            Feature matrix of shape (batch_size, num_features)
        """
        features_list = []
        for img in images:
            features = self.extract_features(img)
            features_list.append(features)
        return np.array(features_list)

    def build(self) -> None:
        """Build Decision Tree model."""
        max_depth = self.config.get("max_depth", 20)
        min_samples_split = self.config.get("min_samples_split", 10)
        min_samples_leaf = self.config.get("min_samples_leaf", 5)

        self.dt_model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            criterion="gini",  # or 'entropy' for information gain
        )

        print("Decision Tree Model built successfully!")
        print(f"  Max depth: {max_depth}")
        print(f"  Min samples split: {min_samples_split}")
        print(f"  Min samples leaf: {min_samples_leaf}")
        print(f"  Criterion: gini")

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train the Decision Tree classifier.

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Not used for Decision Tree (included for interface compatibility)
            **kwargs: Additional parameters

        Returns:
            Training history dictionary
        """
        if self.dt_model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        print("\nExtracting features from training data...")

        # Extract all training data and features
        X_train = []
        y_train = []

        train_generator.reset()
        steps = train_generator.samples // train_generator.batch_size

        for i in range(steps):
            batch_x, batch_y = next(train_generator)

            # Extract features for this batch
            batch_features = self.extract_features_batch(batch_x)
            X_train.append(batch_features)

            # Convert one-hot to class indices
            y_train.append(np.argmax(batch_y, axis=1))

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{steps} batches")

        X_train = np.vstack(X_train)
        y_train = np.concatenate(y_train)

        print(
            f"\n✓ Extracted {X_train.shape[0]} training samples with {X_train.shape[1]} features each"
        )

        # Normalize features
        from sklearn.preprocessing import StandardScaler

        self.feature_scaler = StandardScaler()
        X_train_scaled = self.feature_scaler.fit_transform(X_train)

        print("\nTraining Decision Tree...")
        self.dt_model.fit(X_train_scaled, y_train)

        train_predictions = self.dt_model.predict(X_train_scaled)
        train_accuracy = accuracy_score(y_train, train_predictions)

        print(f"✓ Training complete!")
        print(f"  Training accuracy: {train_accuracy:.4f}")

        # Evaluate on validation set
        print("\nExtracting features from validation data...")
        X_val = []
        y_val = []

        validation_generator.reset()
        val_steps = validation_generator.samples // validation_generator.batch_size

        for i in range(val_steps):
            batch_x, batch_y = next(validation_generator)
            batch_features = self.extract_features_batch(batch_x)
            X_val.append(batch_features)
            y_val.append(np.argmax(batch_y, axis=1))

        X_val = np.vstack(X_val)
        y_val = np.concatenate(y_val)

        X_val_scaled = self.feature_scaler.transform(X_val)

        val_predictions = self.dt_model.predict(X_val_scaled)
        val_accuracy = accuracy_score(y_val, val_predictions)

        print(f"✓ Validation accuracy: {val_accuracy:.4f}")

        # Store history for compatibility with CNN interface
        self.history = {
            "accuracy": [train_accuracy],
            "val_accuracy": [val_accuracy],
            "loss": [1 - train_accuracy],  # Approximate loss
            "val_loss": [1 - val_accuracy],
        }

        # Print feature importance
        print("\nTop 10 Most Important Features:")
        feature_importance = self.dt_model.feature_importances_
        top_indices = np.argsort(feature_importance)[-10:][::-1]

        feature_names = self._get_feature_names()
        for idx in top_indices:
            print(
                f"  Feature {idx} ({feature_names[idx]}): {feature_importance[idx]:.4f}"
            )

        return self.history

    def _get_feature_names(self) -> list:
        """Get descriptive names for features.

        Returns:
            List of feature names
        """
        names = []

        # Color histogram (18)
        for channel in ["R", "G", "B"]:
            for i in range(6):
                names.append(f"{channel}_hist_bin{i}")

        # Color moments (9)
        for channel in ["R", "G", "B"]:
            names.extend([f"{channel}_mean", f"{channel}_std", f"{channel}_skew"])

        # Edge features (4)
        names.extend(["edge_mean", "edge_std", "edge_max", "edge_p90"])

        # Texture features (4)
        names.extend(["grad_x_mean", "grad_x_std", "grad_y_mean", "grad_y_std"])

        # Shape features (5)
        names.extend(
            [
                "aspect_ratio",
                "intensity_mean",
                "intensity_std",
                "intensity_median",
                "intensity_iqr",
            ]
        )

        # Contrast and brightness (2)
        names.extend(["contrast", "brightness"])

        return names

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Make prediction on a single image.

        Args:
            image: Preprocessed image array of shape (height, width, 3), values in [0, 1]

        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.dt_model is None:
            raise ValueError("Model must be built and trained before prediction")

        # Extract features
        features = self.extract_features(image)
        features = features.reshape(1, -1)

        # Scale features
        if self.feature_scaler is not None:
            features = self.feature_scaler.transform(features)

        # Make prediction
        prediction = self.dt_model.predict(features)[0]

        # Get prediction probabilities
        probabilities = self.dt_model.predict_proba(features)[0]
        confidence = float(probabilities[prediction])

        # Get class name
        class_names = self.config.get("class_names", ["portrait", "landscape"])
        predicted_class = class_names[prediction]

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save the trained model.

        Args:
            filepath: Path to save the model
        """
        if self.dt_model is None:
            raise ValueError("No model to save. Train the model first.")

        # Save as pickle
        model_data = {
            "dt_model": self.dt_model,
            "feature_scaler": self.feature_scaler,
            "config": self.config,
            "history": self.history if hasattr(self, "history") else None,
        }

        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

        print(f"Decision Tree model saved to {filepath}")

    def load(self, filepath: str) -> None:
        """Load a trained model.

        Args:
            filepath: Path to the saved model
        """
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        self.dt_model = model_data["dt_model"]
        self.feature_scaler = model_data["feature_scaler"]
        self.config = model_data["config"]

        if "history" in model_data:
            self.history = model_data["history"]

        print(f"Decision Tree model loaded from {filepath}")

    def evaluate(self, test_generator: Any) -> Tuple[float, float]:
        """Evaluate the model on test data.

        Args:
            test_generator: Test data generator

        Returns:
            Tuple of (loss, accuracy)
        """
        if self.dt_model is None:
            raise ValueError("Model must be built and trained before evaluation")

        print("Extracting features from test data...")
        X_test = []
        y_test = []

        test_generator.reset()
        steps = test_generator.samples // test_generator.batch_size

        for i in range(steps):
            batch_x, batch_y = next(test_generator)
            batch_features = self.extract_features_batch(batch_x)
            X_test.append(batch_features)
            y_test.append(np.argmax(batch_y, axis=1))

        X_test = np.vstack(X_test)
        y_test = np.concatenate(y_test)

        X_test_scaled = self.feature_scaler.transform(X_test)

        predictions = self.dt_model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, predictions)
        loss = 1 - accuracy  # Approximate loss

        return loss, accuracy
