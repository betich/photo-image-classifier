"""Regression-based classifier using EXIF metadata to predict portrait probability score."""

import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier


class RegressionEXIFClassifier(BaseClassifier):
    """Regression-based classifier using EXIF metadata and image features.

    Instead of direct classification, this model:
    1. Predicts a "portrait score" from 0.0 (landscape) to 1.0 (portrait)
    2. Uses regression (continuous output) rather than classification
    3. Applies threshold (default 0.5) to get final class

    Key insight: Portrait probability is a continuous function of:
    - Focal length (longer = more portrait-like)
    - F-number (lower = more portrait-like)
    - Image features (skin tones, faces, composition)

    Total features: 44 (2 EXIF + 42 image features)
    """

    def __init__(self, config: dict):
        """Initialize the regression EXIF classifier.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.regression_model = None
        self.poly_features = None  # For polynomial regression
        self.feature_scaler = None
        self.use_polynomial = config.get("use_polynomial", True)
        self.poly_degree = config.get("poly_degree", 2)
        self.threshold = config.get("threshold", 0.5)

    def extract_exif_metadata(self, image_path_or_pil: any) -> Dict[str, float]:
        """Extract EXIF metadata from image.

        Args:
            image_path_or_pil: Path to image file or PIL Image object

        Returns:
            Dictionary with focal_length and f_number
        """
        metadata = {
            "focal_length": -1.0,
            "f_number": -1.0,
            "shutter_speed": -1.0,
            "iso": -1.0,
        }

        try:
            if isinstance(image_path_or_pil, str):
                img = Image.open(image_path_or_pil)
            else:
                img = image_path_or_pil

            exif_data = img._getexif()

            if exif_data is not None:
                for tag_id, value in exif_data.items():
                    tag_name = TAGS.get(tag_id, tag_id)

                    if tag_name == "FocalLength":
                        if isinstance(value, tuple):
                            metadata["focal_length"] = float(value[0]) / float(value[1])
                        else:
                            metadata["focal_length"] = float(value)

                    elif tag_name == "FNumber":
                        if isinstance(value, tuple):
                            metadata["f_number"] = float(value[0]) / float(value[1])
                        else:
                            metadata["f_number"] = float(value)

                    elif tag_name == "ExposureTime":
                        if isinstance(value, tuple):
                            metadata["shutter_speed"] = float(value[0]) / float(value[1])
                        else:
                            metadata["shutter_speed"] = float(value)

                    elif tag_name == "ISOSpeedRatings" or tag_name == "ISO":
                        if isinstance(value, (tuple, list)):
                            metadata["iso"] = float(value[0])
                        else:
                            metadata["iso"] = float(value)

        except Exception:
            pass

        return metadata

    def extract_image_features(self, image: np.ndarray) -> np.ndarray:
        """Extract hand-crafted features from image (42 features)."""
        img_uint8 = (image * 255).astype(np.uint8)
        features = []

        # Color histogram (18)
        for channel in range(3):
            hist = cv2.calcHist([img_uint8], [channel], None, [6], [0, 256])
            hist = hist.flatten() / hist.sum()
            features.extend(hist)

        # Color moments (9)
        for channel in range(3):
            channel_data = img_uint8[:, :, channel].flatten()
            mean = np.mean(channel_data)
            std = np.std(channel_data)
            skewness = np.mean(((channel_data - mean) / (std + 1e-7)) ** 3)
            features.extend([mean, std, skewness])

        # Edge detection (4)
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_magnitude = np.sqrt(sobelx**2 + sobely**2)

        features.append(np.mean(edge_magnitude))
        features.append(np.std(edge_magnitude))
        features.append(np.max(edge_magnitude))
        features.append(np.percentile(edge_magnitude, 90))

        # Texture (4)
        gradient_x = np.abs(np.gradient(gray, axis=1))
        gradient_y = np.abs(np.gradient(gray, axis=0))
        features.append(np.mean(gradient_x))
        features.append(np.std(gradient_x))
        features.append(np.mean(gradient_y))
        features.append(np.std(gradient_y))

        # Shape (5)
        height, width = gray.shape
        aspect_ratio = width / height
        features.append(aspect_ratio)
        features.append(np.mean(gray))
        features.append(np.std(gray))
        features.append(np.median(gray))
        features.append(np.percentile(gray, 75) - np.percentile(gray, 25))

        # Contrast and brightness (2)
        features.append(gray.max() - gray.min())
        features.append(np.mean(gray))

        return np.array(features, dtype=np.float32)

    def extract_all_features(
        self, image: np.ndarray, image_path: Optional[str] = None
    ) -> np.ndarray:
        """Extract EXIF + image features (44 total)."""
        image_features = self.extract_image_features(image)
        exif_metadata = self.extract_exif_metadata(image_path if image_path else image)

        all_features = np.concatenate(
            [
                [exif_metadata["focal_length"]],
                [exif_metadata["f_number"]],
                image_features,
            ]
        )

        return all_features

    def extract_features_batch(
        self, images: np.ndarray, image_paths: list = None
    ) -> np.ndarray:
        """Extract features from batch of images."""
        features_list = []

        for i, img in enumerate(images):
            img_path = image_paths[i] if image_paths and i < len(image_paths) else None
            features = self.extract_all_features(img, img_path)
            features_list.append(features)

        return np.array(features_list)

    def build(self) -> None:
        """Build regression model."""
        alpha = self.config.get("alpha", 1.0)  # Regularization strength

        self.regression_model = Ridge(alpha=alpha, random_state=42)

        # Polynomial feature transformer
        if self.use_polynomial:
            self.poly_features = PolynomialFeatures(
                degree=self.poly_degree, include_bias=False
            )

        print("Regression-based EXIF Classifier built successfully!")
        print(f"  Model: Ridge Regression (alpha={alpha})")
        print(f"  Polynomial features: {'Yes' if self.use_polynomial else 'No'}")
        if self.use_polynomial:
            print(f"  Polynomial degree: {self.poly_degree}")
        print(f"  Features: 2 EXIF + 42 image = 44 total")
        print(f"  Output: Portrait score (0.0-1.0)")
        print(f"  Classification threshold: {self.threshold}")

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train the regression classifier.

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Not used (included for interface compatibility)
            **kwargs: Additional parameters

        Returns:
            Training history dictionary
        """
        if self.regression_model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        print("\nExtracting features from training data (EXIF + image features)...")

        X_train = []
        y_train = []

        train_generator.reset()
        steps = train_generator.samples // train_generator.batch_size

        exif_available_count = 0

        for i in range(steps):
            batch_x, batch_y = next(train_generator)

            batch_features = self.extract_features_batch(batch_x)
            exif_available_count += np.sum(batch_features[:, 0] != -1)

            X_train.append(batch_features)

            # Convert one-hot to regression targets (0.0 or 1.0)
            # Class 0 (portrait) → 1.0, Class 1 (landscape) → 0.0
            batch_targets = batch_y[:, 0]  # Portrait probability
            y_train.append(batch_targets)

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{steps} batches")

        X_train = np.vstack(X_train)
        y_train = np.concatenate(y_train)

        print(
            f"\n✓ Extracted {X_train.shape[0]} training samples with {X_train.shape[1]} features each"
        )
        print(
            f"  EXIF data available: {exif_available_count}/{X_train.shape[0]} images ({exif_available_count / X_train.shape[0] * 100:.1f}%)"
        )

        # Normalize features
        from sklearn.preprocessing import StandardScaler

        self.feature_scaler = StandardScaler()
        X_train_scaled = self.feature_scaler.fit_transform(X_train)

        # Apply polynomial features if enabled
        if self.use_polynomial:
            print(f"\nGenerating polynomial features (degree {self.poly_degree})...")
            X_train_scaled = self.poly_features.fit_transform(X_train_scaled)
            print(f"  Features after polynomial expansion: {X_train_scaled.shape[1]}")

        print("\nTraining Ridge Regression model...")
        self.regression_model.fit(X_train_scaled, y_train)

        # Evaluate on training set
        train_predictions_continuous = self.regression_model.predict(X_train_scaled)
        train_predictions_continuous = np.clip(train_predictions_continuous, 0, 1)

        train_mse = mean_squared_error(y_train, train_predictions_continuous)
        train_r2 = r2_score(y_train, train_predictions_continuous)

        # Classification accuracy
        train_predictions_class = (
            train_predictions_continuous >= self.threshold
        ).astype(int)
        train_y_class = (y_train >= 0.5).astype(int)
        train_accuracy = np.mean(train_predictions_class == train_y_class)

        print(f"✓ Training complete!")
        print(f"  Training MSE: {train_mse:.4f}")
        print(f"  Training R²: {train_r2:.4f}")
        print(f"  Training Classification Accuracy: {train_accuracy:.4f}")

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
            y_val.append(batch_y[:, 0])

        X_val = np.vstack(X_val)
        y_val = np.concatenate(y_val)

        X_val_scaled = self.feature_scaler.transform(X_val)

        if self.use_polynomial:
            X_val_scaled = self.poly_features.transform(X_val_scaled)

        val_predictions_continuous = self.regression_model.predict(X_val_scaled)
        val_predictions_continuous = np.clip(val_predictions_continuous, 0, 1)

        val_mse = mean_squared_error(y_val, val_predictions_continuous)
        val_r2 = r2_score(y_val, val_predictions_continuous)

        val_predictions_class = (val_predictions_continuous >= self.threshold).astype(
            int
        )
        val_y_class = (y_val >= 0.5).astype(int)
        val_accuracy = np.mean(val_predictions_class == val_y_class)

        print(f"✓ Validation MSE: {val_mse:.4f}")
        print(f"✓ Validation R²: {val_r2:.4f}")
        print(f"✓ Validation Classification Accuracy: {val_accuracy:.4f}")

        # Store history
        self.history = {
            "train_mse": train_mse,
            "train_r2": train_r2,
            "train_accuracy": train_accuracy,
            "val_mse": val_mse,
            "val_r2": val_r2,
            "val_accuracy": val_accuracy,
            "accuracy": [train_accuracy],
            "val_accuracy": [val_accuracy],
            "loss": [train_mse],
            "val_loss": [val_mse],
        }

        # Print feature coefficients (top predictors)
        print("\nTop 10 Features by Coefficient Magnitude:")
        feature_names = self._get_feature_names()

        if not self.use_polynomial:
            coefficients = self.regression_model.coef_
            top_indices = np.argsort(np.abs(coefficients))[-10:][::-1]

            for idx in top_indices[: min(10, len(feature_names))]:
                coef = coefficients[idx]
                sign = "+" if coef > 0 else "-"
                print(
                    f"  {feature_names[idx]}: {sign}{abs(coef):.4f} ({'portrait' if coef > 0 else 'landscape'})"
                )

        return self.history

    def _get_feature_names(self) -> list:
        """Get descriptive names for features."""
        names = ["focal_length_mm", "f_number"]

        for channel in ["R", "G", "B"]:
            for i in range(6):
                names.append(f"{channel}_hist_bin{i}")

        for channel in ["R", "G", "B"]:
            names.extend([f"{channel}_mean", f"{channel}_std", f"{channel}_skew"])

        names.extend(["edge_mean", "edge_std", "edge_max", "edge_p90"])
        names.extend(["grad_x_mean", "grad_x_std", "grad_y_mean", "grad_y_std"])
        names.extend(
            [
                "aspect_ratio",
                "intensity_mean",
                "intensity_std",
                "intensity_median",
                "intensity_iqr",
            ]
        )
        names.extend(["contrast", "brightness"])

        return names

    def predict(
        self, image: np.ndarray, image_path: Optional[str] = None
    ) -> Tuple[str, float]:
        """Make prediction using regression model.

        Args:
            image: Preprocessed image array
            image_path: Optional path for EXIF extraction

        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.regression_model is None:
            raise ValueError("Model must be built and trained before prediction")

        # Extract features
        features = self.extract_all_features(image, image_path)
        features = features.reshape(1, -1)

        # Scale features
        if self.feature_scaler is not None:
            features = self.feature_scaler.transform(features)

        # Apply polynomial if used
        if self.use_polynomial and self.poly_features is not None:
            features = self.poly_features.transform(features)

        # Predict portrait score (0.0 = landscape, 1.0 = portrait)
        portrait_score = self.regression_model.predict(features)[0]
        portrait_score = np.clip(portrait_score, 0, 1)

        # Threshold for classification
        class_names = self.config.get("class_names", ["portrait", "landscape"])

        if portrait_score >= self.threshold:
            predicted_class = class_names[0]  # portrait
            confidence = float(portrait_score)
        else:
            predicted_class = class_names[1]  # landscape
            confidence = float(1 - portrait_score)

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save the trained model."""
        if self.regression_model is None:
            raise ValueError("No model to save. Train the model first.")

        model_data = {
            "regression_model": self.regression_model,
            "poly_features": self.poly_features,
            "feature_scaler": self.feature_scaler,
            "config": self.config,
            "use_polynomial": self.use_polynomial,
            "poly_degree": self.poly_degree,
            "threshold": self.threshold,
            "history": self.history if hasattr(self, "history") else None,
        }

        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

        print(f"Regression EXIF model saved to {filepath}")

    def load(self, filepath: str) -> None:
        """Load a trained model."""
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        self.regression_model = model_data["regression_model"]
        self.poly_features = model_data["poly_features"]
        self.feature_scaler = model_data["feature_scaler"]
        self.config = model_data["config"]
        self.use_polynomial = model_data["use_polynomial"]
        self.poly_degree = model_data["poly_degree"]
        self.threshold = model_data["threshold"]

        if "history" in model_data:
            self.history = model_data["history"]

        print(f"Regression EXIF model loaded from {filepath}")

    def evaluate(self, test_generator: Any) -> Tuple[float, float]:
        """Evaluate the model on test data."""
        if self.regression_model is None:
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
            y_test.append(batch_y[:, 0])

        X_test = np.vstack(X_test)
        y_test = np.concatenate(y_test)

        X_test_scaled = self.feature_scaler.transform(X_test)

        if self.use_polynomial:
            X_test_scaled = self.poly_features.transform(X_test_scaled)

        predictions_continuous = self.regression_model.predict(X_test_scaled)
        predictions_continuous = np.clip(predictions_continuous, 0, 1)

        mse = mean_squared_error(y_test, predictions_continuous)

        predictions_class = (predictions_continuous >= self.threshold).astype(int)
        y_test_class = (y_test >= 0.5).astype(int)
        accuracy = np.mean(predictions_class == y_test_class)

        return mse, accuracy
