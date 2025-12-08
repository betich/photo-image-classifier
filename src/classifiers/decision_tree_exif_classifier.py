"""Decision Tree classifier using EXIF metadata (focal length, f-number) + image features."""

import numpy as np
import pickle
from typing import Any, Tuple, Dict, Optional
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import cv2
from PIL import Image
from PIL.ExifTags import TAGS

import sys
from pathlib import Path

# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier


class DecisionTreeEXIFClassifier(BaseClassifier):
    """Decision Tree classifier with EXIF metadata and image features.

    EXIF features (4):
    - Focal length: Portrait typically 50-200mm
    - F-number (aperture): Portrait typically f/1.4-f/2.8 (low f-stop)
    - Shutter speed: Fast shutter (1/200s+) with low f-number = portrait
    - ISO: High ISO with low f-number = compensating for DOF (portrait)
    
    Derived EXIF features (5):
    - Portrait bias: Low f-number + fast shutter = shallow DOF
    - Landscape bias: High f-number + slow shutter = deep DOF
    - ISO-aperture ratio: High ISO / low f-number = portrait technique
    - Exposure balance: f-number * shutter / ISO
    - DOF indicator: focal_length / f-number (higher = shallower DOF)
    
    Image features (42): Color, edges, texture

    Total: 51 features (4 EXIF + 5 derived + 42 image)
    """

    def __init__(self, config: dict):
        """Initialize the Decision Tree EXIF classifier.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.dt_model = None
        self.feature_scaler = None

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
            # Load image if path is provided
            if isinstance(image_path_or_pil, str):
                img = Image.open(image_path_or_pil)
            else:
                img = image_path_or_pil

            # Get EXIF data
            exif_data = img._getexif()

            if exif_data is not None:
                for tag_id, value in exif_data.items():
                    tag_name = TAGS.get(tag_id, tag_id)

                    # Focal length
                    if tag_name == "FocalLength":
                        if isinstance(value, tuple):
                            metadata["focal_length"] = float(value[0]) / float(value[1])
                        else:
                            metadata["focal_length"] = float(value)

                    # F-number (aperture)
                    elif tag_name == "FNumber":
                        if isinstance(value, tuple):
                            metadata["f_number"] = float(value[0]) / float(value[1])
                        else:
                            metadata["f_number"] = float(value)

                    # Shutter speed
                    elif tag_name == "ExposureTime":
                        if isinstance(value, tuple):
                            metadata["shutter_speed"] = float(value[0]) / float(value[1])
                        else:
                            metadata["shutter_speed"] = float(value)

                    # ISO
                    elif tag_name == "ISOSpeedRatings" or tag_name == "ISO":
                        if isinstance(value, (tuple, list)):
                            metadata["iso"] = float(value[0])
                        else:
                            metadata["iso"] = float(value)

        except Exception as e:
            # EXIF data not available or error reading
            pass

        return metadata

    def extract_image_features(self, image: np.ndarray) -> np.ndarray:
        """Extract hand-crafted features from an image.

        Same as standard Decision Tree: 42 features

        Args:
            image: Image array of shape (height, width, 3), values in [0, 1]

        Returns:
            1D feature vector (42 features)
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

        features.append(np.mean(edge_magnitude))
        features.append(np.std(edge_magnitude))
        features.append(np.max(edge_magnitude))
        features.append(np.percentile(edge_magnitude, 90))

        # 4. Texture features (4 features)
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

        features.append(np.mean(gray))
        features.append(np.std(gray))
        features.append(np.median(gray))
        features.append(np.percentile(gray, 75) - np.percentile(gray, 25))

        # 6. Contrast and brightness (2 features)
        features.append(gray.max() - gray.min())
        features.append(np.mean(gray))

        return np.array(features, dtype=np.float32)

    def compute_derived_exif_features(self, exif_metadata: Dict[str, float]) -> np.ndarray:
        """Compute derived features that indicate depth-of-field bias.
        
        Portrait indicators:
        - Low f-number (f/1.4-f/2.8) + high shutter speed = shallow depth of field
        - Low f-number + high ISO = trying to maintain fast shutter in low light
        
        Landscape indicators:
        - High f-number (f/8-f/22) + low shutter speed = deep depth of field
        - High f-number + low ISO = prioritizing sharpness over speed
        
        Args:
            exif_metadata: Dictionary with focal_length, f_number, shutter_speed, iso
            
        Returns:
            Array of 5 derived features
        """
        f_num = exif_metadata["f_number"]
        shutter = exif_metadata["shutter_speed"]
        iso = exif_metadata["iso"]
        focal = exif_metadata["focal_length"]
        
        derived = []
        
        # Feature 1: Portrait bias score (low f-number + fast shutter)
        # Low f < 2.8 and fast shutter < 1/200s indicates portrait
        if f_num > 0 and shutter > 0:
            # Normalize: lower f-number and faster shutter = higher score
            portrait_bias = (1.0 / (f_num + 0.1)) * (1.0 / (shutter + 0.001))
            derived.append(portrait_bias)
        else:
            derived.append(0.0)
        
        # Feature 2: Landscape bias score (high f-number + slow shutter)
        # High f > 8 and slow shutter > 1/60s indicates landscape
        if f_num > 0 and shutter > 0:
            # Higher f-number and slower shutter = higher score
            landscape_bias = f_num * shutter
            derived.append(landscape_bias)
        else:
            derived.append(0.0)
        
        # Feature 3: ISO compensation ratio
        # High ISO with low f-number = trying to get both speed and DOF (portrait)
        if f_num > 0 and iso > 0:
            iso_aperture_ratio = iso / (f_num + 0.1)
            derived.append(iso_aperture_ratio)
        else:
            derived.append(0.0)
        
        # Feature 4: Exposure triangle balance
        # f-number * shutter_speed / ISO (normalized)
        if f_num > 0 and shutter > 0 and iso > 0:
            exposure_balance = (f_num * shutter) / (iso / 100.0)
            derived.append(exposure_balance)
        else:
            derived.append(0.0)
        
        # Feature 5: Depth of field indicator
        # Combination of focal length and f-number
        # Longer focal + lower f = shallower DOF (portrait)
        if f_num > 0 and focal > 0:
            dof_indicator = focal / (f_num + 0.1)
            derived.append(dof_indicator)
        else:
            derived.append(0.0)
        
        return np.array(derived, dtype=np.float32)

    def extract_all_features(
        self, image: np.ndarray, image_path: Optional[str] = None
    ) -> np.ndarray:
        """Extract EXIF + derived EXIF + image features.

        Args:
            image: Image array
            image_path: Optional path to image file for EXIF extraction

        Returns:
            Feature vector (51 features: 4 EXIF + 5 derived EXIF + 42 image)
        """
        # Extract image features
        image_features = self.extract_image_features(image)

        # Extract EXIF metadata
        exif_metadata = self.extract_exif_metadata(image_path if image_path else image)
        
        # Compute derived EXIF features for DOF bias detection
        derived_features = self.compute_derived_exif_features(exif_metadata)

        # Combine: [focal_length, f_number, shutter_speed, iso, ...5 derived..., ...42 image features...]
        all_features = np.concatenate(
            [
                [exif_metadata["focal_length"]],
                [exif_metadata["f_number"]],
                [exif_metadata["shutter_speed"]],
                [exif_metadata["iso"]],
                derived_features,
                image_features,
            ]
        )

        return all_features

    def extract_features_batch(
        self, images: np.ndarray, image_paths: list = None
    ) -> np.ndarray:
        """Extract features from a batch of images.

        Args:
            images: Batch of images, shape (batch_size, height, width, 3)
            image_paths: Optional list of image paths for EXIF

        Returns:
            Feature matrix of shape (batch_size, 51)
        """
        features_list = []

        for i, img in enumerate(images):
            img_path = image_paths[i] if image_paths and i < len(image_paths) else None
            features = self.extract_all_features(img, img_path)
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
            criterion="gini",
        )

        print("Decision Tree with EXIF Metadata Model built successfully!")
        print(f"  Max depth: {max_depth}")
        print(f"  Min samples split: {min_samples_split}")
        print(f"  Min samples leaf: {min_samples_leaf}")
        print(f"  Features: 4 EXIF + 5 derived (DOF bias) + 42 image = 51 total")
        print(f"  DOF bias detection: low f-number + fast shutter = portrait")
        print(f"                       high f-number + slow shutter = landscape")

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train the Decision Tree classifier with EXIF metadata.

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Not used (included for interface compatibility)
            **kwargs: Additional parameters

        Returns:
            Training history dictionary
        """
        if self.dt_model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        print("\nExtracting features from training data (EXIF + image features)...")

        # Extract all training data and features
        X_train = []
        y_train = []

        train_generator.reset()
        steps = train_generator.samples // train_generator.batch_size

        exif_available_count = 0

        for i in range(steps):
            batch_x, batch_y = next(train_generator)

            # Extract features for this batch
            # Note: We don't have image paths from generator, so EXIF will be -1
            batch_features = self.extract_features_batch(batch_x)

            # Count how many images have EXIF data
            exif_available_count += np.sum(batch_features[:, 0] != -1)

            X_train.append(batch_features)
            y_train.append(np.argmax(batch_y, axis=1))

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

        print("\nTraining Decision Tree with EXIF features...")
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

        # Store history
        self.history = {
            "accuracy": [train_accuracy],
            "val_accuracy": [val_accuracy],
            "loss": [1 - train_accuracy],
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
        """Get descriptive names for all features.

        Returns:
            List of 44 feature names
        """
        names = []

        # EXIF features (2)
        names.extend(["focal_length_mm", "f_number"])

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

    def predict(
        self, image: np.ndarray, image_path: Optional[str] = None
    ) -> Tuple[str, float]:
        """Make prediction on a single image.

        Args:
            image: Preprocessed image array of shape (height, width, 3), values in [0, 1]
            image_path: Optional path to image file for EXIF extraction

        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.dt_model is None:
            raise ValueError("Model must be built and trained before prediction")

        # Extract features (EXIF + image)
        features = self.extract_all_features(image, image_path)
        features = features.reshape(1, -1)

        # Scale features
        if self.feature_scaler is not None:
            features = self.feature_scaler.transform(features)

        # Make prediction
        prediction = self.dt_model.predict(features)[0]
        probabilities = self.dt_model.predict_proba(features)[0]
        confidence = float(probabilities[prediction])

        # Get class name
        class_names = self.config.get("class_names", ["portrait", "landscape"])
        predicted_class = class_names[prediction]

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save the trained model."""
        if self.dt_model is None:
            raise ValueError("No model to save. Train the model first.")

        model_data = {
            "dt_model": self.dt_model,
            "feature_scaler": self.feature_scaler,
            "config": self.config,
            "history": self.history if hasattr(self, "history") else None,
        }

        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

        print(f"Decision Tree with EXIF model saved to {filepath}")

    def load(self, filepath: str) -> None:
        """Load a trained model."""
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        self.dt_model = model_data["dt_model"]
        self.feature_scaler = model_data["feature_scaler"]
        self.config = model_data["config"]

        if "history" in model_data:
            self.history = model_data["history"]
            self.history = model_data['history']

        print(f"Decision Tree with EXIF model loaded from {filepath}")

    def evaluate(self, test_generator: Any) -> Tuple[float, float]:
        """Evaluate the model on test data."""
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
        loss = 1 - accuracy

        return loss, accuracy
