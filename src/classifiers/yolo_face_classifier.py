"""YOLO-based face detection classifier for portrait vs landscape classification.

Uses YOLOv8 face detection model to classify images:
- If face(s) detected -> portrait
- If no face detected -> landscape
"""

import pickle
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier


class YOLOFaceClassifier(BaseClassifier):
    """Face detection-based classifier using YOLO.

    This classifier uses a pre-trained YOLO face detection model.
    No training is required - it uses face detection to classify:
    - Face detected = portrait
    - No face = landscape
    """

    def __init__(self, config: dict):
        """Initialize YOLO face classifier.

        Args:
            config: Dictionary containing classifier configuration
        """
        super().__init__(config)
        self.face_model = None
        self.confidence_threshold = config.get("confidence_threshold", 0.25)
        self.class_names = config.get("class_names", ["portrait", "landscape"])

    def build(self) -> None:
        """Load the YOLO face detection model."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics package is required for YOLO face detection.\n"
                "Install it with: poetry add ultralytics"
            )

        # Model selection:
        # - yolov8n.pt: general model, detects 'person' class (class 0 in COCO)
        # - yolov8n-face.pt: face-specific model (if available)
        model_path = self.config.get("model_path", "yolov8n.pt")

        print(f"Loading YOLO model: {model_path}")

        # Load the model
        self.face_model = YOLO(model_path)

        # Check if using a face-specific model or general model
        if "face" in model_path.lower():
            # Face-specific model - any detection means face found
            self.detection_mode = "face"
        else:
            # Use general YOLO model and detect 'person' class (class 0 in COCO)
            self.detection_mode = "person"

        print(f"YOLO Face Classifier built successfully!")
        print(f"Detection mode: {self.detection_mode}")
        print(f"Confidence threshold: {self.confidence_threshold}")

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Training is not required for this classifier.

        This method exists for API compatibility but the YOLO model
        is pre-trained for face/person detection.

        Args:
            train_generator: Training data generator (unused)
            validation_generator: Validation data generator (unused)
            epochs: Number of epochs (unused)
            **kwargs: Additional parameters (unused)

        Returns:
            None (no training history)
        """
        print("=" * 60)
        print("YOLO FACE CLASSIFIER - NO TRAINING REQUIRED")
        print("=" * 60)
        print("\nThis classifier uses a pre-trained face detection model.")
        print("Classification is based on face detection results:")
        print("  - Face detected -> portrait")
        print("  - No face detected -> landscape")
        print("\nSkipping training phase...")

        # For compatibility, return a mock history object
        class MockHistory:
            def __init__(self):
                self.history = {
                    "accuracy": [1.0],
                    "val_accuracy": [1.0],
                    "loss": [0.0],
                    "val_loss": [0.0],
                }

        self.history = MockHistory()
        return self.history

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Classify image based on face detection.

        Args:
            image: Image array of shape (height, width, 3), values 0-1 or 0-255

        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.face_model is None:
            raise ValueError("Model not loaded. Call build() first.")

        # Ensure image is in correct format (0-255 uint8)
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)

        # Run detection
        results = self.face_model(image, verbose=False, conf=self.confidence_threshold)

        # Check for detections
        detections = results[0].boxes

        if self.detection_mode == "face":
            # Face model - any detection means face found
            face_detected = len(detections) > 0
            if face_detected:
                # Get highest confidence
                confidence = (
                    float(detections.conf.max()) if len(detections) > 0 else 0.0
                )
            else:
                confidence = 1.0 - self.confidence_threshold  # Confidence in "no face"
        else:
            # Person detection mode (class 0 in COCO)
            person_detections = [d for d in detections if int(d.cls) == 0]
            face_detected = len(person_detections) > 0
            if face_detected:
                confidences = [float(d.conf) for d in person_detections]
                confidence = max(confidences)
            else:
                confidence = 1.0 - self.confidence_threshold

        if face_detected:
            return self.class_names[0], confidence  # portrait
        else:
            return self.class_names[1], confidence  # landscape

    def predict_batch(self, images: np.ndarray) -> list:
        """Classify multiple images.

        Args:
            images: Array of images, shape (batch, height, width, 3)

        Returns:
            List of (predicted_class, confidence) tuples
        """
        results = []
        for image in images:
            results.append(self.predict(image))
        return results

    def detect_faces(self, image: np.ndarray) -> dict:
        """Get detailed face detection results.

        Args:
            image: Image array

        Returns:
            Dictionary with detection details
        """
        if self.face_model is None:
            raise ValueError("Model not loaded. Call build() first.")

        # Ensure image is in correct format
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)

        results = self.face_model(image, verbose=False, conf=self.confidence_threshold)
        detections = results[0].boxes

        faces = []
        for det in detections:
            if self.detection_mode == "person" and int(det.cls) != 0:
                continue

            box = det.xyxy[0].cpu().numpy()
            faces.append(
                {
                    "bbox": box.tolist(),  # [x1, y1, x2, y2]
                    "confidence": float(det.conf),
                }
            )

        return {
            "num_faces": len(faces),
            "faces": faces,
            "classification": "portrait" if len(faces) > 0 else "landscape",
        }

    def save(self, filepath: str) -> None:
        """Save classifier configuration.

        Note: The YOLO model itself is not saved as it's loaded from
        pre-trained weights. Only the configuration is saved.

        Args:
            filepath: Path to save configuration
        """
        config_data = {
            "classifier_type": "yolo_face",
            "config": self.config,
            "confidence_threshold": self.confidence_threshold,
            "detection_mode": getattr(self, "detection_mode", "face"),
            "class_names": self.class_names,
        }

        with open(filepath, "wb") as f:
            pickle.dump(config_data, f)

        print(f"YOLO Face Classifier config saved to {filepath}")

    def load(self, filepath: str) -> None:
        """Load classifier configuration and rebuild model.

        Args:
            filepath: Path to saved configuration
        """
        with open(filepath, "rb") as f:
            config_data = pickle.load(f)

        self.config = config_data.get("config", self.config)
        self.confidence_threshold = config_data.get("confidence_threshold", 0.25)
        self.class_names = config_data.get("class_names", ["portrait", "landscape"])

        # Rebuild the model
        self.build()

        print(f"YOLO Face Classifier loaded from {filepath}")
