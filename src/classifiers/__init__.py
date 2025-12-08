"""Base classifier interface for adaptability."""

from abc import ABC, abstractmethod
from typing import Any, Tuple

import numpy as np


class BaseClassifier(ABC):
    """Abstract base class for all classifiers."""

    def __init__(self, config: dict):
        """Initialize classifier with configuration.

        Args:
            config: Dictionary containing classifier configuration
        """
        self.config = config
        self.model = None
        self.history = None

    @abstractmethod
    def build(self) -> None:
        """Build the classifier model architecture."""
        pass

    @abstractmethod
    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train the classifier.

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs
            **kwargs: Additional training parameters

        Returns:
            Training history
        """
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Make prediction on a single image.

        Args:
            image: Preprocessed image array

        Returns:
            Tuple of (predicted_class, confidence)
        """
        pass

    def save(self, filepath: str) -> None:
        """Save the trained model.

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model has not been built or trained yet")
        self.model.save(filepath)

    def load(self, filepath: str) -> None:
        """Load a trained model.

        Args:
            filepath: Path to the saved model
        """
        raise NotImplementedError("Subclasses must implement load method")


# Import all classifiers after BaseClassifier is defined to avoid circular imports
from .cnn_classifier import CNNClassifier
from .cnn_finetuned_classifier import (
    CNNFineTuned1,
    CNNFineTuned2,
    CNNFineTuned3,
    CNNRegressionHybrid,
)
from .decision_tree_classifier import DecisionTreeImageClassifier
from .decision_tree_exif_classifier import DecisionTreeEXIFClassifier
from .ensemble_classifier import EnsembleClassifier
from .meta_ensemble_classifier import MetaEnsembleClassifier
from .regression_exif_classifier import RegressionEXIFClassifier
from .transfer_learning_classifier import TransferLearningClassifier
from .yolo_face_classifier import YOLOFaceClassifier

__all__ = [
    "BaseClassifier",
    "CNNClassifier",
    "CNNFineTuned1",
    "CNNFineTuned2",
    "CNNFineTuned3",
    "CNNRegressionHybrid",
    "DecisionTreeImageClassifier",
    "DecisionTreeEXIFClassifier",
    "RegressionEXIFClassifier",
    "YOLOFaceClassifier",
    "EnsembleClassifier",
    "MetaEnsembleClassifier",
    "TransferLearningClassifier",
]
