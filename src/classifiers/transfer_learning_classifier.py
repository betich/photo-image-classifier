"""Transfer Learning classifier using pre-trained models (ResNet, VGG, etc.)."""

import os
import pickle
import sys
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from tensorflow.keras.applications import VGG16, EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.losses import categorical_crossentropy
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier
from config import MODEL_FORMAT


class TransferLearningClassifier(BaseClassifier):
    """Transfer Learning classifier using pre-trained models for image classification."""

    AVAILABLE_MODELS = {
        "resnet50": ResNet50,
        "vgg16": VGG16,
        "mobilenetv2": MobileNetV2,
        "efficientnetb0": EfficientNetB0,
    }

    def __init__(self, config: dict):
        """Initialize the Transfer Learning classifier.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.base_model_name = config.get("base_model", "resnet50").lower()
        self.fine_tune = config.get("fine_tune", True)
        self.fine_tune_at = config.get(
            "fine_tune_at", 100
        )  # Layer to start fine-tuning from

    def build(self) -> None:
        """Build Transfer Learning model with pre-trained base."""
        input_shape = self.config.get("input_shape", (150, 150, 3))
        num_classes = self.config.get("num_classes", 2)

        if self.base_model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Unknown base model: {self.base_model_name}. "
                f"Available models: {list(self.AVAILABLE_MODELS.keys())}"
            )

        print(
            f"Building Transfer Learning model with {self.base_model_name.upper()}..."
        )
        print(f"Fine-tuning: {self.fine_tune}")

        # Load pre-trained model
        base_model_class = self.AVAILABLE_MODELS[self.base_model_name]

        # Create base model without top classification layer
        self.base_model = base_model_class(
            weights="imagenet", include_top=False, input_shape=input_shape
        )

        # Freeze base model initially
        self.base_model.trainable = False

        # Add custom classification head
        x = self.base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(256, activation="relu")(x)
        x = Dropout(0.5)(x)
        x = Dense(128, activation="relu")(x)
        x = Dropout(0.3)(x)
        predictions = Dense(num_classes, activation="softmax")(x)

        # Create final model
        self.model = Model(inputs=self.base_model.input, outputs=predictions)

        # Compile model
        learning_rate = self.config.get("learning_rate", 0.001)
        optimizer = Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer, loss=categorical_crossentropy, metrics=["accuracy"]
        )

        print(f"\n✓ Model built successfully!")
        print(f"  Base model: {self.base_model_name.upper()}")
        print(f"  Total layers: {len(self.model.layers)}")
        print(
            f"  Trainable layers: {sum([1 for layer in self.model.layers if layer.trainable])}"
        )
        print(f"  Total parameters: {self.model.count_params():,}")

        trainable_params = sum([np.prod(v.shape) for v in self.model.trainable_weights])
        print(f"  Trainable parameters: {trainable_params:,}")

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train the Transfer Learning classifier with optional fine-tuning.

        Training happens in two phases:
        1. Train only the top layers with frozen base
        2. (Optional) Fine-tune the entire network

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs
            **kwargs: Additional training parameters

        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        steps_per_epoch = train_generator.samples // train_generator.batch_size
        validation_steps = (
            validation_generator.samples // validation_generator.batch_size
        )

        # Phase 1: Train only top layers
        print("\n" + "=" * 60)
        print("PHASE 1: TRAINING TOP LAYERS (BASE MODEL FROZEN)")
        print("=" * 60)

        initial_epochs = epochs // 2 if self.fine_tune else epochs

        history1 = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=initial_epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            **kwargs,
        )

        # Phase 2: Fine-tune (if enabled)
        if self.fine_tune:
            print("\n" + "=" * 60)
            print("PHASE 2: FINE-TUNING ENTIRE NETWORK")
            print("=" * 60)

            # Unfreeze base model
            self.base_model.trainable = True

            # Optionally freeze early layers
            if self.fine_tune_at > 0:
                for layer in self.base_model.layers[: self.fine_tune_at]:
                    layer.trainable = False

                trainable_layers = sum(
                    [1 for layer in self.base_model.layers if layer.trainable]
                )
                print(f"Fine-tuning from layer {self.fine_tune_at}")
                print(
                    f"Trainable layers in base model: {trainable_layers}/{len(self.base_model.layers)}"
                )
            else:
                print("Fine-tuning all layers")

            # Recompile with lower learning rate for fine-tuning
            fine_tune_lr = self.config.get("fine_tune_lr", 0.0001)
            self.model.compile(
                optimizer=Adam(learning_rate=fine_tune_lr),
                loss=categorical_crossentropy,
                metrics=["accuracy"],
            )

            trainable_params = sum(
                [np.prod(v.shape) for v in self.model.trainable_weights]
            )
            print(f"Total trainable parameters: {trainable_params:,}")

            # Reset generators
            train_generator.reset()
            validation_generator.reset()

            # Continue training
            history2 = self.model.fit(
                train_generator,
                steps_per_epoch=steps_per_epoch,
                epochs=epochs,
                initial_epoch=initial_epochs,
                validation_data=validation_generator,
                validation_steps=validation_steps,
                **kwargs,
            )

            # Combine histories
            self.history = {
                "accuracy": history1.history["accuracy"] + history2.history["accuracy"],
                "val_accuracy": history1.history["val_accuracy"]
                + history2.history["val_accuracy"],
                "loss": history1.history["loss"] + history2.history["loss"],
                "val_loss": history1.history["val_loss"] + history2.history["val_loss"],
            }

            # Convert to history-like object
            class CombinedHistory:
                def __init__(self, history_dict):
                    self.history = history_dict

            self.history = CombinedHistory(self.history)
        else:
            self.history = history1

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)

        return self.history

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Make prediction on a single image.

        Args:
            image: Preprocessed image array of shape (height, width, 3)

        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.model is None:
            raise ValueError("Model must be built and trained before prediction")

        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)

        # Make prediction
        predictions = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])

        # Get class name
        class_names = self.config.get("class_names", ["portrait", "landscape"])
        predicted_class = class_names[predicted_class_idx]

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save the trained model.

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")

        if MODEL_FORMAT == "pickle":
            # Save as pickle with weights
            with open(filepath, "wb") as f:
                model_data = {
                    "weights": self.model.get_weights(),
                    "config": self.model.get_config(),
                    "optimizer_config": self.model.optimizer.get_config(),
                    "base_model_name": self.base_model_name,
                    "fine_tune": self.fine_tune,
                    "fine_tune_at": self.fine_tune_at,
                    "user_config": self.config,
                }
                pickle.dump(model_data, f)
            print(f"Transfer Learning model saved as pickle to {filepath}")
        else:
            # Save as Keras format
            self.model.save(filepath)

            # Save additional config
            config_path = filepath.replace(".keras", "_config.pkl")
            with open(config_path, "wb") as f:
                config_data = {
                    "base_model_name": self.base_model_name,
                    "fine_tune": self.fine_tune,
                    "fine_tune_at": self.fine_tune_at,
                    "user_config": self.config,
                }
                pickle.dump(config_data, f)

            print(f"Transfer Learning model saved as Keras to {filepath}")
            print(f"Config saved to {config_path}")

    def load(self, filepath: str) -> None:
        """Load a trained model.

        Args:
            filepath: Path to the saved model
        """
        from tensorflow.keras.models import load_model as keras_load_model

        if filepath.endswith(".pkl"):
            # Load from pickle
            with open(filepath, "rb") as f:
                model_data = pickle.load(f)

            self.base_model_name = model_data["base_model_name"]
            self.fine_tune = model_data["fine_tune"]
            self.fine_tune_at = model_data["fine_tune_at"]
            self.config = model_data["user_config"]

            # Rebuild model architecture
            self.build()

            # Restore weights
            self.model.set_weights(model_data["weights"])

            # Recompile with optimizer
            optimizer = Adam.from_config(model_data["optimizer_config"])
            self.model.compile(
                optimizer=optimizer, loss=categorical_crossentropy, metrics=["accuracy"]
            )

            print(f"Transfer Learning model loaded from pickle {filepath}")
        else:
            # Load from Keras format
            self.model = keras_load_model(filepath)

            # Load config
            config_path = filepath.replace(".keras", "_config.pkl")
            if os.path.exists(config_path):
                with open(config_path, "rb") as f:
                    config_data = pickle.load(f)

                self.base_model_name = config_data["base_model_name"]
                self.fine_tune = config_data["fine_tune"]
                self.fine_tune_at = config_data["fine_tune_at"]
                self.config = config_data["user_config"]

            print(f"Transfer Learning model loaded from Keras {filepath}")
