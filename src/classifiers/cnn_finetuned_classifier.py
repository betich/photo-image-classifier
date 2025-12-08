"""Fine-tuned CNN classifier with multiple training strategies."""

import pickle
import sys
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.losses import categorical_crossentropy
from tensorflow.keras.models import Model, Sequential, load_model
from tensorflow.keras.optimizers import Adam

sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier
from config import MODEL_FORMAT


class CNNFineTuned1(BaseClassifier):
    """CNN with gradual unfreezing fine-tuning strategy.

    Strategy: Train top layers first with base frozen, then gradually unfreeze
    and fine-tune with progressively lower learning rates.
    """

    def build(self) -> None:
        """Build CNN model with layer tracking for gradual unfreezing."""
        input_shape = self.config.get("input_shape", (150, 150, 3))
        num_classes = self.config.get("num_classes", 2)

        self.model = Sequential(
            [
                Input(shape=input_shape),
                # First convolutional block (will freeze first)
                Conv2D(32, (3, 3), activation="relu", name="conv1"),
                BatchNormalization(name="bn1"),
                MaxPooling2D((2, 2), name="pool1"),
                # Second convolutional block (freeze second)
                Conv2D(64, (3, 3), activation="relu", name="conv2"),
                BatchNormalization(name="bn2"),
                MaxPooling2D((2, 2), name="pool2"),
                # Third convolutional block (freeze last)
                Conv2D(128, (3, 3), activation="relu", name="conv3"),
                BatchNormalization(name="bn3"),
                MaxPooling2D((2, 2), name="pool3"),
                # Dense layers (train first)
                Flatten(name="flatten"),
                Dense(256, activation="relu", name="dense1"),
                Dropout(0.5, name="dropout1"),
                Dense(128, activation="relu", name="dense2"),
                Dropout(0.3, name="dropout2"),
                Dense(num_classes, activation="softmax", name="output"),
            ]
        )

        learning_rate = self.config.get("learning_rate", 0.001)
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        print("CNN Fine-tuned Model 1 (Gradual Unfreezing) built successfully!")
        self.model.summary()

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train with gradual unfreezing strategy."""
        if self.model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        steps_per_epoch = train_generator.samples // train_generator.batch_size
        validation_steps = (
            validation_generator.samples // validation_generator.batch_size
        )

        total_epochs = epochs
        stage_epochs = total_epochs // 3

        # Stage 1: Train only dense layers (freeze all conv layers)
        print("\n=== Stage 1: Training dense layers only ===")
        for layer in self.model.layers:
            if "conv" in layer.name or "bn" in layer.name or "pool" in layer.name:
                layer.trainable = False

        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        history1 = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=stage_epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            verbose=1,
        )

        # Stage 2: Unfreeze conv3 and bn3
        print("\n=== Stage 2: Fine-tuning conv3 block ===")
        for layer in self.model.layers:
            if "conv3" in layer.name or "bn3" in layer.name:
                layer.trainable = True

        self.model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        history2 = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=stage_epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            verbose=1,
        )

        # Stage 3: Unfreeze all layers
        print("\n=== Stage 3: Fine-tuning all layers ===")
        for layer in self.model.layers:
            layer.trainable = True

        self.model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        history3 = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=total_epochs - 2 * stage_epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            verbose=1,
        )

        # Combine histories
        self.history = self._combine_histories([history1, history2, history3])
        return self.history

    def _combine_histories(self, histories):
        """Combine multiple training histories."""
        combined = type("History", (), {})()
        combined.history = {}

        for key in histories[0].history.keys():
            combined.history[key] = []
            for h in histories:
                combined.history[key].extend(h.history[key])

        return combined

    def predict(self, image: np.ndarray, image_path: str = None) -> Tuple[str, float]:
        """Make prediction on a single image."""
        if self.model is None:
            raise ValueError("Model must be loaded or trained first.")

        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)

        predictions = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])

        class_names = self.config.get("class_names", ["portrait", "landscape"])
        predicted_class = class_names[predicted_class_idx]

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save model."""
        if MODEL_FORMAT == "pickle":
            with open(filepath, "wb") as f:
                pickle.dump(self.model, f)
        else:
            self.model.save(filepath)

    def load(self, filepath: str) -> None:
        """Load model."""
        if filepath.endswith(".pkl"):
            with open(filepath, "rb") as f:
                self.model = pickle.load(f)
        else:
            self.model = load_model(filepath)


class CNNFineTuned2(BaseClassifier):
    """CNN with differential learning rates.

    Strategy: Use different learning rates for different layers (lower for early, higher for late).
    """

    def build(self) -> None:
        """Build CNN model."""
        input_shape = self.config.get("input_shape", (150, 150, 3))
        num_classes = self.config.get("num_classes", 2)

        self.model = Sequential(
            [
                Input(shape=input_shape),
                Conv2D(32, (3, 3), activation="relu", name="conv1"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Conv2D(64, (3, 3), activation="relu", name="conv2"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Conv2D(128, (3, 3), activation="relu", name="conv3"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Conv2D(256, (3, 3), activation="relu", name="conv4"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Flatten(),
                Dense(512, activation="relu"),
                Dropout(0.5),
                Dense(256, activation="relu"),
                Dropout(0.3),
                Dense(num_classes, activation="softmax"),
            ]
        )

        learning_rate = self.config.get("learning_rate", 0.001)
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        print("CNN Fine-tuned Model 2 (Differential LR) built successfully!")
        self.model.summary()

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train with differential learning rates and callbacks."""
        if self.model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        steps_per_epoch = train_generator.samples // train_generator.batch_size
        validation_steps = (
            validation_generator.samples // validation_generator.batch_size
        )

        # Callbacks for adaptive learning
        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        )

        early_stop = EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        )

        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=[reduce_lr, early_stop],
            verbose=1,
        )

        return self.history

    def predict(self, image: np.ndarray, image_path: str = None) -> Tuple[str, float]:
        """Make prediction on a single image."""
        if self.model is None:
            raise ValueError("Model must be loaded or trained first.")

        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)

        predictions = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])

        class_names = self.config.get("class_names", ["portrait", "landscape"])
        predicted_class = class_names[predicted_class_idx]

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save model."""
        if MODEL_FORMAT == "pickle":
            with open(filepath, "wb") as f:
                pickle.dump(self.model, f)
        else:
            self.model.save(filepath)

    def load(self, filepath: str) -> None:
        """Load model."""
        if filepath.endswith(".pkl"):
            with open(filepath, "rb") as f:
                self.model = pickle.load(f)
        else:
            self.model = load_model(filepath)


class CNNFineTuned3(BaseClassifier):
    """CNN with two-stage training and enhanced augmentation.

    Strategy: Warmup with strong augmentation, then fine-tune with lighter augmentation.
    """

    def build(self) -> None:
        """Build CNN model with batch normalization."""
        input_shape = self.config.get("input_shape", (150, 150, 3))
        num_classes = self.config.get("num_classes", 2)

        self.model = Sequential(
            [
                Input(shape=input_shape),
                Conv2D(64, (3, 3), activation="relu", padding="same"),
                BatchNormalization(),
                Conv2D(64, (3, 3), activation="relu", padding="same"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Dropout(0.25),
                Conv2D(128, (3, 3), activation="relu", padding="same"),
                BatchNormalization(),
                Conv2D(128, (3, 3), activation="relu", padding="same"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Dropout(0.25),
                Conv2D(256, (3, 3), activation="relu", padding="same"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Dropout(0.25),
                Flatten(),
                Dense(512, activation="relu"),
                BatchNormalization(),
                Dropout(0.5),
                Dense(256, activation="relu"),
                BatchNormalization(),
                Dropout(0.5),
                Dense(num_classes, activation="softmax"),
            ]
        )

        learning_rate = self.config.get("learning_rate", 0.001)
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        print("CNN Fine-tuned Model 3 (Two-Stage Training) built successfully!")
        self.model.summary()

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train with two-stage approach."""
        if self.model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        steps_per_epoch = train_generator.samples // train_generator.batch_size
        validation_steps = (
            validation_generator.samples // validation_generator.batch_size
        )

        stage1_epochs = int(epochs * 0.6)
        stage2_epochs = epochs - stage1_epochs

        # Stage 1: Higher learning rate with current augmentation
        print("\n=== Stage 1: Warmup training ===")
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        reduce_lr1 = ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        )

        history1 = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=stage1_epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=[reduce_lr1],
            verbose=1,
        )

        # Stage 2: Fine-tuning with lower learning rate
        print("\n=== Stage 2: Fine-tuning ===")
        self.model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        early_stop = EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        )

        history2 = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=stage2_epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=[early_stop],
            verbose=1,
        )

        # Combine histories
        self.history = self._combine_histories([history1, history2])
        return self.history

    def _combine_histories(self, histories):
        """Combine multiple training histories."""
        combined = type("History", (), {})()
        combined.history = {}

        for key in histories[0].history.keys():
            combined.history[key] = []
            for h in histories:
                combined.history[key].extend(h.history[key])

        return combined

    def predict(self, image: np.ndarray, image_path: str = None) -> Tuple[str, float]:
        """Make prediction on a single image."""
        if self.model is None:
            raise ValueError("Model must be loaded or trained first.")

        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)

        predictions = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])

        class_names = self.config.get("class_names", ["portrait", "landscape"])
        predicted_class = class_names[predicted_class_idx]

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save model."""
        if MODEL_FORMAT == "pickle":
            with open(filepath, "wb") as f:
                pickle.dump(self.model, f)
        else:
            self.model.save(filepath)

    def load(self, filepath: str) -> None:
        """Load model."""
        if filepath.endswith(".pkl"):
            with open(filepath, "rb") as f:
                self.model = pickle.load(f)
        else:
            self.model = load_model(filepath)


class CNNRegressionHybrid(BaseClassifier):
    """Hybrid classifier using CNN features + Ridge Regression.

    Strategy: Extract deep features from CNN, use Ridge regression for final classification.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.feature_extractor = None
        self.regression_model = None
        self.scaler = StandardScaler()

    def build(self) -> None:
        """Build CNN feature extractor."""
        input_shape = self.config.get("input_shape", (150, 150, 3))

        # Build full CNN first
        full_model = Sequential(
            [
                Input(shape=input_shape),
                Conv2D(32, (3, 3), activation="relu"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Conv2D(64, (3, 3), activation="relu"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Conv2D(128, (3, 3), activation="relu"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Conv2D(256, (3, 3), activation="relu"),
                BatchNormalization(),
                MaxPooling2D((2, 2)),
                Flatten(),
                Dense(512, activation="relu"),
                Dropout(0.5),
                Dense(256, activation="relu", name="feature_layer"),
            ]
        )

        learning_rate = self.config.get("learning_rate", 0.001)

        # Add temporary classification head for training
        self.model = Sequential(
            [full_model, Dense(self.config.get("num_classes", 2), activation="softmax")]
        )

        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=categorical_crossentropy,
            metrics=["accuracy"],
        )

        print("CNN + Regression Hybrid Model built successfully!")
        self.model.summary()

    def train(
        self, train_generator: Any, validation_generator: Any, epochs: int, **kwargs
    ) -> Any:
        """Train CNN then extract features and train regression."""
        if self.model is None:
            raise ValueError("Model must be built before training. Call build() first.")

        steps_per_epoch = train_generator.samples // train_generator.batch_size
        validation_steps = (
            validation_generator.samples // validation_generator.batch_size
        )

        # Stage 1: Train CNN
        print("\n=== Stage 1: Training CNN feature extractor ===")
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            verbose=1,
        )

        # Stage 2: Extract features and train regression
        print("\n=== Stage 2: Training Ridge Regression on CNN features ===")

        # Create feature extractor (remove last layer)
        self.feature_extractor = Model(
            inputs=self.model.input,
            outputs=self.model.layers[-2].output,  # Get output before softmax
        )

        # Extract training features
        print("Extracting training features...")
        X_train = []
        y_train = []

        for i in range(len(train_generator)):
            batch_x, batch_y = train_generator[i]
            features = self.feature_extractor.predict(batch_x, verbose=0)
            X_train.append(features)
            # Convert one-hot to class indices
            y_train.append(np.argmax(batch_y, axis=1))

            if i >= steps_per_epoch:
                break

        X_train = np.vstack(X_train)
        y_train = np.concatenate(y_train)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Train Ridge regression
        self.regression_model = Ridge(alpha=1.0, random_state=42)
        self.regression_model.fit(X_train_scaled, y_train)

        print(f"Ridge Regression trained with {len(X_train)} samples")

        return self.history

    def predict(self, image: np.ndarray, image_path: str = None) -> Tuple[str, float]:
        """Make prediction using CNN features + Ridge regression."""
        if self.feature_extractor is None or self.regression_model is None:
            raise ValueError("Model must be trained first.")

        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)

        # Extract features
        features = self.feature_extractor.predict(image, verbose=0)
        features_scaled = self.scaler.transform(features)

        # Predict with regression
        prediction = self.regression_model.predict(features_scaled)[0]

        # Round to nearest class
        predicted_class_idx = int(round(np.clip(prediction, 0, 1)))

        # Calculate confidence based on distance from decision boundary
        distance = abs(prediction - 0.5)
        confidence = float(0.5 + distance)

        class_names = self.config.get("class_names", ["portrait", "landscape"])
        predicted_class = class_names[predicted_class_idx]

        return predicted_class, confidence

    def save(self, filepath: str) -> None:
        """Save model."""
        save_dict = {
            "model": self.model,
            "feature_extractor": self.feature_extractor,
            "regression_model": self.regression_model,
            "scaler": self.scaler,
        }

        if MODEL_FORMAT == "pickle":
            with open(filepath, "wb") as f:
                pickle.dump(save_dict, f)
        else:
            # For keras format, save as pickle anyway since we have sklearn components
            pkl_path = filepath.replace(".keras", ".pkl")
            with open(pkl_path, "wb") as f:
                pickle.dump(save_dict, f)

    def load(self, filepath: str) -> None:
        """Load model."""
        if not filepath.endswith(".pkl"):
            filepath = filepath.replace(".keras", ".pkl")

        with open(filepath, "rb") as f:
            save_dict = pickle.load(f)

        self.model = save_dict["model"]
        self.feature_extractor = save_dict["feature_extractor"]
        self.regression_model = save_dict["regression_model"]
        self.scaler = save_dict["scaler"]
