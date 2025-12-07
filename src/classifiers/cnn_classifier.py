"""CNN classifier implementation for image classification."""
import numpy as np
import pickle
from typing import Any, Tuple
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import categorical_crossentropy

import sys
from pathlib import Path
# Ensure parent directory is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifiers import BaseClassifier
from config import MODEL_FORMAT


class CNNClassifier(BaseClassifier):
    """Convolutional Neural Network classifier for image classification."""
    
    def build(self) -> None:
        """Build CNN model architecture."""
        input_shape = self.config.get('input_shape', (150, 150, 3))
        num_classes = self.config.get('num_classes', 2)
        
        self.model = Sequential([
            Input(shape=input_shape),
            
            # First convolutional block
            Conv2D(32, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            
            # Second convolutional block
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            
            # Third convolutional block
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            
            # Flatten and dense layers
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])
        
        # Compile the model
        learning_rate = self.config.get('learning_rate', 0.001)
        optimizer = Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss=categorical_crossentropy,
            metrics=['accuracy']
        )
        
        print("CNN Model built successfully!")
        self.model.summary()
    
    def train(self, train_generator: Any, validation_generator: Any, 
              epochs: int, **kwargs) -> Any:
        """Train the CNN classifier.
        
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
        validation_steps = validation_generator.samples // validation_generator.batch_size
        
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            **kwargs
        )
        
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
        class_names = self.config.get('class_names', ['portrait', 'landscape'])
        predicted_class = class_names[predicted_class_idx]
        
        return predicted_class, confidence
    
    def save(self, filepath: str) -> None:
        """Save the trained model.
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        if MODEL_FORMAT == 'pickle':
            # Save as pickle with weights
            with open(filepath, 'wb') as f:
                model_data = {
                    'weights': self.model.get_weights(),
                    'config': self.model.get_config(),
                    'optimizer_config': self.model.optimizer.get_config()
                }
                pickle.dump(model_data, f)
            print(f"Model saved as pickle to {filepath}")
        else:
            # Save as Keras format
            self.model.save(filepath)
            print(f"Model saved as Keras to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load a trained model.
        
        Args:
            filepath: Path to the saved model
        """
        if filepath.endswith('.pkl'):
            # Load from pickle
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            # Rebuild model from config
            self.model = Sequential.from_config(model_data['config'])
            
            # Recompile with optimizer
            optimizer = Adam.from_config(model_data['optimizer_config'])
            self.model.compile(
                optimizer=optimizer,
                loss=categorical_crossentropy,
                metrics=['accuracy']
            )
            
            # Restore weights
            self.model.set_weights(model_data['weights'])
            print(f"Model loaded from pickle {filepath}")
        else:
            # Load from Keras format
            self.model = load_model(filepath)
            print(f"Model loaded from Keras {filepath}")
