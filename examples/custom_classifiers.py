"""
Example: How to add a new classifier to the system

This file demonstrates how to create a custom classifier that can be easily
swapped in place of the CNN classifier.
"""

from typing import Any, Tuple
import numpy as np
from src.classifiers.base import BaseClassifier


class ExampleRandomForestClassifier(BaseClassifier):
    """
    Example classifier using Random Forest (sklearn).
    
    This demonstrates how to implement a non-neural-network classifier
    that works with the same interface.
    """
    
    def build(self) -> None:
        """Build the Random Forest classifier."""
        from sklearn.ensemble import RandomForestClassifier
        
        n_estimators = self.config.get('n_estimators', 100)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42
        )
        print(f"Random Forest classifier built with {n_estimators} trees")
    
    def train(self, train_generator: Any, validation_generator: Any, 
              epochs: int, **kwargs) -> Any:
        """
        Train the Random Forest classifier.
        
        Note: For sklearn classifiers, we need to convert the image data
        from generators into flattened arrays.
        """
        if self.model is None:
            raise ValueError("Model must be built before training")
        
        # Extract all training data from generator
        print("Extracting training data...")
        X_train, y_train = [], []
        for i in range(len(train_generator)):
            batch_x, batch_y = train_generator[i]
            # Flatten images for traditional ML
            batch_x_flat = batch_x.reshape(batch_x.shape[0], -1)
            X_train.append(batch_x_flat)
            y_train.append(np.argmax(batch_y, axis=1))
        
        X_train = np.vstack(X_train)
        y_train = np.concatenate(y_train)
        
        print(f"Training on {len(X_train)} samples...")
        self.model.fit(X_train, y_train)
        
        # Evaluate on validation set
        print("Evaluating on validation set...")
        X_val, y_val = [], []
        for i in range(len(validation_generator)):
            batch_x, batch_y = validation_generator[i]
            batch_x_flat = batch_x.reshape(batch_x.shape[0], -1)
            X_val.append(batch_x_flat)
            y_val.append(np.argmax(batch_y, axis=1))
        
        X_val = np.vstack(X_val)
        y_val = np.concatenate(y_val)
        
        val_accuracy = self.model.score(X_val, y_val)
        print(f"Validation accuracy: {val_accuracy:.4f}")
        
        # Return a history-like object
        self.history = {
            'val_accuracy': [val_accuracy]
        }
        return self.history
    
    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Make prediction on a single image."""
        if self.model is None:
            raise ValueError("Model must be built and trained before prediction")
        
        # Flatten image
        img_flat = image.reshape(1, -1)
        
        # Make prediction
        prediction = self.model.predict(img_flat)[0]
        probabilities = self.model.predict_proba(img_flat)[0]
        confidence = float(probabilities[prediction])
        
        # Get class name
        class_names = self.config.get('class_names', ['portrait', 'landscape'])
        predicted_class = class_names[prediction]
        
        return predicted_class, confidence
    
    def save(self, filepath: str) -> None:
        """Save the trained Random Forest model."""
        import pickle
        
        if self.model is None:
            raise ValueError("Model has not been built or trained yet")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load a trained Random Forest model."""
        import pickle
        
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {filepath}")


class ExampleSVMClassifier(BaseClassifier):
    """
    Example classifier using Support Vector Machine.
    
    Another example showing how to implement different classification methods.
    """
    
    def build(self) -> None:
        """Build the SVM classifier."""
        from sklearn.svm import SVC
        
        kernel = self.config.get('kernel', 'rbf')
        C = self.config.get('C', 1.0)
        
        self.model = SVC(
            kernel=kernel,
            C=C,
            probability=True,  # Enable probability estimates
            random_state=42
        )
        print(f"SVM classifier built with {kernel} kernel and C={C}")
    
    def train(self, train_generator: Any, validation_generator: Any, 
              epochs: int, **kwargs) -> Any:
        """Train the SVM classifier."""
        # Similar implementation as Random Forest
        # Extract and flatten data, then train
        if self.model is None:
            raise ValueError("Model must be built before training")
        
        print("Extracting training data...")
        X_train, y_train = [], []
        for i in range(len(train_generator)):
            batch_x, batch_y = train_generator[i]
            batch_x_flat = batch_x.reshape(batch_x.shape[0], -1)
            X_train.append(batch_x_flat)
            y_train.append(np.argmax(batch_y, axis=1))
        
        X_train = np.vstack(X_train)
        y_train = np.concatenate(y_train)
        
        print(f"Training SVM on {len(X_train)} samples...")
        self.model.fit(X_train, y_train)
        
        print("Training complete!")
        return {}
    
    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Make prediction on a single image."""
        if self.model is None:
            raise ValueError("Model must be built and trained before prediction")
        
        img_flat = image.reshape(1, -1)
        prediction = self.model.predict(img_flat)[0]
        probabilities = self.model.predict_proba(img_flat)[0]
        confidence = float(probabilities[prediction])
        
        class_names = self.config.get('class_names', ['portrait', 'landscape'])
        predicted_class = class_names[prediction]
        
        return predicted_class, confidence
    
    def save(self, filepath: str) -> None:
        """Save the trained SVM model."""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load a trained SVM model."""
        import pickle
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {filepath}")


# To use these classifiers in train.py, you would:
# 1. Import the classifier: from classifiers.random_forest_classifier import RandomForestClassifier
# 2. Add it to the classifier_type conditions:
#    elif classifier_type.lower() == 'random_forest':
#        classifier = RandomForestClassifier(config)
# 3. Run: poetry run python src/train.py --classifier random_forest
