"""
train.py
Training pipeline for emotion recognition models
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os


class EmotionTrainer:
    """Training pipeline for emotion recognition models"""

    def __init__(self, model, model_name='emotion_model'):
        """
        Initialize trainer

        Args:
            model: Keras model to train
            model_name (str): Name for saving model and results
        """
        self.model = model
        self.model_name = model_name
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.history = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None

    def prepare_data(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """
        Prepare and split data for training

        Args:
            X (np.array): Feature matrix
            y (np.array): Labels
            test_size (float): Proportion of test set
            val_size (float): Proportion of validation set
            random_state (int): Random seed

        Returns:
            tuple: Split datasets
        """
        print("\n" + "=" * 60)
        print("PREPARING DATA")
        print("=" * 60)

        # Encode labels
        print("\n[1/3] Encoding labels...")
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded)

        print(f"  Classes found: {self.label_encoder.classes_}")
        print(f"  Number of classes: {len(self.label_encoder.classes_)}")

        # Split data: train, validation, test
        print("\n[2/3] Splitting data...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y_categorical,
            test_size=(test_size + val_size),
            random_state=random_state,
            stratify=y_encoded
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(test_size / (test_size + val_size)),
            random_state=random_state
        )

        print(f"  Training samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}")
        print(f"  Test samples: {len(X_test)}")

        # Standardize features
        print("\n[3/3] Standardizing features...")
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)

        print("  ✓ Feature standardization complete")

        # Store for later use
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test

        print("\n" + "=" * 60)
        print("DATA PREPARATION COMPLETE")
        print("=" * 60)

        return X_train, X_val, X_test, y_train, y_val, y_test

    def train(self, X_train=None, y_train=None, X_val=None, y_val=None,
              epochs=100, batch_size=32, save_best=True):
        """
        Train the model

        Args:
            X_train: Training features (uses stored if None)
            y_train: Training labels (uses stored if None)
            X_val: Validation features (uses stored if None)
            y_val: Validation labels (uses stored if None)
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            save_best (bool): Save best model during training

        Returns:
            History: Training history object
        """
        # Use stored data if not provided
        if X_train is None:
            X_train = self.X_train
            y_train = self.y_train
            X_val = self.X_val
            y_val = self.y_val

        print("\n" + "=" * 60)
        print("TRAINING MODEL")
        print("=" * 60)

        # Setup callbacks
        callbacks = []

        if save_best:
            # Create models directory if it doesn't exist
            os.makedirs('./models', exist_ok=True)

            checkpoint = ModelCheckpoint(
                f'./models/best_{self.model_name}.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            )
            callbacks.append(checkpoint)

        early_stop = EarlyStopping(
            monitor='val_accuracy',
            patience=20,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop)

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)

        # Display model info
        print(f"\nModel: {self.model.name}")
        print(f"Total parameters: {self.model.count_params():,}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")

        # Train model
        print("\nStarting training...\n")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)

        return self.history

    def evaluate(self, X_test=None, y_test=None):
        """
        Evaluate model on test set

        Args:
            X_test: Test features (uses stored if None)
            y_test: Test labels (uses stored if None)

        Returns:
            tuple: (accuracy, classification_report, confusion_matrix)
        """
        # Use stored data if not provided
        if X_test is None:
            X_test = self.X_test
            y_test = self.y_test

        print("\n" + "=" * 60)
        print("EVALUATING MODEL")
        print("=" * 60)

        # Make predictions
        print("\nMaking predictions...")
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)

        # Calculate metrics
        accuracy = accuracy_score(y_true_classes, y_pred_classes)
        report = classification_report(
            y_true_classes, y_pred_classes,
            target_names=self.label_encoder.classes_,
            digits=4
        )
        cm = confusion_matrix(y_true_classes, y_pred_classes)

        # Print results
        print(f"\n{'=' * 60}")
        print(f"TEST ACCURACY: {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print(f"{'=' * 60}")

        print("\n" + "=" * 60)
        print("CLASSIFICATION REPORT")
        print("=" * 60)
        print(report)

        return accuracy, report, cm

    def plot_training_history(self, save_path='./results'):
        """
        Plot training history

        Args:
            save_path (str): Directory to save plots
        """
        if self.history is None:
            print("No training history available. Train the model first.")
            return

        # Create results directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Accuracy plot
        ax1.plot(self.history.history['accuracy'], label='Train Accuracy', linewidth=2)
        ax1.plot(self.history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        # Loss plot
        ax2.plot(self.history.history['loss'], label='Train Loss', linewidth=2)
        ax2.plot(self.history.history['val_loss'], label='Val Loss', linewidth=2)
        ax2.set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(save_path, f'{self.model_name}_training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Training history plot saved: {plot_path}")

        plt.show()

    def plot_confusion_matrix(self, cm, save_path='./results'):
        """
        Plot confusion matrix

        Args:
            cm: Confusion matrix
            save_path (str): Directory to save plot
        """
        # Create results directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)

        plt.figure(figsize=(10, 8))

        # Create heatmap
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=self.label_encoder.classes_,
            yticklabels=self.label_encoder.classes_,
            cbar_kws={'label': 'Count'}
        )

        plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=13)
        plt.xlabel('Predicted Label', fontsize=13)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(save_path, f'{self.model_name}_confusion_matrix.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix plot saved: {plot_path}")

        plt.show()

    def predict_emotion(self, audio_file, feature_extractor):
        """
        Predict emotion from audio file

        Args:
            audio_file (str): Path to audio file
            feature_extractor: AudioFeatureExtractor instance

        Returns:
            tuple: (emotion, confidence, all_probabilities)
        """
        # Extract features
        features = feature_extractor.extract_all_features(audio_file)

        if features is None:
            print(f"Error: Could not extract features from {audio_file}")
            return None, None, None

        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        # Predict
        prediction = self.model.predict(features_scaled, verbose=0)
        predicted_class = np.argmax(prediction)
        confidence = prediction[0][predicted_class]
        emotion = self.label_encoder.inverse_transform([predicted_class])[0]

        return emotion, confidence, prediction[0]

    def save_model(self, filepath=None):
        """
        Save model to file

        Args:
            filepath (str): Path to save model
        """
        if filepath is None:
            os.makedirs('./models', exist_ok=True)
            filepath = f'./models/{self.model_name}_final.h5'

        self.model.save(filepath)
        print(f"\n✓ Model saved: {filepath}")


if __name__ == "__main__":
    print("Training Pipeline Module")
    print("=" * 50)
    print("This module provides training functionality.")
    print("Use main.py to run the complete pipeline.")