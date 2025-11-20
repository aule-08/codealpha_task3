
import tensorflow as tf
from tensorflow.keras import layers, models


class EmotionModels:
    """Collection of emotion recognition model architectures"""

    @staticmethod
    def build_cnn_model(input_shape, num_classes):
        """
        Build 1D CNN model for emotion recognition

        Args:
            input_shape (tuple): Shape of input features
            num_classes (int): Number of emotion classes

        Returns:
            keras.Model: Compiled CNN model
        """
        model = models.Sequential([
            layers.Input(shape=input_shape),
            layers.Reshape((input_shape[0], 1)),

            # Convolutional Block 1
            layers.Conv1D(128, kernel_size=5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),

            # Convolutional Block 2
            layers.Conv1D(256, kernel_size=5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),

            # Convolutional Block 3
            layers.Conv1D(512, kernel_size=5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),

            # Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),

            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),

            # Output Layer
            layers.Dense(num_classes, activation='softmax')
        ], name='CNN_Model')

        return model

    @staticmethod
    def build_lstm_model(input_shape, num_classes):
        """
        Build LSTM model for emotion recognition

        Args:
            input_shape (tuple): Shape of input features
            num_classes (int): Number of emotion classes

        Returns:
            keras.Model: Compiled LSTM model
        """
        model = models.Sequential([
            layers.Input(shape=input_shape),
            layers.Reshape((input_shape[0], 1)),

            # LSTM Layers
            layers.LSTM(256, return_sequences=True),
            layers.Dropout(0.3),

            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.3),

            layers.LSTM(64, return_sequences=False),
            layers.Dropout(0.3),

            # Dense Layers
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),

            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),

            # Output Layer
            layers.Dense(num_classes, activation='softmax')
        ], name='LSTM_Model')

        return model


    @staticmethod
    def get_model(model_type, input_shape, num_classes):
        """
        Factory method to get model by type

        Args:
            model_type (str): Type of model ('cnn', 'lstm', 'hybrid', 'deep_cnn')
            input_shape (tuple): Shape of input features
            num_classes (int): Number of emotion classes

        Returns:
            keras.Model: Compiled model
        """
        model_builders = {
            'cnn': EmotionModels.build_cnn_model,
            'lstm': EmotionModels.build_lstm_model,
            
        }

        if model_type not in model_builders:
            raise ValueError(f"Unknown model type: {model_type}. "
                             f"Choose from: {list(model_builders.keys())}")

        model = model_builders[model_type](input_shape, num_classes)

        # Compile model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model


if __name__ == "__main__":
    # Test model building
    print("Testing Model Architectures")
    print("=" * 50)

    input_shape = (193,)  # Typical feature vector size
    num_classes = 8  # Number of emotions

    models_to_test = ['cnn', 'lstm', 'hybrid', 'deep_cnn']

    for model_type in models_to_test:
        print(f"\n{model_type.upper()} Model:")
        model = EmotionModels.get_model(model_type, input_shape, num_classes)
        print(f"  ✓ Model created successfully")
        print(f"  Parameters: {model.count_params():,}")
        print(f"  Layers: {len(model.layers)}")