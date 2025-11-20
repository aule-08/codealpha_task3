"""
main.py
Main execution script for Speech Emotion Recognition

This script orchestrates the complete workflow:
1. Load and extract features from audio dataset
2. Prepare data for training
3. Build and train the model
4. Evaluate performance
5. Generate visualizations
6. Test predictions on new audio
"""

import os
import argparse
import numpy as np
from datetime import datetime

# Import custom modules
from feature_extraction import AudioFeatureExtractor, DatasetLoader
from model import EmotionModels
from train import EmotionTrainer


def main(config):
    """
    Main execution function

    Args:
        config (dict): Configuration parameters
    """

    print("\n" + "=" * 70)
    print(" " * 15 + "SPEECH EMOTION RECOGNITION SYSTEM")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 70)

    # =====================================================================
    # STEP 1: LOAD DATASET
    # =====================================================================
    print("\n" + "=" * 70)
    print("STEP 1: LOADING DATASET")
    print("=" * 70)

    data_loader = DatasetLoader(config['data_path'])

    # Choose dataset type
    if config['dataset_type'] == 'ravdess':
        X, y = data_loader.load_ravdess()
    elif config['dataset_type'] == 'tess':
        X, y = data_loader.load_tess()
    else:
        raise ValueError(f"Unknown dataset type: {config['dataset_type']}")

    print(f"\n✓ Dataset loaded successfully!")
    print(f"  Total samples: {len(X)}")
    print(f"  Feature dimension: {X.shape[1]}")
    print(f"  Number of emotions: {len(np.unique(y))}")
    print(f"  Emotions: {np.unique(y)}")

    # Display emotion distribution
    unique, counts = np.unique(y, return_counts=True)
    print(f"\n  Emotion distribution:")
    for emotion, count in zip(unique, counts):
        print(f"    {emotion}: {count} samples")

    # =====================================================================
    # STEP 2: BUILD MODEL
    # =====================================================================
    print("\n" + "=" * 70)
    print("STEP 2: BUILDING MODEL")
    print("=" * 70)

    input_shape = (X.shape[1],)
    num_classes = len(np.unique(y))

    print(f"\n  Building {config['model_type'].upper()} model...")
    model = EmotionModels.get_model(
        config['model_type'],
        input_shape,
        num_classes
    )

    print(f"\n✓ Model built successfully!")
    print(f"  Model name: {model.name}")
    print(f"  Total parameters: {model.count_params():,}")
    print(f"  Trainable parameters: {sum([np.prod(w.shape) for w in model.trainable_weights]):,}")

    # Display model architecture
    if config['show_model_summary']:
        print("\n  Model Architecture:")
        print("  " + "-" * 68)
        model.summary()
        print("  " + "-" * 68)

    # =====================================================================
    # STEP 3: PREPARE DATA AND TRAIN
    # =====================================================================
    print("\n" + "=" * 70)
    print("STEP 3: TRAINING MODEL")
    print("=" * 70)

    # Create trainer
    trainer = EmotionTrainer(model, model_name=config['model_type'])

    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(
        X, y,
        test_size=config['test_size'],
        val_size=config['val_size']
    )

    # Train model
    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        save_best=config['save_best_model']
    )

    # =====================================================================
    # STEP 4: EVALUATE MODEL
    # =====================================================================
    print("\n" + "=" * 70)
    print("STEP 4: EVALUATING MODEL")
    print("=" * 70)

    accuracy, report, cm = trainer.evaluate(X_test, y_test)

    # =====================================================================
    # STEP 5: GENERATE VISUALIZATIONS
    # =====================================================================
    print("\n" + "=" * 70)
    print("STEP 5: GENERATING VISUALIZATIONS")
    print("=" * 70)

    # Plot training history
    print("\n  Generating training history plot...")
    trainer.plot_training_history(save_path=config['results_path'])

    # Plot confusion matrix
    print("  Generating confusion matrix plot...")
    trainer.plot_confusion_matrix(cm, save_path=config['results_path'])

    # =====================================================================
    # STEP 6: SAVE MODEL
    # =====================================================================
    if config['save_final_model']:
        print("\n" + "=" * 70)
        print("STEP 6: SAVING FINAL MODEL")
        print("=" * 70)

        trainer.save_model()

    # =====================================================================
    # STEP 7: TEST PREDICTION (if test file provided)
    # =====================================================================
    if config['test_audio_file'] and os.path.exists(config['test_audio_file']):
        print("\n" + "=" * 70)
        print("STEP 7: TESTING PREDICTION")
        print("=" * 70)

        print(f"\n  Test audio file: {config['test_audio_file']}")

        feature_extractor = AudioFeatureExtractor()
        emotion, confidence, all_probs = trainer.predict_emotion(
            config['test_audio_file'],
            feature_extractor
        )

        if emotion is not None:
            print(f"\n  " + "=" * 66)
            print(f"  PREDICTION RESULT")
            print(f"  " + "=" * 66)
            print(f"  Predicted Emotion: {emotion.upper()}")
            print(f"  Confidence: {confidence * 100:.2f}%")
            print(f"\n  All emotion probabilities:")

            # Sort by probability
            emotion_probs = list(zip(trainer.label_encoder.classes_, all_probs))
            emotion_probs.sort(key=lambda x: x[1], reverse=True)

            for emo, prob in emotion_probs:
                bar = "█" * int(prob * 50)
                print(f"    {emo:12s}: {prob * 100:5.2f}% {bar}")

    # =====================================================================
    # FINAL SUMMARY
    # =====================================================================
    print("\n" + "=" * 70)
    print("EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"\n  Final Results:")
    print(f"    Test Accuracy: {accuracy * 100:.2f}%")
    print(f"    Model Type: {config['model_type'].upper()}")
    print(f"    Total Epochs: {len(history.history['loss'])}")
    print(f"    Best Val Accuracy: {max(history.history['val_accuracy']) * 100:.2f}%")

    if config['save_best_model']:
        print(f"\n  Saved Files:")
        print(f"    Best model: ./models/best_{config['model_type']}.h5")
    if config['save_final_model']:
        print(f"    Final model: ./models/{config['model_type']}_final.h5")

    print(f"    Training plot: {config['results_path']}/{config['model_type']}_training_history.png")
    print(f"    Confusion matrix: {config['results_path']}/{config['model_type']}_confusion_matrix.png")

    print(f"\n  Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")

    return trainer, accuracy


if __name__ == "__main__":
    # =====================================================================
    # CONFIGURATION
    # =====================================================================

    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Speech Emotion Recognition')
    parser.add_argument('--data_path', type=str, default='F:/kushan/Task 3/wav data/TESS',
                        help='Path to dataset directory')
    parser.add_argument('--dataset_type', type=str, default='tess',
                        choices=['ravdess', 'tess'],
                        help='Type of dataset to use')
    parser.add_argument('--model_type', type=str, default='lstm',
                        choices=['cnn', 'lstm'],
                        help='Type of model architecture')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Proportion of test set')
    parser.add_argument('--val_size', type=float, default=0.1,
                        help='Proportion of validation set')
    parser.add_argument('--results_path', type=str, default='./results',
                        help='Directory to save results')
    parser.add_argument('--test_audio', type=str, default=None,
                        help='Path to test audio file for prediction')
    parser.add_argument('--show_summary', action='store_true',
                        help='Show model summary')

    args = parser.parse_args()

    # Configuration dictionary
    config = {
        'data_path': args.data_path,
        'dataset_type': args.dataset_type,
        'model_type': args.model_type,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'test_size': args.test_size,
        'val_size': args.val_size,
        'results_path': args.results_path,
        'test_audio_file': args.test_audio,
        'save_best_model': True,
        'save_final_model': True,
        'show_model_summary': args.show_summary
    }

    # Create necessary directories
    os.makedirs(config['results_path'], exist_ok=True)
    os.makedirs('./models', exist_ok=True)

    # Run main pipeline
    try:
        trainer, accuracy = main(config)
        print("\n✓ All tasks completed successfully!")

    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")

    except Exception as e:
        print(f"\n\n✗ Error occurred: {str(e)}")
        import traceback

        traceback.print_exc()