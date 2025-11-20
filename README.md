
# 🎤 Speech Emotion Recognition

Deep Learning system for recognizing human emotions from speech audio using CNN and LSTM architectures.

## 📁 Project Structure

```
speech-emotion-recognition/
│
├── feature_extraction.py    # Audio feature extraction module
├── model.py                 # Neural network architectures (CNN & LSTM)
├── train.py                 # Training pipeline
├── main.py                  # Main execution script
├── requirements.txt         # Python dependencies
│
├── data/
│   └── RAVDESS/            # Place RAVDESS dataset here
│       ├── Actor_01/
│       ├── Actor_02/
│       └── ...
│   └──  TESS/
|         ├── OAF_angry/
│         ├── OAF_disgust/
│         └── ... 
│
├── models/                  # Saved models (auto-created)
│   ├── lstm_finla.h5
│   └── best_lstm.h5
│
└── results/                 # Results and visualizations (auto-created)
    ├── lstm_training_history.png
    └── lstm_confusion_matrix.png
```

## 🚀 Quick Start

### 1. Setup Environment with Conda

```bash
# Create conda environment
conda create -n emotion python=3.10 -y

# Activate environment
conda activate emotion

# Install dependencies
conda install -c conda-forge librosa scikit-learn matplotlib seaborn pandas numpy -y
pip install tensorflow
```

### 2. Download Dataset

**RAVDESS Dataset**:
- Download from: https://www.kaggle.com/datasets/orvile/ravdess-dataset
- Extract to: `./wav data/RAVDESS/`
- Structure: `./data/RAVDESS/Actor_01/*.wav`, `Actor_02/*.wav`, etc.

**TESS Dataset**
- Download fomr: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess
- Extract to: `./wav data/TESS/
**Verify structure:**
```
./data/RAVDESS/
├── Actor_01/
│   ├── 03-01-01-01-01-01-01.wav
│   └── ...
├── Actor_02/
└── ... (up to Actor_24)
```

### 3. Run the Project

#### Train LSTM Model (Best Results - 95.19% Accuracy!) ⭐
```bash
python main.py --model_type lstm
```

#### Train CNN Model (Faster Alternative)
```bash
python main.py --model_type cnn
```

#### Custom Configuration
```bash
python main.py \
    --model_type cnn \
    --epochs 100 \
    --batch_size 32 \
    --show_summary
```

## 📊 Model Architectures

### 1. CNN Model (`--model_type cnn`)
- **Best for**: Fast training
- **Architecture**: 3 Conv1D blocks + 2 Dense layers
- **Parameters**: ~2M
- **Expected Accuracy**: 70-75%
- **Training Time**: 20-30 minutes

### 2. LSTM Model (`--model_type lstm`) ⭐ **Achieved 95.19% Accuracy**
- **Best for**: Highest accuracy, capturing temporal patterns
- **Architecture**: 3 LSTM layers + 2 Dense layers
- **Parameters**: ~3M
- **Achieved Accuracy**: 95.19% (Test), 97.14% (Validation)
- **Training Time**: 40-60 minutes
- **Epochs**: 63 (early stopping)

## 🎯 Features Extracted

The system extracts comprehensive audio features:

1. **MFCC** (40 coefficients) - Voice timbre and texture
2. **Mel Spectrogram** (128 bands) - Frequency content
3. **Chroma** (12 features) - Pitch class distribution
4. **Zero Crossing Rate** - Signal noisiness
5. **RMS Energy** - Loudness/intensity
6. **Spectral Features** - Centroid, rolloff, bandwidth

**Total Feature Dimension**: 193 features per audio sample

## 📈 Expected Results

### Performance Metrics

| Model | Accuracy | Training Time | Best For |
|-------|----------|---------------|----------|
| CNN | 70-75% | 20-30 min | Quick results |
| **LSTM** | **95.19%** | **40-60 min** | **Best accuracy** ⭐ |

### Actual Training Results (LSTM Model)

```
STEP 4: EVALUATING MODEL
================================================================

TEST ACCURACY: 0.9519 (95.19%)
================================================================

Final Results:
    Test Accuracy: 95.19%
    Model Type: LSTM
    Total Epochs: 63
    Best Val Accuracy: 97.14%

Saved Files:
    Best model: ./models/best_lstm.h5
    Final model: ./models/lstm_final.h5
    Training plot: ./results/lstm_training_history.png
    Confusion matrix: ./results/lstm_confusion_matrix.png

CLASSIFICATION REPORT
================================================================
              precision    recall  f1-score   support

       angry     0.97      0.97      0.97        88
     disgust     0.98      0.98      0.98        80
     fearful     0.96      0.96      0.96        74
       happy     0.92      0.92      0.92        77
     neutral     1.00      1.00      1.00        78
         sad     0.99      0.99      0.99        78
   surprised     0.86      0.86      0.86        86

    accuracy                         0.95       561
   macro avg     0.95      0.95      0.95       561
weighted avg     0.95      0.95      0.95       561
```

## 🔧 Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_path` | `./data/RAVDESS` | Path to dataset directory |
| `--dataset_type` | `ravdess` | Dataset type (only RAVDESS supported) |
| `--model_type` | `cnn` | Model: `cnn` or `lstm` |
| `--epochs` | `100` | Number of training epochs |
| `--batch_size` | `32` | Batch size for training |
| `--test_size` | `0.2` | Proportion of test set (0-1) |
| `--val_size` | `0.1` | Proportion of validation set (0-1) |
| `--results_path` | `./results` | Directory to save results |
| `--test_audio` | `None` | Path to test audio for prediction |
| `--show_summary` | `False` | Show model architecture summary |

## 🧪 Usage Examples

### Example 1: Train CNN Model (Recommended)
```bash
python main.py --model_type cnn --epochs 100
```

### Example 2: Train LSTM Model
```bash
python main.py --model_type lstm --epochs 100
```

### Example 3: Quick Test (10 epochs)
```bash
python main.py --model_type cnn --epochs 10 --batch_size 64
```

### Example 4: Training with Test Audio Prediction
```bash
python main.py \
    --model_type cnn \
    --epochs 100 \
    --test_audio ./samples/test_angry.wav \
    --show_summary
```

## 🔍 Prediction on New Audio

After training, use the saved model for predictions:

```python
from feature_extraction import AudioFeatureExtractor
from train import EmotionTrainer
from tensorflow import keras

# Load trained model
model = keras.models.load_model('./models/best_cnn.h5')

# Create trainer instance
trainer = EmotionTrainer(model, model_name='cnn')

# Note: You'll need the scaler and label_encoder from training
# Best approach: retrain or save these objects during training

# Predict
feature_extractor = AudioFeatureExtractor()
emotion, confidence, probs = trainer.predict_emotion(
    './test_audio.wav',
    feature_extractor
)

print(f"Predicted: {emotion} ({confidence*100:.2f}%)")
```

## 📊 Output Files

After successful execution:

### 1. Models (in `./models/`)
- `best_cnn.h5` - Best CNN model during training
- `cnn_final.h5` - Final CNN model after all epochs
- `best_lstm.h5` - Best LSTM model during training
- `lstm_final.h5` - Final LSTM model after all epochs

### 2. Visualizations (in `./results/`)
- `cnn_training_history.png` - CNN training curves
- `cnn_confusion_matrix.png` - CNN confusion matrix
- `lstm_training_history.png` - LSTM training curves
- `lstm_confusion_matrix.png` - LSTM confusion matrix

### 3. Console Output
- Detailed training logs
- Evaluation metrics
- Classification report

## 🐛 Troubleshooting

### Issue 1: "No such file or directory: data/RAVDESS"
**Solution**: Download and extract RAVDESS dataset to `./data/RAVDESS/`

### Issue 2: "ImportError: librosa"
**Solution**: 
```bash
conda activate emotion
conda install -c conda-forge librosa
```

### Issue 3: Low accuracy (<60%)
**Solutions**:
- Train for more epochs (`--epochs 150`)
- **Use LSTM model** (`--model_type lstm`) - achieved 95.19%
- Check dataset quality
- Verify all 1440 audio files are present

### Issue 4: Out of Memory
**Solutions**:
```bash
# Reduce batch size
python main.py --batch_size 16

# Or use smaller model
python main.py --model_type cnn
```

### Issue 5: "Error loading audio file"
**Solution**: Ensure audio files are:
- WAV format
- Not corrupted
- Accessible (check file permissions)

### Issue 6: Conda environment issues
**Solution**:
```bash
# Remove and recreate environment
conda deactivate
conda env remove -n emotion
conda create -n emotion python=3.10 -y
conda activate emotion

# Reinstall packages
conda install -c conda-forge librosa scikit-learn matplotlib seaborn pandas numpy -y
pip install tensorflow
```

## 🎓 Understanding the Output

### Training Progress
```
Epoch 45/100
45/45 [==============================] - 8s 175ms/step
loss: 0.4521 - accuracy: 0.8234 
val_loss: 0.6789 - val_accuracy: 0.7654
```
- `loss`: Training error (lower is better)
- `accuracy`: Training accuracy
- `val_accuracy`: Validation accuracy (most important)

### Early Stopping
```
Restoring model weights from the end of the best epoch: 35
```
Model automatically stops if no improvement for 20 epochs.

### Confusion Matrix Interpretation
- **Diagonal**: Correct predictions (darker = better)
- **Off-diagonal**: Misclassifications
- Common confusion: Sad ↔ Calm, Angry ↔ Fear

## 🔬 Dataset Information

### RAVDESS Emotions
The dataset contains 8 emotions:
1. **Neutral** - No emotion
2. **Calm** - Relaxed state
3. **Happy** - Joyful expression
4. **Sad** - Sorrowful expression
5. **Angry** - Angry expression
6. **Fearful** - Frightened expression
7. **Disgust** - Disgusted expression
8. **Surprised** - Surprised expression

### Dataset Statistics
- **Total files**: 1,440 audio files
- **Actors**: 24 (12 male, 12 female)
- **Duration**: ~3 seconds per file
- **Format**: 16-bit WAV, 48kHz
- **Size**: ~400 MB

### Filename Format
Example: `03-01-06-01-02-01-12.wav`
- `03`: Audio-only
- `01`: Speech (not song)
- `06`: Emotion (01=neutral, 02=calm, ..., 08=surprised)
- `01`: Normal intensity
- `02`: Statement ("Dogs are sitting by the door")
- `01`: 1st repetition
- `12`: Actor 12

## 📚 References


### Libraries
- TensorFlow: https://www.tensorflow.org/
- Librosa: https://librosa.org/
- Scikit-learn: https://scikit-learn.org/
- Conda: https://docs.conda.io/

### Papers
1. "Speech Emotion Recognition Using CNN and LSTM"
2. "Deep Learning for Speech Emotion Recognition"
3. "Emotion Recognition from Speech Using MFCCs and Deep Learning"

## 📧 Project Information

### Technologies Used
- **Python**: 3.10
- **Deep Learning**: TensorFlow/Keras
- **Audio Processing**: Librosa
- **Data Processing**: NumPy, Pandas
- **Visualization**: Matplotlib, Seaborn
- **Environment**: Conda



## 🎉 Success Criteria

Your project is successful if:
- ✅ Code runs without errors
- ✅ Test accuracy ≥ 65% (LSTM achieved **95.19%**! 🎉)
- ✅ Training and confusion matrix plots generated
- ✅ Model can predict emotions from new audio
- ✅ All files properly organized
- ✅ Documentation is clear

## 💡 Tips for Best Results

1. **Use LSTM model** - Achieved 95.19% accuracy in testing!
2. **Train for at least 50 epochs** - Model stopped at 63 epochs with early stopping
3. **Check dataset** - Ensure all 1440 files are present
4. **Monitor validation accuracy** - Should increase over epochs (peaked at 97.14%)
5. **Use Conda** - Better dependency management
6. **Save your work** - Models and plots are automatically saved

## 📝 For Your Project Report

Include these in your report:
1. **Model Architecture** - CNN or LSTM structure
2. **Training Process** - Epochs, batch size, optimization
3. **Results** - Accuracy, confusion matrix, classification report
4. **Feature Extraction** - MFCC, Mel Spectrogram explanation
5. **Challenges** - Issues faced and solutions
6. **Conclusion** - Model performance and future improvements

---

**Ready to start?**
```bash
conda activate emotion
python main.py --model_type lstm  # Best results: 95.19% accuracy!
```

Expected time: 40-60 minutes for LSTM
Expected accuracy: 90-95%

**Congratulations on your excellent results! 🎉**