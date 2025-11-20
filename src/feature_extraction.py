

import numpy as np
import librosa
import os
import glob
import warnings

warnings.filterwarnings('ignore')


class AudioFeatureExtractor:
    """Extract audio features for emotion recognition"""

    def __init__(self, sample_rate=22050, duration=3):
        """
        Initialize feature extractor

        Args:
            sample_rate (int): Sample rate for audio processing
            duration (float): Duration of audio to process in seconds
        """
        self.sample_rate = sample_rate
        self.duration = duration
        self.max_length = sample_rate * duration

    def load_audio(self, file_path):
        """
        Load and preprocess audio file

        Args:
            file_path (str): Path to audio file

        Returns:
            tuple: (audio array, sample rate)
        """
        try:
            # Load audio file
            audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)

            # Pad or truncate to fixed length
            if len(audio) < self.max_length:
                audio = np.pad(audio, (0, self.max_length - len(audio)), mode='constant')
            else:
                audio = audio[:self.max_length]

            return audio, sr
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None, None

    def extract_mfcc(self, audio, sr, n_mfcc=40):
        """
        Extract MFCC features

        Returns:
            np.array: MFCC features
        """
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled

    def extract_mel_spectrogram(self, audio, sr, n_mels=128):

        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_scaled = np.mean(mel_db.T, axis=0)
        return mel_scaled

    def extract_chroma(self, audio, sr):
        """
        Extract Chroma features

        Returns:
            np.array: Chroma features
        """
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_scaled = np.mean(chroma.T, axis=0)
        return chroma_scaled

    def extract_zcr(self, audio):
        """
        Extract Zero Crossing Rate

        Returns:
            np.array: Zero crossing rate
        """
        zcr = librosa.feature.zero_crossing_rate(audio)
        zcr_scaled = np.mean(zcr.T, axis=0)
        return zcr_scaled

    def extract_rms(self, audio):
        """
        Extract Root Mean Square Energy

        Returns:
            np.array: RMS energy
        """
        rms = librosa.feature.rms(y=audio)
        rms_scaled = np.mean(rms.T, axis=0)
        return rms_scaled

    def extract_spectral_features(self, audio, sr):
        """
        Extract spectral features (centroid, rolloff, bandwidth)

        Returns:
            np.array: Spectral features
        """
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)

        features = np.hstack([
            np.mean(spectral_centroid.T, axis=0),
            np.mean(spectral_rolloff.T, axis=0),
            np.mean(spectral_bandwidth.T, axis=0)
        ])
        return features

    def extract_all_features(self, file_path):
        """
        Extract all features from audio file

        Args:
            file_path (str): Path to audio file

        Returns:
            np.array: Combined feature vector
        """
        audio, sr = self.load_audio(file_path)

        if audio is None:
            return None

        # Extract various features
        mfcc = self.extract_mfcc(audio, sr)
        mel = self.extract_mel_spectrogram(audio, sr)
        chroma = self.extract_chroma(audio, sr)
        zcr = self.extract_zcr(audio)
        rms = self.extract_rms(audio)
        spectral = self.extract_spectral_features(audio, sr)

        # Combine all features
        features = np.hstack([mfcc, mel, chroma, zcr, rms, spectral])

        return features


class DatasetLoader:
    """Load emotion recognition datasets"""

    def __init__(self, data_path):
        """
        Initialize dataset loader

        Args:
            data_path (str): Path to dataset directory
        """
        self.data_path = data_path
        self.feature_extractor = AudioFeatureExtractor()

    def load_ravdess(self):
        """
        Load RAVDESS dataset

        Returns:
            tuple: (features, labels)
        """
        emotion_map = {
            '01': 'neutral',
            '02': 'calm',
            '03': 'happy',
            '04': 'sad',
            '05': 'angry',
            '06': 'fearful',
            '07': 'disgust',
            '08': 'surprised'
        }

        audio_files = glob.glob(os.path.join(self.data_path, 'Actor_*/*.wav'))

        features_list = []
        emotions_list = []

        print(f"Found {len(audio_files)} audio files in RAVDESS dataset")

        for i, file_path in enumerate(audio_files):
            if i % 100 == 0:
                print(f"Processing file {i}/{len(audio_files)}")

            # Extract emotion from filename
            filename = os.path.basename(file_path)
            emotion_code = filename.split('-')[2]
            emotion = emotion_map.get(emotion_code, 'unknown')

            # Extract features
            features = self.feature_extractor.extract_all_features(file_path)

            if features is not None:
                features_list.append(features)
                emotions_list.append(emotion)

        print(f"Successfully processed {len(features_list)} files")
        return np.array(features_list), np.array(emotions_list)

    def load_tess(self):
        """
        Load TESS dataset

        Filename format: YAF_dog_angry.wav

        Returns:
            tuple: (features, labels)
        """
        emotion_map = {
            'angry': 'angry',
            'disgust': 'disgust',
            'fear': 'fearful',
            'happy': 'happy',
            'neutral': 'neutral',
            'ps': 'surprised',
            'sad': 'sad'
        }

        audio_files = glob.glob(os.path.join(self.data_path, '*/*.wav'))

        features_list = []
        emotions_list = []

        print(f"Found {len(audio_files)} audio files in TESS dataset")

        for i, file_path in enumerate(audio_files):
            if i % 100 == 0:
                print(f"Processing file {i}/{len(audio_files)}")

            # Extract emotion from filename
            filename = os.path.basename(file_path)
            emotion_key = filename.split('_')[-1].replace('.wav', '')
            emotion = emotion_map.get(emotion_key, 'unknown')

            # Extract features
            features = self.feature_extractor.extract_all_features(file_path)

            if features is not None:
                features_list.append(features)
                emotions_list.append(emotion)

        print(f"Successfully processed {len(features_list)} files")
        return np.array(features_list), np.array(emotions_list)


if __name__ == "__main__":
    # Test feature extraction
    print("Testing Feature Extraction Module")
    print("=" * 50)

    extractor = AudioFeatureExtractor()

    # Test with a sample file (update path as needed)
    test_file = "./data/RAVDESS/Actor_01/03-01-01-01-01-01-01.wav"

    if os.path.exists(test_file):
        features = extractor.extract_all_features(test_file)
        print(f"✓ Feature extraction successful!")
        print(f"  Feature vector shape: {features.shape}")
        print(f"  Feature vector size: {len(features)}")
    else:
        print(f"✗ Test file not found: {test_file}")
        print("  Please update the test_file path")