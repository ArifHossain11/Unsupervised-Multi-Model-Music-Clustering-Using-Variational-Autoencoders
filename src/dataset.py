"""
Dataset processing module for audio and lyrics features
Handles feature extraction from music files
"""

import numpy as np
import librosa
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, List
import os
from pathlib import Path


class AudioFeatureExtractor:
    """Extract audio features from music files"""
    
    def __init__(self, sr: int = 22050, n_mfcc: int = 20, n_fft: int = 2048, 
                 hop_length: int = 512, n_mels: int = 128):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
    
    def extract_mfcc(self, audio_path: str, duration: float = 30.0) -> np.ndarray:
        """
        Extract MFCC features from audio file
        Returns: (n_mfcc, time_steps)
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr, duration=duration)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc, 
                                       n_fft=self.n_fft, hop_length=self.hop_length)
            # Normalize
            mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)
            return mfcc
        except Exception as e:
            print(f"Error extracting MFCC from {audio_path}: {e}")
            return np.zeros((self.n_mfcc, 100))
    
    def extract_melspectrogram(self, audio_path: str, duration: float = 30.0) -> np.ndarray:
        """
        Extract Mel-spectrogram from audio file
        Returns: (n_mels, time_steps)
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr, duration=duration)
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=self.n_mels,
                                                     n_fft=self.n_fft, hop_length=self.hop_length)
            # Convert to log scale (dB)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            # Normalize
            mel_spec_db = (mel_spec_db - np.mean(mel_spec_db)) / (np.std(mel_spec_db) + 1e-8)
            return mel_spec_db
        except Exception as e:
            print(f"Error extracting mel-spectrogram from {audio_path}: {e}")
            return np.zeros((self.n_mels, 100))
    
    def extract_combined_features(self, audio_path: str, duration: float = 30.0) -> np.ndarray:
        """
        Extract combined audio features including:
        - MFCCs, Chroma, Spectral contrast, Tonnetz
        Returns: flattened feature vector
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr, duration=duration)
            
            # MFCC
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            chroma_std = np.std(chroma, axis=1)
            
            # Spectral contrast
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            contrast_mean = np.mean(contrast, axis=1)
            contrast_std = np.std(contrast, axis=1)
            
            # Tonnetz (tonal centroid features) - with error handling
            try:
                tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
                tonnetz_mean = np.mean(tonnetz, axis=1)
                tonnetz_std = np.std(tonnetz, axis=1)
            except:
                # If tonnetz fails, use zeros
                tonnetz_mean = np.zeros(6)
                tonnetz_std = np.zeros(6)
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)
            zcr_mean = np.mean(zcr)
            zcr_std = np.std(zcr)
            
            # Spectral centroid
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            sc_mean = np.mean(spectral_centroid)
            sc_std = np.std(spectral_centroid)
            
            # Spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            sr_mean = np.mean(spectral_rolloff)
            sr_std = np.std(spectral_rolloff)
            
            # Combine all features
            features = np.concatenate([
                mfcc_mean, mfcc_std,
                chroma_mean, chroma_std,
                contrast_mean, contrast_std,
                tonnetz_mean, tonnetz_std,
                [zcr_mean, zcr_std, sc_mean, sc_std, sr_mean, sr_std]
            ])
            
            return features
        except Exception as e:
            print(f"Error extracting features from {audio_path}: {e}")
            # Return zero vector with expected dimension
            expected_dim = self.n_mfcc * 2 + 12 * 2 + 7 * 2 + 6 * 2 + 6
            return np.zeros(expected_dim)


class LyricsFeatureExtractor:
    """Extract features from song lyrics"""
    
    def __init__(self, vocab_size: int = 5000, max_length: int = 500):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.word_to_idx = {}
        self.idx_to_word = {}
    
    def build_vocabulary(self, lyrics_list: List[str]):
        """Build vocabulary from lyrics"""
        from collections import Counter
        import re
        
        word_counts = Counter()
        for lyrics in lyrics_list:
            words = re.findall(r'\w+', lyrics.lower())
            word_counts.update(words)
        
        # Get most common words
        most_common = word_counts.most_common(self.vocab_size - 2)  # Reserve for <PAD> and <UNK>
        
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word
    
    def extract_bow(self, lyrics: str) -> np.ndarray:
        """
        Extract Bag-of-Words representation
        Returns: (vocab_size,) vector
        """
        import re
        words = re.findall(r'\w+', lyrics.lower())
        bow = np.zeros(self.vocab_size)
        
        for word in words:
            idx = self.word_to_idx.get(word, 1)  # 1 is <UNK>
            bow[idx] += 1
        
        # Normalize
        if bow.sum() > 0:
            bow = bow / bow.sum()
        
        return bow
    
    def extract_tfidf(self, lyrics: str, idf_weights: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Extract TF-IDF representation
        """
        bow = self.extract_bow(lyrics)
        if idf_weights is not None:
            return bow * idf_weights
        return bow


def load_lyrics_corpus(lyrics_dir: str) -> Tuple[List[str], List[str]]:
    """Load all .txt lyrics files from a directory."""
    lyrics_dir = Path(lyrics_dir)
    texts = []
    names = []
    for path in sorted(lyrics_dir.glob('*.txt')):
        try:
            text = path.read_text(encoding='utf-8', errors='ignore')
            texts.append(text)
            names.append(path.name)
        except Exception as exc:
            print(f"Error reading {path}: {exc}")
    return texts, names


def load_lyrics_from_csv(csv_path: str, lyrics_col: str = None, id_col: str = None) -> Tuple[List[str], List[str]]:
    """Load lyrics from CSV file.
    
    Args:
        csv_path: Path to CSV file
        lyrics_col: Name of lyrics column (auto-detected if None)
        id_col: Name of ID/filename column (auto-detected if None)
    
    Returns:
        texts: List of lyrics strings
        ids: List of identifiers (filename stems or indices)
    """
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    
    # Auto-detect lyrics column
    if lyrics_col is None:
        # Look for common column names
        possible_cols = ['lyrics', 'lyric', 'text', 'song_lyrics', 'song_text']
        for col in possible_cols:
            if col in df.columns or col.lower() in [c.lower() for c in df.columns]:
                # Case-insensitive match
                lyrics_col = [c for c in df.columns if c.lower() == col.lower()][0]
                break
        
        if lyrics_col is None:
            # Use first text column with long strings
            for col in df.columns:
                if df[col].dtype == object:
                    avg_len = df[col].astype(str).str.len().mean()
                    if avg_len > 50:  # Likely lyrics if avg > 50 chars
                        lyrics_col = col
                        break
    
    if lyrics_col is None or lyrics_col not in df.columns:
        raise ValueError(f"Could not find lyrics column. Available columns: {list(df.columns)}")
    
    print(f"  Using lyrics column: '{lyrics_col}'")
    
    # Auto-detect ID column
    if id_col is None:
        possible_id_cols = ['id', 'filename', 'file', 'song_id', 'track_id', 'name', 'title']
        for col in possible_id_cols:
            if col in df.columns or col.lower() in [c.lower() for c in df.columns]:
                id_col = [c for c in df.columns if c.lower() == col.lower()][0]
                break
    
    # Extract texts
    texts = df[lyrics_col].fillna('').astype(str).tolist()
    
    # Extract IDs
    if id_col and id_col in df.columns:
        ids = df[id_col].astype(str).tolist()
        print(f"  Using ID column: '{id_col}'")
    else:
        ids = [str(i) for i in range(len(texts))]
        print(f"  No ID column found, using indices")
    
    return texts, ids


def build_lyrics_features(lyrics_path: str, vocab_size: int = 5000,
                          use_tfidf: bool = True, lyrics_col: str = None, 
                          id_col: str = None) -> Tuple[np.ndarray, List[str]]:
    """Build BoW/TF-IDF features from lyrics directory or CSV file.
    
    Args:
        lyrics_path: Path to lyrics directory (.txt files) or CSV file
        vocab_size: Vocabulary size
        use_tfidf: Use TF-IDF weighting
        lyrics_col: CSV lyrics column name (auto-detected if None)
        id_col: CSV ID column name (auto-detected if None)
    """
    path = Path(lyrics_path)
    
    # Check if CSV file or directory
    if path.is_file() and path.suffix == '.csv':
        texts, names = load_lyrics_from_csv(str(path), lyrics_col, id_col)
    elif path.is_dir():
        texts, names = load_lyrics_corpus(str(path))
    else:
        raise ValueError(f"Invalid lyrics path: {lyrics_path}. Must be directory with .txt or .csv file.")
    
    if not texts:
        return np.array([]), []
    
    extractor = LyricsFeatureExtractor(vocab_size=vocab_size)
    extractor.build_vocabulary(texts)

    # Simple IDF: log(N / df)
    idf_weights = None
    if use_tfidf:
        df = np.zeros(vocab_size)
        for text in texts:
            bow = extractor.extract_bow(text)
            df += (bow > 0).astype(float)
        n_docs = max(len(texts), 1)
        df[df == 0] = 1.0
        idf_weights = np.log(n_docs / df)

    feats = []
    for text in texts:
        if use_tfidf and idf_weights is not None:
            feat = extractor.extract_tfidf(text, idf_weights)
        else:
            feat = extractor.extract_bow(text)
        feats.append(feat)

    return np.array(feats), names


class MusicDataset(Dataset):
    """
    Dataset for hybrid music features (audio + lyrics)
    """
    def __init__(self, audio_features: np.ndarray, 
                 lyrics_features: Optional[np.ndarray] = None,
                 labels: Optional[np.ndarray] = None,
                 feature_type: str = 'audio'):
        """
        Args:
            audio_features: Audio feature array (n_samples, feature_dim)
            lyrics_features: Lyrics feature array (n_samples, feature_dim)
            labels: Labels for each sample (optional)
            feature_type: 'audio', 'lyrics', or 'hybrid'
        """
        self.audio_features = audio_features
        self.lyrics_features = lyrics_features
        self.labels = labels
        self.feature_type = feature_type
        
        if feature_type == 'hybrid' and lyrics_features is None:
            raise ValueError("lyrics_features required for hybrid mode")
    
    def __len__(self):
        return len(self.audio_features)
    
    def __getitem__(self, idx):
        if self.feature_type == 'audio':
            features = torch.FloatTensor(self.audio_features[idx])
        elif self.feature_type == 'lyrics':
            features = torch.FloatTensor(self.lyrics_features[idx])
        else:  # hybrid
            audio_feat = self.audio_features[idx]
            lyrics_feat = self.lyrics_features[idx]
            features = torch.FloatTensor(np.concatenate([audio_feat, lyrics_feat]))
        
        if self.labels is not None:
            return features, torch.LongTensor([self.labels[idx]])[0]
        return features


class SpectrogramDataset(Dataset):
    """
    Dataset for spectrogram/MFCC 2D features (for ConvVAE)
    """
    def __init__(self, spectrograms: np.ndarray, labels: Optional[np.ndarray] = None,
                 target_shape: Tuple[int, int] = (128, 128)):
        """
        Args:
            spectrograms: Array of spectrograms (n_samples, height, width)
            labels: Labels for each sample
            target_shape: Target (height, width) for resizing
        """
        self.spectrograms = spectrograms
        self.labels = labels
        self.target_shape = target_shape
    
    def __len__(self):
        return len(self.spectrograms)
    
    def _resize_spectrogram(self, spec: np.ndarray) -> np.ndarray:
        """Resize spectrogram to target shape"""
        from scipy.ndimage import zoom
        
        if spec.shape == self.target_shape:
            return spec
        
        zoom_factors = (self.target_shape[0] / spec.shape[0], 
                       self.target_shape[1] / spec.shape[1])
        resized = zoom(spec, zoom_factors, order=1)
        return resized
    
    def __getitem__(self, idx):
        spec = self.spectrograms[idx]
        
        # Handle both 2D (H, W) and 3D (C, H, W) inputs
        if spec.ndim == 3:
            # Already has channel dimension, extract it
            spec = spec[0] if spec.shape[0] == 1 else spec
        
        spec = self._resize_spectrogram(spec)
        # Add channel dimension
        spec = torch.FloatTensor(spec).unsqueeze(0)  # (1, H, W)
        
        if self.labels is not None:
            return spec, torch.LongTensor([self.labels[idx]])[0]
        return spec


def create_synthetic_dataset(n_samples: int = 500, n_features: int = 100, 
                            n_classes: int = 5, feature_type: str = 'audio',
                            random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic music dataset for testing
    Simulates clustered structure in feature space
    """
    np.random.seed(random_state)
    
    features = []
    labels = []
    
    samples_per_class = n_samples // n_classes
    
    for class_id in range(n_classes):
        # Create cluster centers
        center = np.random.randn(n_features) * 5
        
        # Generate samples around center
        class_samples = center + np.random.randn(samples_per_class, n_features) * 2
        
        features.append(class_samples)
        labels.extend([class_id] * samples_per_class)
    
    features = np.vstack(features)
    labels = np.array(labels)
    
    # Shuffle
    idx = np.random.permutation(len(features))
    features = features[idx]
    labels = labels[idx]
    
    # Normalize
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
    
    return features, labels


def load_audio_dataset(audio_dir: str, feature_extractor: AudioFeatureExtractor,
                      feature_type: str = 'combined', max_files: Optional[int] = None) -> np.ndarray:
    """
    Load and extract features from audio files in directory
    """
    audio_dir = Path(audio_dir)
    audio_files = list(audio_dir.glob('*.mp3')) + list(audio_dir.glob('*.wav'))
    
    if max_files:
        audio_files = audio_files[:max_files]
    
    features = []
    
    for audio_file in audio_files:
        if feature_type == 'mfcc':
            feat = feature_extractor.extract_mfcc(str(audio_file))
            feat = feat.flatten()
        elif feature_type == 'melspec':
            feat = feature_extractor.extract_melspectrogram(str(audio_file))
            feat = feat.flatten()
        else:  # combined
            feat = feature_extractor.extract_combined_features(str(audio_file))
        
        features.append(feat)
    
    return np.array(features)


def create_dataloaders(features: np.ndarray, labels: Optional[np.ndarray] = None,
                      batch_size: int = 32, train_split: float = 0.8,
                      random_state: int = 42) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test dataloaders
    """
    from sklearn.model_selection import train_test_split
    
    if labels is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, train_size=train_split, random_state=random_state, stratify=labels
        )
    else:
        X_train, X_test = train_test_split(
            features, train_size=train_split, random_state=random_state
        )
        y_train, y_test = None, None
    
    train_dataset = MusicDataset(X_train, labels=y_train, feature_type='audio')
    test_dataset = MusicDataset(X_test, labels=y_test, feature_type='audio')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader
