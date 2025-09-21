"""
Data utilities for Wav2Vec2 implementation.
Handles audio loading, feature extraction, and data preprocessing.
"""

import torch
import torchaudio
import numpy as np
import librosa
from typing import Tuple, List, Optional, Union
import random
import math


class AudioProcessor:
    """Handles audio loading and preprocessing for Wav2Vec2."""

    def __init__(self, sample_rate: int = 16000, normalize: bool = True):
        """
        Initialize audio processor.

        Args:
            sample_rate: Target sample rate for audio
            normalize: Whether to normalize audio waveforms
        """
        self.sample_rate = sample_rate
        self.normalize = normalize

    def load_audio(self, audio_path: str) -> torch.Tensor:
        """
        Load audio file and convert to tensor.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio waveform as tensor
        """
        waveform, sr = torchaudio.load(audio_path)

        # Convert to mono if stereo
        if waveform.shape[0] == 2:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Resample if necessary
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        if self.normalize:
            waveform = self.normalize_audio(waveform)

        return waveform

    def normalize_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """Normalize audio waveform to [-1, 1] range."""
        return waveform / (torch.max(torch.abs(waveform)) + 1e-8)

    def extract_features(self, waveform: torch.Tensor, n_mels: int = 80) -> torch.Tensor:
        """
        Extract mel-spectrogram features from audio waveform.

        Args:
            waveform: Input audio waveform
            n_mels: Number of mel frequency bins

        Returns:
            Mel-spectrogram features
        """
        # Convert to numpy for librosa processing
        audio_np = waveform.squeeze().numpy()

        # Extract mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio_np,
            sr=self.sample_rate,
            n_mels=n_mels,
            hop_length=320,  # ~20ms at 16kHz
            win_length=640,  # ~40ms at 16kHz
            fmax=8000
        )

        # Convert to log scale
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

        # Normalize
        log_mel_spec = (log_mel_spec - log_mel_spec.mean()) / (log_mel_spec.std() + 1e-8)

        return torch.from_numpy(log_mel_spec).float()

    def pad_or_truncate(self, waveform: torch.Tensor, max_length: int) -> torch.Tensor:
        """
        Pad or truncate waveform to specified length.

        Args:
            waveform: Input waveform
            max_length: Target length in samples

        Returns:
            Padded/truncated waveform
        """
        current_length = waveform.shape[-1]

        if current_length > max_length:
            # Truncate
            return waveform[..., :max_length]
        elif current_length < max_length:
            # Pad
            padding = max_length - current_length
            return torch.nn.functional.pad(waveform, (0, padding))
        else:
            return waveform


class FeatureExtractor:
    """Extracts convolutional features for Wav2Vec2 feature encoder."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def extract_conv_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract convolutional features from raw waveform.

        Args:
            waveform: Input audio waveform [batch, time]

        Returns:
            Convolutional features [batch, time, features]
        """
        # Normalize waveform
        waveform = waveform / (torch.max(torch.abs(waveform)) + 1e-8)

        # Add batch dimension if needed
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        batch_size = waveform.shape[0]

        # Extract features for each sample in batch
        features_list = []
        for i in range(batch_size):
            # Convert to numpy for processing
            audio_np = waveform[i].numpy()

            # Extract MFCC features (simplified version of Wav2Vec2 feature extraction)
            mfcc = librosa.feature.mfcc(
                y=audio_np,
                sr=self.sample_rate,
                n_mfcc=40,
                hop_length=320,
                win_length=400,
                n_fft=512
            )

            features_list.append(torch.from_numpy(mfcc).T)

        # Stack features
        features = torch.stack(features_list)

        return features.float()

    def normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize convolutional features."""
        return (features - features.mean(dim=-1, keepdim=True)) / (features.std(dim=-1, keepdim=True) + 1e-8)


class DataAugmentation:
    """Applies data augmentation for training."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def time_masking(self, features: torch.Tensor, max_mask_length: int = 10) -> torch.Tensor:
        """
        Apply time masking for SpecAugment.

        Args:
            features: Input features [time, features]
            max_mask_length: Maximum length of mask

        Returns:
            Masked features
        """
        time_steps = features.shape[0]

        # Choose random mask length
        mask_length = random.randint(1, max_mask_length)

        # Choose random start position
        start = random.randint(0, time_steps - mask_length)

        # Apply mask (set to zero)
        features = features.clone()
        features[start:start + mask_length, :] = 0

        return features

    def frequency_masking(self, features: torch.Tensor, max_mask_length: int = 10) -> torch.Tensor:
        """
        Apply frequency masking for SpecAugment.

        Args:
            features: Input features [time, features]
            max_mask_length: Maximum length of mask

        Returns:
            Masked features
        """
        time_steps, feature_dim = features.shape

        # Choose random mask length
        mask_length = random.randint(1, max_mask_length)

        # Choose random start position
        start = random.randint(0, feature_dim - mask_length)

        # Apply mask (set to zero)
        features = features.clone()
        features[:, start:start + mask_length] = 0

        return features

    def add_noise(self, waveform: torch.Tensor, noise_factor: float = 0.005) -> torch.Tensor:
        """Add random noise to waveform."""
        noise = torch.randn_like(waveform) * noise_factor
        return waveform + noise

    def time_stretch(self, waveform: torch.Tensor, rate: float = 0.9) -> torch.Tensor:
        """Apply time stretching."""
        # Convert to numpy for processing
        audio_np = waveform.squeeze().numpy()

        # Apply time stretch
        stretched = librosa.effects.time_stretch(audio_np, rate=rate)

        return torch.from_numpy(stretched).unsqueeze(0)

    def pitch_shift(self, waveform: torch.Tensor, sr: int = 16000, n_steps: int = 2) -> torch.Tensor:
        """Apply pitch shifting."""
        # Convert to numpy for processing
        audio_np = waveform.squeeze().numpy()

        # Apply pitch shift
        shifted = librosa.effects.pitch_shift(audio_np, sr=sr, n_steps=n_steps)

        return torch.from_numpy(shifted).unsqueeze(0)


def collate_fn(batch: List) -> dict:
    """
    Custom collate function for DataLoader.

    Args:
        batch: List of data samples

    Returns:
        Dictionary with batched data
    """
    # Assume each item in batch is a dictionary with 'audio', 'features', 'labels' etc.
    batch_dict = {}

    for key in batch[0].keys():
        if isinstance(batch[0][key], torch.Tensor):
            # Stack tensors
            batch_dict[key] = torch.stack([item[key] for item in batch])
        elif isinstance(batch[0][key], np.ndarray):
            # Convert numpy arrays to tensors and stack
            batch_dict[key] = torch.stack([torch.from_numpy(item[key]) for item in batch])
        else:
            # Keep other data types as lists
            batch_dict[key] = [item[key] for item in batch]

    return batch_dict


def create_dataloader(dataset, batch_size: int = 32, shuffle: bool = True,
                     num_workers: int = 4) -> torch.utils.data.DataLoader:
    """
    Create DataLoader with custom collate function.

    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes

    Returns:
        DataLoader instance
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
