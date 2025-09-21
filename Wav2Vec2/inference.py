#!/usr/bin/env python3
"""
Inference script for Wav2Vec2 model.
Handles model loading, feature extraction, and transcription.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import yaml
import os
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import librosa
import matplotlib.pyplot as plt
from tqdm import tqdm
import soundfile as sf

from model import Wav2Vec2Model
from data_utils import AudioProcessor, FeatureExtractor


class Wav2Vec2Inference:
    """Inference class for Wav2Vec2 model."""

    def __init__(self, checkpoint_path: str, device: str = 'auto'):
        """
        Initialize inference model.

        Args:
            checkpoint_path: Path to model checkpoint
            device: Device to run inference on ('auto', 'cpu', 'cuda')
        """
        self.device = self._get_device(device)
        self.processor = AudioProcessor()

        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def _get_device(self, device: str) -> torch.device:
        """Get appropriate device for inference."""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            return torch.device(device)

    def _load_model(self, checkpoint_path: str) -> Wav2Vec2Model:
        """Load model from checkpoint."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Initialize model with config from checkpoint
        config = checkpoint.get('config', {})
        model = Wav2Vec2Model(
            feature_dim=config.get('model', {}).get('feature_dim', 512),
            context_dim=config.get('model', {}).get('context_dim', 768),
            num_layers=config.get('model', {}).get('num_layers', 12),
            num_heads=config.get('model', {}).get('num_heads', 12),
            codebook_size=config.get('model', {}).get('codebook_size', 320),
            codebook_dim=config.get('model', {}).get('codebook_dim', 256)
        )

        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)

        self.logger.info(f"Loaded model from {checkpoint_path}")
        return model

    @torch.no_grad()
    def extract_features(self, audio_path: str, layer: int = -1) -> np.ndarray:
        """
        Extract features from audio file.

        Args:
            audio_path: Path to audio file
            layer: Which layer to extract features from (-1 for final layer)

        Returns:
            Extracted features as numpy array
        """
        # Load and process audio
        waveform = self.processor.load_audio(audio_path)
        waveform = waveform.to(self.device)

        # Forward pass
        outputs = self.model(audio_path if isinstance(audio_path, str) else waveform)

        # Extract features from specified layer
        if layer == -1:
            features = outputs['contextual_features']
        else:
            # For intermediate layers, we'd need to modify the model to return intermediate outputs
            features = outputs['contextual_features']

        # Convert to numpy
        features_np = features.squeeze().cpu().numpy()

        return features_np

    @torch.no_grad()
    def process_batch(self, audio_paths: List[str], batch_size: int = 8) -> List[np.ndarray]:
        """
        Process multiple audio files in batches.

        Args:
            audio_paths: List of audio file paths
            batch_size: Batch size for processing

        Returns:
            List of feature arrays
        """
        features_list = []

        for i in tqdm(range(0, len(audio_paths), batch_size), desc="Processing audio"):
            batch_paths = audio_paths[i:i + batch_size]

            batch_waveforms = []
            for path in batch_paths:
                waveform = self.processor.load_audio(path)
                batch_waveforms.append(waveform)

            # Pad batch to same length
            max_length = max(w.shape[-1] for w in batch_waveforms)
            padded_waveforms = []
            for waveform in batch_waveforms:
                if waveform.shape[-1] < max_length:
                    padding = max_length - waveform.shape[-1]
                    waveform = F.pad(waveform, (0, padding))
                padded_waveforms.append(waveform)

            batch_tensor = torch.stack(padded_waveforms).to(self.device)

            # Extract features
            outputs = self.model(batch_tensor)
            features = outputs['contextual_features']

            # Convert to numpy and append
            for j in range(features.shape[0]):
                features_np = features[j].cpu().numpy()
                features_list.append(features_np)

        return features_list

    def get_quantized_representation(self, audio_path: str) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Get quantized representation of audio.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (quantized_features, codebook_indices)
        """
        # Load and process audio
        waveform = self.processor.load_audio(audio_path)
        waveform = waveform.to(self.device)

        # Forward pass
        outputs = self.model(waveform)

        quantized_features = outputs['quantized_features'].squeeze().cpu().numpy()
        codebook_indices = outputs['codebook_indices'].squeeze().cpu()

        return quantized_features, codebook_indices

    def compute_similarity(self, audio_path1: str, audio_path2: str) -> float:
        """
        Compute similarity between two audio files based on extracted features.

        Args:
            audio_path1: Path to first audio file
            audio_path2: Path to second audio file

        Returns:
            Similarity score between 0 and 1
        """
        # Extract features
        features1 = self.extract_features(audio_path1)
        features2 = self.extract_features(audio_path2)

        # Compute cosine similarity
        features1_flat = features1.reshape(-1, features1.shape[-1])
        features2_flat = features2.reshape(-1, features2.shape[-1])

        similarity_matrix = torch.mm(
            F.normalize(torch.from_numpy(features1_flat), dim=-1),
            F.normalize(torch.from_numpy(features2_flat), dim=-1).t()
        )

        return similarity_matrix.mean().item()

    def visualize_features(self, audio_path: str, save_path: str = None):
        """
        Visualize extracted features from audio.

        Args:
            audio_path: Path to audio file
            save_path: Optional path to save visualization
        """
        # Extract features
        features = self.extract_features(audio_path)

        # Load audio for comparison
        waveform, sr = librosa.load(audio_path)
        duration = len(waveform) / sr

        # Create visualization
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))

        # Plot waveform
        time = np.linspace(0, duration, len(waveform))
        axes[0].plot(time, waveform)
        axes[0].set_title('Audio Waveform')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Amplitude')

        # Plot features
        feature_time = np.linspace(0, duration, features.shape[0])
        im = axes[1].imshow(features.T, aspect='auto', origin='lower',
                           extent=[0, duration, 0, features.shape[1]])
        axes[1].set_title('Extracted Features')
        axes[1].set_xlabel('Time (s)')
        axes[1].set_ylabel('Feature Dimension')
        plt.colorbar(im, ax=axes[1])

        # Plot feature statistics
        feature_mean = features.mean(axis=0)
        feature_std = features.std(axis=0)
        axes[2].plot(feature_mean, label='Mean')
        axes[2].plot(feature_std, label='Std')
        axes[2].set_title('Feature Statistics')
        axes[2].set_xlabel('Feature Dimension')
        axes[2].legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved visualization to {save_path}")
        else:
            plt.show()

    def save_features(self, audio_path: str, output_path: str, format: str = 'npy'):
        """
        Save extracted features to file.

        Args:
            audio_path: Path to audio file
            output_path: Path to save features
            format: Output format ('npy', 'pt', 'txt')
        """
        features = self.extract_features(audio_path)

        if format == 'npy':
            np.save(output_path, features)
        elif format == 'pt':
            torch.save(torch.from_numpy(features), output_path)
        elif format == 'txt':
            np.savetxt(output_path, features)
        else:
            raise ValueError(f"Unsupported format: {format}")

        self.logger.info(f"Saved features to {output_path}")

    def transcribe_audio(self, audio_path: str, decoder_type: str = 'greedy') -> str:
        """
        Transcribe audio to text (requires a decoder head).

        Args:
            audio_path: Path to audio file
            decoder_type: Type of decoder to use

        Returns:
            Transcribed text
        """
        # This is a placeholder - in a full implementation, you'd need:
        # 1. A language model head
        # 2. A vocabulary
        # 3. A decoding strategy

        self.logger.warning("Transcription not implemented - this is a feature extraction model")
        return "Transcription not available"

    def evaluate_model(self, audio_paths: List[str], labels: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Evaluate model performance on a set of audio files.

        Args:
            audio_paths: List of audio file paths
            labels: Optional ground truth labels for evaluation

        Returns:
            Dictionary with evaluation metrics
        """
        features_list = self.process_batch(audio_paths)

        metrics = {
            'num_samples': len(features_list),
            'avg_feature_length': np.mean([f.shape[0] for f in features_list]),
            'avg_feature_dim': features_list[0].shape[1] if features_list else 0,
        }

        if labels:
            # If we have labels, we could compute classification metrics
            # This would require a classifier head
            self.logger.warning("Label-based evaluation not implemented")
            metrics['accuracy'] = 0.0

        return metrics


class AudioSearchEngine:
    """Simple audio search engine using Wav2Vec2 features."""

    def __init__(self, inference_model: Wav2Vec2Inference, audio_paths: List[str]):
        """
        Initialize search engine.

        Args:
            inference_model: Wav2Vec2Inference instance
            audio_paths: List of audio files to index
        """
        self.inference = inference_model
        self.audio_paths = audio_paths
        self.features = None
        self._build_index()

    def _build_index(self):
        """Build feature index for all audio files."""
        self.logger.info("Building feature index...")
        self.features = self.inference.process_batch(self.audio_paths)
        self.logger.info(f"Indexed {len(self.features)} audio files")

    def search(self, query_audio_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Search for similar audio files.

        Args:
            query_audio_path: Path to query audio
            top_k: Number of results to return

        Returns:
            List of (audio_path, similarity_score) tuples
        """
        # Extract query features
        query_features = self.inference.extract_features(query_audio_path)

        # Compute similarities
        similarities = []
        for i, features in enumerate(self.features):
            sim = self.inference.compute_similarity_from_features(query_features, features)
            similarities.append((self.audio_paths[i], sim))

        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def compute_similarity_from_features(self, features1: np.ndarray, features2: np.ndarray) -> float:
        """Compute similarity between two feature arrays."""
        # Flatten features
        f1_flat = features1.reshape(-1, features1.shape[-1])
        f2_flat = features2.reshape(-1, features2.shape[-1])

        # Compute cosine similarity
        similarity_matrix = torch.mm(
            F.normalize(torch.from_numpy(f1_flat), dim=-1),
            F.normalize(torch.from_numpy(f2_flat), dim=-1).t()
        )

        return similarity_matrix.mean().item()


def main():
    parser = argparse.ArgumentParser(description='Wav2Vec2 Inference')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--audio_path', type=str, help='Path to audio file for inference')
    parser.add_argument('--audio_dir', type=str, help='Directory containing audio files')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    parser.add_argument('--extract_features', action='store_true', help='Extract features from audio')
    parser.add_argument('--visualize', action='store_true', help='Visualize features')
    parser.add_argument('--batch_process', action='store_true', help='Process multiple files')
    parser.add_argument('--search', action='store_true', help='Search for similar audio')
    parser.add_argument('--query_audio', type=str, help='Query audio for search')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize inference model
    inference = Wav2Vec2Inference(args.checkpoint)

    if args.extract_features and args.audio_path:
        # Extract features from single audio file
        features = inference.extract_features(args.audio_path)
        output_path = os.path.join(args.output_dir, 'features.npy')
        np.save(output_path, features)
        print(f"Features saved to {output_path}")
        print(f"Feature shape: {features.shape}")

    if args.visualize and args.audio_path:
        # Visualize features
        output_path = os.path.join(args.output_dir, 'feature_visualization.png')
        inference.visualize_features(args.audio_path, output_path)

    if args.batch_process and args.audio_dir:
        # Process all audio files in directory
        audio_paths = []
        for ext in ['.wav', '.mp3', '.flac']:
            audio_paths.extend(Path(args.audio_dir).rglob(f'*{ext}'))

        audio_paths = [str(p) for p in audio_paths]

        if audio_paths:
            features_list = inference.process_batch(audio_paths)
            print(f"Processed {len(features_list)} audio files")

            # Save features
            for i, (path, features) in enumerate(zip(audio_paths, features_list)):
                filename = Path(path).stem
                output_path = os.path.join(args.output_dir, f'{filename}_features.npy')
                np.save(output_path, features)

    if args.search and args.query_audio and args.audio_dir:
        # Search for similar audio
        audio_paths = []
        for ext in ['.wav', '.mp3', '.flac']:
            audio_paths.extend(Path(args.audio_dir).rglob(f'*{ext}'))

        audio_paths = [str(p) for p in audio_paths]

        if audio_paths:
            search_engine = AudioSearchEngine(inference, audio_paths)
            results = search_engine.search(args.query_audio, top_k=5)

            print("Search results:")
            for i, (audio_path, similarity) in enumerate(results):
                print(f"{i+1}. {Path(audio_path).name} - Similarity: {similarity".4f"}")


if __name__ == "__main__":
    main()
