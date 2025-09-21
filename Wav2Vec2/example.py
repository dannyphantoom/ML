#!/usr/bin/env python3
"""
Example script demonstrating Wav2Vec2 usage.
This script shows how to use the model for feature extraction and basic training.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import Wav2Vec2Model
from data_utils import AudioProcessor
from train import Wav2Vec2Trainer, AudioDataset


def create_sample_audio():
    """Create a sample audio file for demonstration."""
    print("Creating sample audio file...")

    # Create synthetic audio (speech-like signal)
    sample_rate = 16000
    duration = 3.0
    samples = int(sample_rate * duration)

    # Generate synthetic speech signal
    t = np.linspace(0, duration, samples, False)

    # Create a signal with varying frequency content
    audio = np.zeros(samples)

    # Add fundamental frequency and harmonics
    for i in range(5):
        freq = 100 + i * 50  # Varying frequencies
        audio += 0.3 * np.sin(2 * np.pi * freq * t + np.random.random() * 2 * np.pi)

    # Add formant-like structure
    formants = [700, 1200, 2500]  # Vowel formants
    for f in formants:
        audio += 0.2 * np.sin(2 * np.pi * f * t)

    # Add some noise and normalize
    audio += 0.05 * np.random.randn(samples)
    audio = audio / np.max(np.abs(audio))

    # Save as WAV file
    import soundfile as sf
    sf.write('sample_audio.wav', audio, sample_rate)
    print(f"Created sample audio: sample_audio.wav ({duration}s, {sample_rate}Hz)")


def demonstrate_feature_extraction():
    """Demonstrate feature extraction from audio."""
    print("\n" + "="*50)
    print("DEMONSTRATION: Feature Extraction")
    print("="*50)

    # Create model
    model = Wav2Vec2Model(
        feature_dim=256,  # Smaller model for demo
        context_dim=384,
        num_layers=6,
        num_heads=6,
        codebook_size=100,
        codebook_dim=128
    )

    # Load audio
    processor = AudioProcessor()
    waveform = processor.load_audio('sample_audio.wav')

    print(f"Input audio shape: {waveform.shape}")

    # Extract features
    with torch.no_grad():
        outputs = model(waveform)

    # Print feature shapes
    features = outputs['features']
    contextual_features = outputs['contextual_features']
    quantized_features = outputs['quantized_features']

    print(f"CNN features shape: {features.shape}")
    print(f"Transformer features shape: {contextual_features.shape}")
    print(f"Quantized features shape: {quantized_features.shape}")

    # Visualize features
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # Plot waveform
    audio_np = waveform.squeeze().numpy()
    time = np.linspace(0, 3.0, len(audio_np))
    axes[0].plot(time, audio_np)
    axes[0].set_title('Audio Waveform')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')

    # Plot CNN features
    features_np = features.squeeze().cpu().numpy()
    im1 = axes[1].imshow(features_np.T, aspect='auto', origin='lower',
                        extent=[0, 3.0, 0, features_np.shape[1]])
    axes[1].set_title('CNN Features (Feature Encoder)')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Feature Dimension')
    plt.colorbar(im1, ax=axes[1])

    # Plot Transformer features
    contextual_np = contextual_features.squeeze().cpu().numpy()
    im2 = axes[2].imshow(contextual_np.T, aspect='auto', origin='lower',
                        extent=[0, 3.0, 0, contextual_np.shape[1]])
    axes[2].set_title('Contextual Features (Transformer)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Feature Dimension')
    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()
    plt.savefig('feature_extraction_demo.png', dpi=300, bbox_inches='tight')
    print("Saved feature visualization to: feature_extraction_demo.png")
    plt.show()


def demonstrate_training():
    """Demonstrate basic training setup."""
    print("\n" + "="*50)
    print("DEMONSTRATION: Training Setup")
    print("="*50)

    # Create a simple configuration
    config = {
        'model': {
            'feature_dim': 256,
            'context_dim': 384,
            'num_layers': 6,
            'num_heads': 6,
            'codebook_size': 100,
            'codebook_dim': 128
        },
        'training': {
            'learning_rate': 1e-4,
            'batch_size': 2,  # Small batch for demo
            'max_epochs': 3,  # Few epochs for demo
            'mask_ratio': 0.065,
            'temperature': 0.1,
            'codebook_weight': 1.0
        },
        'audio': {
            'sample_rate': 16000,
            'max_length': 48000,  # 3 seconds for demo
            'normalize': True
        },
        'device': 'cpu'  # Use CPU for demo
    }

    # Create dataset with our sample audio
    processor = AudioProcessor()
    audio_paths = ['sample_audio.wav']  # Use our created sample

    print(f"Creating dataset with {len(audio_paths)} audio files")
    print(f"Config: {config}")

    # Create dataset
    dataset = AudioDataset(
        audio_paths=audio_paths,
        processor=processor,
        max_length=config['audio']['max_length'],
        augment=False  # Disable augmentation for demo
    )

    print(f"Dataset created with {len(dataset)} samples")

    # Create trainer
    trainer = Wav2Vec2Trainer(config)

    print("Trainer created successfully!")
    print(f"Model parameters: {sum(p.numel() for p in trainer.model.parameters()):,}")


def demonstrate_inference():
    """Demonstrate inference capabilities."""
    print("\n" + "="*50)
    print("DEMONSTRATION: Inference")
    print("="*50)

    # This would normally load a trained model
    # For demo, we'll use the untrained model
    print("Note: This demo uses an untrained model.")
    print("In practice, you would load a checkpoint from training.")

    # Create inference model (simulated)
    model = Wav2Vec2Model(
        feature_dim=256,
        context_dim=384,
        num_layers=6,
        num_heads=6,
        codebook_size=100,
        codebook_dim=128
    )

    # Simulate feature extraction
    processor = AudioProcessor()
    waveform = processor.load_audio('sample_audio.wav')

    with torch.no_grad():
        outputs = model(waveform)

    # Show what inference can extract
    print("Inference outputs:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
        else:
            print(f"  {key}: {value}")


def main():
    """Run all demonstrations."""
    print("Wav2Vec2 Implementation Demonstration")
    print("=====================================")

    # Check if sample audio exists, create if not
    if not Path('sample_audio.wav').exists():
        create_sample_audio()

    try:
        # Run demonstrations
        demonstrate_feature_extraction()
        demonstrate_training()
        demonstrate_inference()

        print("\n" + "="*50)
        print("DEMONSTRATION COMPLETE!")
        print("="*50)
        print("\nTo run actual training:")
        print("1. Prepare your audio data (16kHz WAV files)")
        print("2. Update config.yaml with your settings")
        print("3. Run: python train.py --config config.yaml --data_dir /path/to/audio")
        print("\nTo explore the architecture:")
        print("Run: jupyter notebook Wav2Vec2_Explanation.ipynb")

    except Exception as e:
        print(f"Error during demonstration: {e}")
        print("Make sure all dependencies are installed:")
        print("pip install -r requirements.txt")


if __name__ == "__main__":
    main()
