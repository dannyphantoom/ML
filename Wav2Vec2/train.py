#!/usr/bin/env python3
"""
Training script for Wav2Vec2 self-supervised learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
import yaml
import os
import logging
from pathlib import Path
from tqdm import tqdm
import wandb
from typing import Dict, List, Tuple, Optional
import random

from model import Wav2Vec2Model
from data_utils import AudioProcessor, create_dataloader, DataAugmentation


class AudioDataset(Dataset):
    """Dataset for loading audio files for self-supervised training."""

    def __init__(self, audio_paths: List[str], processor: AudioProcessor,
                 max_length: int = 160000, augment: bool = True):
        """
        Args:
            audio_paths: List of paths to audio files
            processor: Audio processor instance
            max_length: Maximum audio length in samples
            augment: Whether to apply data augmentation
        """
        self.audio_paths = audio_paths
        self.processor = processor
        self.max_length = max_length
        self.augment = augment
        self.augmentor = DataAugmentation()

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        audio_path = self.audio_paths[idx]

        try:
            # Load and process audio
            waveform = self.processor.load_audio(audio_path)
            waveform = self.processor.pad_or_truncate(waveform, self.max_length)

            # Apply augmentation if enabled
            if self.augment:
                if random.random() > 0.5:
                    waveform = self.augmentor.add_noise(waveform, 0.005)
                if random.random() > 0.5:
                    waveform = self.augmentor.time_stretch(waveform, random.uniform(0.8, 1.2))

            return {'audio': waveform, 'path': audio_path}

        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            # Return a random other sample if loading fails
            return self.__getitem__((idx + 1) % len(self.audio_paths))


class ContrastiveLoss(nn.Module):
    """Contrastive loss for self-supervised learning."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, q_features: torch.Tensor, k_features: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q_features: Query features [batch, time, dim]
            k_features: Key features [batch, time, dim]
            mask: Mask indicating which positions to predict [batch, time]

        Returns:
            Contrastive loss
        """
        batch_size, seq_len, dim = q_features.shape

        # Apply mask to get positions to predict
        q_masked = q_features[mask].view(-1, dim)  # [num_masked, dim]
        k_targets = k_features[~mask].view(-1, dim)  # [num_unmasked, dim]

        # Normalize features
        q_masked = F.normalize(q_masked, dim=-1)
        k_targets = F.normalize(k_targets, dim=-1)

        # Compute similarity matrix
        similarity = torch.mm(q_masked, k_targets.t()) / self.temperature  # [num_masked, num_unmasked]

        # Create labels (diagonal should be positive pairs)
        labels = torch.arange(similarity.size(0), device=similarity.device)

        # Compute cross-entropy loss
        loss = F.cross_entropy(similarity, labels)

        return loss


class Wav2Vec2Trainer:
    """Trainer class for Wav2Vec2 self-supervised learning."""

    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

        # Initialize model
        self.model = Wav2Vec2Model(
            feature_dim=config['model']['feature_dim'],
            context_dim=config['model']['context_dim'],
            num_layers=config['model']['num_layers'],
            num_heads=config['model']['num_heads'],
            codebook_size=config['model']['codebook_size'],
            codebook_dim=config['model']['codebook_dim']
        ).to(self.device)

        # Initialize processor and augmentor
        self.processor = AudioProcessor(
            sample_rate=config['audio']['sample_rate'],
            normalize=config['audio']['normalize']
        )
        self.augmentor = DataAugmentation(sample_rate=config['audio']['sample_rate'])

        # Initialize losses
        self.contrastive_loss = ContrastiveLoss(temperature=config['training']['temperature'])
        self.codebook_weight = config['training']['codebook_weight']

        # Initialize optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['max_epochs']
        )

        # Setup logging
        self.setup_logging()

        # Setup checkpoint directory
        self.checkpoint_dir = Path(config['training']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def create_mask(self, batch_size: int, seq_len: int, mask_ratio: float = 0.065) -> torch.Tensor:
        """
        Create mask for masked prediction.

        Args:
            batch_size: Batch size
            seq_len: Sequence length
            mask_ratio: Ratio of positions to mask

        Returns:
            Boolean mask tensor [batch, time]
        """
        # Calculate number of positions to mask per sample
        num_mask = int(seq_len * mask_ratio)

        # Create mask spans
        masks = []
        for _ in range(batch_size):
            mask = torch.zeros(seq_len, dtype=torch.bool)

            # Create random mask spans
            for _ in range(num_mask // 10 + 1):  # Each span covers ~10 positions
                start = random.randint(0, seq_len - 10)
                end = min(start + random.randint(1, 10), seq_len)
                mask[start:end] = True

            masks.append(mask)

        return torch.stack(masks)

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform one training step."""
        self.model.train()
        self.optimizer.zero_grad()

        # Move batch to device
        audio = batch['audio'].to(self.device)

        # Create mask
        batch_size, _, seq_len = audio.shape
        mask = self.create_mask(batch_size, seq_len // 320, self.config['training']['mask_ratio'])

        # Forward pass
        outputs = self.model(audio)

        # Get features
        contextual_features = outputs['contextual_features']
        codebook_loss = outputs['codebook_loss']

        # Apply feature projection for contrastive learning
        proj_features = F.normalize(contextual_features, dim=-1)

        # Compute contrastive loss
        contrastive_loss = self.contrastive_loss(proj_features, proj_features, mask)

        # Total loss
        total_loss = contrastive_loss + self.codebook_weight * codebook_loss

        # Backward pass
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

        # Optimizer step
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'contrastive_loss': contrastive_loss.item(),
            'codebook_loss': codebook_loss.item()
        }

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_losses = []

        with tqdm(dataloader, desc="Training") as pbar:
            for batch in pbar:
                losses = self.train_step(batch)
                epoch_losses.append(losses)

                # Update progress bar
                avg_loss = np.mean([loss['total_loss'] for loss in epoch_losses[-100:]])
                pbar.set_postfix({'loss': f'{avg_loss".4f"}'})

        # Compute average losses
        avg_losses = {}
        for key in epoch_losses[0].keys():
            avg_losses[key] = np.mean([loss[key] for loss in epoch_losses])

        return avg_losses

    def save_checkpoint(self, epoch: int, losses: Dict[str, float]):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch"03d"}.pt'

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'losses': losses,
            'config': self.config
        }

        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Saved checkpoint: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.logger.info(f"Loaded checkpoint: {checkpoint_path}")
        return checkpoint['epoch'], checkpoint['losses']

    def train(self, train_dataset: AudioDataset, num_epochs: int):
        """Main training loop."""
        # Initialize wandb if enabled
        if self.config['training']['use_wandb']:
            wandb.init(
                project=self.config['training']['wandb_project'],
                config=self.config,
                name=f"wav2vec2_{self.config['training']['run_name']}"
            )

        # Create dataloader
        dataloader = create_dataloader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['training']['num_workers']
        )

        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Dataset size: {len(train_dataset)}")
        self.logger.info(f"Batch size: {self.config['training']['batch_size']}")

        for epoch in range(num_epochs):
            self.logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train for one epoch
            epoch_losses = self.train_epoch(dataloader)

            # Step scheduler
            self.scheduler.step()

            # Log losses
            log_msg = f"Epoch {epoch + 1} losses: "
            for key, value in epoch_losses.items():
                log_msg += f"{key}: {value".4f"} "

            self.logger.info(log_msg)

            # Log to wandb
            if self.config['training']['use_wandb']:
                wandb.log(epoch_losses, step=epoch)

            # Save checkpoint
            if (epoch + 1) % self.config['training']['save_every'] == 0:
                self.save_checkpoint(epoch + 1, epoch_losses)

        # Save final checkpoint
        self.save_checkpoint(num_epochs, epoch_losses)

        if self.config['training']['use_wandb']:
            wandb.finish()


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_audio_paths(data_dir: str) -> List[str]:
    """Get all audio file paths from directory."""
    audio_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.ogg'}

    audio_paths = []
    for ext in audio_extensions:
        audio_paths.extend(Path(data_dir).rglob(f'*{ext}'))

    return [str(path) for path in audio_paths]


def main():
    parser = argparse.ArgumentParser(description='Train Wav2Vec2 model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--data_dir', type=str, required=True, help='Directory containing audio files')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs to train')
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override epochs if provided
    if args.epochs is not None:
        config['training']['max_epochs'] = args.epochs

    # Get audio paths
    audio_paths = get_audio_paths(args.data_dir)

    if len(audio_paths) == 0:
        raise ValueError(f"No audio files found in {args.data_dir}")

    print(f"Found {len(audio_paths)} audio files")

    # Create dataset
    processor = AudioProcessor(
        sample_rate=config['audio']['sample_rate'],
        normalize=config['audio']['normalize']
    )

    train_dataset = AudioDataset(
        audio_paths=audio_paths,
        processor=processor,
        max_length=config['audio']['max_length'],
        augment=config['training']['augment']
    )

    # Create trainer
    trainer = Wav2Vec2Trainer(config)

    # Start training
    trainer.train(train_dataset, config['training']['max_epochs'])


if __name__ == "__main__":
    main()
