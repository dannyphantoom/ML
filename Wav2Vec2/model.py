"""
Wav2Vec2 Model Implementation
Based on the paper "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import math
import numpy as np


class ConvLayerBlock(nn.Module):
    """Convolutional layer block with layer normalization and GELU activation."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, dropout: float = 0.1):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=kernel_size // 2
        )
        self.layer_norm = nn.LayerNorm(out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, channels, time]

        Returns:
            Output tensor after conv, norm, activation, dropout
        """
        x = self.conv(x)
        # Layer norm expects [batch, time, channels]
        x = x.transpose(1, 2)
        x = self.layer_norm(x)
        x = x.transpose(1, 2)
        x = self.activation(x)
        x = self.dropout(x)
        return x


class FeatureEncoder(nn.Module):
    """Feature encoder that processes raw audio waveforms into features."""

    def __init__(self, input_dim: int = 1, output_dim: int = 512):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            # First block
            ConvLayerBlock(input_dim, 512, kernel_size=10, stride=5),
            ConvLayerBlock(512, 512, kernel_size=3, stride=2),
            ConvLayerBlock(512, 512, kernel_size=3, stride=2),
            ConvLayerBlock(512, 512, kernel_size=3, stride=2),
            ConvLayerBlock(512, 512, kernel_size=3, stride=2),
            ConvLayerBlock(512, 512, kernel_size=2, stride=2),
            ConvLayerBlock(512, 512, kernel_size=2, stride=2),
        )

        # Feature projection
        self.feature_projection = nn.Sequential(
            nn.Linear(512, output_dim),
            nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input waveform [batch, time] or [batch, 1, time]

        Returns:
            Features [batch, time, feature_dim]
        """
        # Add channel dimension if needed
        if x.dim() == 2:
            x = x.unsqueeze(1)

        # Convolutional feature extraction
        x = self.feature_extractor(x)

        # Project to output dimension
        # x: [batch, channels, time] -> [batch, time, channels]
        x = x.transpose(1, 2)
        x = self.feature_projection(x)

        return x


class PositionalEmbedding(nn.Module):
    """Learnable positional embeddings."""

    def __init__(self, max_length: int, embed_dim: int):
        super().__init__()
        self.embeddings = nn.Embedding(max_length, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, time, features]

        Returns:
            Positional embeddings [batch, time, features]
        """
        batch_size, seq_len, _ = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        return self.embeddings(positions)


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        assert embed_dim % num_heads == 0, f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

        # Scaling factor for attention scores
        self.scale = self.head_dim ** -0.5

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            query: Query tensor [batch, tgt_len, embed_dim]
            key: Key tensor [batch, src_len, embed_dim]
            value: Value tensor [batch, src_len, embed_dim]
            key_padding_mask: Mask for padded keys [batch, src_len]
            attn_mask: Attention mask [tgt_len, src_len]

        Returns:
            Attention output [batch, tgt_len, embed_dim]
        """
        batch_size, tgt_len, embed_dim = query.shape
        src_len = key.shape[1]

        # Project inputs
        Q = self.q_proj(query)  # [batch, tgt_len, embed_dim]
        K = self.k_proj(key)    # [batch, src_len, embed_dim]
        V = self.v_proj(value)  # [batch, src_len, embed_dim]

        # Reshape for multi-head attention
        Q = Q.view(batch_size, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask

        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf')
            )

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Compute attention output
        attn_output = torch.matmul(attn_weights, V)

        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, tgt_len, embed_dim
        )

        return self.out_proj(attn_output)


class TransformerLayer(nn.Module):
    """Single transformer layer with multi-head attention and feed-forward network."""

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int = 2048,
                 dropout: float = 0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, time, embed_dim]
            mask: Optional attention mask

        Returns:
            Output tensor after transformer layer
        """
        # Self-attention with residual connection
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, key_padding_mask=mask)
        x = residual + x

        # Feed-forward with residual connection
        residual = x
        x = self.norm2(x)
        x = self.feed_forward(x)
        x = residual + x

        return x


class ContextNetwork(nn.Module):
    """Context network consisting of multiple transformer layers."""

    def __init__(self, embed_dim: int = 768, num_layers: int = 12, num_heads: int = 12):
        super().__init__()

        self.positional_embedding = PositionalEmbedding(10000, embed_dim)

        self.layers = nn.ModuleList([
            TransformerLayer(embed_dim, num_heads) for _ in range(num_layers)
        ])

        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input features [batch, time, embed_dim]
            mask: Optional attention mask

        Returns:
            Contextualized features [batch, time, embed_dim]
        """
        # Add positional embeddings
        x = x + self.positional_embedding(x)

        # Apply transformer layers
        for layer in self.layers:
            x = layer(x, mask)

        return self.layer_norm(x)


class QuantizationModule(nn.Module):
    """Quantization module for discrete representation learning."""

    def __init__(self, input_dim: int, codebook_size: int = 320, codebook_dim: int = 256):
        super().__init__()

        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim

        # Codebook: learnable embeddings
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

        # Projection layer
        self.projection = nn.Linear(input_dim, codebook_dim)

        # Initialize codebook
        self.codebook.weight.data.uniform_(-1/codebook_size, 1/codebook_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input features [batch, time, input_dim]

        Returns:
            Tuple of (quantized_features, codebook_indices, codebook_loss)
        """
        batch_size, seq_len, input_dim = x.shape

        # Project to codebook dimension
        x_proj = self.projection(x)  # [batch, time, codebook_dim]

        # Flatten for codebook lookup
        x_proj_flat = x_proj.view(-1, self.codebook_dim)  # [batch*time, codebook_dim]

        # Compute distances to codebook entries
        distances = torch.cdist(x_proj_flat, self.codebook.weight)  # [batch*time, codebook_size]

        # Find nearest codebook entries
        indices = torch.argmin(distances, dim=-1)  # [batch*time]

        # Get quantized features
        quantized_flat = self.codebook(indices)  # [batch*time, codebook_dim]

        # Reshape back
        quantized = quantized_flat.view(batch_size, seq_len, self.codebook_dim)
        indices = indices.view(batch_size, seq_len)

        # Compute codebook loss (vector quantization loss)
        codebook_loss = F.mse_loss(x_proj, quantized.detach()) + 0.1 * F.mse_loss(x_proj.detach(), quantized)

        return quantized, indices, codebook_loss

    def get_codebook_entries(self) -> torch.Tensor:
        """Get all codebook entries."""
        return self.codebook.weight


class Wav2Vec2Model(nn.Module):
    """Main Wav2Vec2 model combining feature encoder, context network, and quantization."""

    def __init__(self, feature_dim: int = 512, context_dim: int = 768,
                 num_layers: int = 12, num_heads: int = 12,
                 codebook_size: int = 320, codebook_dim: int = 256):
        super().__init__()

        self.feature_encoder = FeatureEncoder(output_dim=feature_dim)
        self.context_network = ContextNetwork(
            embed_dim=context_dim,
            num_layers=num_layers,
            num_heads=num_heads
        )
        self.quantization = QuantizationModule(
            input_dim=context_dim,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim
        )

        # Feature projection from feature encoder to context network dimension
        self.feature_projection = nn.Linear(feature_dim, context_dim)

    def forward(self, audio: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            audio: Input audio waveform [batch, time] or [batch, 1, time]
            mask: Optional mask for masked prediction [batch, time]

        Returns:
            Dictionary containing model outputs
        """
        # Feature extraction
        features = self.feature_encoder(audio)  # [batch, time, feature_dim]

        # Project to context network dimension
        features = self.feature_projection(features)  # [batch, time, context_dim]

        # Context network
        contextual_features = self.context_network(features, mask)  # [batch, time, context_dim]

        # Quantization
        quantized_features, codebook_indices, codebook_loss = self.quantization(contextual_features)

        return {
            'features': features,
            'contextual_features': contextual_features,
            'quantized_features': quantized_features,
            'codebook_indices': codebook_indices,
            'codebook_loss': codebook_loss
        }

    def extract_features(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Extract features for downstream tasks.

        Args:
            audio: Input audio waveform

        Returns:
            Contextualized features
        """
        outputs = self.forward(audio)
        return outputs['contextual_features']

    def get_quantized_features(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Get quantized features for contrastive learning.

        Args:
            audio: Input audio waveform

        Returns:
            Quantized features
        """
        outputs = self.forward(audio)
        return outputs['quantized_features']
