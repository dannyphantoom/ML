# Wav2Vec2 Implementation

A complete PyTorch implementation of Wav2Vec2: A Framework for Self-Supervised Learning of Speech Representations.

## 🚀 Overview

This project provides a full implementation of the Wav2Vec2 architecture including:

- **Model Architecture**: Feature encoder, context network, and quantization module
- **Training Pipeline**: Self-supervised training with contrastive learning
- **Inference System**: Feature extraction and model evaluation tools
- **Documentation**: Comprehensive Jupyter notebook explaining the architecture
- **Data Utilities**: Audio processing and augmentation tools

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Architecture](#architecture)
- [Training](#training)
- [Inference](#inference)
- [Examples](#examples)
- [Configuration](#configuration)
- [Citation](#citation)

## ✨ Features

### Core Components
- **Feature Encoder**: Convolutional layers for processing raw audio waveforms
- **Context Network**: Multi-layer transformer for temporal modeling
- **Quantization Module**: Learnable codebook for discrete representations
- **Contrastive Learning**: Self-supervised training with masked prediction

### Training Features
- **Data Augmentation**: Time stretching, noise addition, SpecAugment
- **Mixed Precision Training**: Support for automatic mixed precision
- **Gradient Clipping**: Prevents exploding gradients
- **Learning Rate Scheduling**: Cosine annealing scheduler
- **Checkpoint Management**: Automatic saving and loading

### Inference Features
- **Feature Extraction**: Extract representations at different layers
- **Audio Search**: Similarity search using learned representations
- **Visualization**: Feature visualization and analysis tools
- **Batch Processing**: Efficient processing of multiple audio files

## 🛠 Installation

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- CUDA-compatible GPU (recommended)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Wav2Vec2
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install additional system dependencies (for audio processing)**
   ```bash
   # Ubuntu/Debian
   sudo apt-get install libsndfile1 ffmpeg

   # macOS
   brew install libsndfile ffmpeg
   ```

4. **Verify installation**
   ```bash
   python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   python -c "import torchaudio; print(f'Torchaudio version: {torchaudio.__version__}')"
   ```

## 🚀 Quick Start

### 1. Explore the Architecture

Start with the Jupyter notebook to understand Wav2Vec2:

```bash
jupyter notebook Wav2Vec2_Explanation.ipynb
```

### 2. Feature Extraction Example

```python
from model import Wav2Vec2Model
from data_utils import AudioProcessor
import torch

# Load model
model = Wav2Vec2Model()
processor = AudioProcessor()

# Process audio file
waveform = processor.load_audio("path/to/audio.wav")
with torch.no_grad():
    features = model.extract_features(waveform)

print(f"Extracted features shape: {features.shape}")
```

### 3. Training Example

```bash
# Prepare your audio data (place .wav files in a directory)
mkdir -p data/audio

# Run training
python train.py \
    --config config.yaml \
    --data_dir data/audio \
    --epochs 10
```

## 📖 Usage

### Model Architecture

The main components are implemented in `model.py`:

```python
from model import Wav2Vec2Model

# Initialize model
model = Wav2Vec2Model(
    feature_dim=512,      # Feature encoder output dimension
    context_dim=768,      # Transformer hidden dimension
    num_layers=12,        # Number of transformer layers
    num_heads=12,         # Number of attention heads
    codebook_size=320,    # Codebook size for quantization
    codebook_dim=256      # Codebook dimension
)

# Forward pass
audio = torch.randn(1, 1, 16000)  # 1 second at 16kHz
outputs = model(audio)

# Available outputs
features = outputs['features']              # CNN features
contextual_features = outputs['contextual_features']  # Transformer features
quantized_features = outputs['quantized_features']    # Quantized features
codebook_indices = outputs['codebook_indices']        # Discrete codes
codebook_loss = outputs['codebook_loss']              # Quantization loss
```

### Data Processing

Use the data utilities for audio processing:

```python
from data_utils import AudioProcessor, DataAugmentation

# Audio processing
processor = AudioProcessor(sample_rate=16000)
waveform = processor.load_audio("audio.wav")
features = processor.extract_features(waveform)

# Data augmentation
augmentor = DataAugmentation(sample_rate=16000)
augmented = augmentor.time_stretch(waveform, rate=0.9)
augmented = augmentor.add_noise(augmented, noise_factor=0.005)
```

### Training Pipeline

Configure and run training:

```python
from train import Wav2Vec2Trainer, AudioDataset

# Create dataset
processor = AudioProcessor()
dataset = AudioDataset(
    audio_paths=["audio1.wav", "audio2.wav", "audio3.wav"],
    processor=processor,
    max_length=160000  # 10 seconds at 16kHz
)

# Create trainer
config = {
    'model': {'feature_dim': 512, 'context_dim': 768, ...},
    'training': {'learning_rate': 1e-4, 'batch_size': 8, ...}
}
trainer = Wav2Vec2Trainer(config)

# Train
trainer.train(dataset, num_epochs=10)
```

## 🏗 Architecture

### Feature Encoder
- **Purpose**: Processes raw audio waveforms into initial features
- **Architecture**: 7-layer CNN with GELU activations
- **Input**: Raw waveform [batch, 1, time]
- **Output**: Features [batch, time, feature_dim]

### Context Network
- **Purpose**: Models temporal relationships using attention
- **Architecture**: Multi-layer transformer with positional embeddings
- **Input**: Features from encoder [batch, time, feature_dim]
- **Output**: Contextualized features [batch, time, feature_dim]

### Quantization Module
- **Purpose**: Creates discrete representations for contrastive learning
- **Components**:
  - Learnable codebook with 320 entries
  - Vector quantization with commitment loss
  - Projection layer to codebook dimension

## 🎯 Training

### Loss Functions

The training uses multiple loss components:

1. **Contrastive Loss**: Distinguishes between correct and incorrect audio segments
2. **Codebook Loss**: Commitment loss for vector quantization
3. **Feature Loss**: L1 loss between quantized and original features

### Training Configuration

Key hyperparameters in `config.yaml`:

```yaml
model:
  feature_dim: 512
  context_dim: 768
  num_layers: 12
  num_heads: 12
  codebook_size: 320
  codebook_dim: 256

training:
  learning_rate: 0.0001
  batch_size: 8
  max_epochs: 100
  mask_ratio: 0.065
  temperature: 0.1
  codebook_weight: 1.0

audio:
  sample_rate: 16000
  max_length: 160000
  normalize: true
```

### Data Preparation

1. **Audio Format**: Use 16kHz mono WAV files
2. **Duration**: 1-10 seconds per audio clip
3. **Quality**: Clean audio without heavy background noise
4. **Quantity**: 100+ hours for effective training

## 🔍 Inference

### Feature Extraction

```python
from inference import Wav2Vec2Inference

# Initialize inference
inference = Wav2Vec2Inference("path/to/checkpoint.pt")

# Extract features
features = inference.extract_features("audio.wav")
print(f"Features shape: {features.shape}")

# Get quantized representation
quantized, indices = inference.get_quantized_representation("audio.wav")
```

### Audio Search

```python
from inference import AudioSearchEngine

# Create search engine
search_engine = AudioSearchEngine(inference, ["audio1.wav", "audio2.wav", ...])

# Search for similar audio
results = search_engine.search("query_audio.wav", top_k=5)
for audio_path, similarity in results:
    print(f"{audio_path}: {similarity:.4f}")
```

### Visualization

```python
# Visualize features
inference.visualize_features("audio.wav", "features.png")

# Process multiple files
features_list = inference.process_batch(["audio1.wav", "audio2.wav", "audio3.wav"])
```

## 📊 Examples

### 1. Basic Feature Extraction

```python
import torch
from model import Wav2Vec2Model
from data_utils import AudioProcessor

# Load model
model = Wav2Vec2Model()
processor = AudioProcessor()

# Process audio
audio_path = "sample_audio.wav"
waveform = processor.load_audio(audio_path)
print(f"Audio shape: {waveform.shape}")

# Extract features
with torch.no_grad():
    outputs = model(waveform)

features = outputs['contextual_features']
print(f"Features shape: {features.shape}")
```

### 2. Training Loop

```python
from train import Wav2Vec2Trainer, AudioDataset
from data_utils import create_dataloader
import torch

# Create dataset
audio_paths = ["data/audio/file1.wav", "data/audio/file2.wav", ...]
dataset = AudioDataset(audio_paths, processor)

# Create dataloader
dataloader = create_dataloader(dataset, batch_size=8)

# Training loop
trainer = Wav2Vec2Trainer(config)
for epoch in range(10):
    for batch in dataloader:
        losses = trainer.train_step(batch)
        print(f"Loss: {losses['total_loss']:.4f}")
```

### 3. Model Evaluation

```python
from inference import Wav2Vec2Inference

# Load trained model
inference = Wav2Vec2Inference("checkpoints/best_model.pt")

# Evaluate on test set
audio_paths = ["test/audio1.wav", "test/audio2.wav", ...]
features_list = inference.process_batch(audio_paths)

# Compute metrics
metrics = inference.evaluate_model(audio_paths)
print(f"Evaluation metrics: {metrics}")
```

## ⚙ Configuration

### Training Configuration (`config.yaml`)

```yaml
# Model configuration
model:
  feature_dim: 512
  context_dim: 768
  num_layers: 12
  num_heads: 12
  codebook_size: 320
  codebook_dim: 256

# Training configuration
training:
  learning_rate: 0.0001
  batch_size: 8
  max_epochs: 100
  mask_ratio: 0.065
  temperature: 0.1
  codebook_weight: 1.0
  weight_decay: 0.01
  save_every: 5
  use_wandb: true
  wandb_project: "wav2vec2-training"

# Audio configuration
audio:
  sample_rate: 16000
  max_length: 160000
  normalize: true

# Data augmentation
augmentation:
  time_stretch: true
  add_noise: true
  spec_augment: true
```

## 📈 Performance

### Training Time
- **GPU**: ~1 hour per epoch on V100 GPU with 100 hours of data
- **CPU**: Significantly slower, GPU highly recommended

### Memory Requirements
- **Model size**: ~300MB for base configuration
- **Batch size**: 8-16 recommended for 16GB GPU
- **Peak memory**: ~8GB during training

### Training Tips
1. Use mixed precision training for faster training
2. Start with small batch sizes and gradually increase
3. Monitor validation loss to prevent overfitting
4. Use learning rate scheduling for better convergence

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup
```bash
# Fork the repository
git clone https://github.com/your-username/Wav2Vec2.git
cd Wav2Vec2

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .  # Install in development mode
```

## 📄 Citation

If you use this implementation in your research, please cite the original Wav2Vec2 paper:

```bibtex
@inproceedings{baevski2020wav2vec,
  title={wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations},
  author={Baevski, Alexei and Zhou, Henry and Mohamed, Abdelrahman and Auli, Michael},
  booktitle={Advances in Neural Information Processing Systems},
  year={2020}
}
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Facebook AI Research for the original Wav2Vec2 paper and implementation
- The PyTorch team for the excellent deep learning framework
- Contributors to the audio processing libraries used in this project

## 📧 Contact

For questions, suggestions, or issues, please open an issue on GitHub or contact the maintainers.

---

**Happy learning with Wav2Vec2! 🎵🤖**
