# Motion-S Tokenizer Documentation

## Overview

The Motion-S Tokenizer is an encoder-decoder architecture designed to learn continuous latent representations of sign language motion sequences. It converts high-dimensional motion features extracted from BVH files into compressed, downsampled latent codes that can be used for downstream tasks like text-to-motion generation.

The tokenizer follows a two-stage approach inspired by the MoMask paper:
1. **Stage 1: Continuous Tokenization** - Train an encoder-decoder pair to learn good latent representations (this implementation)
2. **Stage 2: Quantization** - Add vector quantization (VQ-VAE) on top of the learned latents (future work)

## Architecture

### Encoder-Decoder Architecture

```
Input Motion (B, D_POSE, N)
    ↓
[Encoder: 1D Convolutional Layers]
    ↓
Latent Representation (B, d, n) where n = N / downsampling_ratio
    ↓
[Decoder: 1D Transposed Convolutional Layers]
    ↓
Reconstructed Motion (B, D_POSE, N)
```

### Key Components

- **MotionEncoder**: 1D convolutional encoder that downsamples motion sequences
- **MotionDecoder**: 1D transposed convolutional decoder that reconstructs motion from latents
- **Downsampling**: Uses strided convolutions to reduce temporal resolution (default: 4x)
- **Feature Extraction**: Processes BVH files to extract pose features (6D rotations, velocities, foot contacts)

## Directory Structure

```
tokenizer/
├── main.py              # Main batch processing pipeline
├── train_tokenizer.py   # Training script for encoder-decoder
├── encoder.py           # Encoder and decoder model definitions
├── parser.py            # BVH file parsing
├── feat_ext.py          # Feature extraction (6D rotations, velocities, contacts)
├── center.py            # Position centering (remove root translation)
├── normalize.py         # Z-score normalization
├── test_tokenizer.py    # Testing utilities
└── example_usage.py     # Usage examples
```

## Workflow

### 1. Data Preparation (`main.py`)

Process BVH files through the complete pipeline:

```bash
uv run tokenizer/main.py \
    --bvh_dir /path/to/bvh/files \
    --output_dir /path/to/output \
    --normalize_aggregate
```

**Pipeline Stages:**
1. **Parse BVH** → Extract hierarchy, channels, and motion data
2. **Forward Kinematics** → Compute global positions and rotations
3. **Feature Extraction** → Compute 6D rotations, velocities, and foot contacts
4. **Centering** → Remove root X/Z translation (keep Y for height)
5. **Normalization** → Z-score normalization across all sequences

**Output:**
- Individual normalized feature files: `{filename}_normalized_pose_features.npz`
- Batch summary: `batch_summary.npz` (contains concatenated features for training)

**Batch Summary Contents:**
- `all_normalized_features`: (total_frames, D_POSE) - Concatenated normalized features
- `sequence_lengths`: (num_sequences,) - Length of each sequence
- `sequence_starts`: (num_sequences,) - Starting indices for each sequence
- `num_sequences`: Number of processed sequences
- `feature_dim`: Dimension of pose features (D_POSE)
- `aggregate_mean/std`: Normalization statistics

### 2. Training (`train_tokenizer.py`)

Train the encoder-decoder tokenizer:

```bash
python tokenizer/train_tokenizer.py \
    --batch_summary data/batch_summary.npz \
    --output_dir models \
    --latent_dim 256 \
    --downsampling_ratio 4 \
    --num_layers 4 \
    --hidden_dim 512 \
    --batch_size 32 \
    --num_epochs 100 \
    --learning_rate 2e-4
```

**Training Parameters:**
- `latent_dim`: Dimension of latent representation (default: 256)
- `downsampling_ratio`: Temporal downsampling factor (default: 4)
- `num_layers`: Number of convolutional layers (default: 4)
- `hidden_dim`: Hidden dimension in intermediate layers (default: 512)
- `batch_size`: Training batch size (default: 32)
- `num_epochs`: Number of training epochs (default: 100)
- `learning_rate`: Learning rate for Adam optimizer (default: 2e-4)

**Output:**
- Checkpoints: `tokenizer_epoch_{N}.pth` (saved every `save_interval` epochs)
- Final models: `encoder_final.pth`, `decoder_final.pth`
- Config: `tokenizer_config.json`
- Training losses: `training_losses.json`
- Training log: `training_{timestamp}.log`

### 3. Encoding Motion (`encoder.py`)

Encode motion sequences to latent representation:

```python
from tokenizer.encoder import load_trained_tokenizer, encode_motion
import numpy as np

# Load trained models
encoder, decoder, config = load_trained_tokenizer(
    encoder_path='models/encoder_final.pth',
    decoder_path='models/decoder_final.pth'
)

# Load normalized features
data = np.load('data/normalized_pose_features.npz')
features = data['d_pose']  # (N, D_POSE)

# Encode to latent
latent = encode_motion(features, encoder, device='cuda')
# Returns: (n, d) where n = N / downsampling_ratio
```

### 4. Decoding Motion (`encoder.py`)

Reconstruct motion from latent representation:

```python
from tokenizer.encoder import decode_motion

# Decode latent back to motion
reconstructed = decode_motion(latent, decoder, device='cuda')
# Returns: (N, D_POSE)
```

## Feature Representation (D_POSE)

The pose features concatenate multiple motion representations:

```
D_POSE = [6D_rotations | velocities | foot_contacts]
```

**Components:**
1. **6D Rotations** (6D continuous representation of rotation matrices)
   - Applied to all rotating joints (excluding End Sites)
   - More stable than Euler angles for neural networks
   
2. **Velocities** (3D velocity vectors for all joints)
   - Computed from centered positions
   - Captures motion dynamics
   
3. **Foot Contacts** (Binary contact indicators)
   - Left foot contact: 1 if in contact, 0 otherwise
   - Right foot contact: 1 if in contact, 0 otherwise

**Example:**
- 20 rotating joints → 20 × 6 = 120 dimensions
- 22 joints (positions) → 22 × 3 = 66 dimensions
- 2 foot contacts → 2 dimensions
- **Total D_POSE = 188 dimensions**

## Model Architecture Details

### Encoder

```python
MotionEncoder(
    input_dim=D_POSE,      # Input feature dimension
    latent_dim=256,         # Latent dimension
    downsampling_ratio=4,   # Temporal downsampling factor
    num_layers=4,           # Number of conv layers
    hidden_dim=512          # Hidden dimension
)
```

**Architecture:**
- Input: `(B, D_POSE, N)` - Batch of motion sequences
- Layers: Stacked 1D convolutions with stride=2 for downsampling
- Activation: ReLU + BatchNorm
- Output: `(B, latent_dim, n)` where `n = N / downsampling_ratio`

### Decoder

```python
MotionDecoder(
    output_dim=D_POSE,      # Output feature dimension
    latent_dim=256,         # Latent dimension
    downsampling_ratio=4,   # Temporal upsampling factor
    num_layers=4,           # Number of conv transpose layers
    hidden_dim=512          # Hidden dimension
)
```

**Architecture:**
- Input: `(B, latent_dim, n)` - Latent representation
- Layers: Stacked 1D transposed convolutions with stride=2 for upsampling
- Activation: ReLU + BatchNorm (except final layer)
- Output: `(B, D_POSE, N)` - Reconstructed motion

## Training Details

### Loss Function
- **MSE Loss**: Mean Squared Error between input and reconstructed motion
- Computed on all frames (padding is handled automatically)

### Optimizer
- **Adam** optimizer with learning rate 2e-4
- Joint optimization of encoder and decoder parameters

### Data Handling
- **Variable-length sequences**: Handled with padding in collate function
- **Padding**: Sequences are padded to be divisible by `downsampling_ratio`
- **Shuffling**: DataLoader shuffles sequences for training

### Training Loop
1. Load batch of motion sequences
2. Transpose to `(B, D_POSE, N)` format
3. Forward pass: Encode → Decode
4. Compute MSE loss
5. Backward pass and optimizer step
6. Save checkpoints periodically

## Usage Examples

### Complete Pipeline

```bash
# Step 1: Process BVH files
python tokenizer/main.py \
    --bvh_dir data/bvh_files \
    --output_dir data/processed \
    --normalize_aggregate

# Step 2: Train tokenizer
python tokenizer/train_tokenizer.py \
    --batch_summary data/processed/batch_summary.npz \
    --output_dir models/tokenizer \
    --num_epochs 100

# Step 3: Encode new sequences (using encoder.py main)
python tokenizer/encoder.py \
    --input_npz data/processed/motion_normalized_pose_features.npz \
    --output_npz data/encoded/motion_latent.npz \
    --encoder_path models/tokenizer/encoder_final.pth \
    --decoder_path models/tokenizer/decoder_final.pth
```

### Python API

```python
import numpy as np
from tokenizer.encoder import MotionEncoder, MotionDecoder, encode_motion, decode_motion
import torch

# Initialize models
encoder = MotionEncoder(
    input_dim=518,  # Your D_POSE dimension
    latent_dim=256,
    downsampling_ratio=4,
    num_layers=4,
    hidden_dim=512
)

decoder = MotionDecoder(
    output_dim=518,
    latent_dim=256,
    downsampling_ratio=4,
    num_layers=4,
    hidden_dim=512
)

# Load normalized features
data = np.load('normalized_features.npz')
features = data['d_pose']  # (N, D_POSE)

# Encode
device = 'cuda' if torch.cuda.is_available() else 'cpu'
latent = encode_motion(features, encoder, device=device)
print(f"Latent shape: {latent.shape}")  # (n, 256)

# Decode
reconstructed = decode_motion(latent, decoder, device=device)
print(f"Reconstructed shape: {reconstructed.shape}")  # (N, 518)

# Compute reconstruction error
mse = np.mean((features - reconstructed) ** 2)
print(f"Reconstruction MSE: {mse:.6f}")
```

## Configuration Files

### Tokenizer Config (`tokenizer_config.json`)

```json
{
  "D_POSE": 518,
  "latent_dim": 256,
  "downsampling_ratio": 4,
  "num_layers": 4,
  "hidden_dim": 512,
  "batch_size": 32,
  "num_epochs": 100,
  "learning_rate": 0.0002,
  "num_sequences": 954,
  "total_frames": 193915,
  "final_loss": 0.001234,
  "best_loss": 0.001123,
  "device": "cuda",
  "training_date": ""
}
```



`TODO`

After training the tokenizer:

1. **Quantization**: Add VQ-VAE quantization on top of learned latents
2. **Codebook Training**: Train a discrete codebook for tokenization
3. **Text-to-Motion**: Use tokens for conditional generation models
4. **Evaluation**: Measure reconstruction quality and downstream task performance

## References

- **MoMask**: Motion Masking for Text-to-Motion Generation
- **VQ-VAE**: Neural Discrete Representation Learning
- **6D Rotation Representation**: On the Continuity of Rotation Representations in Neural Networks

## License

MIT LICENSE


