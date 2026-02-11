# Motion-S: Semantic Driven Sign Motion Generation

## Abstract

We introduce Motion-S, a novel framework for text-driven sign language motion generation. Motion-S adapts the generative masked modeling approach of MoMask to the domain of sign language, enabling high-quality 3D sign motion synthesis from natural language descriptions. Our approach employs a hierarchical residual vector quantization (RVQ) scheme to represent sign motions as multi-layer discrete tokens, preserving fine-grained details essential for accurate sign language expression. The framework consists of two key components: a Masked Transformer that generates base-layer motion tokens conditioned on text input through iterative masked token prediction, and a Residual Transformer that progressively refines the motion by predicting residual-layer tokens. This design enables efficient bidirectional generation of sign motions with precise semantic alignment to textual descriptions, making it suitable for applications in accessibility, education, and human-computer interaction.


## Implementation

### 1. BVH-motion processor
 - using pymotion we build Motion-S sample dataset comprising of >900 seqeunces. **Pymotion** Lib allows us to convert BVH motion capture files to NPZ format containing D-Pose features: 6D rotations, centered velocities, and foot contacts.

    #### Pipeline

    ##### 1. BVH Parsing
    - Load BVH file using `pymotion.io.bvh.BVH`
    - Extract: `local_quaternions` (N, J, 4), `local_positions` (N, J, 3), joint hierarchy (`parents`, `offsets`), `joint_names`
    - Filter rotating joints: exclude joints ending with `_EndSite`
    - Default frame rate: 30fps (`frame_time=1/30.0`)

    ##### 2. 6D Rotation Features
    - Convert local quaternions → 6D orthonormal representation (`ortho6d.from_quat`)
    - Select only rotating joints (exclude End Sites)
    - Shape: `(N, num_rotating_joints * 6)`

    ##### 3. Centered Velocity Features
    - Forward kinematics: compute global positions from local quaternions + root positions
    - Center positions: subtract root translation (`global_pos - global_pos[:, root_idx, :]`)
    - Calculate velocities: finite differences `(pos[t] - pos[t-1]) / frame_time`
    - Frame 0: forward difference
    - Frames 1+: backward difference
    - Shape: `(N, num_joints * 3)`

    ##### 4. Foot Contact Features
    - Find foot joints via name matching (case-insensitive):
    - Left: `['leftfoot', 'l_foot', 'foot_l', 'lfoot', 'leftankle', 'l_ankle']`
    - Right: `['rightfoot', 'r_foot', 'foot_r', 'rfoot', 'rightankle', 'r_ankle']`
    - Contact detection: `(height < 0.04m) & (|vertical_velocity| < 0.1 m/s)`
    - Shape: `(N, 2)` binary array `[left_contact, right_contact]`

    ##### 5. Feature Aggregation
    - Concatenate: `[rot_6d, centered_velocities, foot_contacts]`
    - Final shape: `(N, D)` where `D = num_rotating_joints*6 + num_joints*3 + 2`


### 2. Motion-S Tokenizer

- The Motion-S Tokenizer is an encoder-decoder architecture designed to learn continuous latent representations of sign language motion sequences. It converts high-dimensional motion features extracted from BVH files into compressed, downsampled latent codes.

 #### Encoder-Decoder Architecture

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
#### Training (`train_tokenizer.py`)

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

### Model Architecture Details

#### Encoder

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

#### Decoder

```python
MotionDecoder(
    output_dim=D_POSE,      # Output feature dimension
    latent_dim=256,         # Latent dimension
    downsampling_ratio=4,   # Temporal upsampling factor
    num_layers=4,           # Number of conv transpose layers
    hidden_dim=512          # Hidden dimension
)
```

## Quantization

```python
uv run quantization/train_rvq_vae.py     --batch_summary data/batch_summary.npz     --output_dir models     --num_quantizers 6     --num_embeddings 512     --batch_size 16     --num_epochs 100     --learning_rate 2e-4
```

## Transformers

Train Mask for 500 epochs

```bash
uv run python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --epochs 500 \
    --use_amp \
    --batch_size 64 \
    --gradient_accumulation_steps 2 \
    --num_workers 4 \
    --output_dir transformer_checkpoints
```

Train the residual after for also 500 epochs

```bash
uv run python -m transformer.train_transformer \
    --vq_path models/rvq_vae_best.pth \
    --train_residual_only \
    --mask_checkpoint transformer_checkpoints/best_model.pth \
    --residual_epochs 500 \
    --use_amp \
    --batch_size 64 \
    --gradient_accumulation_steps 2 \
    --num_workers 4 \
    --output_dir residual_checkpoints
```

This is a public excerpt/minimal version of work done at Signvrse 

