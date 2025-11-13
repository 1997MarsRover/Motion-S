#!/usr/bin/env python3
"""
Training script for Motion Tokenizer (Encoder-Decoder).
This completes the tokenization step by training the encoder-decoder pair
to learn a good continuous latent representation of motion sequences.

Based on MoMask paper: first train the encoder-decoder (tokenization),
then add quantization (VQ-VAE) later.

Usage:
    python train_tokenizer.py --batch_summary batch_summary.npz --output_dir ./tokenizer_models
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import json
import logging
from datetime import datetime

from tokenizer.encoder import MotionEncoder, MotionDecoder
import wandb

def setup_logging(output_dir, log_level=logging.INFO):
    """
    Setup logging to both file and console.
    
    Args:
        output_dir: Directory to save log file
        log_level: Logging level (default: INFO)
    
    Returns:
        logger: Configured logger instance
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create timestamp for log filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = output_dir / f"training_{timestamp}.log"
    
    # Create logger
    logger = logging.getLogger('MotionTokenizer')
    logger.setLevel(log_level)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    simple_formatter = logging.Formatter('%(levelname)s - %(message)s')
    
    # File handler (detailed logs)
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # Console handler (simpler logs)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    logger.info(f"Logging initialized. Log file: {log_file}")
    
    return logger


class MotionDataset(Dataset):
    """Dataset for motion sequences with variable lengths."""
    
    def __init__(self, all_features, sequence_lengths, sequence_starts, max_length=None, logger=None):
        """
        Args:
            all_features: (total_frames, D_POSE) - concatenated features
            sequence_lengths: (num_sequences,) - length of each sequence
            sequence_starts: (num_sequences,) - starting index for each sequence
            max_length: Optional max sequence length (for padding/truncation)
            logger: Logger instance for logging
        """
        self.all_features = all_features
        self.sequence_lengths = sequence_lengths
        self.sequence_starts = sequence_starts
        self.max_length = max_length
        self.num_sequences = len(sequence_lengths)
        self.logger = logger
        
        if self.logger:
            self.logger.debug(f"Dataset initialized with {self.num_sequences} sequences")
            if max_length:
                self.logger.debug(f"Max sequence length set to: {max_length}")
        
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, idx):
        start_idx = self.sequence_starts[idx]
        length = self.sequence_lengths[idx]
        end_idx = start_idx + length
        
        # Extract sequence
        sequence = self.all_features[start_idx:end_idx]  # (length, D_POSE)
        
        # Truncate or pad if max_length is specified
        if self.max_length is not None:
            if length > self.max_length:
                # Truncate
                sequence = sequence[:self.max_length]
                length = self.max_length
            elif length < self.max_length:
                # Pad with zeros
                pad_length = self.max_length - length
                padding = np.zeros((pad_length, sequence.shape[1]))
                sequence = np.vstack([sequence, padding])
        
        return torch.from_numpy(sequence).float(), length


def collate_fn(batch, downsampling_ratio=4):
    """Custom collate function to handle variable-length sequences."""
    sequences, lengths = zip(*batch)
    max_len = max(lengths)
    
    # Pad to make divisible by downsampling_ratio to avoid dimension mismatches
    # after encode/decode cycle
    if max_len % downsampling_ratio != 0:
        max_len = ((max_len // downsampling_ratio) + 1) * downsampling_ratio
    
    # Pad sequences to same length
    padded_sequences = []
    for seq, length in zip(sequences, lengths):
        if seq.shape[0] < max_len:
            pad = torch.zeros(max_len - seq.shape[0], seq.shape[1])
            seq = torch.cat([seq, pad], dim=0)
        padded_sequences.append(seq)
    
    # Stack into batch: (B, N, D_POSE)
    batch_tensor = torch.stack(padded_sequences)
    lengths_tensor = torch.tensor(lengths)
    
    return batch_tensor, lengths_tensor


def train_tokenizer(
    batch_summary_path,
    output_dir,
    latent_dim=256,
    downsampling_ratio=4,
    num_layers=4,
    hidden_dim=512,
    batch_size=32,
    num_epochs=100,
    learning_rate=2e-4,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    save_interval=10,
    max_seq_length=None,
    log_level=logging.INFO
):
    """
    Train the encoder-decoder tokenizer.
    
    This learns a continuous latent representation (tokenization) without quantization.
    After training, we can add quantization (VQ-VAE) on top of the learned latents.
    """
    # Setup logging
    logger = setup_logging(output_dir, log_level)
    
    logger.info("=" * 60)
    logger.info("Motion Tokenizer Training (Encoder-Decoder)")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    logger.info(f"Loading data from {batch_summary_path}...")
    try:
        data = np.load(batch_summary_path, allow_pickle=True)
        
        # Check if it's the new batch summary format or old format
        if 'all_normalized_features' in data:
            # Old format: already processed
            all_features = data['all_normalized_features']  # (total_frames, D_POSE)
            sequence_lengths = data['sequence_lengths']
            sequence_starts = data['sequence_starts']
            logger.info("Loaded preprocessed data (old format)")
        elif 'd_pose' in data:
            # New batch summary format: need to process
            logger.info("Detected batch summary format - processing...")
            d_poses = data['d_pose']  # Object array of (N_i, D) arrays
            num_sequences = len(d_poses)
            
            logger.info(f"Found {num_sequences} sequences")
            
            # Check feature dimensions are consistent
            first_dim = d_poses[0].shape[1]
            for i, d_pose in enumerate(d_poses):
                if d_pose.shape[1] != first_dim:
                    logger.warning(f"Sequence {i} has different feature dim: {d_pose.shape[1]} vs {first_dim}")
            
            # Concatenate all sequences
            all_features_list = []
            sequence_lengths = []
            sequence_starts = []
            current_start = 0
            
            for i, d_pose in enumerate(d_poses):
                num_frames = d_pose.shape[0]
                all_features_list.append(d_pose)
                sequence_lengths.append(num_frames)
                sequence_starts.append(current_start)
                current_start += num_frames
            
            # Concatenate into single array
            all_features = np.concatenate(all_features_list, axis=0)  # (total_frames, D_POSE)
            sequence_lengths = np.array(sequence_lengths, dtype=np.int64)
            sequence_starts = np.array(sequence_starts, dtype=np.int64)
            
            logger.info(f"Concatenated {num_sequences} sequences into {all_features.shape[0]} total frames")
            
            # Normalize features (zero mean, unit variance per feature dimension)
            logger.info("Normalizing features...")
            feature_mean = np.mean(all_features, axis=0, keepdims=True)  # (1, D_POSE)
            feature_std = np.std(all_features, axis=0, keepdims=True)  # (1, D_POSE)
            feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)  # Avoid division by zero
            
            all_features = (all_features - feature_mean) / feature_std
            
            logger.info("Features normalized (zero mean, unit variance)")
            logger.info(f"  Feature mean range: [{feature_mean.min():.4f}, {feature_mean.max():.4f}]")
            logger.info(f"  Feature std range: [{feature_std.min():.4f}, {feature_std.max():.4f}]")
            
        else:
            raise ValueError("Unknown data format. Expected 'all_normalized_features' or 'd_pose' key.")
        
        logger.info("Data loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load data: {str(e)}")
        raise
    
    D_POSE = all_features.shape[1]
    num_sequences = len(sequence_lengths)
    total_frames = all_features.shape[0]
    
    logger.info(f"Dataset statistics:")
    logger.info(f"  - Number of sequences: {num_sequences}")
    logger.info(f"  - Total frames: {total_frames}")
    logger.info(f"  - Feature dimension: {D_POSE}")
    logger.info(f"  - Average sequence length: {sequence_lengths.mean():.1f}")
    logger.info(f"  - Min sequence length: {sequence_lengths.min()}")
    logger.info(f"  - Max sequence length: {sequence_lengths.max()}")
    logger.info(f"  - Median sequence length: {np.median(sequence_lengths):.1f}")
    
    # Create dataset and dataloader
    logger.info("Creating dataset and dataloader...")
    dataset = MotionDataset(
        all_features, 
        sequence_lengths, 
        sequence_starts, 
        max_length=max_seq_length,
        logger=logger
    )
    
    # Create partial collate_fn with downsampling_ratio
    from functools import partial
    collate_fn_partial = partial(collate_fn, downsampling_ratio=downsampling_ratio)
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        collate_fn=collate_fn_partial,
        num_workers=0  # Set to 0 to avoid issues with numpy arrays
    )
    logger.info(f"DataLoader created with batch_size={batch_size}")
    logger.info(f"Sequences will be padded to be divisible by downsampling_ratio={downsampling_ratio}")
    logger.info(f"Total batches per epoch: {len(dataloader)}")
    
    # Initialize models
    logger.info("Initializing encoder-decoder models...")
    try:
        encoder = MotionEncoder(
            input_dim=D_POSE,
            latent_dim=latent_dim,
            downsampling_ratio=downsampling_ratio,
            num_layers=num_layers,
            hidden_dim=hidden_dim
        )
        
        decoder = MotionDecoder(
            output_dim=D_POSE,
            latent_dim=latent_dim,
            downsampling_ratio=downsampling_ratio,
            num_layers=num_layers,
            hidden_dim=hidden_dim
        )
        
        encoder.to(device)
        decoder.to(device)
        logger.info("Models moved to device successfully")
    except Exception as e:
        logger.error(f"Failed to initialize models: {str(e)}")
        raise
    
    # Count parameters
    num_params_enc = sum(p.numel() for p in encoder.parameters())
    num_params_dec = sum(p.numel() for p in decoder.parameters())
    logger.info(f"Model architecture:")
    logger.info(f"  - Encoder parameters: {num_params_enc:,}")
    logger.info(f"  - Decoder parameters: {num_params_dec:,}")
    logger.info(f"  - Total parameters: {num_params_enc + num_params_dec:,}")
    logger.info(f"  - Latent dimension: {latent_dim}")
    logger.info(f"  - Downsampling ratio: {downsampling_ratio}")
    logger.info(f"  - Number of layers: {num_layers}")
    logger.info(f"  - Hidden dimension: {hidden_dim}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=learning_rate
    )
    logger.info(f"Optimizer: Adam with learning_rate={learning_rate}")
    logger.info(f"Loss function: MSELoss")
    
    # Initialize wandb
    wandb.init(
        project="Motion-S-Tokenizer",
        config={
            'D_POSE': D_POSE,
            'latent_dim': latent_dim,
            'downsampling_ratio': downsampling_ratio,
            'num_layers': num_layers,
            'hidden_dim': hidden_dim,
            'batch_size': batch_size,
            'num_epochs': num_epochs,
            'learning_rate': learning_rate,
            'num_sequences': num_sequences,
            'total_frames': total_frames,
            'device': device,
        }
    )
    logger.info("Weights & Biases initialized for experiment tracking")
    
    # Training loop
    logger.info("=" * 60)
    logger.info(f"Starting training for {num_epochs} epochs...")
    logger.info("=" * 60)
    
    best_loss = float('inf')
    train_losses = []
    
    for epoch in range(num_epochs):
        encoder.train()
        decoder.train()
        
        epoch_loss = 0.0
        num_batches = 0
        batch_losses = []
        
        logger.info(f"Epoch {epoch+1}/{num_epochs} started")
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx, (batch_features, batch_lengths) in enumerate(pbar):
            # batch_features: (B, N, D_POSE)
            B, N, D = batch_features.shape
            
            # Move to device
            batch_features = batch_features.to(device)
            
            # Transpose for conv1d: (B, D_POSE, N)
            x = batch_features.transpose(1, 2)  # (B, D_POSE, N)
            
            # Forward pass
            optimizer.zero_grad()
            
            try:
                # Encode
                latent = encoder(x)  # (B, latent_dim, n)
                
                # Decode
                reconstructed = decoder(latent)  # (B, D_POSE, N)
                
                # Verify dimensions match before computing loss
                if reconstructed.shape != x.shape:
                    logger.error(f"Dimension mismatch!")
                    logger.error(f"  Input shape: {x.shape}")
                    logger.error(f"  Latent shape: {latent.shape}")
                    logger.error(f"  Reconstructed shape: {reconstructed.shape}")
                    raise RuntimeError(
                        f"Decoder output shape {reconstructed.shape} doesn't match "
                        f"input shape {x.shape}. This usually means the sequence length "
                        f"is not divisible by downsampling_ratio={downsampling_ratio}."
                    )
                
                # Compute loss (only on valid frames, ignore padding)
                loss = criterion(reconstructed, x)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                batch_losses.append(loss.item())
                num_batches += 1
                
                # Update progress bar
                pbar.set_postfix({'loss': f'{loss.item():.6f}'})
                
                # Log batch loss to wandb (every 10 batches to avoid too much logging)
                if batch_idx % 10 == 0:
                    wandb.log({
                        'batch_loss': loss.item(),
                        'epoch': epoch + 1,
                        'batch': batch_idx,
                        'global_step': epoch * len(dataloader) + batch_idx
                    })
                
                # Log detailed batch info occasionally
                if batch_idx % 50 == 0:
                    logger.debug(f"Epoch {epoch+1}, Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.6f}")
                
            except Exception as e:
                logger.error(f"Error in batch {batch_idx}: {str(e)}")
                raise
        
        avg_loss = epoch_loss / num_batches
        min_batch_loss = min(batch_losses)
        max_batch_loss = max(batch_losses)
        train_losses.append(avg_loss)
        
        # Update best loss if needed
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss
            logger.info(f"  → New best loss: {best_loss:.6f}")
        
        # Log epoch metrics to wandb
        log_dict = {
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'min_batch_loss': min_batch_loss,
            'max_batch_loss': max_batch_loss,
            'best_loss': best_loss,
        }
        wandb.log(log_dict)
        
        logger.info(f"Epoch {epoch+1}/{num_epochs} completed")
        logger.info(f"  - Average Loss: {avg_loss:.6f}")
        logger.info(f"  - Min Batch Loss: {min_batch_loss:.6f}")
        logger.info(f"  - Max Batch Loss: {max_batch_loss:.6f}")
        
        # Save checkpoint
        if (epoch + 1) % save_interval == 0 or is_best:
            
            checkpoint_path = output_dir / f"tokenizer_epoch_{epoch+1}.pth"
            try:
                torch.save({
                    'epoch': epoch + 1,
                    'encoder_state_dict': encoder.state_dict(),
                    'decoder_state_dict': decoder.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_loss,
                    'best_loss': best_loss,
                    'config': {
                        'D_POSE': D_POSE,
                        'latent_dim': latent_dim,
                        'downsampling_ratio': downsampling_ratio,
                        'num_layers': num_layers,
                        'hidden_dim': hidden_dim,
                    }
                }, checkpoint_path)
                logger.info(f"  → Checkpoint saved: {checkpoint_path}")
            except Exception as e:
                logger.error(f"Failed to save checkpoint: {str(e)}")
        
        logger.info("-" * 60)
    
    # Save final models
    logger.info("Saving final models...")
    final_encoder_path = output_dir / "encoder_final.pth"
    final_decoder_path = output_dir / "decoder_final.pth"
    
    try:
        torch.save(encoder.state_dict(), final_encoder_path)
        torch.save(decoder.state_dict(), final_decoder_path)
        logger.info(f"✓ Final encoder saved: {final_encoder_path}")
        logger.info(f"✓ Final decoder saved: {final_decoder_path}")
    except Exception as e:
        logger.error(f"Failed to save final models: {str(e)}")
        raise
    
    # Save training config and losses
    config = {
        'D_POSE': D_POSE,
        'latent_dim': latent_dim,
        'downsampling_ratio': downsampling_ratio,
        'num_layers': num_layers,
        'hidden_dim': hidden_dim,
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'num_sequences': num_sequences,
        'total_frames': total_frames,
        'final_loss': train_losses[-1],
        'best_loss': best_loss,
        'device': device,
        'training_date': datetime.now().isoformat(),
    }
    
    config_path = output_dir / "tokenizer_config.json"
    try:
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"✓ Config saved: {config_path}")
    except Exception as e:
        logger.error(f"Failed to save config: {str(e)}")
    
    losses_path = output_dir / "training_losses.json"
    try:
        with open(losses_path, 'w') as f:
            json.dump({'train_losses': train_losses}, f, indent=2)
        logger.info(f"✓ Training losses saved: {losses_path}")
    except Exception as e:
        logger.error(f"Failed to save training losses: {str(e)}")
    
    # Log final summary to wandb
    improvement_pct = ((train_losses[0] - train_losses[-1]) / train_losses[0] * 100) if train_losses[0] > 0 else 0
    wandb.summary.update({
        'final_loss': train_losses[-1],
        'best_loss': best_loss,
        'improvement_percent': improvement_pct,
        'total_epochs': num_epochs,
    })
    wandb.finish()
    
    logger.info("=" * 60)
    logger.info("Tokenization training complete!")
    logger.info(f"Best loss: {best_loss:.6f}")
    logger.info(f"Final loss: {train_losses[-1]:.6f}")
    logger.info(f"Improvement: {improvement_pct:.2f}%")
    logger.info(f"\nNext step: Add quantization (VQ-VAE) on top of learned latents.")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Train Motion Tokenizer (Encoder-Decoder) for motion sequences."
    )
    parser.add_argument(
        "--batch_summary",
        required=True,
        help="Path to batch_summary.npz from main.py output"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to save trained models"
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=256,
        help="Latent dimension (default: 256)"
    )
    parser.add_argument(
        "--downsampling_ratio",
        type=int,
        default=4,
        help="Downsampling ratio (default: 4)"
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=4,
        help="Number of convolutional layers (default: 4)"
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=512,
        help="Hidden dimension (default: 512)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate (default: 2e-4)"
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=None,
        help="Maximum sequence length for padding/truncation (default: None)"
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=10,
        help="Save checkpoint every N epochs (default: 10)"
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    
    args = parser.parse_args()
    
    # Convert log level string to logging constant
    log_level = getattr(logging, args.log_level)
    
    # Validate input
    if not os.path.exists(args.batch_summary):
        print(f"Error: Batch summary file {args.batch_summary} does not exist")
        sys.exit(1)
    
    try:
        train_tokenizer(
            batch_summary_path=args.batch_summary,
            output_dir=args.output_dir,
            latent_dim=args.latent_dim,
            downsampling_ratio=args.downsampling_ratio,
            num_layers=args.num_layers,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            max_seq_length=args.max_seq_length,
            save_interval=args.save_interval,
            log_level=log_level
        )
    except Exception as e:
        # This will be caught by the logger if it's set up, otherwise print
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()