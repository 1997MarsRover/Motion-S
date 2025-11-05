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

from encoder import MotionEncoder, MotionDecoder


class MotionDataset(Dataset):
    """Dataset for motion sequences with variable lengths."""
    
    def __init__(self, all_features, sequence_lengths, sequence_starts, max_length=None):
        """
        Args:
            all_features: (total_frames, D_POSE) - concatenated features
            sequence_lengths: (num_sequences,) - length of each sequence
            sequence_starts: (num_sequences,) - starting index for each sequence
            max_length: Optional max sequence length (for padding/truncation)
        """
        self.all_features = all_features
        self.sequence_lengths = sequence_lengths
        self.sequence_starts = sequence_starts
        self.max_length = max_length
        self.num_sequences = len(sequence_lengths)
        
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


def collate_fn(batch):
    """Custom collate function to handle variable-length sequences."""
    sequences, lengths = zip(*batch)
    max_len = max(lengths)
    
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
    max_seq_length=None
):
    """
    Train the encoder-decoder tokenizer.
    
    This learns a continuous latent representation (tokenization) without quantization.
    After training, we can add quantization (VQ-VAE) on top of the learned latents.
    """
    print("=" * 60)
    print("Motion Tokenizer Training (Encoder-Decoder)")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"\nLoading data from {batch_summary_path}...")
    data = np.load(batch_summary_path)
    all_features = data['all_normalized_features']  # (total_frames, D_POSE)
    sequence_lengths = data['sequence_lengths']
    sequence_starts = data['sequence_starts']
    
    D_POSE = all_features.shape[1]
    num_sequences = len(sequence_lengths)
    total_frames = all_features.shape[0]
    
    print(f"Loaded {num_sequences} sequences, {total_frames} total frames")
    print(f"Feature dimension: {D_POSE}")
    print(f"Average sequence length: {sequence_lengths.mean():.1f}")
    print(f"Min/Max sequence length: {sequence_lengths.min()}/{sequence_lengths.max()}")
    
    # Create dataset and dataloader
    dataset = MotionDataset(all_features, sequence_lengths, sequence_starts, max_length=max_seq_length)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Set to 0 to avoid issues with numpy arrays
    )
    
    # Initialize models
    print(f"\nInitializing encoder-decoder...")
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
    
    # Count parameters
    num_params_enc = sum(p.numel() for p in encoder.parameters())
    num_params_dec = sum(p.numel() for p in decoder.parameters())
    print(f"Encoder parameters: {num_params_enc:,}")
    print(f"Decoder parameters: {num_params_dec:,}")
    print(f"Total parameters: {num_params_enc + num_params_dec:,}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=learning_rate
    )
    
    # Training loop
    print(f"\nStarting training for {num_epochs} epochs...")
    print(f"Batch size: {batch_size}, Learning rate: {learning_rate}")
    
    best_loss = float('inf')
    train_losses = []
    
    for epoch in range(num_epochs):
        encoder.train()
        decoder.train()
        
        epoch_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_features, batch_lengths in pbar:
            # batch_features: (B, N, D_POSE)
            B, N, D = batch_features.shape
            
            # Move to device
            batch_features = batch_features.to(device)
            
            # Transpose for conv1d: (B, D_POSE, N)
            x = batch_features.transpose(1, 2)  # (B, D_POSE, N)
            
            # Forward pass
            optimizer.zero_grad()
            
            # Encode
            latent = encoder(x)  # (B, latent_dim, n)
            
            # Decode
            reconstructed = decoder(latent)  # (B, D_POSE, N)
            
            # Compute loss (only on valid frames, ignore padding)
            # For now, compute loss on all frames (padding will be near zero)
            loss = criterion(reconstructed, x)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        
        avg_loss = epoch_loss / num_batches
        train_losses.append(avg_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs} - Average Loss: {avg_loss:.6f}")
        
        # Save checkpoint
        if (epoch + 1) % save_interval == 0 or avg_loss < best_loss:
            if avg_loss < best_loss:
                best_loss = avg_loss
                print(f"  → New best loss: {best_loss:.6f}")
            
            checkpoint_path = output_dir / f"tokenizer_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch + 1,
                'encoder_state_dict': encoder.state_dict(),
                'decoder_state_dict': decoder.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'config': {
                    'D_POSE': D_POSE,
                    'latent_dim': latent_dim,
                    'downsampling_ratio': downsampling_ratio,
                    'num_layers': num_layers,
                    'hidden_dim': hidden_dim,
                }
            }, checkpoint_path)
            print(f"  → Saved checkpoint: {checkpoint_path}")
    
    # Save final models
    print(f"\nSaving final models...")
    final_encoder_path = output_dir / "encoder_final.pth"
    final_decoder_path = output_dir / "decoder_final.pth"
    
    torch.save(encoder.state_dict(), final_encoder_path)
    torch.save(decoder.state_dict(), final_decoder_path)
    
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
    }
    
    config_path = output_dir / "tokenizer_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    losses_path = output_dir / "training_losses.json"
    with open(losses_path, 'w') as f:
        json.dump({'train_losses': train_losses}, f, indent=2)
    
    print(f"✓ Final encoder saved: {final_encoder_path}")
    print(f"✓ Final decoder saved: {final_decoder_path}")
    print(f"✓ Config saved: {config_path}")
    print(f"✓ Training losses saved: {losses_path}")
    print(f"\n{'='*60}")
    print("Tokenization training complete!")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Final loss: {train_losses[-1]:.6f}")
    print(f"\nNext step: Add quantization (VQ-VAE) on top of learned latents.")
    print(f"{'='*60}")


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
    
    args = parser.parse_args()
    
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
            save_interval=args.save_interval
        )
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

