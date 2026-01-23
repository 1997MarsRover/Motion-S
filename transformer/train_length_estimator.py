#!/usr/bin/env python3
"""
Train Length Estimator for Text-to-Motion Generation.

Predicts the appropriate motion sequence length from text descriptions.
Uses CLIP text embeddings as input and predicts discrete length bins.

This follows MoMask's approach where length prediction is treated as
a classification task over discrete bins.

Usage:
    python transformer/train_length_estimator.py \
        --motion_dir data/motion-s_feats \
        --metadata_dir dataset \
        --epochs 100 \
        --batch_size 64 \
        --text_source both

The trained model can then be used in generate.py for automatic length prediction.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformer.length_estimator import LengthEstimator
from transformer.text_encoder import CLIPTextEncoder


def parse_metadata(metadata_path: str) -> dict:
    """
    Parse metadata.txt file to extract SENTENCE and GLOSS.
    
    Args:
        metadata_path: Path to metadata.txt file
        
    Returns:
        Dictionary with 'sentence' and 'gloss' keys
    """
    result = {'sentence': '', 'gloss': ''}
    
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('SENTENCE:'):
                    result['sentence'] = line[len('SENTENCE:'):].strip()
                elif line.startswith('GLOSS:'):
                    result['gloss'] = line[len('GLOSS:'):].strip()
    except Exception as e:
        print(f"Warning: Failed to parse {metadata_path}: {e}")
    
    return result


class LengthDataset(Dataset):
    """
    Dataset for training length estimator.
    
    Loads (text, motion_length) pairs from the motion dataset.
    Matches the data format used by SignMotionDataset.
    """
    
    # Format template for combined text (matches SignMotionDataset)
    COMBINED_FORMAT = "Sentence: {sentence} Signs: {gloss}"
    
    def __init__(
        self,
        motion_dir: str,
        metadata_dir: str,
        split_file: str = None,
        text_source: str = 'both',
        downsampling_ratio: int = 4,
        min_motion_frames: int = 40,
        max_motion_frames: int = 800
    ):
        """
        Args:
            motion_dir: Directory containing .npy motion files
            metadata_dir: Directory containing {id}/metadata.txt files
            split_file: Path to split file (train.txt or val.txt)
            text_source: 'sentence', 'gloss', 'both', or 'random'
            downsampling_ratio: RVQ-VAE temporal downsampling
            min_motion_frames: Minimum motion length in frames
            max_motion_frames: Maximum motion length in frames
        """
        self.motion_dir = Path(motion_dir)
        self.metadata_dir = Path(metadata_dir)
        self.text_source = text_source
        self.downsampling_ratio = downsampling_ratio
        self.min_frames = min_motion_frames
        self.max_frames = max_motion_frames
        
        # Load split file or get all motion files
        if split_file is not None:
            split_path = Path(split_file)
            if not split_path.exists():
                raise FileNotFoundError(f"Split file not found: {split_file}")
            with open(split_path, 'r') as f:
                motion_ids = [line.strip() for line in f if line.strip()]
        else:
            # Get all motion files
            motion_ids = [f.stem for f in self.motion_dir.glob("*.npy")]
        
        # Build dataset
        self.data = []
        skipped_missing = 0
        skipped_length = 0
        skipped_metadata = 0
        
        for motion_id in tqdm(motion_ids, desc="Loading dataset"):
            # Find motion file
            motion_file = self.motion_dir / f'{motion_id}.npy'
            if not motion_file.exists():
                skipped_missing += 1
                continue
            
            # Get metadata
            metadata_path = self.metadata_dir / motion_id / 'metadata.txt'
            if not metadata_path.exists():
                skipped_metadata += 1
                continue
            
            # Get motion length (in frames)
            try:
                motion = np.load(motion_file, mmap_mode='r')
                motion_frames = motion.shape[0]
                del motion  # Release mmap
            except Exception as e:
                print(f"Warning: Failed to load {motion_file}: {e}")
                skipped_missing += 1
                continue
            
            # Filter by length
            if motion_frames < self.min_frames or motion_frames > self.max_frames:
                skipped_length += 1
                continue
            
            # Calculate token length
            token_length = motion_frames // downsampling_ratio
            
            # Parse metadata
            metadata = parse_metadata(str(metadata_path))
            sentence = metadata.get('sentence', '')
            gloss = metadata.get('gloss', '')
            
            self.data.append({
                'motion_id': motion_id,
                'sentence': sentence,
                'gloss': gloss,
                'motion_frames': motion_frames,
                'token_length': token_length
            })
        
        print(f"LengthDataset: {len(self.data)} samples")
        print(f"  Skipped - motion missing: {skipped_missing}, metadata missing: {skipped_metadata}, length filter: {skipped_length}")
        print(f"  Token length range: {self._get_token_stats()}")
    
    def _get_token_stats(self) -> str:
        """Get statistics on token lengths."""
        if not self.data:
            return "N/A"
        lengths = [d['token_length'] for d in self.data]
        return f"min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.1f}"
    
    def _get_text(self, item: dict) -> str:
        """Get text based on text_source setting."""
        sentence = item['sentence']
        gloss = item['gloss']
        
        if self.text_source == 'sentence':
            return sentence
        elif self.text_source == 'gloss':
            return gloss
        elif self.text_source == 'both':
            return self.COMBINED_FORMAT.format(sentence=sentence, gloss=gloss)
        elif self.text_source == 'random':
            # Randomly choose between sentence, gloss, or combined
            choice = np.random.choice(['sentence', 'gloss', 'both'])
            if choice == 'sentence':
                return sentence
            elif choice == 'gloss':
                return gloss
            else:
                return self.COMBINED_FORMAT.format(sentence=sentence, gloss=gloss)
        else:
            raise ValueError(f"Unknown text_source: {self.text_source}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = self._get_text(item)
        token_length = item['token_length']
        return text, token_length


def collate_fn(batch):
    """Collate function for LengthDataset."""
    texts, lengths = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return list(texts), lengths


def train_epoch(
    model: LengthEstimator,
    clip_model: CLIPTextEncoder,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int
) -> dict:
    """Train for one epoch."""
    model.train()
    clip_model.eval()
    
    total_loss = 0
    total_acc = 0
    total_mae = 0  # Mean Absolute Error in tokens
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for texts, lengths in pbar:
        lengths = lengths.to(device)
        
        # Get CLIP embeddings (frozen)
        with torch.no_grad():
            clip_emb = clip_model.encode_text(texts)
        
        # Convert lengths to bins
        target_bins = model.tokens_to_bin(lengths)
        
        # Forward pass
        logits = model(clip_emb)
        
        # Classification loss
        loss = F.cross_entropy(logits, target_bins)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Metrics
        pred_bins = logits.argmax(dim=-1)
        acc = (pred_bins == target_bins).float().mean()
        
        # MAE in tokens
        pred_lengths = model.bin_to_tokens(pred_bins)
        mae = (pred_lengths - lengths).abs().float().mean()
        
        total_loss += loss.item()
        total_acc += acc.item()
        total_mae += mae.item()
        num_batches += 1
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{acc.item()*100:.1f}%',
            'mae': f'{mae.item():.1f}'
        })
    
    return {
        'loss': total_loss / num_batches,
        'acc': total_acc / num_batches,
        'mae': total_mae / num_batches
    }


@torch.no_grad()
def validate(
    model: LengthEstimator,
    clip_model: CLIPTextEncoder,
    dataloader: DataLoader,
    device: torch.device
) -> dict:
    """Validate the model."""
    model.eval()
    clip_model.eval()
    
    total_loss = 0
    total_acc = 0
    total_mae = 0
    total_mae_sample = 0  # MAE when sampling (stochastic)
    num_batches = 0
    
    all_targets = []
    all_preds = []
    
    for texts, lengths in tqdm(dataloader, desc="Validating"):
        lengths = lengths.to(device)
        
        # Get CLIP embeddings
        clip_emb = clip_model.encode_text(texts)
        
        # Convert lengths to bins
        target_bins = model.tokens_to_bin(lengths)
        
        # Forward pass
        logits = model(clip_emb)
        
        # Loss
        loss = F.cross_entropy(logits, target_bins)
        
        # Accuracy (argmax)
        pred_bins = logits.argmax(dim=-1)
        acc = (pred_bins == target_bins).float().mean()
        
        # MAE (argmax)
        pred_lengths = model.bin_to_tokens(pred_bins)
        mae = (pred_lengths - lengths).abs().float().mean()
        
        # MAE (sampling)
        pred_lengths_sample = model.predict(clip_emb, mode='sample')
        mae_sample = (pred_lengths_sample - lengths).abs().float().mean()
        
        total_loss += loss.item()
        total_acc += acc.item()
        total_mae += mae.item()
        total_mae_sample += mae_sample.item()
        num_batches += 1
        
        all_targets.extend(lengths.cpu().tolist())
        all_preds.extend(pred_lengths.cpu().tolist())
    
    # Calculate correlation
    correlation = np.corrcoef(all_targets, all_preds)[0, 1]
    
    return {
        'loss': total_loss / num_batches,
        'acc': total_acc / num_batches,
        'mae': total_mae / num_batches,
        'mae_sample': total_mae_sample / num_batches,
        'correlation': correlation
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train Length Estimator for motion generation",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Data paths
    parser.add_argument("--motion_dir", type=str, required=True,
                        help="Directory containing .npy motion files")
    parser.add_argument("--metadata_dir", type=str, required=True,
                        help="Directory containing {id}/metadata.txt files")
    parser.add_argument("--train_split", type=str, default=None,
                        help="Path to train split file (e.g., transformer_checkpoints/splits/train.txt)")
    parser.add_argument("--val_split", type=str, default=None,
                        help="Path to val split file (e.g., transformer_checkpoints/splits/val.txt)")
    
    # Model parameters
    parser.add_argument("--num_bins", type=int, default=50,
                        help="Number of discrete length bins")
    parser.add_argument("--hidden_dim", type=int, default=512,
                        help="Hidden layer dimension")
    parser.add_argument("--min_tokens", type=int, default=10,
                        help="Minimum token length (40 frames)")
    parser.add_argument("--max_tokens", type=int, default=200,
                        help="Maximum token length (800 frames)")
    parser.add_argument("--clip_version", type=str, default="ViT-B/32",
                        help="CLIP model version")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5,
                        help="Weight decay")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Dropout rate")
    
    # Data parameters
    parser.add_argument("--text_source", type=str, default='both',
                        choices=['sentence', 'gloss', 'both', 'random'],
                        help="Which text to use")
    parser.add_argument("--downsampling_ratio", type=int, default=4,
                        help="RVQ-VAE temporal downsampling")
    parser.add_argument("--min_motion_frames", type=int, default=40,
                        help="Minimum motion length in frames")
    parser.add_argument("--max_motion_frames", type=int, default=800,
                        help="Maximum motion length in frames")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="models",
                        help="Output directory for checkpoints")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Run name for logging")
    
    # Misc
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run name
    if args.run_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.run_name = f"length_estimator_{timestamp}"
    
    print(f"\n{'='*60}")
    print(f"Training Length Estimator: {args.run_name}")
    print(f"{'='*60}")
    
    # Create datasets
    print("\nLoading datasets...")
    
    # Auto-detect split files if not provided
    if args.train_split is None:
        # Try common locations
        possible_paths = [
            Path(args.metadata_dir) / 'train.txt',
            Path('transformer_checkpoints/splits/train.txt'),
            Path('splits/train.txt'),
        ]
        for p in possible_paths:
            if p.exists():
                args.train_split = str(p)
                print(f"  Auto-detected train split: {p}")
                break
    
    if args.val_split is None:
        # Try common locations
        possible_paths = [
            Path(args.metadata_dir) / 'val.txt',
            Path('transformer_checkpoints/splits/val.txt'),
            Path('splits/val.txt'),
        ]
        for p in possible_paths:
            if p.exists():
                args.val_split = str(p)
                print(f"  Auto-detected val split: {p}")
                break
    
    train_dataset = LengthDataset(
        motion_dir=args.motion_dir,
        metadata_dir=args.metadata_dir,
        split_file=args.train_split,
        text_source=args.text_source,
        downsampling_ratio=args.downsampling_ratio,
        min_motion_frames=args.min_motion_frames,
        max_motion_frames=args.max_motion_frames
    )
    
    val_dataset = LengthDataset(
        motion_dir=args.motion_dir,
        metadata_dir=args.metadata_dir,
        split_file=args.val_split,
        text_source=args.text_source,
        downsampling_ratio=args.downsampling_ratio,
        min_motion_frames=args.min_motion_frames,
        max_motion_frames=args.max_motion_frames
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Create models
    print("\nCreating models...")
    
    # CLIP text encoder (frozen)
    clip_model = CLIPTextEncoder(
        clip_version=args.clip_version,
        device=device,
        freeze=True
    )
    clip_dim = clip_model.embed_dim
    print(f"  CLIP encoder: {args.clip_version} (dim={clip_dim})")
    
    # Length estimator
    model = LengthEstimator(
        clip_dim=clip_dim,
        num_bins=args.num_bins,
        hidden_dim=args.hidden_dim,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        dropout=args.dropout
    )
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Length Estimator: {num_params:,} trainable parameters")
    print(f"    Bins: {args.num_bins} (tokens {args.min_tokens}-{args.max_tokens})")
    print(f"    Bin size: {model.bin_size:.1f} tokens")
    
    # Optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    best_mae = float('inf')
    best_epoch = 0
    
    # Config for saving
    config = {
        'clip_dim': clip_dim,
        'num_bins': args.num_bins,
        'hidden_dim': args.hidden_dim,
        'min_tokens': args.min_tokens,
        'max_tokens': args.max_tokens,
        'text_source': args.text_source,
        'clip_version': args.clip_version,
        'downsampling_ratio': args.downsampling_ratio
    }
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_metrics = train_epoch(
            model, clip_model, train_loader, optimizer, device, epoch
        )
        
        # Validate
        val_metrics = validate(model, clip_model, val_loader, device)
        
        # Update scheduler
        scheduler.step()
        
        # Print metrics
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['acc']*100:.1f}%, "
              f"MAE: {train_metrics['mae']:.1f} tokens")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['acc']*100:.1f}%, "
              f"MAE: {val_metrics['mae']:.1f} tokens (argmax), "
              f"{val_metrics['mae_sample']:.1f} tokens (sample)")
        print(f"          Correlation: {val_metrics['correlation']:.3f}")
        
        # Save best model
        if val_metrics['mae'] < best_mae:
            best_mae = val_metrics['mae']
            best_epoch = epoch
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics
            }
            
            save_path = output_dir / 'length_estimator_best.pth'
            torch.save(checkpoint, save_path)
            print(f"  ✓ New best model saved! MAE: {best_mae:.1f} tokens")
        
        # Save latest
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'config': config,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        }
        torch.save(checkpoint, output_dir / 'length_estimator_latest.pth')
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"{'='*60}")
    print(f"Best model at epoch {best_epoch} with MAE: {best_mae:.1f} tokens")
    print(f"Saved to: {output_dir / 'length_estimator_best.pth'}")
    
    # Final example predictions
    print(f"\n{'='*60}")
    print("Example Predictions")
    print(f"{'='*60}")
    
    model.eval()
    example_texts = [
        "Hello",
        "How are you today?",
        "I want to learn sign language because it helps me communicate better",
        "Sentence: The weather is nice Signs: WEATHER NICE"
    ]
    
    with torch.no_grad():
        clip_emb = clip_model.encode_text(example_texts)
        
        # Argmax predictions
        pred_argmax = model.predict(clip_emb, mode='argmax')
        
        # Sample predictions (3 samples each)
        for i, text in enumerate(example_texts):
            samples = [model.predict(clip_emb[i:i+1], mode='sample').item() for _ in range(3)]
            frames_argmax = pred_argmax[i].item() * args.downsampling_ratio
            duration = frames_argmax / 30  # Assuming 30fps
            
            print(f"\n  \"{text[:50]}{'...' if len(text) > 50 else ''}\"")
            print(f"    Argmax: {pred_argmax[i].item()} tokens ({frames_argmax} frames, {duration:.1f}s)")
            print(f"    Samples: {samples}")


if __name__ == "__main__":
    main()
