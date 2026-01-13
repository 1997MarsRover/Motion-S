#!/usr/bin/env python3
"""
Train Text-Motion Alignment Model.

Trains a contrastive model that maps both text and motion to a shared
embedding space. This is essential for computing meaningful R-Precision
and Matching Score metrics.

The model learns:
- Motion Encoder: motion sequences → shared embedding space
- Text Projection: CLIP embeddings → shared embedding space

Training uses InfoNCE contrastive loss to:
- Pull matching (text, motion) pairs CLOSE
- Push non-matching pairs FAR apart

Usage:
    python transformer/train_text_motion_align.py \
        --motion_dir data/motion-s_feats \
        --metadata_dir dataset \
        --epochs 100 \
        --batch_size 64
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformer.dataset import SignMotionDataset, collate_fn
from transformer.text_encoder import CLIPTextEncoder


class MotionEncoder(nn.Module):
    """
    Motion sequence encoder using bidirectional GRU.
    
    Takes motion sequences and produces fixed-size embeddings.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        output_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Temporal encoder (bidirectional GRU)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output projection to shared embedding space
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(
        self,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Encode motion sequences.
        
        Args:
            motion: (B, T, D) motion features
            lengths: (B,) sequence lengths
            
        Returns:
            embeddings: (B, output_dim) motion embeddings
        """
        B, T, D = motion.shape
        
        # Project input
        x = self.input_proj(motion)  # (B, T, hidden_dim)
        
        # Handle variable lengths
        if lengths is not None:
            # Pack sequences
            sorted_lengths, sort_idx = lengths.sort(descending=True)
            sorted_x = x[sort_idx]
            
            packed = nn.utils.rnn.pack_padded_sequence(
                sorted_x,
                sorted_lengths.cpu().clamp(min=1),
                batch_first=True,
                enforce_sorted=True
            )
            
            # Encode
            _, hidden = self.gru(packed)  # hidden: (num_layers*2, B, hidden_dim)
            
            # Unsort
            _, unsort_idx = sort_idx.sort()
            hidden = hidden[:, unsort_idx, :]
        else:
            _, hidden = self.gru(x)
        
        # Concatenate forward and backward final hidden states
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=-1)  # (B, hidden_dim*2)
        
        # Project to output space
        embeddings = self.output_proj(hidden_cat)  # (B, output_dim)
        
        return embeddings


class TextMotionAlignmentModel(nn.Module):
    """
    Text-Motion Alignment Model.
    
    Uses contrastive learning to map text and motion to a shared space.
    """
    
    def __init__(
        self,
        motion_dim: int,
        clip_dim: int = 512,
        hidden_dim: int = 512,
        shared_dim: int = 512,
        temperature: float = 0.07,
        device: str = 'cuda'
    ):
        super().__init__()
        
        self.device = device
        self.temperature = temperature
        self.shared_dim = shared_dim
        
        # Motion encoder
        self.motion_encoder = MotionEncoder(
            input_dim=motion_dim,
            hidden_dim=hidden_dim,
            output_dim=shared_dim
        )
        
        # Text projection (from CLIP space to shared space)
        self.text_projector = nn.Sequential(
            nn.Linear(clip_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, shared_dim)
        )
        
        # CLIP text encoder (frozen)
        self.clip_encoder = CLIPTextEncoder(
            clip_version="ViT-B/32",
            device=device,
            freeze=True
        )
        
        # Learnable temperature (like CLIP)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / temperature))
        
        self.to(device)
        self._init_weights()
    
    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and 'clip' not in name:
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def encode_text(self, texts: list) -> torch.Tensor:
        """Encode text to shared embedding space."""
        with torch.no_grad():
            clip_embeddings = self.clip_encoder.encode_text(texts)  # (B, 512)
        
        # Project to shared space
        text_embeddings = self.text_projector(clip_embeddings)  # (B, shared_dim)
        
        # L2 normalize
        text_embeddings = F.normalize(text_embeddings, dim=-1)
        
        return text_embeddings
    
    def encode_motion(
        self,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ) -> torch.Tensor:
        """Encode motion to shared embedding space."""
        motion_embeddings = self.motion_encoder(motion, lengths)  # (B, shared_dim)
        
        # L2 normalize
        motion_embeddings = F.normalize(motion_embeddings, dim=-1)
        
        return motion_embeddings
    
    def forward(
        self,
        texts: list,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ):
        """
        Forward pass for contrastive training.
        
        Args:
            texts: List of B text strings
            motion: (B, T, D) motion sequences
            lengths: (B,) motion lengths
            
        Returns:
            loss: InfoNCE contrastive loss
            metrics: Dict with loss components
        """
        # Encode both modalities
        text_embeddings = self.encode_text(texts)  # (B, shared_dim)
        motion_embeddings = self.encode_motion(motion, lengths)  # (B, shared_dim)
        
        # Compute similarity matrix
        logit_scale = self.logit_scale.exp().clamp(max=100)
        
        # (B, B) similarity matrix
        logits_per_text = logit_scale * text_embeddings @ motion_embeddings.T
        logits_per_motion = logit_scale * motion_embeddings @ text_embeddings.T
        
        # Ground truth: diagonal is the matching pair
        B = len(texts)
        labels = torch.arange(B, device=self.device)
        
        # Symmetric InfoNCE loss
        loss_t2m = F.cross_entropy(logits_per_text, labels)
        loss_m2t = F.cross_entropy(logits_per_motion, labels)
        loss = (loss_t2m + loss_m2t) / 2
        
        # Compute accuracy for monitoring
        with torch.no_grad():
            acc_t2m = (logits_per_text.argmax(dim=1) == labels).float().mean()
            acc_m2t = (logits_per_motion.argmax(dim=1) == labels).float().mean()
        
        metrics = {
            'loss': loss.item(),
            'loss_t2m': loss_t2m.item(),
            'loss_m2t': loss_m2t.item(),
            'acc_t2m': acc_t2m.item(),
            'acc_m2t': acc_m2t.item(),
            'logit_scale': logit_scale.item()
        }
        
        return loss, metrics
    
    def get_co_embeddings(
        self,
        texts: list,
        motion: torch.Tensor,
        lengths: torch.Tensor = None
    ):
        """
        Get co-embeddings for evaluation (MoMask-compatible interface).
        
        Returns:
            text_embeddings: (B, shared_dim)
            motion_embeddings: (B, shared_dim)
        """
        text_embeddings = self.encode_text(texts)
        motion_embeddings = self.encode_motion(motion, lengths)
        return text_embeddings, motion_embeddings


def train_epoch(
    model: TextMotionAlignmentModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int
) -> dict:
    """Train for one epoch."""
    model.train()
    
    total_loss = 0
    total_acc_t2m = 0
    total_acc_m2t = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for texts, motion, lengths in pbar:
        motion = motion.to(device)
        lengths = lengths.to(device)
        
        optimizer.zero_grad()
        
        loss, metrics = model(texts, motion, lengths)
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += metrics['loss']
        total_acc_t2m += metrics['acc_t2m']
        total_acc_m2t += metrics['acc_m2t']
        num_batches += 1
        
        pbar.set_postfix({
            'loss': f"{metrics['loss']:.4f}",
            'acc_t2m': f"{metrics['acc_t2m']:.2%}",
            'acc_m2t': f"{metrics['acc_m2t']:.2%}"
        })
    
    return {
        'loss': total_loss / num_batches,
        'acc_t2m': total_acc_t2m / num_batches,
        'acc_m2t': total_acc_m2t / num_batches
    }


@torch.no_grad()
def validate(
    model: TextMotionAlignmentModel,
    dataloader: DataLoader,
    device: str
) -> dict:
    """Validate the model."""
    model.eval()
    
    total_loss = 0
    total_acc_t2m = 0
    total_acc_m2t = 0
    num_batches = 0
    
    for texts, motion, lengths in tqdm(dataloader, desc="Validating"):
        motion = motion.to(device)
        lengths = lengths.to(device)
        
        loss, metrics = model(texts, motion, lengths)
        
        total_loss += metrics['loss']
        total_acc_t2m += metrics['acc_t2m']
        total_acc_m2t += metrics['acc_m2t']
        num_batches += 1
    
    return {
        'loss': total_loss / num_batches,
        'acc_t2m': total_acc_t2m / num_batches,
        'acc_m2t': total_acc_m2t / num_batches
    }


def main():
    parser = argparse.ArgumentParser(description="Train Text-Motion Alignment Model")
    
    # Data
    parser.add_argument("--motion_dir", type=str, required=True,
                        help="Directory containing motion .npy files")
    parser.add_argument("--metadata_dir", type=str, required=True,
                        help="Directory containing metadata")
    parser.add_argument("--text_source", type=str, default="sentence",
                        choices=["sentence", "gloss"],
                        help="Text source for training")
    
    # Model
    parser.add_argument("--hidden_dim", type=int, default=512,
                        help="Hidden dimension")
    parser.add_argument("--shared_dim", type=int, default=512,
                        help="Shared embedding dimension")
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="Initial temperature for contrastive loss")
    
    # Training
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--train_split", type=float, default=0.9,
                        help="Train/val split ratio")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="models",
                        help="Output directory for checkpoints")
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save checkpoint every N epochs")
    
    # Other
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of dataloader workers")
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load normalization stats
    motion_dir = Path(args.motion_dir)
    stats_path = motion_dir.parent / "motion_stats.npz"
    
    if stats_path.exists():
        stats = np.load(stats_path)
        mean = stats['mean']
        std = stats['std']
        print(f"Loaded normalization stats from {stats_path}")
    else:
        # Compute stats from data using online/streaming algorithm (Welford's)
        print("Computing normalization stats (streaming to save RAM)...")
        files = list(motion_dir.glob("*.npy"))[:1000]
        
        # Get dimension from first file
        sample = np.load(files[0], mmap_mode='r')
        D = sample.shape[1]
        del sample
        
        # Welford's online algorithm for mean and variance
        n = 0
        mean = np.zeros(D, dtype=np.float64)
        M2 = np.zeros(D, dtype=np.float64)
        
        for f in tqdm(files):
            motion = np.load(f, mmap_mode='r')
            for frame in motion:
                n += 1
                delta = frame - mean
                mean += delta / n
                delta2 = frame - mean
                M2 += delta * delta2
            del motion
        
        variance = M2 / n if n > 0 else M2
        std = np.sqrt(variance).astype(np.float32)
        mean = mean.astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std)  # Avoid division by zero
        np.savez(stats_path, mean=mean, std=std)
        print(f"Saved normalization stats to {stats_path}")
    
    # Get motion dimension
    sample_file = list(motion_dir.glob("*.npy"))[0]
    motion_dim = np.load(sample_file).shape[1]
    print(f"Motion dimension: {motion_dim}")
    
    # Create datasets
    print("\nLoading datasets...")
    
    # Get all valid IDs and split
    metadata_dir = Path(args.metadata_dir)
    all_ids = []
    for f in motion_dir.glob("*.npy"):
        sid = f.stem
        metadata_path = metadata_dir / sid / "metadata.txt"
        if metadata_path.exists():
            try:
                # Use mmap to check length without loading into RAM
                motion = np.load(f, mmap_mode='r')
                if len(motion) >= 24:  # min_motion_length
                    all_ids.append(sid)
                del motion  # Release mmap
            except:
                continue
    
    # Shuffle and split
    import random
    random.seed(args.seed)
    random.shuffle(all_ids)
    
    split_idx = int(len(all_ids) * args.train_split)
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]
    
    # Save split files
    split_dir = motion_dir.parent / "splits"
    split_dir.mkdir(exist_ok=True)
    
    with open(split_dir / "train_align.txt", 'w') as f:
        f.write('\n'.join(train_ids))
    with open(split_dir / "val_align.txt", 'w') as f:
        f.write('\n'.join(val_ids))
    
    print(f"Split: {len(train_ids)} train, {len(val_ids)} val")
    
    # Create datasets
    train_dataset = SignMotionDataset(
        motion_dir=str(motion_dir),
        metadata_dir=str(metadata_dir),
        mean=mean,
        std=std,
        split_file=str(split_dir / "train_align.txt"),
        max_motion_length=320,
        min_motion_length=24,
        unit_length=4,
        text_source=args.text_source,
        cache_data=False
    )
    
    val_dataset = SignMotionDataset(
        motion_dir=str(motion_dir),
        metadata_dir=str(metadata_dir),
        mean=mean,
        std=std,
        split_file=str(split_dir / "val_align.txt"),
        max_motion_length=320,
        min_motion_length=24,
        unit_length=4,
        text_source=args.text_source,
        cache_data=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=True
    )
    
    # Create model
    print("\nCreating model...")
    model = TextMotionAlignmentModel(
        motion_dim=motion_dim,
        clip_dim=512,
        hidden_dim=args.hidden_dim,
        shared_dim=args.shared_dim,
        temperature=args.temperature,
        device=device
    )
    
    # Count parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Total parameters: {total_params:,}")
    
    # Create optimizer and scheduler
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # Training loop
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    best_val_acc = 0
    history = []
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device, epoch)
        
        # Validate
        val_metrics = validate(model, val_loader, device)
        
        # Update scheduler
        scheduler.step()
        
        # Log
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc T2M: {train_metrics['acc_t2m']:.2%}, "
              f"Acc M2T: {train_metrics['acc_m2t']:.2%}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc T2M: {val_metrics['acc_t2m']:.2%}, "
              f"Acc M2T: {val_metrics['acc_m2t']:.2%}")
        
        # Track history
        history.append({
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
            'lr': scheduler.get_last_lr()[0]
        })
        
        # Save best model
        val_acc = (val_metrics['acc_t2m'] + val_metrics['acc_m2t']) / 2
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = output_dir / "text_motion_align_best.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'config': {
                    'motion_dim': motion_dim,
                    'hidden_dim': args.hidden_dim,
                    'shared_dim': args.shared_dim,
                    'temperature': args.temperature
                }
            }, save_path)
            print(f"  ✓ Saved best model (val_acc: {val_acc:.2%})")
        
        # Save periodic checkpoint
        if epoch % args.save_every == 0:
            save_path = output_dir / f"text_motion_align_epoch{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'config': {
                    'motion_dim': motion_dim,
                    'hidden_dim': args.hidden_dim,
                    'shared_dim': args.shared_dim,
                    'temperature': args.temperature
                }
            }, save_path)
    
    # Save final model
    save_path = output_dir / "text_motion_align_final.pth"
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'config': {
            'motion_dim': motion_dim,
            'hidden_dim': args.hidden_dim,
            'shared_dim': args.shared_dim,
            'temperature': args.temperature
        }
    }, save_path)
    
    # Save training history
    with open(output_dir / "text_motion_align_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation accuracy: {best_val_acc:.2%}")
    print(f"Models saved to: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
