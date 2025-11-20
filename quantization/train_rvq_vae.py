#!/usr/bin/env python3
"""
Training script for Residual Vector Quantization VAE (RVQ-VAE).
This trains the complete RVQ-VAE model including encoder, residual quantizers, and decoder.

Based on MoMask paper: hierarchical quantization with V+1 layers.

Usage:
    python train_rvq_vae.py --batch_summary data/batch_summary.npz --output_dir models
    python train_rvq_vae.py --batch_summary data/processed --output_dir models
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
from functools import partial
import gc
import wandb

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent))
from quantization.encoder_rvq_vae import (
    RVQVAE, 
    compute_rvq_loss
)
from tokenizer.train_tokenizer import MotionDataset, collate_fn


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
    log_file = output_dir / f"rvq_vae_training_{timestamp}.log"
    
    # Create logger
    logger = logging.getLogger('RVQVAE')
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


def train_rvq_vae(
    batch_summary_path,
    output_dir,
    latent_dim=256,
    downsampling_ratio=4,
    num_layers=4,
    hidden_dim=512,
    num_quantizers=6,
    num_embeddings=512,
    commitment_cost=1.0,
    decay=0.99,
    quantization_dropout=0.2,
    beta=1.0,
    batch_size=32,
    num_epochs=100,
    learning_rate=2e-4,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    save_interval=10,
    max_seq_length=None,
    log_level=logging.INFO,
    resume_from=None,
    gradient_accumulation_steps=1,
    use_mixed_precision=True,
    mixed_precision_dtype='float16'
):
    """
    Train the RVQ-VAE model.
    
    This trains the complete pipeline: Encoder → Residual Quantization → Decoder
    """
    # Setup logging
    logger = setup_logging(output_dir, log_level)
    
    logger.info("=" * 60)
    logger.info("RVQ-VAE Training")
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
    
    # Load data - support both directory of .npy files and batch_summary.npz
    batch_summary_path = Path(batch_summary_path)
    
    try:
        already_normalized = False
        
        if batch_summary_path.is_dir():
            # New format: directory of .npy files
            logger.info(f"Loading data from directory: {batch_summary_path}...")
            npy_files = sorted(list(batch_summary_path.glob("*.npy")))
            
            if len(npy_files) == 0:
                raise ValueError(f"No .npy files found in {batch_summary_path}")
            
            logger.info(f"Found {len(npy_files)} .npy files")
            
            # Load all sequences
            all_features_list = []
            sequence_lengths = []
            sequence_starts = []
            current_start = 0
            
            for i, npy_file in enumerate(tqdm(npy_files, desc="Loading .npy files")):
                try:
                    sequence = np.load(npy_file)  # (num_frames, feature_dim)
                    
                    if len(sequence.shape) != 2:
                        logger.warning(f"Skipping {npy_file.name}: expected 2D array, got shape {sequence.shape}")
                        continue
                    
                    num_frames = sequence.shape[0]
                    all_features_list.append(sequence)
                    sequence_lengths.append(num_frames)
                    sequence_starts.append(current_start)
                    current_start += num_frames
                    
                except Exception as e:
                    logger.warning(f"Failed to load {npy_file.name}: {e}")
                    continue
            
            if len(all_features_list) == 0:
                raise ValueError("No valid sequences loaded from .npy files")
            
            # Check feature dimensions are consistent
            first_dim = all_features_list[0].shape[1]
            for i, seq in enumerate(all_features_list):
                if seq.shape[1] != first_dim:
                    logger.warning(f"Sequence {i} has different feature dim: {seq.shape[1]} vs {first_dim}")
            
            # Concatenate into single array
            all_features = np.concatenate(all_features_list, axis=0)  # (total_frames, feature_dim)
            sequence_lengths = np.array(sequence_lengths, dtype=np.int64)
            sequence_starts = np.array(sequence_starts, dtype=np.int64)
            
            logger.info(f"Loaded {len(all_features_list)} sequences into {all_features.shape[0]} total frames")
            logger.info(f"Feature dimension: {first_dim}")
            
        elif batch_summary_path.suffix == '.npz':
            # Old format: batch_summary.npz file
            logger.info(f"Loading data from {batch_summary_path}...")
            data = np.load(batch_summary_path, allow_pickle=True)
            
            # Check if it's the new batch summary format or old format
            if 'all_normalized_features' in data:
                # Old format: already processed
                all_features = data['all_normalized_features']  # (total_frames, D_POSE)
                sequence_lengths = data['sequence_lengths']
                sequence_starts = data['sequence_starts']
                already_normalized = True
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
            else:
                raise ValueError("Unknown data format. Expected 'all_normalized_features' or 'd_pose' key.")
        else:
            raise ValueError(f"Unknown input format. Expected directory or .npz file, got: {batch_summary_path}")
        
        # Normalize features (zero mean, unit variance per feature dimension)
        # Only normalize if not already normalized (old format with 'all_normalized_features' is already normalized)
        if not already_normalized:
            logger.info("Normalizing features...")
            feature_mean = np.mean(all_features, axis=0, keepdims=True)  # (1, feature_dim)
            feature_std = np.std(all_features, axis=0, keepdims=True)  # (1, feature_dim)
            feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)  # Avoid division by zero
            
            all_features = (all_features - feature_mean) / feature_std
            
            logger.info("Features normalized (zero mean, unit variance)")
            logger.info(f"  Feature mean range: [{feature_mean.min():.4f}, {feature_mean.max():.4f}]")
            logger.info(f"  Feature std range: [{feature_std.min():.4f}, {feature_std.max():.4f}]")
        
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
    collate_fn_partial = partial(collate_fn, downsampling_ratio=downsampling_ratio)
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        collate_fn=collate_fn_partial,
        num_workers=0,  # Set to 0 to avoid issues with numpy arrays
        pin_memory=False,  # Disable pin_memory to reduce memory usage
        persistent_workers=False
    )
    logger.info(f"DataLoader created with batch_size={batch_size}")
    logger.info(f"Sequences will be padded to be divisible by downsampling_ratio={downsampling_ratio}")
    logger.info(f"Total batches per epoch: {len(dataloader)}")
    
    # Initialize model
    logger.info("Initializing RVQ-VAE model...")
    try:
        model = RVQVAE(
            input_dim=D_POSE,
            output_dim=D_POSE,
            latent_dim=latent_dim,
            downsampling_ratio=downsampling_ratio,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            num_quantizers=num_quantizers,
            num_embeddings=num_embeddings,
            commitment_cost=commitment_cost,
            decay=decay,
            quantization_dropout=quantization_dropout
        )
        
        model.to(device)
        logger.info("Model moved to device successfully")
    except Exception as e:
        logger.error(f"Failed to initialize model: {str(e)}")
        raise
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model architecture:")
    logger.info(f"  - Total parameters: {num_params:,}")
    logger.info(f"  - Trainable parameters: {num_trainable:,}")
    logger.info(f"  - Latent dimension: {latent_dim}")
    logger.info(f"  - Downsampling ratio: {downsampling_ratio}")
    logger.info(f"  - Number of layers: {num_layers}")
    logger.info(f"  - Hidden dimension: {hidden_dim}")
    logger.info(f"  - Number of quantizers: {num_quantizers}")
    logger.info(f"  - Codebook size: {num_embeddings}")
    logger.info(f"  - Commitment cost: {commitment_cost}")
    logger.info(f"  - EMA decay: {decay}")
    logger.info(f"  - Quantization dropout: {quantization_dropout}")
    
    # Loss and optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )
    logger.info(f"Optimizer: Adam with learning_rate={learning_rate}")
    logger.info(f"Loss function: L1(reconstruction) + {beta} * commitment_loss")
    
    # Mixed precision training setup
    use_amp = use_mixed_precision and device != 'cpu' and torch.cuda.is_available()
    if use_amp:
        if mixed_precision_dtype == 'float16':
            dtype = torch.float16
        elif mixed_precision_dtype == 'bfloat16':
            dtype = torch.bfloat16
        else:
            logger.warning(f"Unknown dtype {mixed_precision_dtype}, using float16")
            dtype = torch.float16
        
        scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))
        logger.info(f"Mixed precision training enabled: {mixed_precision_dtype}")
    else:
        scaler = None
        dtype = None
        logger.info("Mixed precision training disabled")
    
    # Gradient accumulation
    effective_batch_size = batch_size * gradient_accumulation_steps
    logger.info(f"Gradient accumulation: {gradient_accumulation_steps} steps")
    logger.info(f"Effective batch size: {effective_batch_size} (batch_size={batch_size} × accumulation={gradient_accumulation_steps})")
    
    # Resume from checkpoint if provided
    start_epoch = 0
    best_loss = float('inf')
    if resume_from is not None:
        logger.info(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint.get('best_loss', float('inf'))
        logger.info(f"Resumed from epoch {start_epoch}, best loss: {best_loss:.6f}")
        
        # Update learning rate for fine-tuning (override the loaded optimizer state)
        for param_group in optimizer.param_groups:
            old_lr = param_group['lr']
            param_group['lr'] = learning_rate
            logger.info(f"Updated learning rate from {old_lr:.2e} to {learning_rate:.2e} for fine-tuning")
    
    # Initialize wandb
    wandb.init(
        project="Motion-S-RVQ-VAE",
        config={
            'input_dim': D_POSE,
            'output_dim': D_POSE,
            'latent_dim': latent_dim,
            'downsampling_ratio': downsampling_ratio,
            'num_layers': num_layers,
            'hidden_dim': hidden_dim,
            'num_quantizers': num_quantizers,
            'num_embeddings': num_embeddings,
            'commitment_cost': commitment_cost,
            'decay': decay,
            'quantization_dropout': quantization_dropout,
            'beta': beta,
            'batch_size': batch_size,
            'num_epochs': num_epochs,
            'learning_rate': learning_rate,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'effective_batch_size': effective_batch_size,
            'use_mixed_precision': use_mixed_precision,
            'mixed_precision_dtype': mixed_precision_dtype,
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
    
    train_losses = []
    recon_losses = []
    commit_losses = []
    
    # Initialize variables in case training fails early
    avg_loss = float('inf')
    avg_recon_loss = float('inf')
    avg_commit_loss = float('inf')
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        
        epoch_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_commit_loss = 0.0
        num_batches = 0
        batch_losses = []
        
        logger.info(f"Epoch {epoch+1}/{num_epochs} started")
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        optimizer.zero_grad()  # Zero gradients at the start of epoch
        
        for batch_idx, (batch_features, batch_lengths) in enumerate(pbar):
            # batch_features: (B, N, D_POSE)
            B, N, D = batch_features.shape
            
            # Move to device
            batch_features = batch_features.to(device, non_blocking=True)
            
            # Transpose for conv1d: (B, D_POSE, N)
            x = batch_features.transpose(1, 2)  # (B, D_POSE, N)
            
            # Delete original batch_features to free memory
            del batch_features
            
            try:
                # Forward pass with mixed precision
                if use_amp:
                    with torch.amp.autocast(device_type='cuda', dtype=dtype):
                        # Forward through RVQ-VAE
                        reconstructed, tokens, commitment_loss = model(x, return_tokens=True)
                        
                        # Verify dimensions match before computing loss
                        if reconstructed.shape != x.shape:
                            logger.error(f"Dimension mismatch!")
                            logger.error(f"  Input shape: {x.shape}")
                            logger.error(f"  Reconstructed shape: {reconstructed.shape}")
                            raise RuntimeError(
                                f"Decoder output shape {reconstructed.shape} doesn't match "
                                f"input shape {x.shape}. This usually means the sequence length "
                                f"is not divisible by downsampling_ratio={downsampling_ratio}."
                            )
                        
                        # Compute RVQ loss
                        total_loss, recon_loss = compute_rvq_loss(
                            reconstructed, x, commitment_loss, beta=beta
                        )
                        
                        # Scale loss for gradient accumulation
                        total_loss = total_loss / gradient_accumulation_steps
                else:
                    # Forward through RVQ-VAE
                    reconstructed, tokens, commitment_loss = model(x, return_tokens=True)
                    
                    # Verify dimensions match before computing loss
                    if reconstructed.shape != x.shape:
                        logger.error(f"Dimension mismatch!")
                        logger.error(f"  Input shape: {x.shape}")
                        logger.error(f"  Reconstructed shape: {reconstructed.shape}")
                        raise RuntimeError(
                            f"Decoder output shape {reconstructed.shape} doesn't match "
                            f"input shape {x.shape}. This usually means the sequence length "
                            f"is not divisible by downsampling_ratio={downsampling_ratio}."
                        )
                    
                    # Compute RVQ loss
                    total_loss, recon_loss = compute_rvq_loss(
                        reconstructed, x, commitment_loss, beta=beta
                    )
                    
                    # Scale loss for gradient accumulation
                    total_loss = total_loss / gradient_accumulation_steps
                
                # Backward pass with mixed precision
                if use_amp:
                    scaler.scale(total_loss).backward()
                else:
                    total_loss.backward()
                
                # Update weights every gradient_accumulation_steps
                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad()
                
                # Detach tensors and get values before deleting to break computation graph
                total_loss_val = total_loss.detach().item() * gradient_accumulation_steps
                recon_loss_val = recon_loss.detach().item() * gradient_accumulation_steps
                commit_loss_val = commitment_loss.detach().item() * gradient_accumulation_steps
                
                # Accumulate losses (multiply by accumulation steps to get true loss)
                epoch_loss += total_loss_val
                epoch_recon_loss += recon_loss_val
                epoch_commit_loss += commit_loss_val
                batch_losses.append(total_loss_val)
                num_batches += 1
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{total_loss_val:.6f}',
                    'recon': f'{recon_loss_val:.6f}',
                    'commit': f'{commit_loss_val:.6f}'
                })
                
                # Log detailed batch info occasionally
                if batch_idx % 50 == 0:
                    logger.debug(
                        f"Epoch {epoch+1}, Batch {batch_idx}/{len(dataloader)}, "
                        f"Total Loss: {total_loss_val:.6f}, "
                        f"Recon Loss: {recon_loss_val:.6f}, "
                        f"Commit Loss: {commit_loss_val:.6f}"
                    )
                
                # Log batch metrics to wandb (every 10 batches to avoid too much logging)
                if batch_idx % 10 == 0:
                    wandb.log({
                        'batch_loss': total_loss_val,
                        'batch_recon_loss': recon_loss_val,
                        'batch_commit_loss': commit_loss_val,
                        'epoch': epoch + 1,
                        'batch': batch_idx,
                        'global_step': epoch * len(dataloader) + batch_idx
                    })
                
                # Memory cleanup: delete intermediate tensors
                # Note: tokens are not part of the loss computation graph, so we can delete them directly
                del reconstructed, tokens, commitment_loss, total_loss, recon_loss, x
                
                # Periodic cache clearing (every 10 batches)
                if batch_idx % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
            except Exception as e:
                logger.error(f"Error in batch {batch_idx}: {str(e)}")
                # Clean up on error
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise
        
        # Handle remaining gradients if batch count is not divisible by accumulation steps
        if len(dataloader) % gradient_accumulation_steps != 0:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
        
        # Compute statistics before cleanup
        avg_loss = epoch_loss / num_batches
        avg_recon_loss = epoch_recon_loss / num_batches
        avg_commit_loss = epoch_commit_loss / num_batches
        min_batch_loss = min(batch_losses) if batch_losses else 0.0
        max_batch_loss = max(batch_losses) if batch_losses else 0.0
        
        # Memory cleanup after epoch: clear CUDA cache and run garbage collection
        # Clear batch_losses list to free memory
        batch_losses.clear()
        
        # Synchronize CUDA operations before clearing cache
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        
        # Run garbage collection
        gc.collect()
        
        # Force another cache clear after GC
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        train_losses.append(avg_loss)
        recon_losses.append(avg_recon_loss)
        commit_losses.append(avg_commit_loss)
        
        # Log memory usage if CUDA is available
        allocated = None
        reserved = None
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1024**3  # GB
            reserved = torch.cuda.memory_reserved(0) / 1024**3  # GB
            logger.info(f"GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
        
        logger.info(f"Epoch {epoch+1}/{num_epochs} completed")
        logger.info(f"  - Average Total Loss: {avg_loss:.6f}")
        logger.info(f"  - Average Recon Loss: {avg_recon_loss:.6f}")
        logger.info(f"  - Average Commit Loss: {avg_commit_loss:.6f}")
        logger.info(f"  - Min Batch Loss: {min_batch_loss:.6f}")
        logger.info(f"  - Max Batch Loss: {max_batch_loss:.6f}")
        
        # Log epoch metrics to wandb
        log_dict = {
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'recon_loss': avg_recon_loss,
            'commit_loss': avg_commit_loss,
            'min_batch_loss': min_batch_loss,
            'max_batch_loss': max_batch_loss,
            'best_loss': best_loss,
        }
        if torch.cuda.is_available() and allocated is not None:
            log_dict['gpu_memory_allocated_gb'] = allocated
            log_dict['gpu_memory_reserved_gb'] = reserved
        wandb.log(log_dict)
        
        # Save checkpoint
        if (epoch + 1) % save_interval == 0 or avg_loss < best_loss:
            is_best = avg_loss < best_loss
            if is_best:
                best_loss = avg_loss
                logger.info(f"  → New best loss: {best_loss:.6f}")
            
            checkpoint_path = output_dir / f"rvq_vae_epoch_{epoch+1}.pth"
            try:
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_loss,
                    'recon_loss': avg_recon_loss,
                    'commit_loss': avg_commit_loss,
                    'best_loss': best_loss,
                    'config': {
                        'input_dim': D_POSE,
                        'output_dim': D_POSE,
                        'latent_dim': latent_dim,
                        'downsampling_ratio': downsampling_ratio,
                        'num_layers': num_layers,
                        'hidden_dim': hidden_dim,
                        'num_quantizers': num_quantizers,
                        'num_embeddings': num_embeddings,
                        'commitment_cost': commitment_cost,
                        'decay': decay,
                        'quantization_dropout': quantization_dropout,
                        'beta': beta,
                        'gradient_accumulation_steps': gradient_accumulation_steps,
                        'use_mixed_precision': use_mixed_precision,
                        'mixed_precision_dtype': mixed_precision_dtype,
                    }
                }, checkpoint_path)
                logger.info(f"  → Checkpoint saved: {checkpoint_path}")
                
                # Save best model separately
                if is_best:
                    best_model_path = output_dir / "rvq_vae_best.pth"
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': avg_loss,
                        'recon_loss': avg_recon_loss,
                        'commit_loss': avg_commit_loss,
                        'best_loss': best_loss,
                        'config': {
                            'input_dim': D_POSE,
                            'output_dim': D_POSE,
                            'latent_dim': latent_dim,
                            'downsampling_ratio': downsampling_ratio,
                            'num_layers': num_layers,
                            'hidden_dim': hidden_dim,
                            'num_quantizers': num_quantizers,
                            'num_embeddings': num_embeddings,
                            'commitment_cost': commitment_cost,
                            'decay': decay,
                        'quantization_dropout': quantization_dropout,
                        'beta': beta,
                        'gradient_accumulation_steps': gradient_accumulation_steps,
                        'use_mixed_precision': use_mixed_precision,
                        'mixed_precision_dtype': mixed_precision_dtype,
                    }
                }, best_model_path)
                logger.info(f"  → Best model saved: {best_model_path}")
                    
            except Exception as e:
                logger.error(f"Failed to save checkpoint: {str(e)}")
    
    # Save final model
    logger.info("=" * 60)
    logger.info("Training completed!")
    logger.info("=" * 60)
    
    final_model_path = output_dir / "rvq_vae_final.pth"
    try:
        torch.save({
            'epoch': num_epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'recon_loss': avg_recon_loss,
            'commit_loss': avg_commit_loss,
            'best_loss': best_loss,
            'config': {
                'input_dim': D_POSE,
                'output_dim': D_POSE,
                'latent_dim': latent_dim,
                'downsampling_ratio': downsampling_ratio,
                'num_layers': num_layers,
                'hidden_dim': hidden_dim,
                'num_quantizers': num_quantizers,
                'num_embeddings': num_embeddings,
                'commitment_cost': commitment_cost,
                'decay': decay,
                'quantization_dropout': quantization_dropout,
                'beta': beta,
                'gradient_accumulation_steps': gradient_accumulation_steps,
                'use_mixed_precision': use_mixed_precision,
                'mixed_precision_dtype': mixed_precision_dtype,
            }
        }, final_model_path)
        logger.info(f"Final model saved: {final_model_path}")
    except Exception as e:
        logger.error(f"Failed to save final model: {str(e)}")
    
    # Save training history
    training_history = {
        'train_losses': train_losses,
        'recon_losses': recon_losses,
        'commit_losses': commit_losses,
        'best_loss': best_loss,
        'num_epochs': num_epochs,
        'config': {
            'input_dim': D_POSE,
            'output_dim': D_POSE,
            'latent_dim': latent_dim,
            'downsampling_ratio': downsampling_ratio,
            'num_layers': num_layers,
            'hidden_dim': hidden_dim,
            'num_quantizers': num_quantizers,
            'num_embeddings': num_embeddings,
            'commitment_cost': commitment_cost,
            'decay': decay,
            'quantization_dropout': quantization_dropout,
            'beta': beta,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'effective_batch_size': effective_batch_size,
            'use_mixed_precision': use_mixed_precision,
            'mixed_precision_dtype': mixed_precision_dtype,
        }
    }
    
    history_path = output_dir / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    logger.info(f"Training history saved: {history_path}")
    
    # Log final summary to wandb
    # Compute improvement percentage
    if len(train_losses) > 0 and train_losses[0] > 0:
        improvement_pct = ((train_losses[0] - train_losses[-1]) / train_losses[0] * 100)
        final_loss = train_losses[-1]
        final_recon_loss = recon_losses[-1] if len(recon_losses) > 0 else avg_recon_loss
        final_commit_loss = commit_losses[-1] if len(commit_losses) > 0 else avg_commit_loss
    else:
        improvement_pct = 0.0
        final_loss = avg_loss
        final_recon_loss = avg_recon_loss
        final_commit_loss = avg_commit_loss
        if len(train_losses) == 0:
            logger.warning("No training epochs completed, cannot compute final summary")
    
    wandb.summary.update({
        'final_loss': final_loss,
        'final_recon_loss': final_recon_loss,
        'final_commit_loss': final_commit_loss,
        'best_loss': best_loss,
        'improvement_percent': improvement_pct,
        'total_epochs': num_epochs,
    })
    wandb.finish()
    
    logger.info("=" * 60)
    logger.info("Training script completed successfully!")
    logger.info(f"Best loss: {best_loss:.6f}")
    logger.info(f"Final loss: {final_loss:.6f}")
    logger.info(f"Improvement: {improvement_pct:.2f}%")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train RVQ-VAE model for motion quantization"
    )
    parser.add_argument(
        "--batch_summary",
        type=str,
        default="data/batch_summary.npz",
        help="Path to batch_summary.npz file OR directory containing .npy files (from motion_process.py)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models",
        help="Directory to save models and checkpoints"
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
        help="Number of encoder/decoder layers (default: 4)"
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=512,
        help="Hidden dimension (default: 512)"
    )
    parser.add_argument(
        "--num_quantizers",
        type=int,
        default=6,
        help="Number of quantization layers V+1 (default: 6)"
    )
    parser.add_argument(
        "--num_embeddings",
        type=int,
        default=512,
        help="Codebook size (default: 512)"
    )
    parser.add_argument(
        "--commitment_cost",
        type=float,
        default=1.0,
        help="Commitment loss weight (default: 1.0)"
    )
    parser.add_argument(
        "--decay",
        type=float,
        default=0.99,
        help="EMA decay rate (default: 0.99)"
    )
    parser.add_argument(
        "--quantization_dropout",
        type=float,
        default=0.2,
        help="Quantization dropout probability (default: 0.2)"
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Beta weight for commitment loss in total loss (default: 1.0)"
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
        "--save_interval",
        type=int,
        default=10,
        help="Save checkpoint every N epochs (default: 10)"
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=None,
        help="Maximum sequence length (default: None, no limit)"
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint to resume from (default: None)"
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps (default: 1). "
             "Effective batch size = batch_size × gradient_accumulation_steps"
    )
    parser.add_argument(
        "--use_mixed_precision",
        action="store_true",
        default=True,
        help="Enable mixed precision training (FP16/BF16) to reduce memory usage (default: True)"
    )
    parser.add_argument(
        "--no_mixed_precision",
        dest="use_mixed_precision",
        action="store_false",
        help="Disable mixed precision training"
    )
    parser.add_argument(
        "--mixed_precision_dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16"],
        help="Mixed precision dtype: float16 or bfloat16 (default: float16). "
             "bfloat16 is recommended for newer GPUs (A100, H100)"
    )
    
    args = parser.parse_args()
    
    # Convert log level string to logging constant
    log_level = getattr(logging, args.log_level)
    
    train_rvq_vae(
        batch_summary_path=args.batch_summary,
        output_dir=args.output_dir,
        latent_dim=args.latent_dim,
        downsampling_ratio=args.downsampling_ratio,
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        num_quantizers=args.num_quantizers,
        num_embeddings=args.num_embeddings,
        commitment_cost=args.commitment_cost,
        decay=args.decay,
        quantization_dropout=args.quantization_dropout,
        beta=args.beta,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_interval=args.save_interval,
        max_seq_length=args.max_seq_length,
        log_level=log_level,
        resume_from=args.resume_from,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        use_mixed_precision=args.use_mixed_precision,
        mixed_precision_dtype=args.mixed_precision_dtype
    )

