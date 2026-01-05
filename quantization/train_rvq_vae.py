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


def length_to_mask(length, max_len, device=None):
    """
    Create a mask from sequence lengths.
    
    Args:
        length: (B,) tensor of sequence lengths
        max_len: maximum sequence length
        device: device for the mask
    
    Returns:
        mask: (B, max_len) boolean tensor (True = valid, False = padding)
    """
    if device is None:
        device = length.device
    
    if isinstance(length, list):
        length = torch.tensor(length)
    
    length = length.to(device)
    mask = torch.arange(max_len, device=device).expand(
        len(length), max_len
    ) < length.unsqueeze(1)
    return mask


def update_lr_warm_up(optimizer, iteration, warm_up_iter, base_lr):
    """
    Linear warm-up for learning rate.
    
    Args:
        optimizer: optimizer to update
        iteration: current iteration
        warm_up_iter: number of warm-up iterations
        base_lr: base learning rate
    
    Returns:
        current_lr: current learning rate
    """
    if iteration < warm_up_iter:
        current_lr = base_lr * (iteration + 1) / (warm_up_iter + 1)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
        return current_lr
    return base_lr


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
    max_seq_length=None,
    log_level=logging.INFO,
    resume_from=None,
    gradient_accumulation_steps=1,
    use_mixed_precision=True,
    mixed_precision_dtype='float16',
    # New parameters for SnapMoGen-style training
    lambda_global=1.5,
    lambda_commit=0.02,
    lambda_vel=2.0,
    use_smooth_l1=True,
    use_sequence_masking=True,
    warm_up_iter=2000,
    lr_scheduler='multistep',
    lr_milestones=[300, 700],
    lr_gamma=0.3,
    gradient_clip_norm=0.5,
    use_ema=False,
    ema_decay=0.9999,
    eval_interval=10,
    weight_decay=0.0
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
                    
                    if np.isnan(sequence).any() or np.isinf(sequence).any():
                        logger.warning(f"Skipping {npy_file.name}: contains NaN or Inf values")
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
            
            # Pre-allocate array and fill it to save memory (avoids np.concatenate doubling memory)
            total_frames = sum(sequence_lengths)
            logger.info(f"Pre-allocating array for {total_frames} frames...")
            all_features = np.empty((total_frames, first_dim), dtype=np.float32)
            
            curr_pos = 0
            for seq in tqdm(all_features_list, desc="Filling feature array"):
                l = seq.shape[0]
                all_features[curr_pos:curr_pos+l] = seq.astype(np.float32)
                curr_pos += l
            
            # Clear intermediate list and trigger GC
            del all_features_list
            gc.collect()
            
            sequence_lengths = np.array(sequence_lengths, dtype=np.int64)
            sequence_starts = np.array(sequence_starts, dtype=np.int64)
            
            logger.info(f"Loaded {len(sequence_lengths)} sequences into {all_features.shape[0]} total frames")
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
                
                # Pre-allocate array and fill it to save memory
                total_frames = sum(len(d) for d in d_poses)
                logger.info(f"Pre-allocating array for {total_frames} frames...")
                all_features = np.empty((total_frames, first_dim), dtype=np.float32)
                
                sequence_lengths = []
                sequence_starts = []
                current_start = 0
                
                for i, d_pose in enumerate(tqdm(d_poses, desc="Processing d_pose")):
                    num_frames = d_pose.shape[0]
                    all_features[current_start:current_start+num_frames] = d_pose.astype(np.float32)
                    sequence_lengths.append(num_frames)
                    sequence_starts.append(current_start)
                    current_start += num_frames
                
                # Clear d_poses and trigger GC
                del d_poses
                gc.collect()
                
                sequence_lengths = np.array(sequence_lengths, dtype=np.int64)
                sequence_starts = np.array(sequence_starts, dtype=np.int64)
                
                logger.info(f"Processed {num_sequences} sequences into {all_features.shape[0]} total frames")
            else:
                raise ValueError("Unknown data format. Expected 'all_normalized_features' or 'd_pose' key.")
        else:
            raise ValueError(f"Unknown input format. Expected directory or .npz file, got: {batch_summary_path}")
        
        # Normalize features (zero mean, unit variance per feature dimension)
        # Only normalize if not already normalized (old format with 'all_normalized_features' is already normalized)
        if not already_normalized:
            logger.info("Normalizing features...")
            # Compute mean and std on original data (before any modifications)
            feature_mean = np.mean(all_features, axis=0, keepdims=True)  # (1, feature_dim)
            feature_std = np.std(all_features, axis=0, keepdims=True)  # (1, feature_dim)
            feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)  # Avoid division by zero
            
            logger.info(f"  Feature mean range: [{feature_mean.min():.4f}, {feature_mean.max():.4f}]")
            logger.info(f"  Feature std range (after fix): [{feature_std.min():.4f}, {feature_std.max():.4f}]")
            
            # Apply normalization in-place to save memory (mathematically identical to original)
            all_features -= feature_mean
            all_features /= feature_std
            
            logger.info("Features normalized (zero mean, unit variance)")
        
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
    
    # Loss and optimizer (AdamW with SnapMoGen-style config)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.99),
        weight_decay=weight_decay
    )
    logger.info(f"Optimizer: AdamW with learning_rate={learning_rate}, betas=(0.9, 0.99), weight_decay={weight_decay}")
    logger.info(f"Loss function: Multi-component (recon + global*{lambda_global} + commit*{lambda_commit} + vel*{lambda_vel})")
    logger.info(f"  - Using {'SmoothL1' if use_smooth_l1 else 'L1'} loss")
    logger.info(f"  - Sequence masking: {'Enabled' if use_sequence_masking else 'Disabled'}")
    
    # Learning rate scheduler
    if lr_scheduler == 'multistep':
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=lr_milestones,
            gamma=lr_gamma
        )
        logger.info(f"LR Scheduler: MultiStepLR with milestones={lr_milestones}, gamma={lr_gamma}")
    elif lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=1e-6
        )
        logger.info(f"LR Scheduler: CosineAnnealingLR with T_max={num_epochs}")
    else:
        scheduler = None
        logger.info("LR Scheduler: None (constant learning rate)")
    
    # EMA (Exponential Moving Average) model
    ema_model = None
    if use_ema:
        from copy import deepcopy
        ema_model = deepcopy(model).to(device)
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad = False
        logger.info(f"EMA enabled with decay={ema_decay}")
    
    def update_ema(ema_model, model, decay=0.9999):
        """Update EMA model parameters."""
        with torch.no_grad():
            for ema_param, param in zip(ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)
    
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
        
        scaler = torch.amp.GradScaler('cuda', enabled=(dtype == torch.float16))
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
    global_iter = 0
    if resume_from is not None:
        logger.info(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler is not None and 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        if use_ema and ema_model is not None and 'ema_model' in checkpoint:
            ema_model.load_state_dict(checkpoint['ema_model'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint.get('best_loss', float('inf'))
        global_iter = checkpoint.get('global_iter', start_epoch * len(dataloader))
        logger.info(f"Resumed from epoch {start_epoch}, iteration {global_iter}, best loss: {best_loss:.6f}")
    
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
            'lambda_global': lambda_global,
            'lambda_commit': lambda_commit,
            'lambda_vel': lambda_vel,
            'use_smooth_l1': use_smooth_l1,
            'use_sequence_masking': use_sequence_masking,
            'warm_up_iter': warm_up_iter,
            'lr_scheduler': lr_scheduler,
            'lr_milestones': lr_milestones,
            'lr_gamma': lr_gamma,
            'gradient_clip_norm': gradient_clip_norm,
            'use_ema': use_ema,
            'ema_decay': ema_decay,
            'eval_interval': eval_interval,
            'weight_decay': weight_decay,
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
    global_losses = []
    vel_losses = []
    commit_losses = []
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        
        epoch_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_global_loss = 0.0
        epoch_vel_loss = 0.0
        epoch_commit_loss = 0.0
        num_batches = 0
        batch_losses = []
        
        logger.info(f"Epoch {epoch+1}/{num_epochs} started")
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        optimizer.zero_grad()  # Zero gradients at the start of epoch
        
        for batch_idx, (batch_features, batch_lengths) in enumerate(pbar):
            global_iter += 1
            
            # batch_features: (B, N, D_POSE)
            B, N, D = batch_features.shape
            
            # Move to device
            batch_features = batch_features.to(device, non_blocking=True)
            batch_lengths = batch_lengths.to(device)
            
            # Create mask for sequence masking (if enabled)
            mask = None
            if use_sequence_masking:
                # Adjust lengths for downsampling
                adjusted_lengths = (batch_lengths // downsampling_ratio) * downsampling_ratio
                mask = length_to_mask(adjusted_lengths, N, device=device)  # (B, N)
            
            # Transpose for conv1d: (B, D_POSE, N)
            x = batch_features.transpose(1, 2)  # (B, D_POSE, N)
            
            # Delete original batch_features to free memory
            del batch_features
            
            try:
                # Learning rate warm-up
                if global_iter < warm_up_iter:
                    current_lr = update_lr_warm_up(optimizer, global_iter, warm_up_iter, learning_rate)
                else:
                    current_lr = optimizer.param_groups[0]['lr']
                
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
                        
                        # Compute multi-component RVQ loss with masking
                        total_loss, loss_dict = compute_rvq_loss(
                            reconstructed, x, commitment_loss,
                            lambda_global=lambda_global,
                            lambda_commit=lambda_commit,
                            lambda_vel=lambda_vel,
                            mask=mask,
                            use_smooth_l1=use_smooth_l1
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
                    
                    # Compute multi-component RVQ loss with masking
                    total_loss, loss_dict = compute_rvq_loss(
                        reconstructed, x, commitment_loss,
                        lambda_global=lambda_global,
                        lambda_commit=lambda_commit,
                        lambda_vel=lambda_vel,
                        mask=mask,
                        use_smooth_l1=use_smooth_l1
                    )
                    
                    # Scale loss for gradient accumulation
                    total_loss = total_loss / gradient_accumulation_steps
                
                # Backward pass with mixed precision
                if use_amp:
                    scaler.scale(total_loss).backward()
                else:
                    total_loss.backward()
                
                # Gradient clipping (before optimizer step)
                if gradient_clip_norm > 0:
                    if use_amp:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
                
                # Update weights every gradient_accumulation_steps
                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad()
                    
                    # Update EMA model
                    if use_ema and ema_model is not None:
                        update_ema(ema_model, model, decay=ema_decay)
                
                # Detach tensors and get values before deleting to break computation graph
                total_loss_val = total_loss.detach().item() * gradient_accumulation_steps
                recon_loss_val = loss_dict['loss_rec'] * gradient_accumulation_steps
                global_loss_val = loss_dict['loss_global'] * gradient_accumulation_steps
                vel_loss_val = loss_dict['loss_vel'] * gradient_accumulation_steps
                commit_loss_val = loss_dict['loss_commit'] * gradient_accumulation_steps
                
                # Accumulate losses (multiply by accumulation steps to get true loss)
                epoch_loss += total_loss_val
                epoch_recon_loss += recon_loss_val
                epoch_global_loss += global_loss_val
                epoch_vel_loss += vel_loss_val
                epoch_commit_loss += commit_loss_val
                batch_losses.append(total_loss_val)
                num_batches += 1
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{total_loss_val:.6f}',
                    'recon': f'{recon_loss_val:.6f}',
                    'global': f'{global_loss_val:.6f}',
                    'vel': f'{vel_loss_val:.6f}',
                    'commit': f'{commit_loss_val:.6f}',
                    'lr': f'{current_lr:.2e}'
                })
                
                # Log detailed batch info occasionally
                if batch_idx % 50 == 0:
                    logger.debug(
                        f"Epoch {epoch+1}, Batch {batch_idx}/{len(dataloader)}, "
                        f"Total Loss: {total_loss_val:.6f}, "
                        f"Recon: {recon_loss_val:.6f}, Global: {global_loss_val:.6f}, "
                        f"Vel: {vel_loss_val:.6f}, Commit: {commit_loss_val:.6f}, "
                        f"LR: {current_lr:.2e}"
                    )
                
                # Log batch metrics to wandb (every 10 batches to avoid too much logging)
                if batch_idx % 10 == 0:
                    wandb.log({
                        'batch_loss': total_loss_val,
                        'batch_recon_loss': recon_loss_val,
                        'batch_global_loss': global_loss_val,
                        'batch_vel_loss': vel_loss_val,
                        'batch_commit_loss': commit_loss_val,
                        # Aliases to harmonize with previous naming
                        'batch_rec': recon_loss_val,
                        'batch_vel': vel_loss_val,
                        'learning_rate': current_lr,
                        'lr': current_lr,
                        'epoch': epoch + 1,
                        'batch': batch_idx,
                        'global_step': global_iter
                    })
                
                # Memory cleanup: delete intermediate tensors
                # Note: tokens are not part of the loss computation graph, so we can delete them directly
                del reconstructed, tokens, commitment_loss, total_loss, loss_dict, x
                if mask is not None:
                    del mask
                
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
        
        # Update learning rate scheduler (after warm-up)
        if scheduler is not None and global_iter >= warm_up_iter:
            scheduler.step()
        
        # Compute statistics before cleanup
        avg_loss = epoch_loss / num_batches
        avg_recon_loss = epoch_recon_loss / num_batches
        avg_global_loss = epoch_global_loss / num_batches
        avg_vel_loss = epoch_vel_loss / num_batches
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
        global_losses.append(avg_global_loss)
        vel_losses.append(avg_vel_loss)
        commit_losses.append(avg_commit_loss)
        
        # Log memory usage if CUDA is available
        allocated = None
        reserved = None
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1024**3  # GB
            reserved = torch.cuda.memory_reserved(0) / 1024**3  # GB
            logger.info(f"GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
        
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Epoch {epoch+1}/{num_epochs} completed")
        logger.info(f"  - Average Total Loss: {avg_loss:.6f}")
        logger.info(f"  - Average Recon Loss: {avg_recon_loss:.6f}")
        logger.info(f"  - Average Global Loss: {avg_global_loss:.6f}")
        logger.info(f"  - Average Vel Loss: {avg_vel_loss:.6f}")
        logger.info(f"  - Average Commit Loss: {avg_commit_loss:.6f}")
        logger.info(f"  - Min Batch Loss: {min_batch_loss:.6f}")
        logger.info(f"  - Max Batch Loss: {max_batch_loss:.6f}")
        logger.info(f"  - Learning Rate: {current_lr:.2e}")
        
        # Log epoch metrics to wandb
        log_dict = {
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'epoch_loss': avg_loss,  # alias for compatibility
            'recon_loss': avg_recon_loss,
            'global_loss': avg_global_loss,
            'vel_loss': avg_vel_loss,
            'commit_loss': avg_commit_loss,
            'min_batch_loss': min_batch_loss,
            'max_batch_loss': max_batch_loss,
            'best_loss': best_loss,
            'learning_rate': current_lr,
            'lr': current_lr,  # alias for compatibility
        }
        if torch.cuda.is_available() and allocated is not None:
            log_dict['gpu_memory_allocated_gb'] = allocated
            log_dict['gpu_memory_reserved_gb'] = reserved
        wandb.log(log_dict)
        
        # Evaluation (if enabled and at evaluation interval)
        eval_model = ema_model if (use_ema and ema_model is not None) else model
        if eval_interval > 0 and (epoch + 1) % eval_interval == 0:
            logger.info("Running evaluation...")
            eval_model.eval()
            eval_loss = 0.0
            eval_recon_loss = 0.0
            eval_batches = 0
            
            with torch.no_grad():
                for eval_batch_idx, (eval_features, eval_lengths) in enumerate(dataloader):
                    eval_features = eval_features.to(device, non_blocking=True)
                    eval_lengths = eval_lengths.to(device)
                    
                    # Create mask
                    eval_mask = None
                    if use_sequence_masking:
                        adjusted_lengths = (eval_lengths // downsampling_ratio) * downsampling_ratio
                        eval_mask = length_to_mask(adjusted_lengths, eval_features.shape[1], device=device)
                    
                    eval_x = eval_features.transpose(1, 2)
                    
                    # Forward pass
                    eval_reconstructed, _, eval_commitment_loss = eval_model(eval_x, return_tokens=True)
                    
                    # Compute loss
                    eval_total_loss, eval_loss_dict = compute_rvq_loss(
                        eval_reconstructed, eval_x, eval_commitment_loss,
                        lambda_global=lambda_global,
                        lambda_commit=lambda_commit,
                        lambda_vel=lambda_vel,
                        mask=eval_mask,
                        use_smooth_l1=use_smooth_l1
                    )
                    
                    eval_loss += eval_total_loss.item()
                    eval_recon_loss += eval_loss_dict['loss_rec']
                    eval_batches += 1
                    
                    # Only evaluate on first few batches to save time
                    if eval_batches >= 10:
                        break
            
            avg_eval_loss = eval_loss / eval_batches
            avg_eval_recon_loss = eval_recon_loss / eval_batches
            
            logger.info(f"  - Evaluation Loss: {avg_eval_loss:.6f}")
            logger.info(f"  - Evaluation Recon Loss: {avg_eval_recon_loss:.6f}")
            
            wandb.log({
                'eval_loss': avg_eval_loss,
                'eval_recon_loss': avg_eval_recon_loss,
                'epoch': epoch + 1
            })
            
            # Reset model to train mode (EMA model stays in eval mode)
            model.train()
        
        # Save best model only (overwrite if new best)
        if avg_loss < best_loss:
            best_loss = avg_loss
            logger.info(f"  → New best loss: {best_loss:.6f}")
            
            best_model_path = output_dir / "rvq_vae_best.pth"
            try:
                checkpoint_dict = {
                    'epoch': epoch + 1,
                    'global_iter': global_iter,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_loss,
                    'recon_loss': avg_recon_loss,
                    'global_loss': avg_global_loss,
                    'vel_loss': avg_vel_loss,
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
                        'lambda_global': lambda_global,
                        'lambda_commit': lambda_commit,
                        'lambda_vel': lambda_vel,
                        'use_smooth_l1': use_smooth_l1,
                        'use_sequence_masking': use_sequence_masking,
                        'warm_up_iter': warm_up_iter,
                        'lr_scheduler': lr_scheduler,
                        'lr_milestones': lr_milestones,
                        'lr_gamma': lr_gamma,
                        'gradient_clip_norm': gradient_clip_norm,
                        'use_ema': use_ema,
                        'ema_decay': ema_decay,
                        'gradient_accumulation_steps': gradient_accumulation_steps,
                        'use_mixed_precision': use_mixed_precision,
                        'mixed_precision_dtype': mixed_precision_dtype,
                        'weight_decay': weight_decay,
                    }
                }
                
                if scheduler is not None:
                    checkpoint_dict['scheduler'] = scheduler.state_dict()
                
                if use_ema and ema_model is not None:
                    checkpoint_dict['ema_model'] = ema_model.state_dict()
                
                # Overwrite best model file
                torch.save(checkpoint_dict, best_model_path)
                logger.info(f"  → Best model saved (overwritten): {best_model_path}")
                    
            except Exception as e:
                logger.error(f"Failed to save best model: {str(e)}")
    
    # Save final model
    logger.info("=" * 60)
    logger.info("Training completed!")
    logger.info("=" * 60)
    
    final_model_path = output_dir / "rvq_vae_final.pth"
    try:
        final_checkpoint_dict = {
            'epoch': num_epochs,
            'global_iter': global_iter,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'recon_loss': avg_recon_loss,
            'global_loss': avg_global_loss,
            'vel_loss': avg_vel_loss,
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
                'lambda_global': lambda_global,
                'lambda_commit': lambda_commit,
                'lambda_vel': lambda_vel,
                'use_smooth_l1': use_smooth_l1,
                'use_sequence_masking': use_sequence_masking,
                'warm_up_iter': warm_up_iter,
                'lr_scheduler': lr_scheduler,
                'lr_milestones': lr_milestones,
                'lr_gamma': lr_gamma,
                'gradient_clip_norm': gradient_clip_norm,
                'use_ema': use_ema,
                'ema_decay': ema_decay,
                'gradient_accumulation_steps': gradient_accumulation_steps,
                'use_mixed_precision': use_mixed_precision,
                'mixed_precision_dtype': mixed_precision_dtype,
                'weight_decay': weight_decay,
            }
        }
        
        if scheduler is not None:
            final_checkpoint_dict['scheduler'] = scheduler.state_dict()
        
        if use_ema and ema_model is not None:
            final_checkpoint_dict['ema_model'] = ema_model.state_dict()
        
        torch.save(final_checkpoint_dict, final_model_path)
        logger.info(f"Final model saved: {final_model_path}")
    except Exception as e:
        logger.error(f"Failed to save final model: {str(e)}")
    
    # Save training history
    training_history = {
        'train_losses': train_losses,
        'recon_losses': recon_losses,
        'global_losses': global_losses,
        'vel_losses': vel_losses,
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
            'lambda_global': lambda_global,
            'lambda_commit': lambda_commit,
            'lambda_vel': lambda_vel,
            'use_smooth_l1': use_smooth_l1,
            'use_sequence_masking': use_sequence_masking,
            'warm_up_iter': warm_up_iter,
            'lr_scheduler': lr_scheduler,
            'lr_milestones': lr_milestones,
            'lr_gamma': lr_gamma,
            'gradient_clip_norm': gradient_clip_norm,
            'use_ema': use_ema,
            'ema_decay': ema_decay,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'effective_batch_size': effective_batch_size,
            'use_mixed_precision': use_mixed_precision,
            'mixed_precision_dtype': mixed_precision_dtype,
            'weight_decay': weight_decay,
        }
    }
    
    history_path = output_dir / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    logger.info(f"Training history saved: {history_path}")
    
    # Log final summary to wandb
    improvement_pct = ((train_losses[0] - train_losses[-1]) / train_losses[0] * 100) if train_losses[0] > 0 else 0
    wandb.summary.update({
        'final_loss': train_losses[-1],
        'final_recon_loss': recon_losses[-1],
        'final_global_loss': global_losses[-1],
        'final_vel_loss': vel_losses[-1],
        'final_commit_loss': commit_losses[-1],
        'best_loss': best_loss,
        'improvement_percent': improvement_pct,
        'total_epochs': num_epochs,
    })
    wandb.finish()
    
    logger.info("=" * 60)
    logger.info("Training script completed successfully!")
    logger.info(f"Best loss: {best_loss:.6f}")
    logger.info(f"Final loss: {train_losses[-1]:.6f}")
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
    
    # SnapMoGen-style training parameters
    parser.add_argument(
        "--lambda_global",
        type=float,
        default=1.5,
        help="Weight for global/root loss (default: 1.5, SnapMoGen style)"
    )
    parser.add_argument(
        "--lambda_commit",
        type=float,
        default=0.02,
        help="Weight for commitment loss (default: 0.02, SnapMoGen style)"
    )
    parser.add_argument(
        "--lambda_vel",
        type=float,
        default=2.0,
        help="Weight for velocity loss (default: 2.0, SnapMoGen style)"
    )
    parser.add_argument(
        "--use_smooth_l1",
        action="store_true",
        default=True,
        help="Use SmoothL1Loss instead of L1Loss (default: True)"
    )
    parser.add_argument(
        "--no_smooth_l1",
        dest="use_smooth_l1",
        action="store_false",
        help="Disable SmoothL1Loss, use L1Loss"
    )
    parser.add_argument(
        "--use_sequence_masking",
        action="store_true",
        default=True,
        help="Use sequence masking for variable-length sequences (default: True)"
    )
    parser.add_argument(
        "--no_sequence_masking",
        dest="use_sequence_masking",
        action="store_false",
        help="Disable sequence masking"
    )
    parser.add_argument(
        "--warm_up_iter",
        type=int,
        default=2000,
        help="Number of warm-up iterations for learning rate (default: 2000)"
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="multistep",
        choices=["multistep", "cosine", "none"],
        help="Learning rate scheduler: multistep, cosine, or none (default: multistep)"
    )
    parser.add_argument(
        "--lr_milestones",
        type=int,
        nargs="+",
        default=[300, 700],
        help="Milestones for MultiStepLR scheduler (default: [300, 700])"
    )
    parser.add_argument(
        "--lr_gamma",
        type=float,
        default=0.3,
        help="Gamma for MultiStepLR scheduler (default: 0.3)"
    )
    parser.add_argument(
        "--gradient_clip_norm",
        type=float,
        default=0.5,
        help="Gradient clipping max norm (default: 0.5, set to 0 to disable)"
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        default=False,
        help="Enable Exponential Moving Average (EMA) for model weights (default: False)"
    )
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.9999,
        help="EMA decay rate (default: 0.9999)"
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=10,
        help="Evaluate every N epochs (default: 10, set to 0 to disable)"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for AdamW optimizer (default: 0.0, SnapMoGen style)"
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
        max_seq_length=args.max_seq_length,
        log_level=log_level,
        resume_from=args.resume_from,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        use_mixed_precision=args.use_mixed_precision,
        mixed_precision_dtype=args.mixed_precision_dtype,
        # SnapMoGen-style parameters
        lambda_global=args.lambda_global,
        lambda_commit=args.lambda_commit,
        lambda_vel=args.lambda_vel,
        use_smooth_l1=args.use_smooth_l1,
        use_sequence_masking=args.use_sequence_masking,
        warm_up_iter=args.warm_up_iter,
        lr_scheduler=args.lr_scheduler,
        lr_milestones=args.lr_milestones,
        lr_gamma=args.lr_gamma,
        gradient_clip_norm=args.gradient_clip_norm,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        eval_interval=args.eval_interval,
        weight_decay=args.weight_decay
    )

