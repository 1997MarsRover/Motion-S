#!/usr/bin/env python3
"""
Training script for the Masked Transformer (MoMask-style).

This script:
1. Loads a pre-trained RVQ-VAE
2. Tokenizes all motion data using the RVQ-VAE
3. Trains the MaskTransformer to predict masked tokens conditioned on text

Usage:
    python -m transformer.train_transformer \
        --vq_path models/rvq_vae_best.pth \
        --motion_dir data/motion-s_feats \
        --metadata_dir dataset \
        --batch_size 32 \
        --epochs 500
"""

import os
import sys
import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from typing import Optional
import gc
import wandb
from functools import partial

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from quantization.encoder_rvq_vae import RVQVAE, encode_motion_to_tokens
from transformer.mask_transformer import MaskTransformer, lengths_to_mask
from transformer.residual_transformer import ResidualTransformer
from transformer.dataset import parse_metadata
from transformer.eval_wrapper import EvaluationWrapper
 


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TokenizedMotionDataset(Dataset):
    """
    Dataset of pre-tokenized motion sequences with text captions.
    Returns all RVQ layers (base + residual layers).
    
    Text source options:
        - 'sentence': Natural English sentence only
        - 'gloss': Sign language gloss only (better motion alignment)
        - 'both': Concatenated "Sentence: {sentence} Signs: {gloss}" (recommended)
        - 'random': Randomly sample sentence or gloss each time (data augmentation)
    """
    
    # Format template for combined text (matches SignMotionDataset)
    COMBINED_FORMAT = "Sentence: {sentence} Signs: {gloss}"
    
    def __init__(
        self,
        token_data: dict,
        text_source: str = 'both',
        max_token_len: int = 80,
        min_token_len: int = 6,
        return_all_layers: bool = True
    ):
        """
        Args:
            token_data: Dictionary mapping sentence_id -> {
                'tokens': np.array (num_quantizers, n),
                'sentence': str,
                'gloss': str
            }
            text_source: 'sentence', 'gloss', 'both', or 'random'
            max_token_len: Maximum token sequence length
            min_token_len: Minimum token sequence length
            return_all_layers: If True, return all layers; else only base layer
        """
        if text_source not in ('sentence', 'gloss', 'both', 'random'):
            raise ValueError(f"text_source must be 'sentence', 'gloss', 'both', or 'random', got '{text_source}'")
        
        self.text_source = text_source
        self.max_token_len = max_token_len
        self.return_all_layers = return_all_layers
        
        # Filter by length
        self.data = []
        for sid, item in token_data.items():
            tokens = item['tokens']
            # Handle both formats: (num_quantizers, n) or (n,)
            if len(tokens.shape) > 1:
                token_len = tokens.shape[1]
                num_quantizers = tokens.shape[0]
            else:
                token_len = len(tokens)
                num_quantizers = 1
                tokens = tokens[np.newaxis, :]  # Add quantizer dimension
            
            if min_token_len <= token_len <= max_token_len:
                self.data.append({
                    'id': sid,
                    'tokens': tokens,  # (num_quantizers, n) - all layers
                    'sentence': item['sentence'],
                    'gloss': item['gloss'],
                    'length': token_len,
                    'num_quantizers': num_quantizers
                })
        
        print(f"TokenizedMotionDataset: {len(self.data)} samples (filtered from {len(token_data)})")
        print(f"  Text source: '{text_source}'")
        if self.return_all_layers and len(self.data) > 0:
            print(f"  Returning all {self.data[0]['num_quantizers']} layers per sample")
        else:
            print(f"  Returning only base layer")
    
    def __len__(self):
        return len(self.data)
    
    def _get_text(self, item: dict) -> str:
        """Get text based on text_source setting."""
        if self.text_source == 'sentence':
            return item['sentence']
        elif self.text_source == 'gloss':
            return item['gloss']
        elif self.text_source == 'both':
            return self.COMBINED_FORMAT.format(
                sentence=item['sentence'],
                gloss=item['gloss']
            )
        elif self.text_source == 'random':
            # Random augmentation: 50% sentence, 50% gloss
            if random.random() < 0.5:
                return item['sentence']
            else:
                return item['gloss']
        else:
            return item['sentence']
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        tokens = item['tokens'].copy()  # (num_quantizers, n)
        text = self._get_text(item)
        length = item['length']
        
        # Pad to max length for each layer
        if tokens.shape[1] < self.max_token_len:
            padding = np.zeros((tokens.shape[0], self.max_token_len - tokens.shape[1]), dtype=tokens.dtype)
            tokens = np.concatenate([tokens, padding], axis=1)
        else:
            tokens = tokens[:, :self.max_token_len]
            length = self.max_token_len
        
        # Convert to torch tensors
        tokens_torch = torch.from_numpy(tokens).long()  # (num_quantizers, max_token_len)
        
        if self.return_all_layers:
            return text, tokens_torch, length
        else:
            # Return only base layer for backward compatibility
            return text, tokens_torch[0], length


def collate_fn(batch, return_all_layers=True):
    """Collate function for DataLoader."""
    texts, tokens, lengths = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)
    
    if return_all_layers and len(tokens[0].shape) > 1:
        # Multi-layer tokens: (num_quantizers, seq_len)
        # Stack to (B, num_quantizers, seq_len)
        tokens = torch.stack(tokens, dim=0)
    else:
        # Single layer tokens: (seq_len,)
        # Stack to (B, seq_len)
        tokens = torch.stack(tokens, dim=0)
    
    return list(texts), tokens, lengths


def tokenize_all_motions(
    vq_model: RVQVAE,
    motion_dir: str,
    metadata_dir: str,
    mean: np.ndarray,
    std: np.ndarray,
    device: str = 'cuda',
    cache_path: str = None
) -> dict:
    """
    Tokenize all motion files using the RVQ-VAE.
    
    Returns:
        Dictionary mapping sentence_id -> {
            'tokens': np.array (num_quantizers, n),
            'sentence': str,
            'gloss': str
        }
    """
    # Check cache first
    if cache_path and os.path.exists(cache_path):
        print(f"Loading tokenized data from cache: {cache_path}")
        return np.load(cache_path, allow_pickle=True).item()
    
    motion_dir = Path(motion_dir)
    metadata_dir = Path(metadata_dir)
    
    vq_model.eval()
    vq_model.to(device)
    
    token_data = {}
    motion_files = list(motion_dir.glob("*.npy"))
    
    print(f"Tokenizing {len(motion_files)} motion files...")
    
    for motion_file in tqdm(motion_files, desc="Tokenizing"):
        sid = motion_file.stem
        metadata_path = metadata_dir / sid / "metadata.txt"
        
        if not metadata_path.exists():
            continue
        
        try:
            # Load motion
            motion = np.load(motion_file).astype(np.float32)
            
            # Normalize
            motion = (motion - mean) / std
            
            # Tokenize
            tokens = encode_motion_to_tokens(motion, vq_model, device)
            tokens = np.stack(tokens, axis=0)  # (num_quantizers, n)
            
            # Load metadata
            metadata = parse_metadata(str(metadata_path))
            
            token_data[sid] = {
                'tokens': tokens,
                'sentence': metadata['sentence'],
                'gloss': metadata['gloss']
            }
        except Exception as e:
            print(f"Warning: Failed to process {sid}: {e}")
            continue
    
    # Save cache
    if cache_path:
        cache_dir = Path(cache_path).parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, token_data)
        print(f"Saved tokenized data to cache: {cache_path}")
    
    return token_data


def train_epoch(
    base_model: MaskTransformer,
    dataloader: DataLoader,
    base_optimizer: torch.optim.Optimizer,
    base_scheduler,
    device: str,
    epoch: int,
    writer: SummaryWriter = None,
    residual_model: Optional[ResidualTransformer] = None,
    residual_optimizer: Optional[torch.optim.Optimizer] = None,
    residual_scheduler = None,
    vq_model: Optional[RVQVAE] = None,
    train_residual: bool = False,
    residual_prob: float = 0.5,
    use_amp: bool = False,
    scaler: Optional[GradScaler] = None,
    gradient_accumulation_steps: int = 1,
    train_residual_only: bool = False,
    full_mask_prob: float = 0.15,
    label_smoothing: float = 0.1
) -> dict:
    """
    Train for one epoch.
    
    Args:
        base_model: MaskTransformer for base layer
        dataloader: Training dataloader
        base_optimizer: Optimizer for base transformer
        base_scheduler: Scheduler for base transformer
        device: Device to run on
        epoch: Current epoch
        writer: TensorBoard writer
        residual_model: ResidualTransformer for residual layers (optional)
        residual_optimizer: Optimizer for residual transformer (optional)
        residual_scheduler: Scheduler for residual transformer (optional)
        vq_model: RVQ-VAE model (needed for residual transformer)
        train_residual: Whether to train residual transformer
        residual_prob: Probability of training residual transformer per batch
        use_amp: Whether to use automatic mixed precision
        scaler: GradScaler for AMP
        gradient_accumulation_steps: Number of steps to accumulate gradients
        train_residual_only: If True, only train residual transformer (skip base)
    """
    if not train_residual_only:
        base_model.train()
    else:
        base_model.eval()  # Keep base model frozen in residual-only mode
    
    if residual_model is not None:
        residual_model.train()
    
    total_loss = 0
    total_acc = 0
    total_res_loss = 0
    total_res_acc = 0
    num_batches = 0
    num_res_batches = 0
    
    # For gradient accumulation
    accumulated_loss = 0.0
    accumulated_res_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, (texts, tokens, lengths) in enumerate(pbar):
        tokens = tokens.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        
        # Handle multi-layer tokens: (B, num_quantizers, seq_len) or (B, seq_len)
        if len(tokens.shape) == 3:
            # Multi-layer: extract base layer
            base_tokens = tokens[:, 0, :]  # (B, seq_len)
            all_layer_tokens = [tokens[:, i, :] for i in range(tokens.shape[1])]
        else:
            # Single layer (backward compatibility)
            base_tokens = tokens
            all_layer_tokens = [tokens]
        
        # Determine if we should update weights this step (gradient accumulation)
        is_accumulation_step = (batch_idx + 1) % gradient_accumulation_steps != 0
        
        # Train base transformer (skip if residual-only mode)
        base_loss_val = 0.0
        acc = 0.0
        if not train_residual_only:
            # Use AMP if enabled
            with autocast(enabled=use_amp):
                base_loss, pred_ids, acc = base_model(
                    base_tokens, texts, lengths, 
                    full_mask_prob=full_mask_prob,
                    label_smoothing=label_smoothing
                )
                # Scale loss for gradient accumulation
                base_loss = base_loss / gradient_accumulation_steps
            
            if use_amp and scaler is not None:
                scaler.scale(base_loss).backward()
                if not is_accumulation_step:
                    scaler.unscale_(base_optimizer)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters_wo_clip(), 1.0)
                    scaler.step(base_optimizer)
                    scaler.update()
                    base_optimizer.zero_grad()
            else:
                base_loss.backward()
                if not is_accumulation_step:
                    torch.nn.utils.clip_grad_norm_(base_model.parameters_wo_clip(), 1.0)
                    base_optimizer.step()
                    base_optimizer.zero_grad()
            
            base_loss_val = base_loss.item() * gradient_accumulation_steps
            accumulated_loss += base_loss_val
            total_loss += base_loss_val
            total_acc += acc
            num_batches += 1
        
        # Train residual transformer (if enabled and model available)
        res_loss_val = 0.0
        res_acc_val = 0.0
        if train_residual and residual_model is not None and vq_model is not None:
            # Randomly select a residual layer to train (1 to num_quantizers-1)
            num_quantizers = len(all_layer_tokens)
            layer_idx = random.randint(1, num_quantizers - 1)
            
            # Previous layers (0 to layer_idx-1)
            prev_layer_tokens = all_layer_tokens[:layer_idx]
            # Target layer
            target_tokens = all_layer_tokens[layer_idx]
            
            # Forward pass with AMP
            with autocast(enabled=use_amp):
                res_loss, res_pred_ids, res_acc = residual_model(
                    prev_layer_tokens=prev_layer_tokens,
                    target_tokens=target_tokens,
                    layer_idx=layer_idx,
                    texts=texts,
                    m_lens=lengths,
                    vq_model=vq_model
                )
                # Scale loss for gradient accumulation
                res_loss = res_loss / gradient_accumulation_steps
            
            if use_amp and scaler is not None:
                scaler.scale(res_loss).backward()
                if not is_accumulation_step:
                    scaler.unscale_(residual_optimizer)
                    torch.nn.utils.clip_grad_norm_(residual_model.parameters_wo_clip(), 1.0)
                    scaler.step(residual_optimizer)
                    scaler.update()
                    residual_optimizer.zero_grad()
            else:
                res_loss.backward()
                if not is_accumulation_step:
                    torch.nn.utils.clip_grad_norm_(residual_model.parameters_wo_clip(), 1.0)
                    residual_optimizer.step()
                    residual_optimizer.zero_grad()
            
            res_loss_val = res_loss.item() * gradient_accumulation_steps
            accumulated_res_loss += res_loss_val
            total_res_loss += res_loss_val
            total_res_acc += res_acc
            num_res_batches += 1
            res_acc_val = res_acc
    
        # Update progress bar
        postfix = {}
        if not train_residual_only:
            postfix['loss'] = f'{base_loss_val:.4f}'
            postfix['acc'] = f'{acc:.4f}'
        if res_loss_val > 0:
            postfix['res_loss'] = f'{res_loss_val:.4f}'
            postfix['res_acc'] = f'{res_acc_val:.4f}'
        if use_amp:
            postfix['amp'] = 'on'
        pbar.set_postfix(postfix)
        
        # Log batch metrics to wandb
        if batch_idx % 10 == 0:
            log_dict = {
                'epoch': epoch,
                'batch': batch_idx
            }
            if not train_residual_only:
                log_dict.update({
                    'batch_loss': base_loss_val,
                    'batch_acc': acc,
                    'learning_rate': base_optimizer.param_groups[0]['lr'],
                })
            if res_loss_val > 0:
                log_dict.update({
                    'batch_res_loss': res_loss_val,
                    'batch_res_acc': res_acc_val,
                    'res_learning_rate': residual_optimizer.param_groups[0]['lr'] if residual_optimizer else 0
                })
            wandb.log(log_dict)
    
    # Step schedulers
    if base_scheduler is not None:
        base_scheduler.step()
    if residual_scheduler is not None:
        residual_scheduler.step()
    
    # Compute averages
    metrics = {}
    
    if num_batches > 0:
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        metrics['loss'] = avg_loss
        metrics['accuracy'] = avg_acc
    else:
        avg_loss = 0.0
        avg_acc = 0.0
    
    if num_res_batches > 0:
        avg_res_loss = total_res_loss / num_res_batches
        avg_res_acc = total_res_acc / num_res_batches
        metrics['residual_loss'] = avg_res_loss
        metrics['residual_accuracy'] = avg_res_acc
    
    # Log to TensorBoard
    if writer:
        if num_batches > 0:
            writer.add_scalar('train/loss', avg_loss, epoch)
            writer.add_scalar('train/accuracy', avg_acc, epoch)
            writer.add_scalar('train/lr', base_optimizer.param_groups[0]['lr'], epoch)
        if num_res_batches > 0:
            writer.add_scalar('train/residual_loss', avg_res_loss, epoch)
            writer.add_scalar('train/residual_accuracy', avg_res_acc, epoch)
    
    # Log epoch metrics to wandb
    log_dict = {'epoch': epoch}
    if num_batches > 0:
        log_dict.update({
            'train_loss': avg_loss,
            'train_acc': avg_acc,
        })
    if num_res_batches > 0:
        log_dict.update({
            'train_res_loss': avg_res_loss,
            'train_res_acc': avg_res_acc
        })
    wandb.log(log_dict)
    
    return metrics


@torch.no_grad()
def validate(
    model: MaskTransformer,
    dataloader: DataLoader,
    device: str,
    epoch: int,
    writer: SummaryWriter = None,
    vq_model = None,
    mean: np.ndarray = None,
    std: np.ndarray = None,
    generate_motions: bool = False,
    num_generation_samples: int = 10
) -> dict:
    """
    Validate the model.
    
    Args:
        model: MaskTransformer model
        dataloader: Validation dataloader
        device: Device to run on
        epoch: Current epoch
        writer: TensorBoard writer
        vq_model: RVQ-VAE model (for motion generation if generate_motions=True)
        mean: Normalization mean (for motion generation)
        std: Normalization std (for motion generation)
        generate_motions: Whether to generate actual motions for evaluation
        num_generation_samples: Number of samples to generate for motion metrics
    """
    model.eval()
    
    total_loss = 0
    total_acc = 0
    num_batches = 0
    
    # Motion-level metrics (if generating)
    motion_mse_list = []
    motion_mae_list = []
    
    for batch_idx, (texts, tokens, lengths) in enumerate(tqdm(dataloader, desc="Validating")):
        tokens = tokens.to(device)
        lengths = lengths.to(device)
        
        # Handle multi-layer tokens: (B, num_quantizers, seq_len) or (B, seq_len)
        if len(tokens.shape) == 3:
            # Multi-layer: extract base layer for validation
            base_tokens = tokens[:, 0, :]  # (B, seq_len)
        else:
            # Single layer (backward compatibility)
            base_tokens = tokens
        
        # Token-level metrics (on base layer)
        loss, pred_ids, acc = model(base_tokens, texts, lengths)
        
        total_loss += loss.item()
        total_acc += acc
        num_batches += 1
        
        # Motion-level metrics (on subset of batches)
        if generate_motions and vq_model is not None and mean is not None and std is not None:
            if batch_idx < num_generation_samples:
                try:
                    # Generate motions
                    gen_tokens = model.generate(
                        texts=texts,
                        m_lens=lengths,
                        timesteps=10,
                        cond_scale=4.0,
                        temperature=1.0
                    )
                    
                    # Decode generated tokens to motion
                    gen_tokens = torch.clamp(gen_tokens, min=0)
                    gen_tokens_list = [gen_tokens]  # Only base layer for now
                    
                    # Decode using VQ model
                    vq_model.eval()
                    gen_quantized = vq_model.rvq.quantize_from_tokens(gen_tokens_list)
                    gen_motions = vq_model.decoder(gen_quantized)  # (B, D, N)
                    gen_motions = gen_motions.permute(0, 2, 1).cpu().numpy()  # (B, N, D)
                    
                    # Decode ground truth tokens
                    # Handle multi-layer tokens: (B, num_quantizers, seq_len) or (B, seq_len)
                    if len(tokens.shape) == 3:
                        # Multi-layer: use all layers
                        gt_tokens_list = [tokens[:, i, :] for i in range(tokens.shape[1])]
                    else:
                        # Single layer (backward compatibility)
                        gt_tokens_list = [tokens]
                    
                    gt_quantized = vq_model.rvq.quantize_from_tokens(gt_tokens_list)
                    gt_motions = vq_model.decoder(gt_quantized)  # (B, D, N)
                    gt_motions = gt_motions.permute(0, 2, 1).cpu().numpy()  # (B, N, D)
                    
                    # Denormalize
                    gen_motions = gen_motions * std + mean
                    gt_motions = gt_motions * std + mean
                    
                    # Compute metrics on valid frames only
                    for i in range(len(texts)):
                        valid_len = lengths[i].item() * vq_model.downsampling_ratio
                        gen_motion = gen_motions[i, :valid_len]
                        gt_motion = gt_motions[i, :valid_len]
                        
                        # MSE and MAE
                        mse = np.mean((gen_motion - gt_motion) ** 2)
                        mae = np.mean(np.abs(gen_motion - gt_motion))
                        
                        motion_mse_list.append(mse)
                        motion_mae_list.append(mae)
                
                except Exception as e:
                    print(f"Warning: Motion generation failed for batch {batch_idx}: {e}")
                    continue
    
    if num_batches > 0:
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
    else:
        avg_loss = 0.0
        avg_acc = 0.0
    
    metrics = {
        'loss': avg_loss,
        'accuracy': avg_acc
    }
    
    # Add motion-level metrics if available
    if motion_mse_list:
        metrics['motion_mse'] = np.mean(motion_mse_list)
        metrics['motion_mae'] = np.mean(motion_mae_list)
        metrics['motion_rmse'] = np.sqrt(metrics['motion_mse'])
    
    if writer:
        writer.add_scalar('val/loss', avg_loss, epoch)
        writer.add_scalar('val/accuracy', avg_acc, epoch)
        if 'motion_mse' in metrics:
            writer.add_scalar('val/motion_mse', metrics['motion_mse'], epoch)
            writer.add_scalar('val/motion_mae', metrics['motion_mae'], epoch)
            writer.add_scalar('val/motion_rmse', metrics['motion_rmse'], epoch)
    
    # Log validation metrics to wandb
    log_dict = {
        'val_loss': avg_loss,
        'val_acc': avg_acc,
        'epoch': epoch
    }
    if 'motion_mse' in metrics:
        log_dict.update({
            'val_motion_mse': metrics['motion_mse'],
            'val_motion_mae': metrics['motion_mae'],
            'val_motion_rmse': metrics['motion_rmse']
        })
    wandb.log(log_dict)
    
    return metrics


@torch.no_grad()
def evaluate_comprehensive(
    model: MaskTransformer,
    dataloader: DataLoader,
    vq_model: RVQVAE,
    evaluator: EvaluationWrapper,
    mean: np.ndarray,
    std: np.ndarray,
    device: str,
    epoch: int,
    writer: SummaryWriter = None,
    residual_model: ResidualTransformer = None,
    num_samples: int = 500,
    timesteps: int = 10,
    cond_scale: float = 4.0,
    temperature: float = 1.0,
    residual_start_epoch: int = 0
) -> dict:
    """
    Comprehensive evaluation with industry-standard metrics.
    
    Metrics computed:
    - FID: Distribution similarity to real motions (Lower ↓ better)
    - Diversity: Average pairwise distance between motions (Higher ↑ better)
    - R-Precision (Top-1/2/3): Text-motion retrieval accuracy (Higher ↑ better)
    - Matching Score: Distance between paired text-motion (Lower ↓ better)
    - Multimodality: Variation from same text prompt (Higher ↑ better)
    
    Args:
        model: MaskTransformer model
        dataloader: Validation dataloader
        vq_model: RVQ-VAE model for decoding
        evaluator: EvaluationWrapper instance
        mean: Normalization mean
        std: Normalization std
        device: Device to run on
        epoch: Current epoch
        writer: TensorBoard writer
        residual_model: Optional ResidualTransformer
        num_samples: Number of samples to evaluate
        timesteps: Number of demasking steps
        cond_scale: Classifier-free guidance scale
        temperature: Sampling temperature
    
    Returns:
        Dictionary with all metrics
    """
    model.eval()
    vq_model.eval()
    if residual_model is not None:
        residual_model.eval()
    
    generated_motions = []
    real_motions = []
    all_texts = []
    gen_lengths = []
    real_lengths = []
    
    samples_collected = 0
    motion_dim = evaluator.motion_dim
    
    print(f"\n{'='*60}")
    print(f"Comprehensive Evaluation (Epoch {epoch})")
    print(f"{'='*60}")
    print(f"Generating {num_samples} samples...")
    
    for batch_idx, (texts, tokens, lengths) in enumerate(tqdm(dataloader, desc="Generating samples")):
        if samples_collected >= num_samples:
            break
        
        tokens = tokens.to(device)
        lengths = lengths.to(device)
        
        batch_size = len(texts)
        
        # Generate motions
        try:
            # Generate base layer tokens
            gen_tokens = model.generate(
                texts=texts,
                m_lens=lengths,
                timesteps=timesteps,
                cond_scale=cond_scale,
                temperature=temperature
            )
            
            # Generate residual layers if model available
            if residual_model is not None and epoch >= residual_start_epoch:
                all_layer_tokens = [gen_tokens]
                num_quantizers = vq_model.rvq.num_quantizers
                
                for layer_idx in range(1, num_quantizers):
                    layer_tokens = residual_model.generate_layer(
                        prev_layer_tokens=all_layer_tokens,
                        layer_idx=layer_idx,
                        texts=texts,
                        m_lens=lengths,
                        vq_model=vq_model,
                        cond_scale=5.0,
                        temperature=1.0
                    )
                    all_layer_tokens.append(layer_tokens)
                
                # Get valid token range
                max_token_id = vq_model.rvq.quantizers[0].num_embeddings - 1

                # Decode all layers
                all_layer_tokens = [torch.clamp(t, min=0, max=max_token_id) for t in all_layer_tokens]
                gen_quantized = vq_model.rvq.quantize_from_tokens(all_layer_tokens)
            else:
                # Decode only base layer
                gen_tokens = torch.clamp(gen_tokens, min=0, max=vq_model.rvq.quantizers[0].num_embeddings - 1)
                gen_quantized = vq_model.rvq.quantize_from_tokens([gen_tokens])
            
            gen_motion = vq_model.decoder(gen_quantized)  # (B, D, N)
            gen_motion = gen_motion.permute(0, 2, 1).cpu().numpy()  # (B, N, D)
            
            # Decode ground truth
            if len(tokens.shape) == 3:
                gt_tokens_list = [tokens[:, i, :] for i in range(tokens.shape[1])]
            else:
                gt_tokens_list = [tokens]
            
            gt_quantized = vq_model.rvq.quantize_from_tokens(gt_tokens_list)
            gt_motion = vq_model.decoder(gt_quantized)
            gt_motion = gt_motion.permute(0, 2, 1).cpu().numpy()
            
            # Denormalize
            gen_motion = gen_motion * std + mean
            gt_motion = gt_motion * std + mean
            
            # Collect samples
            for i in range(batch_size):
                if samples_collected >= num_samples:
                    break
                
                # Get valid length (in motion frames)
                token_len = lengths[i].item()
                motion_len = token_len * vq_model.downsampling_ratio
                
                generated_motions.append(gen_motion[i, :motion_len])
                real_motions.append(gt_motion[i, :motion_len])
                all_texts.append(texts[i])
                gen_lengths.append(motion_len)
                real_lengths.append(motion_len)
                
                samples_collected += 1
        
        except Exception as e:
            print(f"Warning: Generation failed for batch {batch_idx}: {e}")
            continue
    
    if len(generated_motions) == 0:
        print("No samples generated! Skipping comprehensive evaluation.")
        return {}
    
    # Pad to same length
    max_len = max(m.shape[0] for m in generated_motions)
    
    gen_padded = np.zeros((len(generated_motions), max_len, motion_dim))
    real_padded = np.zeros((len(real_motions), max_len, motion_dim))
    
    for i, (gen, real) in enumerate(zip(generated_motions, real_motions)):
        gen_padded[i, :gen.shape[0]] = gen
        real_padded[i, :real.shape[0]] = real
    
    # Compute metrics
    print("\nComputing evaluation metrics...")
    eval_metrics = evaluator.evaluate(
        generated_motions=gen_padded,
        real_motions=real_padded,
        texts=all_texts,
        gen_lengths=np.array(gen_lengths),
        real_lengths=np.array(real_lengths),
        compute_multimodality=False
    )
    
    # Print results
    print(f"\n{'='*60}")
    print("Evaluation Results:")
    print(f"{'='*60}")
    print(f"  FID:              {eval_metrics.fid:.4f} ↓ (lower is better)")
    print(f"  Diversity:        {eval_metrics.diversity:.4f} ↑ (higher is better)")
    print(f"  R-Precision Top1: {eval_metrics.r_precision_top1:.4f} ↑ (higher is better)")
    print(f"  R-Precision Top2: {eval_metrics.r_precision_top2:.4f} ↑ (higher is better)")
    print(f"  R-Precision Top3: {eval_metrics.r_precision_top3:.4f} ↑ (higher is better)")
    print(f"  Matching Score:   {eval_metrics.matching_score:.4f} ↓ (lower is better)")
    print(f"{'='*60}\n")
    
    # Convert to dict
    metrics = eval_metrics.to_dict()
    
    # Log to TensorBoard
    if writer:
        writer.add_scalar('eval/fid', metrics['fid'], epoch)
        writer.add_scalar('eval/diversity', metrics['diversity'], epoch)
        writer.add_scalar('eval/r_precision_top1', metrics['r_precision_top1'], epoch)
        writer.add_scalar('eval/r_precision_top2', metrics['r_precision_top2'], epoch)
        writer.add_scalar('eval/r_precision_top3', metrics['r_precision_top3'], epoch)
        writer.add_scalar('eval/matching_score', metrics['matching_score'], epoch)
    
    # Log to wandb
    wandb.log({
        'eval_fid': metrics['fid'],
        'eval_diversity': metrics['diversity'],
        'eval_r_precision_top1': metrics['r_precision_top1'],
        'eval_r_precision_top2': metrics['r_precision_top2'],
        'eval_r_precision_top3': metrics['r_precision_top3'],
        'eval_matching_score': metrics['matching_score'],
        'epoch': epoch
    })
    
    return metrics


def save_checkpoint(
    model: MaskTransformer,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    save_path: str,
    residual_model: Optional[ResidualTransformer] = None,
    residual_optimizer: Optional[torch.optim.Optimizer] = None
):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    if residual_model is not None:
        checkpoint['residual_model_state_dict'] = residual_model.state_dict()
    if residual_optimizer is not None:
        checkpoint['residual_optimizer_state_dict'] = residual_optimizer.state_dict()
    torch.save(checkpoint, save_path)
    print(f"Saved checkpoint to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Masked Transformer for sign language motion generation")
    
    # Data paths
    parser.add_argument("--vq_path", type=str, default="models/rvq_vae_best.pth",
                        help="Path to trained RVQ-VAE checkpoint")
    parser.add_argument("--motion_dir", type=str, default="data/motion-s_feats",
                        help="Directory containing motion .npy files")
    parser.add_argument("--metadata_dir", type=str, default="dataset",
                        help="Directory containing metadata subdirectories")
    parser.add_argument("--norm_path", type=str, default="data/motion-s_feats/normalization.npz",
                        help="Path to normalization stats (mean, std)")
    parser.add_argument("--cache_dir", type=str, default="data/tokenized_cache",
                        help="Directory to cache tokenized motions")
    
    # Model parameters
    parser.add_argument("--latent_dim", type=int, default=384,
                        help="Transformer latent dimension")
    parser.add_argument("--ff_size", type=int, default=1024,
                        help="Feedforward dimension")
    parser.add_argument("--num_layers", type=int, default=8,
                        help="Number of transformer layers")
    parser.add_argument("--num_heads", type=int, default=6,
                        help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout probability")
    parser.add_argument("--cond_drop_prob", type=float, default=0.2,
                        help="Probability of dropping text condition (for CFG)")
    parser.add_argument("--full_mask_prob", type=float, default=0.15,
                        help="Probability of masking ALL tokens (forces text dependence)")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="Label smoothing factor to prevent token overconfidence (0.0-0.2)")
    parser.add_argument("--clip_version", type=str, default="ViT-B/32",
                        help="CLIP model version")
    
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Training batch size")
    parser.add_argument("--epochs", type=int, default=500,
                        help="Number of training epochs (MoMask uses 500)")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--warmup_epochs", type=int, default=10,
                        help="Number of warmup epochs")
    parser.add_argument("--train_split", type=float, default=0.8,
                        help="Fraction of data for training")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Fraction of data for validation")
    parser.add_argument("--text_source", type=str, default="both",
                        choices=["sentence", "gloss", "both", "random"],
                        help="Text source for conditioning: 'sentence' (natural English), "
                             "'gloss' (sign grammar), 'both' (concatenated), or 'random' (augmentation)")
    parser.add_argument("--max_token_len", type=int, default=500,
                        help="Maximum token sequence length")
    parser.add_argument("--min_token_len", type=int, default=6,
                        help="Minimum token sequence length")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="transformer_checkpoints",
                        help="Output directory for checkpoints")
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of dataloader workers")
    parser.add_argument("--validate_with_motions", action="store_true",
                        help="Generate actual motions during validation (slower but more informative)")
    parser.add_argument("--val_motion_samples", type=int, default=10,
                        help="Number of batches to generate motions for during validation")
    
    # Comprehensive Evaluation parameters
    parser.add_argument("--comprehensive_eval", action="store_true",
                        help="Run comprehensive evaluation with FID, R-Precision, Diversity, etc.")
    parser.add_argument("--eval_every", type=int, default=10,
                        help="Run comprehensive evaluation every N epochs")
    parser.add_argument("--eval_samples", type=int, default=500,
                        help="Number of samples for comprehensive evaluation")
    parser.add_argument("--eval_timesteps", type=int, default=10,
                        help="Number of demasking timesteps for evaluation")
    parser.add_argument("--eval_cond_scale", type=float, default=4.0,
                        help="Classifier-free guidance scale for evaluation")
    parser.add_argument("--eval_temperature", type=float, default=1.0,
                        help="Sampling temperature for evaluation")
    parser.add_argument("--alignment_model_path", type=str, default=None,
                        help="Path to trained text-motion alignment model for meaningful R-Precision/Matching metrics")
    
    # Residual Transformer parameters
    parser.add_argument("--train_residual", action="store_true",
                        help="Train residual transformer for hierarchical generation")
    parser.add_argument("--res_lr", type=float, default=1e-4,
                        help="Learning rate for residual transformer")
    parser.add_argument("--res_weight_decay", type=float, default=0.01,
                        help="Weight decay for residual transformer")
    parser.add_argument("--res_prob", type=float, default=0.5,
                        help="Probability of training residual transformer per batch")
    parser.add_argument("--res_share_weight", action="store_true",
                        help="Share weights across residual layers")
    parser.add_argument("--res_latent_dim", type=int, default=384,
                        help="Latent dimension for residual transformer")
    parser.add_argument("--res_ff_size", type=int, default=1024,
                        help="Feedforward size for residual transformer")
    parser.add_argument("--res_num_layers", type=int, default=8,
                        help="Number of layers for residual transformer")
    parser.add_argument("--res_num_heads", type=int, default=6,
                        help="Number of attention heads for residual transformer")
    parser.add_argument("--residual_start_epoch", type=int, default=50,
                        help="Epoch to start training residual transformer")
    
    # Separate residual training mode (train residual after mask is fully trained)
    parser.add_argument("--train_residual_only", action="store_true",
                        help="Only train residual transformer (requires --mask_checkpoint)")
    parser.add_argument("--mask_checkpoint", type=str, default=None,
                        help="Path to trained mask transformer checkpoint for residual-only training")
    parser.add_argument("--residual_epochs", type=int, default=500,
                        help="Number of epochs for residual-only training (MoMask uses 500)")
    
    # Speed optimizations
    parser.add_argument("--use_amp", action="store_true",
                        help="Use automatic mixed precision (FP16) for faster training")
    parser.add_argument("--use_compile", action="store_true",
                        help="Use torch.compile() for faster training (PyTorch 2.0+)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Accumulate gradients over N steps (effective batch = batch_size * N)")
    parser.add_argument("--prefetch_factor", type=int, default=2,
                        help="Number of batches to prefetch per worker")
    
    args = parser.parse_args()
    
    # Validate residual-only mode
    if args.train_residual_only:
        if args.mask_checkpoint is None:
            raise ValueError("--train_residual_only requires --mask_checkpoint to be set")
        args.train_residual = True  # Enable residual training
        print("\n" + "="*60)
        print("RESIDUAL-ONLY TRAINING MODE")
        print(f"Loading mask transformer from: {args.mask_checkpoint}")
        print(f"Training residual for {args.residual_epochs} epochs")
        print("="*60)
        # Override epochs with residual_epochs
        args.epochs = args.residual_epochs
    
    # Set seed
    set_seed(args.seed)
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Initialize AMP scaler if enabled
    scaler = None
    if args.use_amp:
        if device == "cuda":
            scaler = GradScaler()
            print("Mixed precision (AMP) enabled - training will be faster!")
        else:
            print("Warning: AMP requires CUDA, disabling...")
            args.use_amp = False
    
    # Print speed optimization settings
    if args.use_amp or args.use_compile or args.gradient_accumulation_steps > 1:
        print("\n" + "="*50)
        print("SPEED OPTIMIZATIONS:")
        if args.use_amp:
            print("  - Mixed Precision (FP16): ENABLED")
        if args.use_compile:
            print("  - torch.compile(): ENABLED")
        if args.gradient_accumulation_steps > 1:
            print(f"  - Gradient Accumulation: {args.gradient_accumulation_steps} steps")
            print(f"    (Effective batch size: {args.batch_size * args.gradient_accumulation_steps})")
        print("="*50)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save args
    with open(output_dir / "args.json", 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Initialize wandb
    wandb.init(
        project="Motion-S-Transformer",
        config=vars(args)
    )
    print("Weights & Biases initialized")
    
    # ==================================================
    # 1. Load RVQ-VAE
    # ==================================================
    print("\n" + "="*50)
    print("Loading RVQ-VAE model...")
    print("="*50)
    
    vq_checkpoint = torch.load(args.vq_path, map_location=device, weights_only=False)
    
    # Get model config from checkpoint
    vq_config = vq_checkpoint.get('model_config', {})
    
    # Try to infer input_dim from state_dict if not in config
    state_dict_key = 'model_state_dict' if 'model_state_dict' in vq_checkpoint else 'state_dict'
    state_dict = vq_checkpoint[state_dict_key]
    
    # Infer input_dim from encoder.encoder.0.weight which has shape [hidden_dim, input_dim, kernel_size]
    if 'input_dim' not in vq_config:
        if 'encoder.encoder.0.weight' in state_dict:
            input_dim = state_dict['encoder.encoder.0.weight'].shape[1]
            print(f"Inferred input_dim from checkpoint: {input_dim}")
        else:
            input_dim = 668  # Correct default for motion-s_feats
    else:
        input_dim = vq_config['input_dim']
        
    latent_dim_vq = vq_config.get('latent_dim', 256)
    num_embeddings = vq_config.get('num_embeddings', 512)
    num_quantizers = vq_config.get('num_quantizers', 6)
    downsampling_ratio = vq_config.get('downsampling_ratio', 4)
    
    print(f"VQ Config: input_dim={input_dim}, latent_dim={latent_dim_vq}, "
          f"num_embeddings={num_embeddings}, num_quantizers={num_quantizers}")
    
    vq_model = RVQVAE(
        input_dim=input_dim,
        output_dim=input_dim,
        latent_dim=latent_dim_vq,
        downsampling_ratio=downsampling_ratio,
        num_quantizers=num_quantizers,
        num_embeddings=num_embeddings
    )
    
    # Load state dict
    vq_model.load_state_dict(state_dict)
    vq_model.to(device)
    vq_model.eval()
    print("RVQ-VAE loaded successfully!")
    
    # ==================================================
    # 2. Load normalization stats
    # ==================================================
    if os.path.exists(args.norm_path):
        norm_data = np.load(args.norm_path)
        mean = norm_data['mean']
        std = norm_data['std']
        print(f"Loaded normalization from {args.norm_path}")
    else:
        # Compute from data
        print("Computing normalization stats...")
        motion_dir = Path(args.motion_dir)
        all_features = []
        for f in tqdm(list(motion_dir.glob("*.npy"))[:1000], desc="Loading for stats"):
            all_features.append(np.load(f))
        all_features = np.concatenate(all_features, axis=0)
        mean = all_features.mean(axis=0)
        std = all_features.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        del all_features
        gc.collect()
        
        # Save
        np.savez(args.norm_path, mean=mean, std=std)
        print(f"Saved normalization to {args.norm_path}")
    
    # ==================================================
    # 3. Tokenize all motions
    # ==================================================
    print("\n" + "="*50)
    print("Tokenizing motion data...")
    print("="*50)
    
    cache_path = os.path.join(args.cache_dir, "tokenized_motions.npy")
    token_data = tokenize_all_motions(
        vq_model=vq_model,
        motion_dir=args.motion_dir,
        metadata_dir=args.metadata_dir,
        mean=mean,
        std=std,
        device=device,
        cache_path=cache_path
    )
    
    print(f"Tokenized {len(token_data)} motion sequences")
    
    # Keep VQ model in memory if we want motion generation during validation, training residual transformer, or comprehensive evaluation
    keep_vq_model = args.validate_with_motions or args.train_residual or args.comprehensive_eval
    if not keep_vq_model:
        print("Clearing VQ model from memory (not needed for validation, residual training, or evaluation)...")
        del vq_model
        torch.cuda.empty_cache()
        gc.collect()
        vq_model_for_training = None
    else:
        if args.train_residual:
            print("Keeping VQ model in memory for residual transformer training...")
        if args.validate_with_motions:
            print("Keeping VQ model in memory for motion generation during validation...")
        if args.comprehensive_eval:
            print("Keeping VQ model in memory for comprehensive evaluation...")
        vq_model.eval()  # Set to eval mode
        vq_model_for_training = vq_model
    
    # ==================================================
    # 4. Create datasets
    # ==================================================
    print("\n" + "="*50)
    print("Creating datasets...")
    print("="*50)
    
    # Split data into train, val, and test
    all_ids = list(token_data.keys())
    random.shuffle(all_ids)
    
    num_total = len(all_ids)
    num_train = int(num_total * args.train_split)
    num_val = int(num_total * args.val_split)
    
    train_ids = all_ids[:num_train]
    val_ids = all_ids[num_train:num_train + num_val]
    test_ids = all_ids[num_train + num_val:]
    
    # Save split IDs
    split_dir = output_dir / "splits"
    split_dir.mkdir(exist_ok=True)
    with open(split_dir / "train.txt", 'w') as f:
        f.write('\n'.join(train_ids))
    with open(split_dir / "val.txt", 'w') as f:
        f.write('\n'.join(val_ids))
    with open(split_dir / "test.txt", 'w') as f:
        f.write('\n'.join(test_ids))
    
    print(f"Dataset split: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")
    
    train_data = {k: token_data[k] for k in train_ids}
    val_data = {k: token_data[k] for k in val_ids}
    # Test data is not used during training but is saved in the split file
    
    # Determine if we need all layers (for residual transformer training)
    return_all_layers = args.train_residual
    
    train_dataset = TokenizedMotionDataset(
        train_data,
        text_source=args.text_source,
        max_token_len=args.max_token_len,
        min_token_len=args.min_token_len,
        return_all_layers=return_all_layers
    )
    
    val_dataset = TokenizedMotionDataset(
        val_data,
        text_source=args.text_source,
        max_token_len=args.max_token_len,
        min_token_len=args.min_token_len,
        return_all_layers=return_all_layers
    )
    
    print(f"After filtering by length ({args.min_token_len}-{args.max_token_len} tokens):")
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create collate function that can be pickled for multiprocessing
    # Use functools.partial instead of lambda to avoid pickling errors
    train_collate_fn = partial(collate_fn, return_all_layers=return_all_layers)
    val_collate_fn = partial(collate_fn, return_all_layers=return_all_layers)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=train_collate_fn,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0  # Keep workers alive between epochs
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=val_collate_fn,
        pin_memory=True,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0
    )
    
    # ==================================================
    # 5. Create MaskTransformer
    # ==================================================
    print("\n" + "="*50)
    print("Creating MaskTransformer...")
    print("="*50)
    
    model = MaskTransformer(
        num_tokens=num_embeddings,
        code_dim=latent_dim_vq,
        latent_dim=args.latent_dim,
        ff_size=args.ff_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        clip_dim=512,
        clip_version=args.clip_version,
        cond_drop_prob=args.cond_drop_prob,
        device=device,
        max_seq_len=args.max_token_len + 77  # Motion + CLIP text tokens
    ).to(device)
    
    # Load from checkpoint if in residual-only mode
    if args.train_residual_only and args.mask_checkpoint:
        print(f"Loading mask transformer weights from: {args.mask_checkpoint}")
        mask_ckpt = torch.load(args.mask_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(mask_ckpt['model_state_dict'])
        print("Mask transformer loaded successfully!")
        # Freeze mask transformer
        for param in model.parameters():
            param.requires_grad = False
        print("Mask transformer FROZEN (not training)")
    
    # Apply torch.compile if enabled (PyTorch 2.0+)
    if args.use_compile and not args.train_residual_only:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("torch.compile() applied to MaskTransformer!")
        except Exception as e:
            print(f"Warning: torch.compile() failed: {e}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters_wo_clip())
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # ==================================================
    # 5b. Create ResidualTransformer (if enabled)
    # ==================================================
    residual_model = None
    residual_optimizer = None
    residual_scheduler = None
    
    if args.train_residual:
        print("\n" + "="*50)
        print("Creating ResidualTransformer...")
        print("="*50)
        
        if vq_model_for_training is None:
            raise ValueError("VQ model must be kept in memory for residual transformer training. "
                           "Set --validate_with_motions or ensure VQ model is available.")
        
        residual_model = ResidualTransformer(
            num_tokens=num_embeddings,
            code_dim=latent_dim_vq,
            num_quantizers=num_quantizers,
            latent_dim=args.res_latent_dim,
            ff_size=args.res_ff_size,
            num_layers=args.res_num_layers,
            num_heads=args.res_num_heads,
            dropout=args.dropout,
            clip_dim=512,
            clip_version=args.clip_version,
            cond_drop_prob=args.cond_drop_prob,
            device=device,
            max_seq_len=args.max_token_len + 77,  # Motion + CLIP text tokens
            share_weight=args.res_share_weight
        ).to(device)
        
        # Apply torch.compile if enabled (PyTorch 2.0+)
        if args.use_compile:
            try:
                residual_model = torch.compile(residual_model, mode="reduce-overhead")
                print("torch.compile() applied to ResidualTransformer!")
            except Exception as e:
                print(f"Warning: torch.compile() failed for ResidualTransformer: {e}")
        
        # Count parameters
        res_total_params = sum(p.numel() for p in residual_model.parameters())
        res_trainable_params = sum(p.numel() for p in residual_model.parameters_wo_clip())
        print(f"ResidualTransformer parameters: {res_total_params:,}")
        print(f"ResidualTransformer trainable parameters: {res_trainable_params:,}")
    
    # ==================================================
    # 6. Setup optimizer and scheduler
    # ==================================================
    optimizer = None
    scheduler = None
    
    # Only create base optimizer if not in residual-only mode
    if not args.train_residual_only:
        optimizer = torch.optim.AdamW(
            model.parameters_wo_clip(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        
        # Warmup + cosine decay
        # Note: LambdaLR computes LR as base_lr * lr_lambda(last_epoch+1) after each step()
        # With last_epoch=-1 (default), initial LR = base_lr * lr_lambda(0)
        # We ensure warmup starts from a small positive value to avoid LR=0 at epoch 0
        def lr_lambda(epoch):
            if epoch < args.warmup_epochs:
                # Linear warmup from 1% to 100% of base_lr
                return max((epoch + 1) / (args.warmup_epochs + 1), 0.01)
            else:
                progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        print("Skipping base transformer optimizer (residual-only mode)")
    
    # Residual transformer optimizer and scheduler
    if residual_model is not None:
        residual_optimizer = torch.optim.AdamW(
            residual_model.parameters_wo_clip(),
            lr=args.res_lr,
            weight_decay=args.res_weight_decay
        )
        
        def res_lr_lambda(epoch):
            if epoch < args.warmup_epochs:
                # Linear warmup from 1% to 100% of base_lr
                return max((epoch + 1) / (args.warmup_epochs + 1), 0.01)
            else:
                progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        residual_scheduler = torch.optim.lr_scheduler.LambdaLR(residual_optimizer, res_lr_lambda)
    
    # TensorBoard
    writer = SummaryWriter(output_dir / "logs")
    
    # ==================================================
    # 6b. Create Evaluation Wrapper (if enabled)
    # ==================================================
    evaluator = None
    if args.comprehensive_eval:
        print("\n" + "="*50)
        print("Creating Evaluation Wrapper...")
        print("="*50)
        
        evaluator = EvaluationWrapper(
            motion_dim=input_dim,
            feature_dim=512,
            shared_dim=256,
            device=device
        )
        
        # Load alignment model if provided (enables meaningful R-Precision/Matching metrics)
        if args.alignment_model_path and os.path.exists(args.alignment_model_path):
            # Pass the already-loaded VQ model to avoid loading it twice
            evaluator.load_alignment_model(args.alignment_model_path, rvq_vae=vq_model_for_training)
        else:
            print("\n⚠️  No alignment model provided or found.")
            print("   R-Precision and Matching Score metrics will be unreliable.")
            print("   Train alignment model with: python transformer/train_text_motion_align.py")
            print("   Then add: --alignment_model_path models/text_motion_align_best.pth\n")
        
        # Save evaluator config
        evaluator_config = {
            'motion_dim': input_dim,
            'feature_dim': 512,
            'shared_dim': 256
        }
        with open(output_dir / "evaluator_config.json", 'w') as f:
            json.dump(evaluator_config, f, indent=2)
    
    # ==================================================
    # 7. Training loop
    # ==================================================
    print("\n" + "="*50)
    if args.train_residual_only:
        print("Starting RESIDUAL-ONLY training...")
    else:
        print("Starting training...")
    print("="*50)
    
    best_val_loss = float('inf')
    best_fid = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # Determine if we should train residual this epoch
        if args.train_residual_only:
            # In residual-only mode, always train residual from epoch 1
            train_residual = True
        else:
            train_residual = args.train_residual and epoch >= args.residual_start_epoch
            if args.train_residual and epoch == args.residual_start_epoch:
                print(f"\n*** Starting Residual Transformer training at epoch {epoch} ***")

        # Train
        train_metrics = train_epoch(
            base_model=model,
            dataloader=train_loader,
            base_optimizer=optimizer,
            base_scheduler=scheduler,
            device=device,
            epoch=epoch,
            writer=writer,
            residual_model=residual_model,
            residual_optimizer=residual_optimizer,
            residual_scheduler=residual_scheduler,
            vq_model=vq_model_for_training,
            train_residual=train_residual,
            residual_prob=args.res_prob,
            use_amp=args.use_amp,
            scaler=scaler,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            train_residual_only=args.train_residual_only,
            full_mask_prob=args.full_mask_prob,
            label_smoothing=args.label_smoothing
        )
        
        # Validate
        val_metrics = validate(
            model, val_loader, device, epoch, writer,
            vq_model=vq_model_for_training if keep_vq_model else None,
            mean=mean if keep_vq_model else None,
            std=std if keep_vq_model else None,
            generate_motions=args.validate_with_motions,
            num_generation_samples=args.val_motion_samples
        )
        
        print(f"\nEpoch {epoch}/{args.epochs}")
        if not args.train_residual_only:
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        if 'residual_loss' in train_metrics:
            print(f"  Train (Res) - Loss: {train_metrics['residual_loss']:.4f}, Acc: {train_metrics['residual_accuracy']:.4f}")
        if not args.train_residual_only:
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        
        # ==================================================
        # Comprehensive Evaluation (if enabled)
        # ==================================================
        eval_metrics = None
        if args.comprehensive_eval and evaluator is not None:
            if epoch % args.eval_every == 0 or epoch == 1:
                eval_metrics = evaluate_comprehensive(
                    model=model,
                    dataloader=val_loader,
                    vq_model=vq_model_for_training,
                    evaluator=evaluator,
                    mean=mean,
                    std=std,
                    device=device,
                    epoch=epoch,
                    writer=writer,
                    residual_model=residual_model,
                    num_samples=args.eval_samples,
                    timesteps=args.eval_timesteps,
                    cond_scale=args.eval_cond_scale,
                    temperature=args.eval_temperature,
                    residual_start_epoch=args.residual_start_epoch
                )
                
                # Save best model based on FID
                if eval_metrics and eval_metrics.get('fid', float('inf')) < best_fid:
                    best_fid = eval_metrics['fid']
                    checkpoint_data = {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'metrics': {'train': train_metrics, 'val': val_metrics, 'eval': eval_metrics}
                    }
                    if optimizer is not None:
                        checkpoint_data['optimizer_state_dict'] = optimizer.state_dict()
                    if residual_model is not None:
                        checkpoint_data['residual_model_state_dict'] = residual_model.state_dict()
                        checkpoint_data['residual_optimizer_state_dict'] = residual_optimizer.state_dict()
                    
                    save_name = "best_fid_residual.pth" if args.train_residual_only else "best_fid_model.pth"
                    torch.save(checkpoint_data, str(output_dir / save_name))
                    print(f"  New best FID model saved! (FID: {best_fid:.4f})")
        
        # Save checkpoint
        if epoch % args.save_every == 0:
            checkpoint_data = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metrics': {'train': train_metrics, 'val': val_metrics}
            }
            if optimizer is not None:
                checkpoint_data['optimizer_state_dict'] = optimizer.state_dict()
            if residual_model is not None:
                checkpoint_data['residual_model_state_dict'] = residual_model.state_dict()
                checkpoint_data['residual_optimizer_state_dict'] = residual_optimizer.state_dict()
            
            prefix = "residual_" if args.train_residual_only else ""
            torch.save(checkpoint_data, str(output_dir / f"{prefix}checkpoint_epoch_{epoch}.pth"))
            print(f"  Saved checkpoint to {prefix}checkpoint_epoch_{epoch}.pth")
        
        # Save best model (based on residual loss in residual-only mode)
        if args.train_residual_only:
            # In residual-only mode, track best residual loss
            res_loss = train_metrics.get('residual_loss', float('inf'))
            if res_loss < best_val_loss:
                best_val_loss = res_loss
                checkpoint_data = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'residual_model_state_dict': residual_model.state_dict(),
                    'residual_optimizer_state_dict': residual_optimizer.state_dict(),
                    'metrics': {'train': train_metrics}
                }
                torch.save(checkpoint_data, str(output_dir / "best_residual_model.pth"))
                print(f"  New best residual model saved! (res_loss: {best_val_loss:.4f})")
        else:
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                checkpoint_data = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': {'train': train_metrics, 'val': val_metrics}
                }
                if residual_model is not None:
                    checkpoint_data['residual_model_state_dict'] = residual_model.state_dict()
                    checkpoint_data['residual_optimizer_state_dict'] = residual_optimizer.state_dict()
                
                torch.save(checkpoint_data, str(output_dir / "best_model.pth"))
                print(f"  New best model saved! (val_loss: {best_val_loss:.4f})")
    
    # Save final model
    checkpoint_data = {
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'metrics': {'train': train_metrics, 'val': val_metrics}
    }
    if optimizer is not None:
        checkpoint_data['optimizer_state_dict'] = optimizer.state_dict()
    if residual_model is not None:
        checkpoint_data['residual_model_state_dict'] = residual_model.state_dict()
        checkpoint_data['residual_optimizer_state_dict'] = residual_optimizer.state_dict()
    
    final_name = "final_residual_model.pth" if args.train_residual_only else "final_model.pth"
    torch.save(checkpoint_data, str(output_dir / final_name))
    
    writer.close()
    wandb.finish()
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

