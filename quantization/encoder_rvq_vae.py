import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
from typing import Tuple, List, Optional
# from torchsummary import summary  #for model summary


class MotionEncoder(nn.Module):
    """
    1D Convolutional Encoder for motion sequences.
    Input: (B, D_POSE, N) - treats D_POSE as channels, N as sequence length.
    Output: (B, d, n) - downsampled latent with n = N // downsampling_ratio.
    Uses stacked Conv1D with stride=downsampling_factor for downsampling.
    """
    def __init__(self, input_dim, latent_dim=256, downsampling_ratio=4, num_layers=4, hidden_dim=512):
        super(MotionEncoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.downsampling_ratio = downsampling_ratio
        self.stride = 2  # Assuming binary downsampling (stride=2 per layer)
        self.num_layers = num_layers
        
        # Build conv layers
        layers = []
        current_dim = input_dim
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else latent_dim
            stride = self.stride if i < int(np.log2(downsampling_ratio)) else 1
            layers.extend([
                nn.Conv1d(current_dim, out_dim, kernel_size=3, stride=stride, padding=1),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(out_dim)  # Stabilizes training
            ])
            current_dim = out_dim
        
        self.encoder = nn.Sequential(*layers)
        self.downsampled_len = None  # Computed on first forward
    
    def forward(self, x):
        # x: (B, D_POSE, N)
        if self.downsampled_len is None:
            with torch.no_grad():
                dummy = self.encoder(x)
                self.downsampled_len = dummy.shape[-1]
        
        encoded = self.encoder(x)  # (B, latent_dim, n)
        return encoded  # Keep as (B, d, n); can transpose/reshape downstream if needed


class MotionDecoder(nn.Module):
    """
    1D Convolutional Decoder for motion sequences.
    Input: (B, d, n) - downsampled latent with n = N // downsampling_ratio.
    Output: (B, D_POSE, N) - upsampled to original motion dimension.
    Uses stacked Conv1D with transpose convolutions for upsampling.
    """
    def __init__(self, output_dim, latent_dim=256, downsampling_ratio=4, num_layers=4, hidden_dim=512):
        super(MotionDecoder, self).__init__()
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.downsampling_ratio = downsampling_ratio
        self.stride = 2  # Binary upsampling (stride=2 per layer)
        self.num_layers = num_layers
        
        # Build conv transpose layers (mirror of encoder)
        layers = []
        current_dim = latent_dim
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else output_dim
            stride = self.stride if i < int(np.log2(downsampling_ratio)) else 1
            # Use ConvTranspose1d for upsampling
            # output_padding compensates for stride to ensure exact upsampling
            output_padding = (stride - 1) if stride > 1 else 0
            layers.extend([
                nn.ConvTranspose1d(current_dim, out_dim, kernel_size=3, stride=stride, padding=1, output_padding=output_padding),
                nn.ReLU(inplace=True) if i < num_layers - 1 else nn.Identity(),
                nn.BatchNorm1d(out_dim) if i < num_layers - 1 else nn.Identity()
            ])
            current_dim = out_dim
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, x):
        # x: (B, latent_dim, n)
        decoded = self.decoder(x)  # (B, D_POSE, N)
        return decoded


class VectorQuantizer(nn.Module):
    """
    Single-layer vector quantizer with EMA updates.
    Implements straight-through estimator for gradients.
    """
    def __init__(self, num_embeddings=512, embedding_dim=256, commitment_cost=1.0, 
                 decay=0.99, epsilon=1e-5):
        super(VectorQuantizer, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon
        
        # Initialize codebook
        self.register_buffer('embedding', torch.randn(embedding_dim, num_embeddings))
        self.register_buffer('cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('embedding_avg', torch.zeros(embedding_dim, num_embeddings))
        
    def forward(self, inputs):
        # inputs: (B, d, n) - reshape to (B*n, d) for quantization
        B, d, n = inputs.shape
        flat_input = inputs.permute(0, 2, 1).contiguous()  # (B, n, d)
        flat_input = flat_input.reshape(-1, d)  # (B*n, d)
        
        # Calculate distances to codebook entries
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding**2, dim=0, keepdim=True)
                    - 2 * torch.matmul(flat_input, self.embedding))  # (B*n, num_embeddings)
        
        # Find nearest codebook entry
        encoding_indices = torch.argmin(distances, dim=1)  # (B*n,)
        
        # Quantize: replace with nearest codebook entry
        quantized = self.embedding[:, encoding_indices].t()  # (B*n, d)
        quantized = quantized.reshape(B, n, d).permute(0, 2, 1)  # (B, d, n)
        
        # Straight-through estimator: use quantized in forward, gradients pass through inputs
        quantized_st = inputs + (quantized - inputs).detach()
        
        # Commitment loss: encourage inputs to be close to quantized codes
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        loss = self.commitment_cost * e_latent_loss
        
        # EMA update (only during training)
        # EMA update (only during training)
        if self.training:
            with torch.no_grad():  # Critical: wrap entire EMA update
                # Update cluster sizes and embedding averages
                encodings = F.one_hot(encoding_indices, self.num_embeddings).float()  # (B*n, num_embeddings)
                
                # Detach flat_input before using in EMA updates
                flat_input_detached = flat_input.detach()
                
                # Update cluster size
                self.cluster_size.mul_(self.decay).add_(encodings.sum(0), alpha=1 - self.decay)
                
                # Update embedding averages (using detached input)
                embed_sum = flat_input_detached.t() @ encodings  # (d, num_embeddings)
                self.embedding_avg.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
                
                # Update codebook entries
                n_clusters = self.cluster_size.sum()
                cluster_size = (
                    (self.cluster_size + self.epsilon) / 
                    (n_clusters + self.num_embeddings * self.epsilon) * 
                    n_clusters
                )
                embed_normalized = self.embedding_avg / cluster_size.unsqueeze(0)
                self.embedding.copy_(embed_normalized)
        
        # Reshape encoding_indices back to (B, n)
        encoding_indices = encoding_indices.reshape(B, n)
        
        return quantized_st, encoding_indices, loss


class ResidualVectorQuantizer(nn.Module):
    """
    Residual Vector Quantization (RVQ) with V+1 quantization layers.
    Implements hierarchical quantization as described in MoMask paper.
    """
    def __init__(self, num_quantizers=6, num_embeddings=512, embedding_dim=256, 
                 commitment_cost=1.0, decay=0.99, quantization_dropout=0.2):
        super(ResidualVectorQuantizer, self).__init__()
        self.num_quantizers = num_quantizers  # V+1 total layers (including base)
        self.quantization_dropout = quantization_dropout
        
        # Create V+1 quantizers
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                commitment_cost=commitment_cost,
                decay=decay
            ) for _ in range(num_quantizers)
        ])
    
    def forward(self, inputs, return_tokens=True):
        """
        Forward pass through residual quantization.
        
        Args:
            inputs: (B, d, n) - continuous latent sequence from encoder
            return_tokens: if True, return token indices; if False, only return quantized codes
        
        Returns:
            quantized: (B, d, n) - sum of all quantized codes
            tokens: List of (B, n) token sequences, one per layer
            commitment_loss: scalar - sum of commitment losses from all layers
        """
        B, d, n = inputs.shape
        
        # Initialize residual with input
        residual = inputs  # r^0 = b̃
        quantized_codes = []
        tokens = []
        commitment_losses = []
        
        # Determine how many layers to use (quantization dropout during training)
        num_active_layers = self.num_quantizers
        if self.training and self.quantization_dropout > 0:
            # Randomly disable last 0 to V layers
            if torch.rand(1).item() < self.quantization_dropout:
                num_active_layers = torch.randint(0, self.num_quantizers, (1,)).item() + 1
        
        # Quantize through each layer
        for v in range(num_active_layers):
            # Quantize current residual: b^v = Q(r^v)
            quantized, token_indices, loss = self.quantizers[v](residual)
            
            quantized_codes.append(quantized)
            tokens.append(token_indices)
            commitment_losses.append(loss)
            
            # Compute next residual: r^{v+1} = r^v - b^v
            if v < num_active_layers - 1:
                residual = residual - quantized
        
        # Pad with zeros if fewer layers were used
        while len(quantized_codes) < self.num_quantizers:
            quantized_codes.append(torch.zeros_like(inputs))
            tokens.append(torch.zeros((B, n), dtype=torch.long, device=inputs.device))
        
        # Sum all quantized codes: Σ_{v=0}^V b^v
        quantized = sum(quantized_codes)
        
        # Total commitment loss
        commitment_loss = sum(commitment_losses)
        
        if return_tokens:
            return quantized, tokens, commitment_loss
        else:
            return quantized, commitment_loss
    
    def quantize_from_tokens(self, tokens):
        """
        Reconstruct quantized codes from token indices.
        
        Args:
            tokens: List of (B, n) token sequences, one per layer
        
        Returns:
            quantized: (B, d, n) - sum of all quantized codes
        """
        quantized_codes = []
        
        for v, token_seq in enumerate(tokens):
            B, n = token_seq.shape
            d = self.quantizers[v].embedding.shape[0]
            
            # Lookup codebook entries
            # token_seq: (B, n) with indices in [0, num_embeddings-1]
            # embedding: (d, num_embeddings)
            # We want: (B, d, n)
            flat_tokens = token_seq.reshape(-1)  # (B*n,)
            quantized_flat = self.quantizers[v].embedding[:, flat_tokens]  # (d, B*n)
            quantized = quantized_flat.reshape(d, B, n).permute(1, 0, 2)  # (B, d, n)
            
            quantized_codes.append(quantized)
        
        # Sum all quantized codes
        quantized = sum(quantized_codes)
        return quantized


class RVQVAE(nn.Module):
    """
    Complete Residual VQ-VAE model combining encoder, RVQ, and decoder.
    """
    def __init__(self, input_dim, output_dim, latent_dim=256, downsampling_ratio=4,
                 num_layers=4, hidden_dim=512, num_quantizers=6, num_embeddings=512,
                 commitment_cost=1.0, decay=0.99, quantization_dropout=0.2):
        super(RVQVAE, self).__init__()
        
        self.encoder = MotionEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            downsampling_ratio=downsampling_ratio,
            num_layers=num_layers,
            hidden_dim=hidden_dim
        )
        
        self.rvq = ResidualVectorQuantizer(
            num_quantizers=num_quantizers,
            num_embeddings=num_embeddings,
            embedding_dim=latent_dim,
            commitment_cost=commitment_cost,
            decay=decay,
            quantization_dropout=quantization_dropout
        )
        
        self.decoder = MotionDecoder(
            output_dim=output_dim,
            latent_dim=latent_dim,
            downsampling_ratio=downsampling_ratio,
            num_layers=num_layers,
            hidden_dim=hidden_dim
        )
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.downsampling_ratio = downsampling_ratio
        self.num_quantizers = num_quantizers
    
    def forward(self, x, return_tokens=True):
        """
        Forward pass through RVQ-VAE.
        
        Args:
            x: (B, D_POSE, N) - input motion sequence
            return_tokens: if True, return token sequences
        
        Returns:
            reconstructed: (B, D_POSE, N) - reconstructed motion
            tokens: List of (B, n) token sequences (if return_tokens=True)
            commitment_loss: scalar - commitment loss from RVQ
        """
        # Encode
        latent = self.encoder(x)  # (B, d, n)
        
        # Quantize
        quantized, tokens, commitment_loss = self.rvq(latent, return_tokens=return_tokens)
        
        # Decode
        reconstructed = self.decoder(quantized)  # (B, D_POSE, N)
        
        if return_tokens:
            return reconstructed, tokens, commitment_loss
        else:
            return reconstructed, commitment_loss
    
    def encode_to_tokens(self, x):
        """
        Encode motion to discrete tokens without decoding.
        
        Args:
            x: (B, D_POSE, N) - input motion sequence
        
        Returns:
            tokens: List of (B, n) token sequences
        """
        latent = self.encoder(x)  # (B, d, n)
        _, tokens, _ = self.rvq(latent, return_tokens=True)
        return tokens
    
    def decode_from_tokens(self, tokens):
        """
        Decode discrete tokens back to motion.
        
        Args:
            tokens: List of (B, n) token sequences
        
        Returns:
            reconstructed: (B, D_POSE, N) - reconstructed motion
        """
        quantized = self.rvq.quantize_from_tokens(tokens)  # (B, d, n)
        reconstructed = self.decoder(quantized)  # (B, D_POSE, N)
        return reconstructed


def compute_output_length(model, seq_len):
    """
    Compute the actual downsampled length by running a dummy forward on CPU.
    """
    model.eval()
    model.to('cpu')
    dummy_input = torch.randn(1, model.input_dim, seq_len)
    with torch.no_grad():
        output = model(dummy_input)
        return output.shape[-1]

def encode_motion(features, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Encode the (N, D_POSE) features to latent (n, d).
    Returns: latent_np (n, d) as numpy array.
    """
    model.eval()
    model.to(device)
    
    # Prepare input: (1, D_POSE, N)
    N, D = features.shape
    x = torch.from_numpy(features.T).unsqueeze(0).float().to(device)  # (1, D, N)
    
    with torch.no_grad():
        if isinstance(model, RVQVAE):
            # For RVQVAE, encode to tokens first, then get quantized latents
            tokens = model.encode_to_tokens(x)
            quantized = model.rvq.quantize_from_tokens(tokens)
            latent_np = quantized.squeeze(0).cpu().numpy().T  # (n, d)
        else:
            # For regular encoder
            latent = model(x)  # (1, d, n)
            latent_np = latent.squeeze(0).cpu().numpy().T  # (n, d)
    
    return latent_np


def decode_motion(latent, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Decode the (n, d) latent to motion features (N, D_POSE).
    Returns: motion_np (N, D_POSE) as numpy array.
    """
    model.eval()
    model.to(device)
    
    # Prepare input: (1, d, n)
    n, d = latent.shape
    x = torch.from_numpy(latent.T).unsqueeze(0).float().to(device)  # (1, d, n)
    
    with torch.no_grad():
        if isinstance(model, RVQVAE):
            # For RVQVAE, use decoder directly
            decoded = model.decoder(x)  # (1, D_POSE, N)
        else:
            # For regular decoder
            decoded = model(x)  # (1, D_POSE, N)
        motion_np = decoded.squeeze(0).cpu().numpy().T  # (N, D_POSE)
    
    return motion_np


def encode_motion_to_tokens(features, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Encode motion to discrete tokens using RVQVAE.
    
    Args:
        features: (N, D_POSE) numpy array
        model: RVQVAE model
        device: device to run on
    
    Returns:
        tokens: List of (n,) numpy arrays, one per quantization layer
    """
    if not isinstance(model, RVQVAE):
        raise ValueError("Model must be RVQVAE for token encoding")
    
    model.eval()
    model.to(device)
    
    # Prepare input: (1, D_POSE, N)
    N, D = features.shape
    x = torch.from_numpy(features.T).unsqueeze(0).float().to(device)  # (1, D, N)
    
    with torch.no_grad():
        tokens = model.encode_to_tokens(x)  # List of (1, n) tensors
        tokens_np = [t.squeeze(0).cpu().numpy() for t in tokens]  # List of (n,) arrays
    
    return tokens_np


def decode_tokens_to_motion(tokens, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Decode discrete tokens back to motion using RVQVAE.
    
    Args:
        tokens: List of (n,) numpy arrays, one per quantization layer
        model: RVQVAE model
        device: device to run on
    
    Returns:
        motion: (N, D_POSE) numpy array
    """
    if not isinstance(model, RVQVAE):
        raise ValueError("Model must be RVQVAE for token decoding")
    
    model.eval()
    model.to(device)
    
    # Prepare tokens: List of (1, n) tensors
    tokens_tensor = [torch.from_numpy(t).unsqueeze(0).long().to(device) for t in tokens]
    
    with torch.no_grad():
        reconstructed = model.decode_from_tokens(tokens_tensor)  # (1, D_POSE, N)
        motion_np = reconstructed.squeeze(0).cpu().numpy().T  # (N, D_POSE)
    
    return motion_np


def mean_flat(tensor: torch.Tensor, mask=None):
    """
    Take the mean over all non-batch dimensions, optionally with masking.
    
    Args:
        tensor: (B, D, T) or (B, T, D) tensor
        mask: (B, T) optional mask for valid frames (True = valid, False = padding)
    
    Returns:
        Scalar mean loss
    """
    if mask is None:
        return tensor.mean()
    else:
        # Ensure mask is correct shape
        if tensor.dim() == 3:
            # (B, D, T) -> need (B, 1, T) mask
            if mask.dim() == 2:
                mask = mask.unsqueeze(1)  # (B, T) -> (B, 1, T)
            elif mask.dim() == 1:
                mask = mask.unsqueeze(0).unsqueeze(0)  # (T,) -> (1, 1, T)
        
        # Compute masked mean
        denom = mask.sum() * tensor.shape[1] if tensor.dim() == 3 else mask.sum()
        loss = (tensor * mask).sum() / (denom + 1e-8)
        return loss


def compute_rvq_loss(reconstructed, target, commitment_loss, 
                     lambda_global=1.5, lambda_commit=0.02, lambda_vel=2.0,
                     mask=None, use_smooth_l1=True):
    """
    Compute multi-component RVQ-VAE training loss (SnapMoGen style).
    
    Loss = loss_rec + lambda_global * loss_global + lambda_commit * loss_commit + lambda_vel * loss_vel
    
    Args:
        reconstructed: (B, D_POSE, N) - reconstructed motion
        target: (B, D_POSE, N) - target motion
        commitment_loss: scalar - commitment loss from RVQ
        lambda_global: weight for global/root loss (default 1.5)
        lambda_commit: weight for commitment loss (default 0.02, SnapMoGen style)
        lambda_vel: weight for velocity loss (default 2.0)
        mask: (B, N) optional mask for valid frames (True = valid, False = padding)
        use_smooth_l1: whether to use SmoothL1Loss (default True)
    
    Returns:
        total_loss: scalar
        loss_dict: dict with individual loss components
    """
    # Choose loss function
    if use_smooth_l1:
        loss_fn = F.smooth_l1_loss
    else:
        loss_fn = F.l1_loss
    
    # Reconstruction loss (full motion)
    if mask is not None:
        # Masked loss: only compute on valid frames
        loss_rec = mean_flat(
            loss_fn(reconstructed, target, reduction='none'),
            mask=mask
        )
    else:
        loss_rec = loss_fn(reconstructed, target)
    
    # Global loss (first 4 dims: root rotation velocity, root linear velocity X/Z, root height)
    if mask is not None:
        loss_global = mean_flat(
            loss_fn(reconstructed[..., :4, :], target[..., :4, :], reduction='none'),
            mask=mask
        )
    else:
        loss_global = loss_fn(reconstructed[..., :4, :], target[..., :4, :])
    
    # Velocity loss (temporal consistency)
    # Compute velocity: diff along time dimension (last dim)
    if reconstructed.shape[-1] > 1:  # Has time dimension
        pred_vel = reconstructed[..., 1:] - reconstructed[..., :-1]  # (B, D, N-1)
        target_vel = target[..., 1:] - target[..., :-1]  # (B, D, N-1)
        
        # Use first 148 dims for velocity loss (SnapMoGen style, adjust if needed)
        # Or use all dims if feature dim < 148
        vel_dim = min(148, reconstructed.shape[1])
        
        if mask is not None:
            # Adjust mask for velocity (one less frame)
            vel_mask = mask[:, 1:]  # (B, N-1)
            loss_vel = mean_flat(
                loss_fn(pred_vel[..., :vel_dim, :], target_vel[..., :vel_dim, :], reduction='none'),
                mask=vel_mask
            )
        else:
            loss_vel = loss_fn(pred_vel[..., :vel_dim, :], target_vel[..., :vel_dim, :])
    else:
        loss_vel = torch.tensor(0.0, device=reconstructed.device)
    
    # Total loss
    total_loss = loss_rec + \
                 lambda_global * loss_global + \
                 lambda_commit * commitment_loss + \
                 lambda_vel * loss_vel
    
    loss_dict = {
        'loss_rec': loss_rec.item() if isinstance(loss_rec, torch.Tensor) else loss_rec,
        'loss_global': loss_global.item() if isinstance(loss_global, torch.Tensor) else loss_global,
        'loss_vel': loss_vel.item() if isinstance(loss_vel, torch.Tensor) else loss_vel,
        'loss_commit': commitment_loss.item() if isinstance(commitment_loss, torch.Tensor) else commitment_loss
    }
    
    return total_loss, loss_dict

def load_rvq_vae(checkpoint_path, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Load trained RVQVAE model from checkpoint.
    
    Args:
        checkpoint_path: Path to RVQVAE checkpoint (.pth file)
        device: Device to load model on
    
    Returns:
        model: RVQVAE model
        config: Dictionary with model configuration
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract config from checkpoint
    if 'config' in checkpoint:
        config = checkpoint['config']
    else:
        print("Warning: No config found in checkpoint, using defaults")
        config = {}
    
    # Get model parameters from config or use defaults
    input_dim = config.get('input_dim', config.get('D_POSE', 256))
    output_dim = config.get('output_dim', config.get('D_POSE', 256))
    latent_dim = config.get('latent_dim', 256)
    downsampling_ratio = config.get('downsampling_ratio', 4)
    num_layers = config.get('num_layers', 4)
    hidden_dim = config.get('hidden_dim', 512)
    num_quantizers = config.get('num_quantizers', 6)
    num_embeddings = config.get('num_embeddings', 512)
    commitment_cost = config.get('commitment_cost', 1.0)
    decay = config.get('decay', 0.99)
    quantization_dropout = config.get('quantization_dropout', 0.2)
    
    # Create model
    model = RVQVAE(
        input_dim=input_dim,
        output_dim=output_dim,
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
    
    # Load state dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model, config


def load_trained_tokenizer(encoder_path, decoder_path=None, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Load trained encoder (and optionally decoder) from checkpoint files.
    
    Args:
        encoder_path: Path to encoder checkpoint (.pth file)
        decoder_path: Optional path to decoder checkpoint (.pth file)
        device: Device to load models on
    
    Returns:
        encoder: MotionEncoder model
        decoder: MotionDecoder model (if decoder_path provided) or None
        config: Dictionary with model configuration
    """
    checkpoint = torch.load(encoder_path, map_location=device)
    
    # Extract config from checkpoint
    if 'config' in checkpoint:
        config = checkpoint['config']
        D_POSE = config.get('D_POSE', config.get('input_dim', 256))
        latent_dim = config.get('latent_dim', 256)
        downsampling_ratio = config.get('downsampling_ratio', 4)
        num_layers = config.get('num_layers', 4)
        hidden_dim = config.get('hidden_dim', 512)
    else:
        # Try to infer from state dict
        print("Warning: No config found in checkpoint, using defaults")
        D_POSE = 256  # Default, will need to be set correctly
        latent_dim = 256
        downsampling_ratio = 4
        num_layers = 4
        hidden_dim = 512
        config = {}
    
    # Load encoder
    encoder = MotionEncoder(
        input_dim=D_POSE,
        latent_dim=latent_dim,
        downsampling_ratio=downsampling_ratio,
        num_layers=num_layers,
        hidden_dim=hidden_dim
    )
    
    if 'encoder_state_dict' in checkpoint:
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
    elif 'state_dict' in checkpoint:
        encoder.load_state_dict(checkpoint['state_dict'])
    else:
        encoder.load_state_dict(checkpoint)
    
    encoder.to(device)
    encoder.eval()
    
    # Load decoder if provided
    decoder = None
    if decoder_path is not None:
        decoder_checkpoint = torch.load(decoder_path, map_location=device)
        decoder = MotionDecoder(
            output_dim=D_POSE,
            latent_dim=latent_dim,
            downsampling_ratio=downsampling_ratio,
            num_layers=num_layers,
            hidden_dim=hidden_dim
        )
        
        if 'decoder_state_dict' in decoder_checkpoint:
            decoder.load_state_dict(decoder_checkpoint['decoder_state_dict'])
        elif 'state_dict' in decoder_checkpoint:
            decoder.load_state_dict(decoder_checkpoint['state_dict'])
        else:
            decoder.load_state_dict(decoder_checkpoint)
        
        decoder.to(device)
        decoder.eval()
    
    return encoder, decoder, config


def main(input_npz='normalized_pose_features.npz', output_npz='encoded_latent.npz', 
         encoder_path=None, decoder_path=None, rvq_vae_path=None, use_tokens=False):
    """
    Load normalized D_POSE and encode using encoder or RVQ-VAE.
    
    Options:
    - If rvq_vae_path is provided: Use RVQ-VAE to encode to discrete tokens
    - If encoder_path is provided: Use regular encoder-decoder
    - Otherwise: Use untrained encoder (for testing)
    
    Args:
        use_tokens: If True and using RVQ-VAE, save discrete tokens instead of continuous latents
    """
    # Load input
    data = np.load(input_npz)
    d_pose = data['d_pose']  # (N, D_POSE)
    N, D_POSE = d_pose.shape
    print(f"Loaded motion features: shape {d_pose.shape}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load or create model
    if rvq_vae_path is not None:
        # Use RVQ-VAE
        print(f"Loading RVQ-VAE from {rvq_vae_path}...")
        model, config = load_rvq_vae(rvq_vae_path, device)
        print(f"Loaded RVQ-VAE: D_POSE={D_POSE}, num_quantizers={model.num_quantizers}")
        
        # Encode to tokens
        if use_tokens:
            tokens = encode_motion_to_tokens(d_pose, model, device)
            print(f"Encoded to {len(tokens)} token sequences:")
            for v, t in enumerate(tokens):
                print(f"  Layer {v}: shape {t.shape}, range [{t.min()}, {t.max()}]")
            
            # Decode to verify
            print("\nDecoding tokens to verify reconstruction...")
            reconstructed = decode_tokens_to_motion(tokens, model, device)
            print(f"Reconstructed motion: shape {reconstructed.shape}")
            
            # Compute reconstruction error
            mse = np.mean((d_pose - reconstructed) ** 2)
            mae = np.mean(np.abs(d_pose - reconstructed))
            print(f"Reconstruction MSE: {mse:.6f}, MAE: {mae:.6f}")
            
            # Save tokens
            save_dict = {
                'tokens': tokens,
                'num_layers': len(tokens),
                'n': tokens[0].shape[0],
                'num_embeddings': config.get('num_embeddings', 512),
                'original_N': N,
                'original_D': D_POSE,
                'frame_time': data.get('frame_time', 1/30.0)
            }
            if 'reconstructed' in locals():
                save_dict['reconstructed'] = reconstructed
                save_dict['reconstruction_mse'] = mse
                save_dict['reconstruction_mae'] = mae
            
            np.savez(output_npz, **save_dict)
            print(f"\nSaved tokens to {output_npz}")
            print("Load example: data = np.load('encoded_latent.npz'); tokens = data['tokens']")
        else:
            # Encode to continuous latent (quantized)
            r0 = encode_motion(d_pose, model, device)
            print(f"Encoded to quantized latent r^0: shape {r0.shape}")
            
            # Decode to verify
            reconstructed = decode_motion(r0, model, device)
            print(f"Reconstructed motion: shape {reconstructed.shape}")
            
            mse = np.mean((d_pose - reconstructed) ** 2)
            print(f"Reconstruction MSE: {mse:.6f}")
            
            save_dict = {
                'r0': r0,
                'n': r0.shape[0],
                'd': r0.shape[1],
                'downsampling_ratio': config.get('downsampling_ratio', 4),
                'original_N': N,
                'original_D': D_POSE,
                'frame_time': data.get('frame_time', 1/30.0),
                'reconstructed': reconstructed,
                'reconstruction_mse': mse
            }
            np.savez(output_npz, **save_dict)
            print(f"\nSaved quantized latent to {output_npz}")
    
    elif encoder_path is not None:
        # Use regular encoder-decoder
        print(f"Loading trained encoder from {encoder_path}...")
        encoder, decoder, config = load_trained_tokenizer(encoder_path, decoder_path)
        downsampling_ratio = config.get('downsampling_ratio', 4)
        latent_dim = config.get('latent_dim', 256)
        print(f"Loaded encoder: D_POSE={D_POSE}, latent_dim={latent_dim}, downsampling={downsampling_ratio}")
        
        # Compute actual expected_n using dummy forward
        expected_n = compute_output_length(encoder, N)
        print(f"Computed downsampled length: {expected_n} (nominal {N // downsampling_ratio})")
        
        # Encode
        r0 = encode_motion(d_pose, encoder, device)
        print(f"Encoded to r^0: shape {r0.shape} (n={r0.shape[0]}, d={r0.shape[1]})")
        assert r0.shape[0] == expected_n, f"Downsampling mismatch: got {r0.shape[0]}, expected {expected_n}"
        
        # Optionally decode to verify reconstruction
        if decoder is not None:
            print("\nDecoding to verify reconstruction...")
            reconstructed = decode_motion(r0, decoder, device)
            print(f"Reconstructed motion: shape {reconstructed.shape}")
            
            # Compute reconstruction error
            mse = np.mean((d_pose - reconstructed) ** 2)
            print(f"Reconstruction MSE: {mse:.6f}")
        
        # Save encoded latent
        save_dict = {
            'r0': r0,
            'n': r0.shape[0],
            'd': r0.shape[1],
            'downsampling_ratio': downsampling_ratio,
            'original_N': N,
            'original_D': D_POSE,
            'frame_time': data.get('frame_time', 1/30.0)
        }
        
        if decoder is not None:
            save_dict['reconstructed'] = reconstructed
            save_dict['reconstruction_mse'] = mse
        
        np.savez(output_npz, **save_dict)
        print(f"\nSaved encoded latent r^0 to {output_npz}")
        print("Next step: Quantization Q(r^0) to discrete tokens using codebook C.")
        print("Load example: data = np.load('encoded_latent.npz'); r0 = data['r0']")
    
    else:
        # Use untrained encoder (for testing)
        print("Using untrained encoder (for testing only)")
        downsampling_ratio = 4
        latent_dim = 256
        encoder = MotionEncoder(input_dim=D_POSE, downsampling_ratio=downsampling_ratio)
        decoder = None
        
        # Compute actual expected_n using dummy forward
        expected_n = compute_output_length(encoder, N)
        print(f"Computed downsampled length: {expected_n} (nominal {N // downsampling_ratio})")
        
        # Encode
        r0 = encode_motion(d_pose, encoder, device)
        print(f"Encoded to r^0: shape {r0.shape} (n={r0.shape[0]}, d={r0.shape[1]})")
        
        save_dict = {
            'r0': r0,
            'n': r0.shape[0],
            'd': r0.shape[1],
            'downsampling_ratio': downsampling_ratio,
            'original_N': N,
            'original_D': D_POSE,
            'frame_time': data.get('frame_time', 1/30.0)
        }
        np.savez(output_npz, **save_dict)
        print(f"\nSaved encoded latent r^0 to {output_npz}")
        print("Note: Using untrained encoder. Train tokenizer first for better results.")
        print("Next step: Quantization Q(r^0) to discrete tokens using codebook C.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Encode normalized D_POSE using Encoder or RVQ-VAE. "
                    "Supports encoding to continuous latents or discrete tokens."
    )
    parser.add_argument("--input_npz", default="normalized_pose_features.npz",
                        help="Path to normalized features .npz.")
    parser.add_argument("--output_npz", default="encoded_latent.npz",
                        help="Path to save encoded latent/tokens .npz.")
    parser.add_argument("--encoder_path", default=None,
                        help="Path to trained encoder checkpoint (.pth file). If None, uses untrained encoder.")
    parser.add_argument("--decoder_path", default=None,
                        help="Path to trained decoder checkpoint (.pth file). If provided, will decode to verify reconstruction.")
    parser.add_argument("--rvq_vae_path", default=None,
                        help="Path to trained RVQ-VAE checkpoint (.pth file). If provided, uses RVQ-VAE instead of encoder-decoder.")
    parser.add_argument("--use_tokens", action="store_true",
                        help="If using RVQ-VAE, save discrete tokens instead of continuous latents.")
    args = parser.parse_args()
    main(args.input_npz, args.output_npz, args.encoder_path, args.decoder_path, 
         args.rvq_vae_path, args.use_tokens)