import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
# from torchsummary import summary  # Optional: for model summary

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
        decoded = model(x)  # (1, D_POSE, N)
        motion_np = decoded.squeeze(0).cpu().numpy().T  # (N, D_POSE)
    
    return motion_np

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
         encoder_path=None, decoder_path=None):
    """
    Load normalized D_POSE, encode to r^0 (n x d) using trained or untrained encoder.
    
    If encoder_path is provided, load a trained encoder. Otherwise, use untrained encoder.
    Optionally, decode back to motion to verify reconstruction quality.
    """
    # Load input
    data = np.load(input_npz)
    d_pose = data['d_pose']  # (N, D_POSE)
    N, D_POSE = d_pose.shape
    print(f"Loaded motion features: shape {d_pose.shape}")
    
    # Load or create encoder
    if encoder_path is not None:
        print(f"Loading trained encoder from {encoder_path}...")
        encoder, decoder, config = load_trained_tokenizer(encoder_path, decoder_path)
        downsampling_ratio = config.get('downsampling_ratio', 4)
        latent_dim = config.get('latent_dim', 256)
        print(f"Loaded encoder: D_POSE={D_POSE}, latent_dim={latent_dim}, downsampling={downsampling_ratio}")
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
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
    torch.save(encoder.state_dict(), output_npz.replace('.npz', '_encoder.pth'))
    save_dict = {
        'r0': r0,
        'n': r0.shape[0],
        'd': r0.shape[1],
        'downsampling_ratio': downsampling_ratio,
        'original_N': N,
        'original_D': D_POSE,
        'frame_time': data['frame_time']
    }
    
    if decoder is not None:
        save_dict['reconstructed'] = reconstructed
        save_dict['reconstruction_mse'] = mse
    
    np.savez(output_npz, **save_dict)
    
    print(f"\nSaved encoded latent r^0 to {output_npz}")
    if decoder is None:
        print("Note: Using untrained encoder. Train tokenizer first for better results.")
    print("Next step: Quantization Q(r^0) to discrete tokens using codebook C.")
    print("Load example: data = np.load('encoded_latent.npz'); r0 = data['r0']")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode normalized D_POSE to latent r^0 using Conv1D Encoder.")
    parser.add_argument("--input_npz", default="normalized_pose_features.npz",
                        help="Path to normalized features .npz.")
    parser.add_argument("--output_npz", default="encoded_latent.npz",
                        help="Path to save encoded latent .npz.")
    parser.add_argument("--encoder_path", default=None,
                        help="Path to trained encoder checkpoint (.pth file). If None, uses untrained encoder.")
    parser.add_argument("--decoder_path", default=None,
                        help="Path to trained decoder checkpoint (.pth file). If provided, will decode to verify reconstruction.")
    args = parser.parse_args()
    main(args.input_npz, args.output_npz, args.encoder_path, args.decoder_path)