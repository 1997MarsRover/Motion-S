#!/usr/bin/env python3
"""
Inference Template for ASL Motion Generation Competition.

This is the template inference script that participants should customize
for their model architecture.

Usage:
    python inference_template.py \
        --model_path /path/to/your/model.pth \
        --test_csv /kaggle/input/test.csv \
        --output_csv /kaggle/working/submission.csv \
        --device cuda \
        --seed 42

Required Model Interface:
    Your model must implement a `generate` method that takes text prompts
    and returns a dictionary of token tensors.
"""

import argparse
import csv
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Optional


# =============================================================================
# MODEL DEFINITION - CUSTOMIZE THIS SECTION
# =============================================================================

class YourBaseTransformer(nn.Module):
    """
    PLACEHOLDER: Replace with your actual base transformer model.
    
    This model generates base layer tokens from text.
    """
    def __init__(self, vocab_size: int = 512, d_model: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        # TODO: Add your model architecture
        
    def generate(
        self, 
        texts: List[str], 
        max_length: int = 150,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Generate base tokens from text prompts.
        
        Args:
            texts: List of text prompts
            max_length: Maximum sequence length
            temperature: Sampling temperature
            
        Returns:
            base_tokens: (B, T) tensor of token IDs
        """
        # TODO: Implement your generation logic
        B = len(texts)
        # Placeholder: return random tokens (replace with actual generation)
        return torch.randint(0, self.vocab_size, (B, max_length))


class YourResidualTransformer(nn.Module):
    """
    PLACEHOLDER: Replace with your actual residual transformer model.
    
    This model generates residual layer tokens conditioned on base tokens.
    """
    def __init__(self, vocab_size: int = 512, num_layers: int = 5):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        # TODO: Add your model architecture
        
    def generate(
        self, 
        base_tokens: torch.Tensor,
        max_length: int = 150
    ) -> Dict[str, torch.Tensor]:
        """
        Generate residual tokens conditioned on base tokens.
        
        Args:
            base_tokens: (B, T) base layer tokens
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with 'residual_1' through 'residual_5' tensors
        """
        B, T = base_tokens.shape
        # TODO: Implement your residual generation logic
        # Placeholder: return zeros (replace with actual generation)
        return {
            f'residual_{i}': torch.zeros(B, T, dtype=torch.long)
            for i in range(1, self.num_layers + 1)
        }


class MotionGenerationModel(nn.Module):
    """
    Combined model wrapper for motion generation.
    
    Wraps base transformer + optional residual transformer.
    """
    def __init__(
        self,
        base_transformer: nn.Module,
        residual_transformer: Optional[nn.Module] = None,
        vocab_size: int = 512
    ):
        super().__init__()
        self.base_transformer = base_transformer
        self.residual_transformer = residual_transformer
        self.vocab_size = vocab_size
    
    def generate(
        self,
        texts: List[str],
        max_length: int = 150,
        temperature: float = 1.0,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Generate all motion tokens from text prompts.
        
        Args:
            texts: List of text prompts (sentences or glosses)
            max_length: Maximum token sequence length
            temperature: Sampling temperature
            
        Returns:
            Dictionary with:
                - 'base_tokens': (B, T) base layer tokens
                - 'residual_1' through 'residual_5': (B, T) residual tokens
        """
        # Generate base tokens
        base_tokens = self.base_transformer.generate(
            texts,
            max_length=max_length,
            temperature=temperature
        )
        
        # Generate residual tokens
        if self.residual_transformer is not None:
            residuals = self.residual_transformer.generate(
                base_tokens,
                max_length=max_length
            )
        else:
            # Pad with zeros if no residual model
            B, T = base_tokens.shape
            residuals = {
                f'residual_{i}': torch.zeros(B, T, dtype=torch.long, device=base_tokens.device)
                for i in range(1, 6)
            }
        
        return {
            'base_tokens': base_tokens,
            **residuals
        }


# =============================================================================
# LOADING FUNCTION - CUSTOMIZE THIS SECTION
# =============================================================================

def load_model(
    model_path: str,
    residual_model_path: Optional[str],
    device: str
) -> MotionGenerationModel:
    """
    Load your trained model(s).
    
    CUSTOMIZE THIS FUNCTION for your model architecture and checkpoint format.
    
    Args:
        model_path: Path to base transformer checkpoint
        residual_model_path: Optional path to residual transformer checkpoint
        device: Device to load model on
        
    Returns:
        MotionGenerationModel ready for inference
    """
    # Load base transformer checkpoint
    print(f"Loading base model from {model_path}")
    base_checkpoint = torch.load(model_path, map_location=device)
    
    # TODO: Extract config from your checkpoint
    # config = base_checkpoint.get('config', {})
    vocab_size = 512  # base_checkpoint['config']['vocab_size']
    d_model = 512     # base_checkpoint['config']['d_model']
    
    # Initialize base transformer
    base_transformer = YourBaseTransformer(
        vocab_size=vocab_size,
        d_model=d_model
    )
    
    # Load weights
    # base_transformer.load_state_dict(base_checkpoint['model_state_dict'])
    base_transformer.to(device)
    base_transformer.eval()
    
    # Load residual transformer (if provided)
    residual_transformer = None
    if residual_model_path and Path(residual_model_path).exists():
        print(f"Loading residual model from {residual_model_path}")
        res_checkpoint = torch.load(residual_model_path, map_location=device)
        
        residual_transformer = YourResidualTransformer(
            vocab_size=vocab_size,
            num_layers=5
        )
        # residual_transformer.load_state_dict(res_checkpoint['model_state_dict'])
        residual_transformer.to(device)
        residual_transformer.eval()
    
    # Wrap in combined model
    model = MotionGenerationModel(
        base_transformer=base_transformer,
        residual_transformer=residual_transformer,
        vocab_size=vocab_size
    )
    
    return model


# =============================================================================
# INFERENCE LOGIC - NO CHANGES NEEDED
# =============================================================================

def tokens_to_string(tokens: torch.Tensor) -> str:
    """Convert token tensor to space-separated string."""
    if tokens.dim() == 2:
        tokens = tokens[0]  # Take first batch item
    return ' '.join(map(str, tokens.cpu().numpy().tolist()))


def run_inference(
    model: nn.Module,
    test_csv: str,
    output_csv: str,
    device: str,
    seed: int = 42,
    batch_size: int = 1,
    max_length: int = 150,
    temperature: float = 1.0,
    use_gloss: bool = False
):
    """
    Run inference on test set and generate submission.
    
    Args:
        model: Model with generate() method
        test_csv: Path to test.csv
        output_csv: Path to save submission.csv
        device: Device string
        seed: Random seed
        batch_size: Batch size for inference
        max_length: Maximum token sequence length
        temperature: Sampling temperature
        use_gloss: Use gloss column instead of sentence
    """
    # Set seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Load test data
    test_data = []
    with open(test_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_data.append({
                'id': row['id'],
                'text': row['gloss'] if use_gloss else row['sentence']
            })
    
    print(f"Loaded {len(test_data)} test samples")
    print(f"Using {'gloss' if use_gloss else 'sentence'} as input")
    
    # Run inference
    results = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(test_data), batch_size), desc="Generating"):
            batch = test_data[i:i + batch_size]
            texts = [item['text'] for item in batch]
            ids = [item['id'] for item in batch]
            
            # Generate tokens
            outputs = model.generate(
                texts=texts,
                max_length=max_length,
                temperature=temperature
            )
            
            # Process each sample in batch
            for j, sample_id in enumerate(ids):
                result = {'id': sample_id}
                
                # Extract tokens for this sample
                for key in ['base_tokens', 'residual_1', 'residual_2', 
                           'residual_3', 'residual_4', 'residual_5']:
                    if key in outputs:
                        tokens = outputs[key]
                        if tokens.dim() == 2:
                            tokens = tokens[j]
                        result[key] = tokens_to_string(tokens)
                    else:
                        # Pad with zeros if layer not generated
                        result[key] = ' '.join(['0'] * max_length)
                
                results.append(result)
    
    # Write submission CSV
    fieldnames = ['id', 'base_tokens', 'residual_1', 'residual_2', 
                  'residual_3', 'residual_4', 'residual_5']
    
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\n✓ Submission saved to {output_csv}")
    print(f"  Total samples: {len(results)}")
    
    # Validate output
    print("\nSample output (first 2 rows):")
    for row in results[:2]:
        print(f"  ID: {row['id']}")
        base_preview = ' '.join(row['base_tokens'].split()[:5])
        print(f"  Base tokens (first 5): {base_preview}...")


def main():
    parser = argparse.ArgumentParser(
        description="ASL Motion Generation - Inference Script"
    )
    
    # Required arguments
    parser.add_argument(
        "--model_path", 
        type=str, 
        required=True,
        help="Path to trained base transformer checkpoint"
    )
    parser.add_argument(
        "--test_csv", 
        type=str, 
        required=True,
        help="Path to test.csv with text prompts"
    )
    parser.add_argument(
        "--output_csv", 
        type=str, 
        required=True,
        help="Path to save submission.csv"
    )
    
    # Optional arguments
    parser.add_argument(
        "--residual_model_path",
        type=str,
        default=None,
        help="Path to residual transformer checkpoint (optional)"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="cuda",
        help="Device: 'cuda' or 'cpu' (default: cuda)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=1,
        help="Inference batch size (default: 1)"
    )
    parser.add_argument(
        "--max_length", 
        type=int, 
        default=150,
        help="Maximum token sequence length (default: 150)"
    )
    parser.add_argument(
        "--temperature", 
        type=float, 
        default=1.0,
        help="Sampling temperature (default: 1.0)"
    )
    parser.add_argument(
        "--use_gloss",
        action="store_true",
        help="Use gloss instead of sentence for generation"
    )
    
    args = parser.parse_args()
    
    # Setup device
    device = args.device if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(
        model_path=args.model_path,
        residual_model_path=args.residual_model_path,
        device=device
    )
    
    # Run inference
    run_inference(
        model=model,
        test_csv=args.test_csv,
        output_csv=args.output_csv,
        device=device,
        seed=args.seed,
        batch_size=args.batch_size,
        max_length=args.max_length,
        temperature=args.temperature,
        use_gloss=args.use_gloss
    )


if __name__ == "__main__":
    main()
