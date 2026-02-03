# Participant Inference Guide

## Overview

This guide explains how to create submissions for the ASL Motion Generation competition. Your task is to generate motion tokens from text prompts using your trained model.

## Required Model Interface

Your model **must** implement a `generate` method with this signature:

```python
def generate(
    self,
    texts: List[str],
    max_length: int = 150,
    temperature: float = 1.0,
    **kwargs
) -> Dict[str, torch.Tensor]:
    """
    Generate motion tokens from text prompts.
    
    Args:
        texts: List of text prompts (sentences or glosses)
        max_length: Maximum token sequence length
        temperature: Sampling temperature (1.0 = no change)
    
    Returns:
        Dictionary with keys:
            - 'base_tokens': (B, T) base layer token IDs
            - 'residual_1': (B, T) residual layer 1 token IDs
            - 'residual_2': (B, T) residual layer 2 token IDs
            - 'residual_3': (B, T) residual layer 3 token IDs
            - 'residual_4': (B, T) residual layer 4 token IDs
            - 'residual_5': (B, T) residual layer 5 token IDs
    """
```

## Example Model Wrapper

If your model has a different interface, wrap it:

```python
class ModelWrapper:
    """Wrapper to standardize model interface for inference."""
    
    def __init__(self, base_transformer, residual_transformer=None):
        self.base_transformer = base_transformer
        self.residual_transformer = residual_transformer
    
    def generate(self, texts, max_length=150, temperature=1.0, **kwargs):
        # Generate base tokens
        base_tokens = self.base_transformer.generate(
            texts, 
            max_length=max_length,
            temperature=temperature
        )
        
        # Generate residual tokens (if you have a residual model)
        if self.residual_transformer is not None:
            residuals = self.residual_transformer.generate(
                base_tokens,
                max_length=max_length
            )
        else:
            # Pad with zeros if no residual model
            B, T = base_tokens.shape
            residuals = {
                f'residual_{i}': torch.zeros(B, T, dtype=torch.long)
                for i in range(1, 6)
            }
        
        return {
            'base_tokens': base_tokens,
            **residuals
        }
```

---

## Inference Script

Save this as `inference.py` in your submission:

```python
#!/usr/bin/env python3
"""
Inference script for ASL Motion Generation Competition.

Usage:
    python inference.py \
        --model_path /path/to/your/model.pth \
        --test_csv /kaggle/input/test.csv \
        --output_csv /kaggle/working/submission.csv \
        --device cuda \
        --seed 42
"""

import argparse
import csv
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Import your model class
from your_model import YourModel  # CHANGE THIS


def load_model(model_path: str, device: str) -> torch.nn.Module:
    """
    Load your trained model.
    
    CUSTOMIZE THIS FUNCTION for your model architecture.
    """
    # Example: Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Example: Initialize your model
    model = YourModel(
        # Your model config here
        vocab_size=512,
        d_model=512,
        # ... other params from checkpoint['config']
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model


def tokens_to_string(tokens: torch.Tensor) -> str:
    """Convert token tensor to space-separated string."""
    if tokens.dim() == 2:
        tokens = tokens[0]  # Take first batch item
    return ' '.join(map(str, tokens.cpu().numpy().tolist()))


def run_inference(
    model: torch.nn.Module,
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
        model: Your trained model with generate() method
        test_csv: Path to test.csv with columns: id, sentence, gloss
        output_csv: Path to save submission CSV
        device: 'cuda' or 'cpu'
        seed: Random seed for reproducibility
        batch_size: Inference batch size
        max_length: Maximum token sequence length
        temperature: Sampling temperature
        use_gloss: If True, use 'gloss' column; else use 'sentence'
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
                        tokens = outputs[key][j] if outputs[key].dim() == 2 else outputs[key]
                        result[key] = tokens_to_string(tokens)
                    else:
                        # Pad with zeros if layer not generated
                        result[key] = '0 ' * max_length.strip()
                
                results.append(result)
    
    # Write submission CSV
    fieldnames = ['id', 'base_tokens', 'residual_1', 'residual_2', 
                  'residual_3', 'residual_4', 'residual_5']
    
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Submission saved to {output_csv}")
    print(f"Total samples: {len(results)}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate motion tokens for ASL competition"
    )
    
    # Required arguments
    parser.add_argument(
        "--model_path", 
        type=str, 
        required=True,
        help="Path to your trained model checkpoint"
    )
    parser.add_argument(
        "--test_csv", 
        type=str, 
        required=True,
        help="Path to test.csv"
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
        help="Path to residual transformer (if separate from base)"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="cuda",
        help="Device: 'cuda' or 'cpu'"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=1,
        help="Inference batch size"
    )
    parser.add_argument(
        "--max_length", 
        type=int, 
        default=150,
        help="Maximum token sequence length"
    )
    parser.add_argument(
        "--temperature", 
        type=float, 
        default=1.0,
        help="Sampling temperature (1.0 = no change)"
    )
    parser.add_argument(
        "--use_gloss",
        action="store_true",
        help="Use gloss instead of sentence for generation"
    )
    
    args = parser.parse_args()
    
    # Setup device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model_path}")
    model = load_model(args.model_path, device)
    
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
```

---

## Submission Format

Your `submission.csv` must have these columns:

| Column | Type | Description |
|--------|------|-------------|
| `id` | string | Sample ID from test.csv |
| `base_tokens` | string | Space-separated base layer token IDs |
| `residual_1` | string | Space-separated residual layer 1 token IDs |
| `residual_2` | string | Space-separated residual layer 2 token IDs |
| `residual_3` | string | Space-separated residual layer 3 token IDs |
| `residual_4` | string | Space-separated residual layer 4 token IDs |
| `residual_5` | string | Space-separated residual layer 5 token IDs |

### Example:

```csv
id,base_tokens,residual_1,residual_2,residual_3,residual_4,residual_5
6420249,427 198 198 198 198,152 502 502 502 502,57 418 418 418 418,416 161 161 161 161,337 483 483 483 483,487 234 287 287 287
6420682,427 198 198 198 198,152 502 502 502 502,57 418 418 20 20,161 161 161 161 161,26 483 483 483 483,487 287 287 287 287
```

---

## Important Notes

1. **Reproducibility**: Always set random seeds. Your submission must be deterministic.

2. **Token Range**: Tokens must be valid IDs from the provided RVQ-VAE codebook (0-511 for 512 codebook size).

3. **Sequence Length**: All 6 token columns must have the **same length** for each sample.

4. **Padding**: If your model generates fewer residual layers, pad with zeros:
   ```python
   residual_5 = "0 0 0 0 0 0 0 0 0 0"  # Zeros = no refinement
   ```

5. **Evaluation**: Tokens are decoded using the shared RVQ-VAE decoder, then compared with ground truth using the text-motion alignment model.

---

## File Structure for Code Submission

```
submission/
├── inference.py          # Main inference script (required)
├── your_model.py         # Your model definition
├── model.pth             # Your trained weights
├── residual_model.pth    # (Optional) Residual transformer weights
├── config.json           # (Optional) Model configuration
└── requirements.txt      # Additional dependencies (if any)
```

---

## Testing Locally

Before submitting, test your inference script:

```bash
# Generate submission
python inference.py \
    --model_path model.pth \
    --test_csv data/test.csv \
    --output_csv submission.csv \
    --device cuda \
    --seed 42

# Validate format
python -c "
import csv
with open('submission.csv') as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        if i >= 3: break
        print(f\"ID: {row['id']}\")
        print(f\"Base tokens (first 10): {' '.join(row['base_tokens'].split()[:10])}\")
        print()
"
```

---

## Common Issues

| Issue | Solution |
|-------|----------|
| `KeyError: 'residual_X'` | Ensure generate() returns all 6 token types |
| Different sequence lengths | Pad/truncate all layers to same length |
| Invalid token IDs | Check codebook size (should be 0 to vocab_size-1) |
| Non-deterministic outputs | Set all random seeds (torch, numpy, cuda) |
| Out of memory | Reduce batch_size to 1 |

---

## Questions?

See the competition discussion forum or contact the organizers.

