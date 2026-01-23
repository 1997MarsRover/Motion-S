#!/usr/bin/env python3
"""
Diagnostic Script: Test if Model Learned Text Conditioning

This script diagnoses whether a trained MaskTransformer actually uses text
conditioning by comparing outputs from different text prompts.

If the model learned text conditioning properly:
  - Different texts should produce DIFFERENT outputs
  - CFG should make outputs MORE different (not more similar!)
  - Similarity between different prompts should be LOW (<80%)

If the model DIDN'T learn text conditioning (the bug):
  - Different texts produce nearly IDENTICAL outputs (>95% similar)
  - CFG makes outputs MORE similar (converging to unconditional mode)
  - This indicates the model is ignoring text!

Usage:
    python -m mogen.diagnose \
        --checkpoint transformer_checkpoints/best_model.pth \
        --vq_path models/rvq_vae_best.pth
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from quantization.encoder_rvq_vae import RVQVAE
from mogen.mask_transformer import MaskTransformer


def compute_similarity(logits1: torch.Tensor, logits2: torch.Tensor) -> float:
    """
    Compute cosine similarity between two sets of logits.
    
    Args:
        logits1, logits2: (B, num_tokens, seq_len)
        
    Returns:
        Mean cosine similarity (0-1, higher = more similar)
    """
    # Flatten to (B, -1)
    flat1 = logits1.view(logits1.shape[0], -1)
    flat2 = logits2.view(logits2.shape[0], -1)
    
    # Normalize
    flat1 = F.normalize(flat1, dim=-1)
    flat2 = F.normalize(flat2, dim=-1)
    
    # Cosine similarity
    sim = (flat1 * flat2).sum(dim=-1)
    return sim.mean().item()


def compute_token_agreement(ids1: torch.Tensor, ids2: torch.Tensor, mask: torch.Tensor) -> float:
    """
    Compute percentage of matching token predictions.
    
    Args:
        ids1, ids2: (B, seq_len) predicted token IDs
        mask: (B, seq_len) valid positions
        
    Returns:
        Agreement percentage (0-100, lower = more text-dependent)
    """
    matches = (ids1 == ids2) & mask
    return (matches.sum().float() / mask.sum().float() * 100).item()


def diagnose_model(
    model,
    vq_model: RVQVAE,
    device: str,
    test_texts: list = None,
    num_samples: int = 5,
    seq_len: int = 50,
    cfg_scales: list = None
):
    """
    Comprehensive diagnosis of text conditioning.
    
    Tests:
    1. Logit similarity between different prompts (should be LOW)
    2. Token agreement between different prompts (should be LOW)
    3. Effect of CFG scale (should INCREASE differences)
    4. Full mask test (100% masking should still use text)
    """
    model.eval()
    
    if test_texts is None:
        test_texts = [
            "A person waves hello happily.",
            "Someone walks forward slowly.",
            "A man signs angrily.",
            "She gestures thank you.",
            "He points to the door.",
        ]
    
    if cfg_scales is None:
        cfg_scales = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    
    print("\n" + "=" * 70)
    print("TEXT CONDITIONING DIAGNOSTIC")
    print("=" * 70)
    print(f"\nTest prompts:")
    for i, text in enumerate(test_texts):
        print(f"  [{i}] {text}")
    
    # Generate lengths
    m_lens = torch.tensor([seq_len] * len(test_texts), device=device)
    
    # Create padding masks
    non_pad_mask = torch.ones(len(test_texts), seq_len, dtype=torch.bool, device=device)
    padding_mask = ~non_pad_mask
    
    # Encode all texts
    with torch.no_grad():
        cond_embs = []
        cond_masks = []
        for text in test_texts:
            emb, mask = model.encode_text([text])
            cond_embs.append(emb)
            cond_masks.append((mask == 0))
    
    # =====================================================
    # TEST 1: Logit similarity at different CFG scales
    # =====================================================
    print("\n" + "-" * 70)
    print("TEST 1: Effect of CFG Scale on Output Similarity")
    print("-" * 70)
    print("\nIf model learned text: similarity should DECREASE as CFG increases")
    print("If model ignores text: similarity will INCREASE or stay ~100%\n")
    
    # Start with all MASK tokens
    mask_ids = torch.full((len(test_texts), seq_len), model.mask_id, device=device)
    
    results = []
    for cfg_scale in cfg_scales:
        # Get logits for each prompt with this CFG scale
        all_logits = []
        for i in range(len(test_texts)):
            logits = model.forward_with_cfg(
                mask_ids[i:i+1],
                cond_embs[i],
                cond_masks[i],
                padding_mask[i:i+1],
                cond_scale=cfg_scale
            )
            all_logits.append(logits)
        
        # Compute pairwise similarities
        sims = []
        for i in range(len(test_texts)):
            for j in range(i + 1, len(test_texts)):
                sim = compute_similarity(all_logits[i], all_logits[j])
                sims.append(sim)
        
        avg_sim = np.mean(sims) * 100
        results.append((cfg_scale, avg_sim))
        
        status = "🔴 BAD" if avg_sim > 90 else "🟡 WEAK" if avg_sim > 70 else "🟢 GOOD"
        print(f"  CFG={cfg_scale:4.1f}: {avg_sim:5.2f}% similarity {status}")
    
    # Check trend
    if results[-1][1] > results[0][1]:
        print("\n  ⚠️  CRITICAL: Similarity INCREASES with CFG!")
        print("      This confirms the model did NOT learn text conditioning.")
        print("      The conditional and unconditional outputs are nearly identical.")
    elif results[-1][1] > 90:
        print("\n  ⚠️  WARNING: High similarity even at max CFG.")
        print("      Text conditioning is very weak.")
    else:
        print("\n  ✅ Good: Similarity decreases with CFG (text affects output)")
    
    # =====================================================
    # TEST 2: Generation comparison
    # =====================================================
    print("\n" + "-" * 70)
    print("TEST 2: Generated Token Agreement (Different Prompts)")
    print("-" * 70)
    print("\nIf model learned text: different prompts → different tokens (<50% match)")
    print("If model ignores text: different prompts → same tokens (>90% match)\n")
    
    for cfg_scale in [1.0, 4.0, 8.0]:
        # Generate for each prompt
        all_generated = []
        for i in range(len(test_texts)):
            gen_ids = model.generate(
                texts=[test_texts[i]],
                m_lens=m_lens[i:i+1],
                timesteps=10,
                cond_scale=cfg_scale,
                temperature=1.0
            )
            all_generated.append(gen_ids)
        
        # Compute pairwise agreement
        agreements = []
        for i in range(len(test_texts)):
            for j in range(i + 1, len(test_texts)):
                mask = (all_generated[i] >= 0) & (all_generated[j] >= 0)
                agr = compute_token_agreement(all_generated[i], all_generated[j], mask)
                agreements.append(agr)
        
        avg_agr = np.mean(agreements)
        status = "🔴 BAD" if avg_agr > 80 else "🟡 WEAK" if avg_agr > 50 else "🟢 GOOD"
        print(f"  CFG={cfg_scale}: {avg_agr:5.1f}% token agreement {status}")
    
    # =====================================================
    # TEST 3: Specific prompt pair comparison
    # =====================================================
    print("\n" + "-" * 70)
    print("TEST 3: Detailed Prompt Pair Analysis")
    print("-" * 70)
    
    pairs = [
        (0, 1),  # Wave vs Walk
        (0, 2),  # Wave vs Angry
        (2, 3),  # Angry vs Thank you
    ]
    
    for cfg_scale in [4.0, 10.0]:
        print(f"\n  CFG Scale = {cfg_scale}")
        for i, j in pairs:
            # Get logits
            logits_i = model.forward_with_cfg(
                mask_ids[i:i+1], cond_embs[i], cond_masks[i], 
                padding_mask[i:i+1], cond_scale=cfg_scale
            )
            logits_j = model.forward_with_cfg(
                mask_ids[j:j+1], cond_embs[j], cond_masks[j],
                padding_mask[j:j+1], cond_scale=cfg_scale
            )
            
            sim = compute_similarity(logits_i, logits_j) * 100
            status = "🔴" if sim > 95 else "🟡" if sim > 80 else "🟢"
            
            print(f"    '{test_texts[i][:20]}...' vs '{test_texts[j][:20]}...'")
            print(f"      Similarity: {sim:.2f}% {status}")
    
    # =====================================================
    # TEST 4: Conditional vs Unconditional
    # =====================================================
    print("\n" + "-" * 70)
    print("TEST 4: Conditional vs Unconditional Comparison")
    print("-" * 70)
    print("\nIf model learned text: cond and uncond should be DIFFERENT (<80% similar)")
    print("If model ignores text: cond ≈ uncond (>95% similar)\n")
    
    for i in range(min(3, len(test_texts))):
        # Conditional
        logits_cond = model.forward_transformer(
            mask_ids[i:i+1], cond_embs[i], cond_masks[i], padding_mask[i:i+1]
        )
        
        # Unconditional
        logits_uncond = model.forward_transformer(
            mask_ids[i:i+1],
            model.mask_cond(cond_embs[i], force_mask=True),
            cond_masks[i],
            padding_mask[i:i+1]
        )
        
        sim = compute_similarity(logits_cond, logits_uncond) * 100
        diff = (logits_cond - logits_uncond).abs().mean().item()
        
        status = "🔴 CRITICAL" if sim > 99 else "🟡 WEAK" if sim > 90 else "🟢 GOOD"
        print(f"  Prompt: '{test_texts[i][:40]}...'")
        print(f"    Cond/Uncond Similarity: {sim:.2f}% {status}")
        print(f"    Mean Absolute Diff: {diff:.6f}")
    
    # =====================================================
    # SUMMARY
    # =====================================================
    print("\n" + "=" * 70)
    print("DIAGNOSIS SUMMARY")
    print("=" * 70)
    
    # Analyze results
    final_sim = results[-1][1]  # Similarity at highest CFG
    sim_trend = results[-1][1] - results[0][1]  # Change in similarity
    
    if final_sim > 95 and sim_trend > 0:
        print("""
🔴 DIAGNOSIS: Model Did NOT Learn Text Conditioning

Root Cause: The model learned to predict tokens from motion context alone,
ignoring the text condition entirely. CFG makes it WORSE because when
conditional ≈ unconditional, the CFG formula amplifies noise.

RECOMMENDED FIX: Use cross-attention architecture
  python -m transformer.train_transformer \\
      --cross_attention \\
      --full_mask_prob 0.3 \\
      --cond_drop_prob 0.1 \\
      ...other args...

This forces the model to attend to text via dedicated cross-attention layers
instead of relying on weak concatenation-based conditioning.
""")
    elif final_sim > 80:
        print("""
🟡 DIAGNOSIS: Weak Text Conditioning

The model shows some text sensitivity but it's not strong enough for
quality generation. Consider:
  1. Increase --full_mask_prob to 0.3-0.5 during training
  2. Reduce condition dropout (--cond_drop_prob 0.05)
  3. Train for more epochs
""")
    else:
        print("""
🟢 DIAGNOSIS: Model Learned Text Conditioning

The model shows good differentiation between prompts. CFG should work
as expected to enhance text adherence during generation.

Suggested generation settings:
  - CFG scale: 4.0-6.0 (start conservative)
  - Temperature: 0.8-1.0
  - Timesteps: 10-20
""")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Diagnose text conditioning in MaskTransformer")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained model checkpoint")
    parser.add_argument("--vq_path", type=str, required=True,
                        help="Path to RVQ-VAE checkpoint")
    parser.add_argument("--seq_len", type=int, default=50,
                        help="Sequence length for testing")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run on")
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load VQ model to get config
    print("\nLoading VQ-VAE...")
    vq_ckpt = torch.load(args.vq_path, map_location=device, weights_only=False)
    vq_config = vq_ckpt.get('model_config', {})
    
    # Get state dict
    state_key = 'model_state_dict' if 'model_state_dict' in vq_ckpt else 'state_dict'
    state_dict = vq_ckpt[state_key]
    
    # Infer dimensions
    if 'encoder.encoder.0.weight' in state_dict:
        input_dim = state_dict['encoder.encoder.0.weight'].shape[1]
    else:
        input_dim = vq_config.get('input_dim', 668)
    
    latent_dim_vq = vq_config.get('latent_dim', 256)
    num_embeddings = vq_config.get('num_embeddings', 512)
    num_quantizers = vq_config.get('num_quantizers', 6)
    
    vq_model = RVQVAE(
        input_dim=input_dim,
        output_dim=input_dim,
        latent_dim=latent_dim_vq,
        num_quantizers=num_quantizers,
        num_embeddings=num_embeddings
    )
    vq_model.load_state_dict(state_dict)
    vq_model.to(device)
    vq_model.eval()
    
    # Load transformer
    print("\nLoading MaskTransformer (Cross-Attention)...")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Get model config (try to infer from checkpoint)
    if 'model_state_dict' in ckpt:
        model_state = ckpt['model_state_dict']
    else:
        model_state = ckpt
    
    # Infer dimensions from state dict
    if 'token_emb.weight' in model_state:
        vocab_size = model_state['token_emb.weight'].shape[0] - 2  # Minus MASK and PAD
        code_dim = model_state['token_emb.weight'].shape[1]
    else:
        vocab_size = num_embeddings
        code_dim = latent_dim_vq
    
    if 'input_process.embedding.weight' in model_state:
        latent_dim = model_state['input_process.embedding.weight'].shape[0]
    else:
        latent_dim = 384
    
    # Count transformer layers (cross-attention architecture uses 'layers.')
    num_layers = 0
    for key in model_state.keys():
        if 'layers.' in key and 'self_attn' in key:
            parts = key.split('.')
            for i, part in enumerate(parts):
                if part == 'layers' and i + 1 < len(parts):
                    try:
                        layer_num = int(parts[i + 1])
                        num_layers = max(num_layers, layer_num + 1)
                    except ValueError:
                        pass
    
    print(f"  Inferred config: vocab={vocab_size}, code_dim={code_dim}, latent_dim={latent_dim}, layers={num_layers}")
    
    # Create model
    model = MaskTransformer(
        num_tokens=vocab_size,
        code_dim=code_dim,
        latent_dim=latent_dim,
        ff_size=1024,
        num_layers=num_layers,
        num_heads=6,
        dropout=0.1,
        clip_version="ViT-B/32",
        device=device
    ).to(device)
    
    # Load weights
    model.load_state_dict(model_state, strict=False)
    model.eval()
    
    print(f"\nModel loaded: MaskTransformer (Cross-Attention)")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Run diagnostics
    diagnose_model(model, vq_model, device, seq_len=args.seq_len)


if __name__ == "__main__":
    main()
