#!/usr/bin/env python3
"""
Text-Motion Dataset for Sign Language Motion Generation.
Loads motion tokens (from RVQ-VAE) paired with text captions for transformer training.
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
from typing import Optional, List, Dict, Tuple


def parse_metadata(metadata_path: str) -> Dict[str, str]:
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


class SignMotionDataset(Dataset):
    """
    Dataset for sign language text-to-motion generation.
    
    Loads motion features and corresponding text captions.
    Motion features are normalized using provided mean/std.
    
    Text source options:
        - 'sentence': Natural English sentence only
        - 'gloss': Sign language gloss only (better motion alignment)
        - 'both': Concatenated "Sentence: {sentence} Signs: {gloss}" (recommended)
        - 'random': Randomly sample sentence or gloss each time (data augmentation)
    """
    
    # Format template for combined text
    COMBINED_FORMAT = "Sentence: {sentence} Signs: {gloss}"
    
    def __init__(
        self,
        motion_dir: str,
        metadata_dir: str,
        mean: np.ndarray,
        std: np.ndarray,
        split_file: Optional[str] = None,
        max_motion_length: int = 320,
        min_motion_length: int = 24,
        unit_length: int = 4,
        text_source: str = 'both',  # 'sentence', 'gloss', 'both', or 'random'
        cache_data: bool = True
    ):
        """
        Args:
            motion_dir: Directory containing .npy motion feature files
            metadata_dir: Directory containing sentence subdirectories with metadata.txt
            mean: Mean for normalization (D,)
            std: Std for normalization (D,)
            split_file: Optional file with list of sentence IDs for train/val split
            max_motion_length: Maximum motion sequence length
            min_motion_length: Minimum motion sequence length
            unit_length: Pad sequences to be divisible by this
            text_source: Which text to use - 'sentence', 'gloss', 'both', or 'random'
            cache_data: Whether to cache loaded data in memory
        """
        if text_source not in ('sentence', 'gloss', 'both', 'random'):
            raise ValueError(f"text_source must be 'sentence', 'gloss', 'both', or 'random', got '{text_source}'")
        self.motion_dir = Path(motion_dir)
        self.metadata_dir = Path(metadata_dir)
        self.mean = mean
        self.std = std
        self.max_motion_length = max_motion_length
        self.min_motion_length = min_motion_length
        self.unit_length = unit_length
        self.text_source = text_source
        self.cache_data = cache_data
        
        # Get list of valid sentence IDs
        if split_file is not None:
            with open(split_file, 'r') as f:
                self.sentence_ids = [line.strip() for line in f.readlines() if line.strip()]
        else:
            # Get all .npy files from motion_dir
            self.sentence_ids = [
                f.stem for f in self.motion_dir.glob("*.npy")
            ]
        
        # Filter to only include IDs that have both motion and metadata
        valid_ids = []
        for sid in tqdm(self.sentence_ids, desc="Validating dataset"):
            motion_path = self.motion_dir / f"{sid}.npy"
            metadata_path = self.metadata_dir / sid / "metadata.txt"
            
            if motion_path.exists() and metadata_path.exists():
                # Check motion length using mmap to avoid loading into RAM
                try:
                    motion = np.load(motion_path, mmap_mode='r')
                    if len(motion) >= self.min_motion_length:
                        valid_ids.append(sid)
                    del motion  # Release mmap
                except Exception as e:
                    print(f"Warning: Failed to load {motion_path}: {e}")
                    continue
        
        self.sentence_ids = valid_ids
        print(f"Loaded {len(self.sentence_ids)} valid motion-text pairs")
        
        # Cache for loaded data
        self.motion_cache = {}
        self.text_cache = {}
        
        # Preload all data if caching is enabled
        if cache_data:
            print("Caching dataset in memory...")
            for sid in tqdm(self.sentence_ids, desc="Caching data"):
                self._load_and_cache(sid)
    
    def _load_and_cache(self, sid: str):
        """Load motion and text for a sentence ID."""
        if sid not in self.motion_cache:
            motion_path = self.motion_dir / f"{sid}.npy"
            motion = np.load(motion_path).astype(np.float32)
            self.motion_cache[sid] = motion
        
        if sid not in self.text_cache:
            metadata_path = self.metadata_dir / sid / "metadata.txt"
            metadata = parse_metadata(str(metadata_path))
            self.text_cache[sid] = metadata
    
    def _get_text(self, metadata: Dict[str, str]) -> str:
        """
        Get text based on text_source setting.
        
        Args:
            metadata: Dictionary with 'sentence' and 'gloss' keys
            
        Returns:
            Formatted text string based on text_source setting
        """
        if self.text_source == 'sentence':
            return metadata['sentence']
        elif self.text_source == 'gloss':
            return metadata['gloss']
        elif self.text_source == 'both':
            # Concatenate with clear markers for the model
            return self.COMBINED_FORMAT.format(
                sentence=metadata['sentence'],
                gloss=metadata['gloss']
            )
        elif self.text_source == 'random':
            # Random augmentation: 50% sentence, 50% gloss
            if random.random() < 0.5:
                return metadata['sentence']
            else:
                return metadata['gloss']
        else:
            # Fallback (shouldn't happen due to __init__ validation)
            return metadata['sentence']
    
    def __len__(self) -> int:
        return len(self.sentence_ids)
    
    def __getitem__(self, idx: int) -> Tuple[str, torch.Tensor, int]:
        """
        Returns:
            text: Text caption (sentence or gloss)
            motion: Normalized motion features (max_len, D)
            m_length: Actual motion length (before padding)
        """
        sid = self.sentence_ids[idx]
        
        # Load data
        if self.cache_data and sid in self.motion_cache:
            motion = self.motion_cache[sid].copy()
            metadata = self.text_cache[sid]
        else:
            motion_path = self.motion_dir / f"{sid}.npy"
            metadata_path = self.metadata_dir / sid / "metadata.txt"
            
            motion = np.load(motion_path).astype(np.float32)
            metadata = parse_metadata(str(metadata_path))
        
        # Get text based on source
        text = self._get_text(metadata)
        
        # Normalize motion
        motion = (motion - self.mean) / self.std
        
        # Get motion length
        m_length = min(len(motion), self.max_motion_length)
        
        # Make length divisible by unit_length
        m_length = (m_length // self.unit_length) * self.unit_length
        
        # Random crop if motion is longer than max_length
        if len(motion) > self.max_motion_length:
            start_idx = random.randint(0, len(motion) - self.max_motion_length)
            motion = motion[start_idx:start_idx + self.max_motion_length]
        else:
            motion = motion[:m_length]
        
        # Pad to max_motion_length
        if len(motion) < self.max_motion_length:
            padding = np.zeros((self.max_motion_length - len(motion), motion.shape[1]), dtype=np.float32)
            motion = np.concatenate([motion, padding], axis=0)
        
        motion = torch.from_numpy(motion).float()
        
        return text, motion, m_length


def collate_fn(batch):
    """
    Collate function for DataLoader.
    
    Returns:
        texts: List of text strings
        motions: (B, max_len, D) tensor
        m_lengths: (B,) tensor of actual lengths
    """
    texts, motions, m_lengths = zip(*batch)
    
    motions = torch.stack(motions, dim=0)
    m_lengths = torch.tensor(m_lengths, dtype=torch.long)
    
    return list(texts), motions, m_lengths


def prepare_dataloaders(
    motion_dir: str,
    metadata_dir: str,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int = 32,
    train_split: float = 0.9,
    max_motion_length: int = 320,
    min_motion_length: int = 24,
    unit_length: int = 4,
    text_source: str = 'sentence',
    num_workers: int = 4,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Prepare train and validation dataloaders.
    
    Args:
        motion_dir: Directory containing .npy motion feature files
        metadata_dir: Directory containing metadata
        mean: Mean for normalization
        std: Std for normalization
        batch_size: Batch size
        train_split: Fraction of data for training
        max_motion_length: Maximum motion length
        min_motion_length: Minimum motion length
        unit_length: Make lengths divisible by this
        text_source: 'sentence' or 'gloss'
        num_workers: Number of dataloader workers
        seed: Random seed for split
        
    Returns:
        train_loader, val_loader
    """
    # Get all valid IDs
    motion_dir = Path(motion_dir)
    metadata_dir = Path(metadata_dir)
    
    all_ids = []
    for f in motion_dir.glob("*.npy"):
        sid = f.stem
        metadata_path = metadata_dir / sid / "metadata.txt"
        if metadata_path.exists():
            try:
                # Use mmap to check length without loading into RAM
                motion = np.load(f, mmap_mode='r')
                if len(motion) >= min_motion_length:
                    all_ids.append(sid)
                del motion  # Release mmap
            except:
                continue
    
    # Shuffle and split
    random.seed(seed)
    random.shuffle(all_ids)
    
    split_idx = int(len(all_ids) * train_split)
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]
    
    # Save split files
    split_dir = motion_dir.parent / "splits"
    split_dir.mkdir(exist_ok=True)
    
    with open(split_dir / "train.txt", 'w') as f:
        f.write('\n'.join(train_ids))
    
    with open(split_dir / "val.txt", 'w') as f:
        f.write('\n'.join(val_ids))
    
    print(f"Split: {len(train_ids)} train, {len(val_ids)} val")
    
    # Create datasets
    train_dataset = SignMotionDataset(
        motion_dir=str(motion_dir),
        metadata_dir=str(metadata_dir),
        mean=mean,
        std=std,
        split_file=str(split_dir / "train.txt"),
        max_motion_length=max_motion_length,
        min_motion_length=min_motion_length,
        unit_length=unit_length,
        text_source=text_source,
        cache_data=True
    )
    
    val_dataset = SignMotionDataset(
        motion_dir=str(motion_dir),
        metadata_dir=str(metadata_dir),
        mean=mean,
        std=std,
        split_file=str(split_dir / "val.txt"),
        max_motion_length=max_motion_length,
        min_motion_length=min_motion_length,
        unit_length=unit_length,
        text_source=text_source,
        cache_data=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test the dataset
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion_dir", type=str, default="data/motion-s_feats")
    parser.add_argument("--metadata_dir", type=str, default="dataset")
    args = parser.parse_args()
    
    # Create dummy mean/std for testing
    sample_file = list(Path(args.motion_dir).glob("*.npy"))[0]
    sample = np.load(sample_file)
    D = sample.shape[1]
    mean = np.zeros(D, dtype=np.float32)
    std = np.ones(D, dtype=np.float32)
    
    # Test dataset
    dataset = SignMotionDataset(
        motion_dir=args.motion_dir,
        metadata_dir=args.metadata_dir,
        mean=mean,
        std=std,
        max_motion_length=320,
        text_source='sentence',
        cache_data=False
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Get a sample
    text, motion, m_length = dataset[0]
    print(f"\nSample:")
    print(f"  Text: {text}")
    print(f"  Motion shape: {motion.shape}")
    print(f"  Motion length: {m_length}")

