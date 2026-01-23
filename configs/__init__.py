"""
Centralized Configuration Module for KaggleXsignvrse.

This module provides a unified way to load, merge, and access configurations
for all models in the pipeline:
    - RVQ-VAE (motion tokenization)
    - MaskTransformer (text-to-motion generation)
    - ResidualTransformer (hierarchical refinement)
    - LengthEstimator (motion length prediction)

Usage:
    from configs import load_config, get_paths, get_model_config
    
    # Load a specific model config
    config = load_config('mask_transformer')
    
    # Get paths
    paths = get_paths()
    
    # Load config with overrides
    config = load_config('rvq_vae', overrides={'training.batch_size': 64})
    
    # Access nested values
    lr = config['training']['learning_rate']
    
    # Or use dot notation with get_nested
    lr = get_nested(config, 'training.learning_rate')
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
from copy import deepcopy


# Get the configs directory path
CONFIG_DIR = Path(__file__).parent

# Available config files
CONFIG_FILES = {
    'paths': 'paths.json',
    'rvq_vae': 'rvq_vae.json',
    'mask_transformer': 'mask_transformer.json',
    'residual_transformer': 'residual_transformer.json',
    'length_estimator': 'length_estimator.json',
    'text_motion_align': 'text_motion_align.json',
    'generation': 'generation.json',
}


def _load_json(filepath: Union[str, Path]) -> Dict:
    """Load a JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def _save_json(data: Dict, filepath: Union[str, Path], indent: int = 4) -> None:
    """Save data to a JSON file."""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=indent)


def get_nested(d: Dict, key: str, default: Any = None) -> Any:
    """
    Get a nested value from a dictionary using dot notation.
    
    Args:
        d: Dictionary to search
        key: Dot-separated key path (e.g., 'training.learning_rate')
        default: Default value if key not found
        
    Returns:
        Value at the key path, or default if not found
        
    Example:
        >>> config = {'training': {'learning_rate': 0.001}}
        >>> get_nested(config, 'training.learning_rate')
        0.001
    """
    keys = key.split('.')
    result = d
    for k in keys:
        if isinstance(result, dict) and k in result:
            result = result[k]
        else:
            return default
    return result


def set_nested(d: Dict, key: str, value: Any) -> None:
    """
    Set a nested value in a dictionary using dot notation.
    
    Args:
        d: Dictionary to modify
        key: Dot-separated key path (e.g., 'training.learning_rate')
        value: Value to set
        
    Example:
        >>> config = {'training': {}}
        >>> set_nested(config, 'training.learning_rate', 0.001)
        >>> config
        {'training': {'learning_rate': 0.001}}
    """
    keys = key.split('.')
    for k in keys[:-1]:
        if k not in d:
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def deep_merge(base: Dict, override: Dict) -> Dict:
    """
    Deep merge two dictionaries. Override values take precedence.
    
    Args:
        base: Base dictionary
        override: Dictionary with override values
        
    Returns:
        Merged dictionary
    """
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(
    name: str,
    overrides: Optional[Dict[str, Any]] = None,
    config_path: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Load a configuration file by name.
    
    Args:
        name: Config name ('paths', 'rvq_vae', 'mask_transformer', 
              'residual_transformer', 'length_estimator')
        overrides: Dictionary of overrides. Keys can use dot notation
                  (e.g., {'training.batch_size': 64})
        config_path: Optional custom path to config file
        
    Returns:
        Configuration dictionary
        
    Raises:
        ValueError: If config name is not recognized
        FileNotFoundError: If config file doesn't exist
        
    Example:
        >>> config = load_config('mask_transformer')
        >>> config = load_config('rvq_vae', overrides={'training.batch_size': 64})
    """
    if config_path:
        filepath = Path(config_path)
    elif name in CONFIG_FILES:
        filepath = CONFIG_DIR / CONFIG_FILES[name]
    else:
        available = ', '.join(CONFIG_FILES.keys())
        raise ValueError(f"Unknown config '{name}'. Available: {available}")
    
    if not filepath.exists():
        raise FileNotFoundError(f"Config file not found: {filepath}")
    
    config = _load_json(filepath)
    
    # Apply overrides
    if overrides:
        for key, value in overrides.items():
            if '.' in key:
                set_nested(config, key, value)
            else:
                config[key] = value
    
    return config


def get_paths() -> Dict:
    """
    Load the paths configuration.
    
    Returns:
        Dictionary with data and model paths
        
    Example:
        >>> paths = get_paths()
        >>> paths['data']['motion_dir']
        'data/motion-s_feats'
    """
    return load_config('paths')


def get_model_config(model_name: str, **overrides) -> Dict:
    """
    Get model-specific configuration with optional overrides.
    
    Args:
        model_name: One of 'rvq_vae', 'mask_transformer', 
                   'residual_transformer', 'length_estimator'
        **overrides: Keyword arguments for overrides
        
    Returns:
        Model configuration dictionary
        
    Example:
        >>> config = get_model_config('mask_transformer', 
        ...                           training={'batch_size': 32})
    """
    config = load_config(model_name)
    
    if overrides:
        config = deep_merge(config, overrides)
    
    return config


def save_config(config: Dict, filepath: Union[str, Path]) -> None:
    """
    Save a configuration to a JSON file.
    
    Args:
        config: Configuration dictionary
        filepath: Path to save the config
        
    Example:
        >>> save_config(config, 'my_experiment/config.json')
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    _save_json(config, filepath)


def config_to_args(config: Dict, prefix: str = '') -> Dict[str, Any]:
    """
    Flatten a nested config into a flat dictionary suitable for argparse.
    
    Args:
        config: Nested configuration dictionary
        prefix: Prefix for keys (used in recursion)
        
    Returns:
        Flat dictionary with underscore-separated keys
        
    Example:
        >>> config = {'training': {'batch_size': 32, 'lr': 0.001}}
        >>> config_to_args(config)
        {'training_batch_size': 32, 'training_lr': 0.001}
    """
    result = {}
    for key, value in config.items():
        # Skip description fields
        if key.startswith('_'):
            continue
            
        full_key = f"{prefix}_{key}" if prefix else key
        
        if isinstance(value, dict):
            result.update(config_to_args(value, full_key))
        else:
            result[full_key] = value
    
    return result


def args_to_config(args: Dict[str, Any], template: Dict) -> Dict:
    """
    Convert flat argparse-style args back to nested config structure.
    
    Uses a template config to determine the nesting structure.
    
    Args:
        args: Flat dictionary from argparse
        template: Template config with desired structure
        
    Returns:
        Nested configuration dictionary
    """
    result = deepcopy(template)
    flat_template = config_to_args(template)
    
    for key, value in args.items():
        if key in flat_template:
            # Find the path in the template
            parts = key.split('_')
            # Try to find matching nested path
            current = result
            for i, part in enumerate(parts[:-1]):
                if part in current and isinstance(current[part], dict):
                    current = current[part]
                else:
                    break
            else:
                current[parts[-1]] = value
    
    return result


class Config:
    """
    Configuration wrapper class for convenient access.
    
    Provides both dictionary-style and attribute-style access.
    
    Example:
        >>> config = Config.load('mask_transformer')
        >>> config.model.latent_dim
        384
        >>> config['model']['latent_dim']
        384
        >>> config.get('model.latent_dim')
        384
    """
    
    def __init__(self, data: Dict):
        self._data = data
        # Convert nested dicts to Config objects
        for key, value in data.items():
            if isinstance(value, dict) and not key.startswith('_'):
                setattr(self, key, Config(value))
            elif not key.startswith('_'):
                setattr(self, key, value)
    
    @classmethod
    def load(cls, name: str, **overrides) -> 'Config':
        """Load a config by name."""
        data = load_config(name, overrides=overrides if overrides else None)
        return cls(data)
    
    def __getitem__(self, key: str) -> Any:
        return self._data[key]
    
    def __contains__(self, key: str) -> bool:
        return key in self._data
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value using dot notation."""
        return get_nested(self._data, key, default)
    
    def to_dict(self) -> Dict:
        """Convert back to dictionary."""
        return deepcopy(self._data)
    
    def save(self, filepath: Union[str, Path]) -> None:
        """Save config to file."""
        save_config(self._data, filepath)
    
    def __repr__(self) -> str:
        return f"Config({list(self._data.keys())})"


# Convenience functions for common use cases
def get_rvq_vae_config(**overrides) -> Config:
    """Get RVQ-VAE configuration."""
    return Config.load('rvq_vae', **overrides)


def get_mask_transformer_config(**overrides) -> Config:
    """Get MaskTransformer configuration."""
    return Config.load('mask_transformer', **overrides)


def get_residual_transformer_config(**overrides) -> Config:
    """Get ResidualTransformer configuration."""
    return Config.load('residual_transformer', **overrides)


def get_length_estimator_config(**overrides) -> Config:
    """Get LengthEstimator configuration."""
    return Config.load('length_estimator', **overrides)


def get_generation_config(**overrides) -> Config:
    """Get generation/inference configuration."""
    return Config.load('generation', **overrides)


def get_text_motion_align_config(**overrides) -> Config:
    """Get text-motion alignment (evaluator) configuration."""
    return Config.load('text_motion_align', **overrides)


# Quick access to commonly needed values
def get_default_paths() -> Dict:
    """Get default data and model paths."""
    paths = get_paths()
    return {
        'motion_dir': paths['data']['motion_dir'],
        'metadata_dir': paths['data']['metadata_dir'],
        'norm_path': paths['data']['norm_path'],
        'rvq_vae_path': paths['models']['rvq_vae'],
        'transformer_path': paths['models']['mask_transformer'],
    }


if __name__ == '__main__':
    # Test the config module
    print("Testing Config Module")
    print("=" * 50)
    
    # Test loading configs
    print("\n1. Loading configs:")
    for name in CONFIG_FILES:
        config = load_config(name)
        print(f"  {name}: {list(config.keys())}")
    
    # Test Config class
    print("\n2. Using Config class:")
    config = Config.load('mask_transformer')
    print(f"  config.model.latent_dim = {config.model.latent_dim}")
    print(f"  config.get('training.learning_rate') = {config.get('training.learning_rate')}")
    
    # Test overrides
    print("\n3. Testing overrides:")
    config = load_config('rvq_vae', overrides={'training.batch_size': 128})
    print(f"  batch_size with override: {config['training']['batch_size']}")
    
    # Test paths
    print("\n4. Default paths:")
    paths = get_default_paths()
    for key, value in paths.items():
        print(f"  {key}: {value}")
    
    print("\n✅ Config module working correctly!")
