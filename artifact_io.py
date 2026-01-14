"""
Artifact I/O Utilities for BrainPromptGAT

This module handles the standardized saving and loading of model artifacts,
specifically:
- Learned Masks (teacher_mask.pt)
- Domain Prototypes (domain_proto.pt)
- Domain Embeddings (domain_embed.pt)
- Statistics (stats.json)

Standard Path Structure:
artifacts/<site>/<artifact_name>
"""

import os
import torch
import json
import numpy as np

ARTIFACTS_DIR = "artifacts"

def get_artifact_path(site, artifact_name, ensure_dir=False):
    """
    Get the standardized path for an artifact.
    
    Args:
        site (str): Site name (e.g., 'NYU', 'UCLA')
        artifact_name (str): Name of the artifact file (e.g., 'teacher_mask.pt')
        ensure_dir (bool): If True, create the directory if it doesn't exist
    
    Returns:
        str: Path to the artifact
    """
    site_dir = os.path.join(ARTIFACTS_DIR, site)
    if ensure_dir:
        os.makedirs(site_dir, exist_ok=True)
    return os.path.join(site_dir, artifact_name)

def save_artifact(site, artifact_name, data):
    """
    Save an artifact to disk.
    
    Args:
        site (str): Site name
        artifact_name (str): Name of fithe file
        data: Data to save (torch.Tensor, dict, etc.)
    """
    path = get_artifact_path(site, artifact_name, ensure_dir=True)
    
    if artifact_name.endswith('.pt') or artifact_name.endswith('.pth'):
        torch.save(data, path)
    elif artifact_name.endswith('.json'):
        # Convert numpy types to python types for JSON serialization
        if isinstance(data, dict):
            data = {k: float(v) if isinstance(v, (np.float32, np.float64)) else v for k, v in data.items()}
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    elif artifact_name.endswith('.npy'):
        np.save(path, data)
    else:
        raise ValueError(f"Unsupported artifact extension: {artifact_name}")
    
    print(f"Saved artifact: {path}")

def load_artifact(site, artifact_name, map_location=None):
    """
    Load an artifact from disk.
    
    Args:
        site (str): Site name
        artifact_name (str): Start filename
        map_location: Device to load tensors to (optional)
    
    Returns:
        The loaded data, or None if not found
    """
    path = get_artifact_path(site, artifact_name)
    if not os.path.exists(path):
        return None
        
    if artifact_name.endswith('.pt') or artifact_name.endswith('.pth'):
        return torch.load(path, map_location=map_location)
    elif artifact_name.endswith('.json'):
        with open(path, 'r') as f:
            return json.load(f)
    elif artifact_name.endswith('.npy'):
        return np.load(path)
    else:
        raise ValueError(f"Unsupported artifact extension: {artifact_name}")

def exists_artifact(site, artifact_name):
    """Check if an artifact exists."""
    return os.path.exists(get_artifact_path(site, artifact_name))
