"""
Unit tests for loss functions.

Tests attention_entropy_loss, head_diversity_loss, and mask_consistency_loss.
"""

import torch
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from braingnn_losses import attention_entropy_loss, head_diversity_loss, mask_consistency_loss


def test_attention_entropy_loss_basic():
    """Test basic functionality of attention_entropy_loss."""
    num_nodes = 116
    num_edges = 500
    num_heads = 2
    
    # Create dummy attention weights [E, H]
    attention_weights = torch.rand(num_edges, num_heads)
    # Normalize to make valid attention distribution
    attention_weights = torch.softmax(attention_weights, dim=0)
    
    # Create edge_index
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    # Calculate loss
    loss = attention_entropy_loss([attention_weights], edge_index, num_nodes=num_nodes)
    
    assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
    assert loss.requires_grad, "Loss should require gradients"
    assert not torch.isnan(loss), "Loss should not be NaN"
    assert not torch.isinf(loss), "Loss should not be Inf"
    assert loss.item() >= 0, "Entropy loss should be non-negative"


def test_attention_entropy_loss_empty():
    """Test attention_entropy_loss with empty input."""
    edge_index = torch.randint(0, 116, (2, 100))
    loss = attention_entropy_loss([], edge_index, num_nodes=116)
    
    assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
    assert loss.item() == 0.0, "Loss should be 0.0 for empty input"


def test_head_diversity_loss_basic():
    """Test basic functionality of head_diversity_loss."""
    num_nodes = 116
    num_edges = 500
    num_heads = 4
    
    # Create dummy attention weights [E, H]
    attention_weights = torch.rand(num_edges, num_heads)
    attention_weights = torch.softmax(attention_weights, dim=0)
    
    # Create edge_index
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    # Calculate loss
    loss = head_diversity_loss([attention_weights], edge_index, num_nodes=num_nodes)
    
    assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
    assert loss.requires_grad, "Loss should require gradients"
    assert not torch.isnan(loss), "Loss should not be NaN"
    assert not torch.isinf(loss), "Loss should not be Inf"
    assert loss.item() >= 0, "Diversity loss should be non-negative"


def test_head_diversity_loss_single_head():
    """Test head_diversity_loss with single head (should return 0.0)."""
    num_nodes = 116
    num_edges = 500
    
    # Single head attention weights [E, 1]
    attention_weights = torch.rand(num_edges, 1)
    attention_weights = torch.softmax(attention_weights, dim=0)
    
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    loss = head_diversity_loss([attention_weights], edge_index, num_nodes=num_nodes)
    
    assert loss.item() == 0.0, "Diversity loss should be 0.0 for single head"


def test_mask_consistency_loss_basic():
    """Test basic functionality of mask_consistency_loss."""
    num_nodes = 116
    batch_size = 8
    
    # Create mask prompt
    mask_prompt = torch.rand(num_nodes, num_nodes)
    
    # Create dummy labels
    labels = torch.randint(0, 2, (batch_size,))
    device = torch.device('cpu')
    
    # Calculate loss
    loss = mask_consistency_loss(mask_prompt, labels, device)
    
    assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
    assert loss.requires_grad, "Loss should require gradients"
    assert not torch.isnan(loss), "Loss should not be NaN"
    assert not torch.isinf(loss), "Loss should not be Inf"
    assert loss.item() >= 0, "Consistency loss should be non-negative"


def test_mask_consistency_loss_none():
    """Test mask_consistency_loss with None mask."""
    labels = torch.randint(0, 2, (8,))
    device = torch.device('cpu')
    
    loss = mask_consistency_loss(None, labels, device)
    
    assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
    assert loss.item() == 0.0, "Loss should be 0.0 for None mask"


def test_mask_consistency_loss_normalized():
    """Test mask_consistency_loss with normalized mask."""
    num_nodes = 116
    batch_size = 8
    
    # Create normalized mask [0, 1]
    mask_prompt = torch.rand(num_nodes, num_nodes)
    
    labels = torch.randint(0, 2, (batch_size,))
    device = torch.device('cpu')
    
    loss = mask_consistency_loss(mask_prompt, labels, device)
    
    assert not torch.isnan(loss), "Loss should not be NaN"
    assert not torch.isinf(loss), "Loss should not be Inf"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
