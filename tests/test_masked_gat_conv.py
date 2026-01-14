"""
Unit tests for MaskedGATConv.

Tests mask application, normalization, and compatibility with different numbers of heads.
"""

import torch
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_baseline_model import MaskedGATConv


def test_masked_gat_conv_basic():
    """Test basic functionality of MaskedGATConv."""
    num_nodes = 116
    in_channels = 64
    out_channels = 32
    num_heads = 2
    
    # Create mask prompt
    mask_prompt = torch.rand(num_nodes, num_nodes)
    
    # Create layer
    conv = MaskedGATConv(in_channels, out_channels, heads=num_heads, 
                        mask_prompt=mask_prompt, num_nodes=num_nodes,
                        add_self_loops=False)
    
    # Create dummy data
    x = torch.randn(num_nodes, in_channels)
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 10))
    
    # Forward pass
    out = conv(x, edge_index)
    
    assert out.shape == (num_nodes, out_channels * num_heads), \
        f"Expected output shape {(num_nodes, out_channels * num_heads)}, got {out.shape}"


def test_masked_gat_conv_no_mask():
    """Test MaskedGATConv without mask (should behave like GATConv)."""
    num_nodes = 116
    in_channels = 64
    out_channels = 32
    
    # Create layer without mask
    conv = MaskedGATConv(in_channels, out_channels, heads=1,
                        mask_prompt=None, num_nodes=num_nodes,
                        add_self_loops=False)
    
    # Create dummy data
    x = torch.randn(num_nodes, in_channels)
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 10))
    
    # Forward pass
    out = conv(x, edge_index)
    
    assert out.shape == (num_nodes, out_channels), \
        f"Expected output shape {(num_nodes, out_channels)}, got {out.shape}"


def test_masked_gat_conv_validation():
    """Test validation of mask_prompt compatibility."""
    num_nodes = 116
    in_channels = 64
    out_channels = 32
    
    # Create layer with wrong-sized mask (should raise error)
    wrong_mask = torch.rand(100, 100)  # Wrong size
    
    with pytest.raises(ValueError):
        conv = MaskedGATConv(in_channels, out_channels, heads=1,
                            mask_prompt=wrong_mask, num_nodes=num_nodes,
                            add_self_loops=False)
        x = torch.randn(num_nodes, in_channels)
        edge_index = torch.randint(0, num_nodes, (2, num_nodes * 10))
        conv(x, edge_index)


def test_masked_gat_conv_batched():
    """Test MaskedGATConv with batched graphs."""
    num_nodes = 116
    batch_size = 2
    in_channels = 64
    out_channels = 32
    
    # Create mask prompt
    mask_prompt = torch.rand(num_nodes, num_nodes)
    
    # Create layer
    conv = MaskedGATConv(in_channels, out_channels, heads=1,
                        mask_prompt=mask_prompt, num_nodes=num_nodes,
                        add_self_loops=False)
    
    # Create batched data (nodes from multiple graphs)
    total_nodes = batch_size * num_nodes
    x = torch.randn(total_nodes, in_channels)
    
    # Create edge_index for batched graphs
    # First graph: nodes 0-115, second graph: nodes 116-231
    edge_list = []
    for b in range(batch_size):
        offset = b * num_nodes
        # Add some edges within each graph
        for _ in range(num_nodes * 5):
            src = torch.randint(0, num_nodes, (1,)).item() + offset
            dst = torch.randint(0, num_nodes, (1,)).item() + offset
            edge_list.append([src, dst])
    
    edge_index = torch.tensor(edge_list).T
    
    # Forward pass
    out = conv(x, edge_index)
    
    assert out.shape == (total_nodes, out_channels), \
        f"Expected output shape {(total_nodes, out_channels)}, got {out.shape}"


def test_masked_gat_conv_attention_weights():
    """Test that attention weights are stored correctly."""
    num_nodes = 116
    in_channels = 64
    out_channels = 32
    
    # Create mask prompt
    mask_prompt = torch.rand(num_nodes, num_nodes)
    
    # Create layer
    conv = MaskedGATConv(in_channels, out_channels, heads=2,
                        mask_prompt=mask_prompt, num_nodes=num_nodes,
                        add_self_loops=False)
    
    # Create dummy data
    x = torch.randn(num_nodes, in_channels)
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 10))
    
    # Forward pass
    out, (edge_idx, attn_weights) = conv(x, edge_index, return_attention_weights=True)
    
    # Check that attention weights are returned
    assert attn_weights is not None, "Attention weights should be returned"
    assert len(attn_weights) == len(edge_idx[0]), \
        f"Attention weights length {len(attn_weights)} should match edge_index length {len(edge_idx[0])}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
