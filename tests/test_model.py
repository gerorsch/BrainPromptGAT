"""
Unit tests for GATBaselineModel.

Tests initialization, forward pass, and mask initialization.
"""

import torch
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_baseline_model import GATBaselineModel
from torch_geometric.data import Data, Batch


def test_model_initialization():
    """Test model initialization with default parameters."""
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2
    )
    
    assert model.num_nodes == 116, "num_nodes should be 116"
    assert model.global_adj is not None, "global_adj should be initialized"


def test_model_forward():
    """Test model forward pass."""
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2
    )
    
    # Create dummy batch data
    num_nodes_batch = 116
    x = torch.randn(num_nodes_batch, 116)
    edge_index = torch.randint(0, num_nodes_batch, (2, num_nodes_batch * 10))
    edge_attr = torch.randn(len(edge_index[0]), 1)
    batch = torch.zeros(num_nodes_batch, dtype=torch.long)
    
    batch_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
    
    # Forward pass
    outputs, weights, features = model(batch_data)
    
    assert outputs.shape == (1, 2), f"Expected output shape (1, 2), got {outputs.shape}"
    assert weights is not None, "Attention weights should be returned"


def test_model_mask_init_strategies():
    """Test different mask initialization strategies."""
    strategies = ['uniform', 'sparse', 'identity']
    
    for strategy in strategies:
        model = GATBaselineModel(
            num_nodes=116,
            input_dim=116,
            hidden_dim=64,
            num_heads=2,
            num_layers=2,
            num_classes=2,
            mask_init_strategy=strategy
        )
        
        assert model.global_adj is not None, f"global_adj should be initialized for strategy {strategy}"
        assert model.global_adj.shape == (116, 116), \
            f"global_adj shape should be (116, 116) for strategy {strategy}"


def test_model_mask_init_correlation():
    """Test mask initialization with correlation_mean strategy."""
    # Create dummy correlation data
    num_subjects = 10
    num_windows = 25
    num_nodes = 116
    init_data = torch.randn(num_subjects, num_windows, num_nodes, num_nodes)
    
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2,
        mask_init_strategy='correlation_mean',
        mask_init_data=init_data
    )
    
    assert model.global_adj is not None, "global_adj should be initialized"
    assert model.global_adj.shape == (116, 116), "global_adj shape should be (116, 116)"


def test_model_initialize_mask_from_external():
    """Test initializing mask from external tensor."""
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2,
        ablation_mask='with_mask'
    )
    
    # Create external mask
    external_mask = torch.randn(116, 116)
    
    # Initialize
    model.initialize_mask_from_external(external_mask)
    
    # Check that mask was updated
    assert torch.allclose(model.global_adj, external_mask), \
        "Mask should match external mask after initialization"


def test_model_initialize_mask_from_external_wrong_shape():
    """Test that wrong shape raises error."""
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2,
        ablation_mask='with_mask'
    )
    
    # Create wrong-sized mask
    wrong_mask = torch.randn(100, 100)
    
    with pytest.raises(ValueError):
        model.initialize_mask_from_external(wrong_mask)


def test_model_no_mask_mode():
    """Test model in no_mask mode."""
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2,
        ablation_mask='no_mask'
    )
    
    assert model.global_adj is None, "global_adj should be None in no_mask mode"
    
    # Should raise error if trying to initialize mask
    external_mask = torch.randn(116, 116)
    with pytest.raises(ValueError):
        model.initialize_mask_from_external(external_mask)


def test_model_get_mask_prompt_l1_norm():
    """Test getting L1 norm of mask."""
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2,
        ablation_mask='with_mask'
    )
    
    l1_norm = model.get_mask_prompt_l1_norm()
    
    assert isinstance(l1_norm, torch.Tensor), "L1 norm should be a tensor"
    assert l1_norm.item() >= 0, "L1 norm should be non-negative"


def test_model_batched_forward():
    """Test model forward pass with batched graphs."""
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116,
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        num_classes=2
    )
    
    # Create batched data (2 graphs)
    batch_size = 2
    num_nodes_per_graph = 116
    total_nodes = batch_size * num_nodes_per_graph
    
    x = torch.randn(total_nodes, 116)
    edge_list = []
    batch = []
    
    for b in range(batch_size):
        offset = b * num_nodes_per_graph
        batch.extend([b] * num_nodes_per_graph)
        # Add edges within each graph
        for _ in range(num_nodes_per_graph * 5):
            src = torch.randint(0, num_nodes_per_graph, (1,)).item() + offset
            dst = torch.randint(0, num_nodes_per_graph, (1,)).item() + offset
            edge_list.append([src, dst])
    
    edge_index = torch.tensor(edge_list).T
    edge_attr = torch.randn(len(edge_list), 1)
    batch = torch.tensor(batch, dtype=torch.long)
    
    batch_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
    
    # Forward pass
    outputs, weights, features = model(batch_data)
    
    assert outputs.shape == (batch_size, 2), \
        f"Expected output shape ({batch_size}, 2), got {outputs.shape}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
