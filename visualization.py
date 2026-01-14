"""
Visualization utilities for BrainPromptGAT.

This module provides functions to visualize attention weights, masks, and other
model components for analysis and debugging.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Optional, List, Tuple


def visualize_mask(mask: torch.Tensor, save_path: Optional[str] = None, 
                   title: str = "Global Adjacency Mask", cmap: str = 'viridis',
                   figsize: Tuple[int, int] = (10, 8)):
    """
    Visualize the global adjacency mask as a heatmap.
    
    Args:
        mask: Mask tensor [num_nodes, num_nodes]
        save_path: Optional path to save the figure. If None, displays interactively.
        title: Title for the plot
        cmap: Colormap for the heatmap
        figsize: Figure size (width, height)
    
    Returns:
        matplotlib figure object
    """
    # Convert to numpy if tensor
    if isinstance(mask, torch.Tensor):
        mask_np = mask.detach().cpu().numpy()
    else:
        mask_np = np.array(mask)
    
    # Normalize mask to [0, 1] if needed
    if mask_np.max() > 1.0 or mask_np.min() < 0.0:
        mask_np = 1 / (1 + np.exp(-mask_np))  # Sigmoid
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    im = ax.imshow(mask_np, cmap=cmap, aspect='auto', vmin=0, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Mask Value', rotation=270, labelpad=20)
    
    # Labels and title
    ax.set_xlabel('Target ROI')
    ax.set_ylabel('Source ROI')
    ax.set_title(title)
    
    # Add grid for better readability
    ax.grid(False)
    
    # Save or show
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Visualization] Saved mask heatmap to {save_path}")
        plt.close(fig)
    else:
        plt.show()
    
    return fig


def visualize_attention_weights(attention_weights: torch.Tensor, edge_index: torch.Tensor,
                                num_nodes: int = 116, save_path: Optional[str] = None,
                                title: str = "Attention Weights", head_idx: int = 0,
                                figsize: Tuple[int, int] = (10, 8)):
    """
    Visualize attention weights as a heatmap.
    
    Args:
        attention_weights: Attention weights tensor [E, H] or [E]
        edge_index: Edge connectivity [2, E]
        num_nodes: Number of nodes in the graph
        save_path: Optional path to save the figure
        title: Title for the plot
        head_idx: Which head to visualize (if multi-head, default: 0)
        figsize: Figure size (width, height)
    
    Returns:
        matplotlib figure object
    """
    # Convert to numpy if tensor
    if isinstance(attention_weights, torch.Tensor):
        attn_np = attention_weights.detach().cpu().numpy()
    else:
        attn_np = np.array(attention_weights)
    
    # Handle multi-head: select specific head
    if attn_np.ndim > 1 and attn_np.shape[1] > 1:
        attn_np = attn_np[:, head_idx]
    
    # Convert edge_index to numpy
    if isinstance(edge_index, torch.Tensor):
        edge_idx_np = edge_index.detach().cpu().numpy()
    else:
        edge_idx_np = np.array(edge_index)
    
    # Create attention matrix [num_nodes, num_nodes]
    attn_matrix = np.zeros((num_nodes, num_nodes))
    row, col = edge_idx_np[0], edge_idx_np[1]
    
    # Map to canonical indices (handle batched graphs)
    row_mod = row % num_nodes
    col_mod = col % num_nodes
    
    # Fill matrix (sum if multiple edges between same nodes)
    for i in range(len(row_mod)):
        attn_matrix[row_mod[i], col_mod[i]] += attn_np[i]
    
    # Normalize rows (each row sums to 1)
    row_sums = attn_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # Avoid division by zero
    attn_matrix = attn_matrix / row_sums
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    im = ax.imshow(attn_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', rotation=270, labelpad=20)
    
    # Labels and title
    ax.set_xlabel('Target ROI')
    ax.set_ylabel('Source ROI')
    ax.set_title(f"{title} (Head {head_idx})")
    
    # Save or show
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Visualization] Saved attention heatmap to {save_path}")
        plt.close(fig)
    else:
        plt.show()
    
    return fig


def visualize_attention_per_head(attention_weights: torch.Tensor, edge_index: torch.Tensor,
                                 num_nodes: int = 116, num_heads: int = 4,
                                 save_path: Optional[str] = None,
                                 title: str = "Attention Weights per Head",
                                 figsize: Tuple[int, int] = (15, 12)):
    """
    Visualize attention weights for each head in a multi-head attention layer.
    
    Args:
        attention_weights: Attention weights tensor [E, H]
        edge_index: Edge connectivity [2, E]
        num_nodes: Number of nodes in the graph
        num_heads: Number of attention heads
        save_path: Optional path to save the figure
        title: Title for the plot
        figsize: Figure size (width, height)
    
    Returns:
        matplotlib figure object
    """
    # Convert to numpy if tensor
    if isinstance(attention_weights, torch.Tensor):
        attn_np = attention_weights.detach().cpu().numpy()
    else:
        attn_np = np.array(attention_weights)
    
    if attn_np.ndim < 2 or attn_np.shape[1] != num_heads:
        raise ValueError(f"Expected attention_weights shape [E, {num_heads}], got {attn_np.shape}")
    
    # Convert edge_index
    if isinstance(edge_index, torch.Tensor):
        edge_idx_np = edge_index.detach().cpu().numpy()
    else:
        edge_idx_np = np.array(edge_index)
    
    # Create subplot grid
    n_cols = min(4, num_heads)  # Max 4 columns
    n_rows = (num_heads + n_cols - 1) // n_cols  # Ceiling division
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if num_heads == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    row, col = edge_idx_np[0], edge_idx_np[1]
    row_mod = row % num_nodes
    col_mod = col % num_nodes
    
    for h in range(num_heads):
        ax = axes[h]
        
        # Create attention matrix for this head
        attn_matrix = np.zeros((num_nodes, num_nodes))
        attn_head = attn_np[:, h]
        
        for i in range(len(row_mod)):
            attn_matrix[row_mod[i], col_mod[i]] += attn_head[i]
        
        # Normalize rows
        row_sums = attn_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        attn_matrix = attn_matrix / row_sums
        
        # Plot heatmap
        im = ax.imshow(attn_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        ax.set_title(f'Head {h}')
        ax.set_xlabel('Target ROI')
        ax.set_ylabel('Source ROI')
        
        # Add colorbar
        plt.colorbar(im, ax=ax)
    
    # Hide unused subplots
    for h in range(num_heads, len(axes)):
        axes[h].axis('off')
    
    plt.suptitle(title, fontsize=14, y=0.995)
    plt.tight_layout()
    
    # Save or show
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Visualization] Saved multi-head attention plot to {save_path}")
        plt.close(fig)
    else:
        plt.show()
    
    return fig


def visualize_mask_evolution(masks_over_epochs: List[torch.Tensor], 
                             epochs: List[int],
                             save_path: Optional[str] = None,
                             title: str = "Mask Evolution Over Training",
                             figsize: Tuple[int, int] = (15, 10)):
    """
    Visualize how the mask evolves over training epochs.
    
    Args:
        masks_over_epochs: List of mask tensors, one per epoch
        epochs: List of epoch numbers corresponding to masks
        save_path: Optional path to save the figure
        title: Title for the plot
        figsize: Figure size (width, height)
    
    Returns:
        matplotlib figure object
    """
    n_epochs = len(masks_over_epochs)
    n_cols = min(4, n_epochs)
    n_rows = (n_epochs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_epochs == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, (mask, epoch) in enumerate(zip(masks_over_epochs, epochs)):
        ax = axes[idx]
        
        # Convert to numpy
        if isinstance(mask, torch.Tensor):
            mask_np = mask.detach().cpu().numpy()
        else:
            mask_np = np.array(mask)
        
        # Normalize if needed
        if mask_np.max() > 1.0 or mask_np.min() < 0.0:
            mask_np = 1 / (1 + np.exp(-mask_np))
        
        # Plot
        im = ax.imshow(mask_np, cmap='viridis', aspect='auto', vmin=0, vmax=1)
        ax.set_title(f'Epoch {epoch}')
        ax.set_xlabel('Target ROI')
        ax.set_ylabel('Source ROI')
        plt.colorbar(im, ax=ax)
    
    # Hide unused subplots
    for idx in range(n_epochs, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(title, fontsize=14, y=0.995)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Visualization] Saved mask evolution plot to {save_path}")
        plt.close(fig)
    else:
        plt.show()
    
    return fig
