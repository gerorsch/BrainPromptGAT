"""
BrainGNN Loss Functions

This module implements loss functions inspired by BrainGNN for graph neural networks:
- TopK Loss: Forces attention scores to be sparse (0 or 1), facilitating interpretation
- Consistency Loss: Enforces that subjects of the same class rely on similar ROIs

These losses help the model learn interpretable attention patterns and consistent
feature selection across similar samples.
"""

import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter

EPS = 1e-10  # Small epsilon to avoid numerical issues in log operations

def topk_loss(s, ratio):
    """
    TopK Pooling Loss (BrainGNN).
    
    Forces the attention scores 's' to be sparse (either 0 or 1), facilitating interpretation.
    This loss encourages the model to focus on a subset of important ROIs.
    
    Mathematical formulation:
    - Top K scores should be close to 1: minimize -log(s_top_k)
    - Bottom K scores should be close to 0: minimize -log(1 - s_bottom_k)
    - Total loss = loss_keep + loss_discard
    
    Args:
        s: Attention scores / ROI weights [Batch, Num_Nodes]
           Should be in range [0, 1] (after softmax or sigmoid)
        ratio: Pooling ratio (0.5 means keep 50% of nodes).
               If > 0.5, it's treated as keeping ratio, so we penalize the bottom (1-ratio).
               Example: ratio=0.5 -> keep top 50%, discard bottom 50%
    
    Returns:
        torch.Tensor: TopK loss value (scalar, requires_grad=True)
                     Returns 0.0 if NaN/Inf detected (with warning)
    """
    # Check for NaN or Inf in input
    if torch.isnan(s).any() or torch.isinf(s).any():
        print(f"[Warning] topk_loss: NaN/Inf detected in input, returning 0")
        return torch.tensor(0.0, device=s.device, requires_grad=True)
    
    if ratio > 0.5:
        # If we want to keep, say, 70% (0.7), we penalize the bottom 30%.
        # BrainGNN logic seems to invert if > 0.5, ensuring we look at the tail properly.
        ratio = 1 - ratio
    
    # Ensure ratio is in [0, 1]
    ratio = max(0.0, min(1.0, ratio))
    
    # Sort scores to identify top-k and bottom-k
    s_sorted = s.sort(dim=1).values
    
    # Calculate number of nodes to penalize
    num_nodes = s.size(1)
    k = max(1, int(num_nodes * ratio))  # Ensure k >= 1
    k = min(k, num_nodes - 1)  # Ensure k < num_nodes to avoid empty slice
    
    # Check if k is valid
    if k <= 0 or k >= num_nodes:
        return torch.tensor(0.0, device=s.device, requires_grad=True)
    
    # Penalize:
    # 1. Top K scores should be close to 1 -> minimize -log(s)
    # 2. Bottom K scores should be close to 0 -> minimize -log(1-s)
    # Note: s_sorted[:,-k:] are the top k (largest values)
    #       s_sorted[:,:k] are the bottom k (smallest values)
    
    # Clamp values to avoid log(0) even with EPS
    s_sorted = torch.clamp(s_sorted, min=EPS, max=1-EPS)
    
    # Check for NaN after clamp
    if torch.isnan(s_sorted).any():
        print(f"[Warning] topk_loss: NaN after clamp, returning 0")
        return torch.tensor(0.0, device=s.device, requires_grad=True)
    
    # Calculate losses with safety checks
    top_k_scores = s_sorted[:, -k:]  # Top k scores
    bottom_k_scores = s_sorted[:, :k]  # Bottom k scores
    
    # Check if slices are not empty
    if top_k_scores.numel() == 0 or bottom_k_scores.numel() == 0:
        return torch.tensor(0.0, device=s.device, requires_grad=True)
    
    loss_keep = -torch.log(top_k_scores).mean()
    loss_discard = -torch.log(1 - bottom_k_scores).mean()
    
    # Check if losses are valid
    if torch.isnan(loss_keep) or torch.isinf(loss_keep):
        loss_keep = torch.tensor(0.0, device=s.device, requires_grad=True)
    if torch.isnan(loss_discard) or torch.isinf(loss_discard):
        loss_discard = torch.tensor(0.0, device=s.device, requires_grad=True)
    
    total_loss = loss_keep + loss_discard
    
    # Final check
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        print(f"[Warning] topk_loss: Final loss is NaN/Inf, returning 0")
        return torch.tensor(0.0, device=s.device, requires_grad=True)
    
    return total_loss


def consist_loss(s, device):
    """
    Group Level Consistency Loss (BrainGNN).
    
    Enforces that subjects of the same class rely on similar ROIs by penalizing
    variance in attention scores across subjects in the same group.
    
    Mathematical formulation:
    - W: Similarity matrix (all ones = force all subjects to be similar)
    - L: Graph Laplacian = D - W (where D is degree matrix)
    - Loss = Trace(S^T * L * S) / N^2
      This measures the variance of attention scores across subjects.
      Lower loss = more consistent ROI selection across subjects.
    
    Args:
        s: Attention scores for a group of subjects [Batch_Group, Num_Nodes]
           Each row represents one subject's attention scores over ROIs
        device: Torch device for tensor operations
    
    Returns:
        torch.Tensor: Consistency loss value (scalar)
                     Returns 0 if input is empty
    """
    if len(s) == 0:
        return 0
    
    # Ensure scores are normalized (BrainGNN uses sigmoid, we might use softmax or sigmoid in model)
    # Assuming 's' is already in [0, 1] range.
    s = torch.sigmoid(s) if s.max() > 1.0 else s
    
    # W: Similarity matrix between subjects (All ones = force everyone to be similar)
    W = torch.ones(s.shape[0], s.shape[0], device=device)
    
    # D: Degree matrix (diagonal matrix with row sums of W)
    D = torch.eye(s.shape[0], device=device) * torch.sum(W, dim=1)
    
    # L: Graph Laplacian
    L = D - W
    
    # Loss = Trace(S^T * L * S) / N^2
    # Measures the variance of scores across subjects
    # Lower values indicate more consistent ROI selection
    res = torch.trace(torch.transpose(s, 0, 1) @ L @ s) / (s.shape[0] * s.shape[0])
    
    return res


def attention_entropy_loss(attention_weights_list, edge_index, num_nodes=116):
    """
    Attention Entropy Loss for GAT layers.
    
    Forces attention to be sparse per node by minimizing entropy of attention distribution.
    This encourages the model to focus on a few important connections rather than
    distributing attention uniformly.
    
    Mathematical formulation:
    - H(α_i) = -Σ_j α_ij log(α_ij)  (entropy of attention for node i)
    - Loss = mean_i H(α_i)  (average entropy across all nodes)
    
    Lower entropy = more focused attention = better discrimination of connections.
    
    Args:
        attention_weights_list: List of attention weight tensors from GAT layers
                                 Each tensor has shape [E, H] where E is number of edges and H is number of heads
        edge_index: Edge connectivity [2, E] to map edges to nodes
        num_nodes: Number of nodes in the graph. Default: 116
    
    Returns:
        torch.Tensor: Entropy loss value (scalar, requires_grad=True)
                     Returns 0.0 if no attention weights provided or NaN/Inf detected
    """
    if not attention_weights_list or len(attention_weights_list) == 0:
        return torch.tensor(0.0, requires_grad=True)
    
    total_entropy = 0.0
    num_layers = 0
    
    for attn_weights in attention_weights_list:
        if attn_weights is None:
            continue
        
        # Check for NaN or Inf
        if torch.isnan(attn_weights).any() or torch.isinf(attn_weights).any():
            continue
        
        # Optimized: Vectorized computation of attention entropy
        # attn_weights shape: [E, H] where E is number of edges, H is number of heads
        row, col = edge_index[:2] if edge_index.dim() > 2 else edge_index
        
        # Handle batched graphs: map to canonical ROI indices
        row_mod = row % num_nodes
        
        # Sum attention over heads: [E, H] -> [E] (vectorized)
        attn_per_edge = attn_weights.sum(dim=-1) if attn_weights.dim() > 1 else attn_weights
        
        # Clamp to avoid log(0) - use in-place operation for efficiency
        attn_per_edge = torch.clamp(attn_per_edge, min=EPS, max=1.0)
        
        # Group attention by source node and normalize per node (vectorized scatter)
        attn_per_node_sum = scatter(attn_per_edge, row_mod, dim=0, dim_size=num_nodes, reduce='sum')  # [N]
        
        # Normalize: divide each edge's attention by its node's total (vectorized)
        attn_normalized = attn_per_edge / (attn_per_node_sum[row_mod] + EPS)  # [E]
        
        # Clamp again after normalization
        attn_normalized = torch.clamp(attn_normalized, min=EPS, max=1.0)
        
        # Calculate entropy per edge: -α_ij log(α_ij) (vectorized)
        log_attn = torch.log(attn_normalized + EPS)
        entropy_per_edge = -attn_normalized * log_attn  # [E]
        
        # Group by source node and sum (vectorized scatter)
        entropy_per_node = scatter(entropy_per_edge, row_mod, dim=0, dim_size=num_nodes, reduce='sum')  # [N]
        
        # Average entropy across nodes (vectorized mean)
        # Only consider nodes that have at least one edge
        node_has_edges = attn_per_node_sum > EPS
        if node_has_edges.sum() > 0:
            layer_entropy = entropy_per_node[node_has_edges].mean()
        else:
            layer_entropy = torch.tensor(0.0, device=attn_weights.device, requires_grad=True)
        
        # Check for NaN/Inf
        if torch.isnan(layer_entropy) or torch.isinf(layer_entropy):
            continue
        
        total_entropy = total_entropy + layer_entropy
        num_layers += 1
    
    if num_layers == 0:
        return torch.tensor(0.0, requires_grad=True)
    
    # Average entropy across layers
    avg_entropy = total_entropy / num_layers
    
    # Check final result
    if torch.isnan(avg_entropy) or torch.isinf(avg_entropy):
        return torch.tensor(0.0, requires_grad=True)
    
    return avg_entropy


def head_diversity_loss(attention_weights_list, edge_index, num_nodes=116):
    """
    Head Diversity Loss for multi-head GAT layers.
    
    Forces different attention heads to learn distinct patterns by penalizing
    similarity between attention distributions of different heads.
    
    Mathematical formulation:
    - L_div = Σ_{h≠h'} ||α^(h) - α^(h')||_2
      This measures the distance between attention patterns of different heads.
      Higher loss = more diverse heads = better capture of different connectivity patterns.
    
    Note: This loss is typically applied only to the first GAT layer (which has multiple heads).
    
    Args:
        attention_weights_list: List of attention weight tensors from GAT layers
                                 Each tensor has shape [E, H] where E is number of edges and H is number of heads
                                 Only layers with H > 1 are considered
        edge_index: Edge connectivity [2, E] (not directly used but kept for consistency)
        num_nodes: Number of nodes in the graph. Default: 116 (not directly used but kept for consistency)
    
    Returns:
        torch.Tensor: Diversity loss value (scalar, requires_grad=True)
                     Returns 0.0 if no multi-head attention weights provided or NaN/Inf detected
    """
    if not attention_weights_list or len(attention_weights_list) == 0:
        return torch.tensor(0.0, requires_grad=True)
    
    total_diversity = 0.0
    num_multihead_layers = 0
    
    for attn_weights in attention_weights_list:
        if attn_weights is None:
            continue
        
        # Check for NaN or Inf
        if torch.isnan(attn_weights).any() or torch.isinf(attn_weights).any():
            continue
        
        # attn_weights shape: [E, H] where E is number of edges, H is number of heads
        # Only process layers with multiple heads (H > 1)
        if attn_weights.dim() < 2 or attn_weights.shape[1] <= 1:
            continue
        
        num_heads = attn_weights.shape[1]
        
        # Optimized: Calculate pairwise L2 distance between heads using vectorized operations
        # Instead of nested loops, compute all pairwise distances at once
        # attn_weights: [E, H] -> expand to [E, H, H] for pairwise comparison
        # Use broadcasting: [E, H, 1] - [E, 1, H] -> [E, H, H]
        attn_expanded_1 = attn_weights.unsqueeze(-1)  # [E, H, 1]
        attn_expanded_2 = attn_weights.unsqueeze(-2)  # [E, 1, H]
        
        # Compute pairwise differences: [E, H, H]
        pairwise_diff = attn_expanded_1 - attn_expanded_2  # [E, H, H]
        
        # Compute L2 norm over edge dimension: [H, H]
        pairwise_l2 = torch.norm(pairwise_diff, p=2, dim=0)  # [H, H]
        
        # Extract upper triangle (excluding diagonal) to get unique pairs
        # Create mask for upper triangle
        triu_mask = torch.triu(torch.ones(num_heads, num_heads, device=attn_weights.device), diagonal=1).bool()
        pairwise_l2_upper = pairwise_l2[triu_mask]  # [num_pairs]
        
        # Check for NaN/Inf and filter
        valid_mask = ~(torch.isnan(pairwise_l2_upper) | torch.isinf(pairwise_l2_upper))
        if valid_mask.sum() > 0:
            layer_diversity = pairwise_l2_upper[valid_mask].mean()
        else:
            continue
            # Check for NaN/Inf
            if not (torch.isnan(layer_diversity) or torch.isinf(layer_diversity)):
                total_diversity = total_diversity + layer_diversity
                num_multihead_layers += 1
    
    if num_multihead_layers == 0:
        return torch.tensor(0.0, requires_grad=True)
    
    # Average diversity across layers
    avg_diversity = total_diversity / num_multihead_layers
    
    # We want to MAXIMIZE diversity, so we minimize the negative (or use as regularization)
    # Actually, we'll return the diversity directly and let the training loop decide
    # whether to maximize (subtract) or minimize (add) it
    
    # Check final result
    if torch.isnan(avg_diversity) or torch.isinf(avg_diversity):
        return torch.tensor(0.0, requires_grad=True)
    
    return avg_diversity


def mask_consistency_loss(mask_prompt, labels, device):
    """
    Mask Consistency Loss for structural consistency.
    
    Since the mask is global (shared across all subjects), this loss promotes structural
    consistency by penalizing high variance in mask values within similar connection patterns.
    This indirectly encourages the mask to be used consistently for subjects of the same class.
    
    Mathematical formulation:
    - Compute variance of mask values per ROI (row-wise variance): Var(P_M[i, :])
    - Compute variance of mask values per ROI (column-wise variance): Var(P_M[:, j])
    - Loss = mean(Var_rows) + mean(Var_cols)
      Lower loss = more consistent mask structure = more consistent usage across subjects
    
    Alternative interpretation:
    - Forces symmetric and smooth mask patterns
    - Encourages consistent mask values for similar connection types
    - Promotes structural regularity that benefits class-consistent usage
    
    Args:
        mask_prompt: Global mask prompt tensor [num_nodes, num_nodes]
        labels: Class labels [Batch] (kept for API compatibility, but mask is global)
        device: Torch device for tensor operations
    
    Returns:
        torch.Tensor: Consistency loss value (scalar, requires_grad=True)
                     Returns 0.0 if mask_prompt is None or contains NaN/Inf
    """
    if mask_prompt is None:
        return torch.tensor(0.0, device=device, requires_grad=True)
    
    # Check for NaN or Inf
    if torch.isnan(mask_prompt).any() or torch.isinf(mask_prompt).any():
        return torch.tensor(0.0, device=device, requires_grad=True)
    
    # Ensure mask is on correct device
    mask_prompt = mask_prompt.to(device)
    
    # Normalize mask to [0, 1] if needed (in case it's raw parameters)
    if mask_prompt.max() > 1.0 or mask_prompt.min() < 0.0:
        mask_normalized = torch.sigmoid(mask_prompt)
    else:
        mask_normalized = mask_prompt
    
    # Compute row-wise variance (variance of mask values for each source ROI)
    # Each row represents connections FROM a specific ROI
    row_variances = torch.var(mask_normalized, dim=1)  # [num_nodes]
    
    # Compute column-wise variance (variance of mask values for each target ROI)
    # Each column represents connections TO a specific ROI
    col_variances = torch.var(mask_normalized, dim=0)  # [num_nodes]
    
    # Average variance across all ROIs
    mean_row_variance = torch.mean(row_variances)
    mean_col_variance = torch.mean(col_variances)
    
    # Total consistency loss: lower variance = more consistent structure
    consistency_loss = mean_row_variance + mean_col_variance
    
    # Check for NaN/Inf in result
    if torch.isnan(consistency_loss) or torch.isinf(consistency_loss):
        return torch.tensor(0.0, device=device, requires_grad=True)
    
    return consistency_loss
