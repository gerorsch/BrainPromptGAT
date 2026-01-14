
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import softmax

class PreSoftmaxMaskedGATConv(GATConv):
    """
    GATConv with Pre-Softmax Gating (Option A: Additive Logit Bias).
    
    Formula:
    e'_ij = e_ij + lambda * log(epsilon + sigma(P_ij))
    
    where:
    - e_ij: Raw attention score (before softmax)
    - P_ij: Mask prompt value for edge (i,j)
    - sigma: Sigmoid function
    - lambda: scaling factor (fixed or learnable, here fixed=1.0 for simplicity unless specified)
    - epsilon: small constant for stability
    """
    def __init__(self, *args, mask_prompt=None, num_nodes=116, gate_lambda=1.0, epsilon=1e-8, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_prompt = mask_prompt # (N, N) parameter or tensor
        self.num_nodes = num_nodes
        self.gate_lambda = gate_lambda
        self.epsilon = epsilon
        
        # Debug / Stats storage
        self.last_stats = {}
        
    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=False, size=None):
        # We override forward mainly to intercept 'alpha' before softmax
        # Copying minimal logic from GATConv.forward and injecting gate
        
        H, C = self.heads, self.out_channels
        
        if isinstance(x, torch.Tensor):
             x_src = x_dst = self.lin_src(x).view(-1, H, C)
        else:
             x_src, x_dst = x
             x_src = self.lin_src(x_src).view(-1, H, C)
             x_dst = self.lin_dst(x_dst).view(-1, H, C)
             
        # Tuple for propagate
        x_tuple = (x_src, x_dst)
        
        # Compute Alpha (Raw Attention Scores)
        col, row = edge_index[0], edge_index[1]
        
        alpha_src = (x_src * self.att_src).sum(dim=-1) # [N, H]
        alpha_dst = (x_dst * self.att_dst).sum(dim=-1) # [N, H]
        
        alpha = alpha_src[col] + alpha_dst[row] # [E, H]
        
        if self.lin_edge is not None and edge_attr is not None:
             if edge_attr.dim() == 1:
                 edge_attr = edge_attr.unsqueeze(-1)
             edge_feat = self.lin_edge(edge_attr).view(-1, H, C)
             alpha_edge = (edge_feat * self.att_edge).sum(dim=-1)
             alpha = alpha + alpha_edge
             
        alpha = F.leaky_relu(alpha, self.negative_slope)
        
        # --- PRE-SOFTMAX GATING INJECTION ---
        if self.mask_prompt is not None:
            # Get P_ij from mask_prompt
            # Handle batching? 
            # If edge_index indices exceed num_nodes, we wrap them (modulo)
            # Assuming mask_prompt is (num_nodes, num_nodes)
            
            row_mod = row % self.num_nodes
            col_mod = col % self.num_nodes
            
            # P_ij
            P_ij = self.mask_prompt[row_mod, col_mod] # [E]
            
            # Expand to heads if necessary (usually shared across heads for structure)
            if P_ij.dim() == 1:
                P_ij = P_ij.unsqueeze(-1) # [E, 1]
            
            # Calculate Gate: b_ij = log(epsilon + sigma(P_ij))
            # Note: If mask_prompt is already logsigmoid processed compatible, we use it directly?
            # Creating explicit gate
            
            # Option A: Additive
            gate_value = torch.log(self.epsilon + torch.sigmoid(P_ij))
            
            # Apply: e' = e + lambda * gate
            alpha = alpha + self.gate_lambda * gate_value
            
            # Statistics for debug
            with torch.no_grad():
                self.last_stats['gate_mean'] = gate_value.mean().item()
                self.last_stats['gate_sparsity'] = (torch.sigmoid(P_ij) < 0.1).float().mean().item()
        
        # --- END INJECTION ---
        
        # Softmax
        original_alpha_shape = alpha.shape
        alpha = softmax(alpha, row)
        
        # Calculate Entropy for stats
        with torch.no_grad():
             # Avoid log(0)
             entropy = -(alpha * torch.log(alpha + 1e-16)).sum(dim=-1).mean().item()
             self.last_stats['attn_entropy'] = entropy

        self.dropout_layer = nn.Dropout(self.dropout)
        alpha = self.dropout_layer(alpha)
        
        # Phase 2: Expose attention weights for inspection
        self._alpha = alpha.detach()
        
        # Propagate
        if size is None:
            if isinstance(x, tuple):
                 size = (x[0].size(0), x[1].size(0))
            elif isinstance(x, torch.Tensor):
                 size = (x.size(0), x.size(0))
                 
        out = self.propagate(edge_index, x=x_tuple, alpha=alpha, edge_attr=edge_attr, size=size)
        
        if self.concat:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)
            
        if self.bias is not None:
            out = out + self.bias
            
        if return_attention_weights:
            return out, (edge_index, alpha)
        return out
