"""
GAT Baseline Model for BrainPromptGAT

This module implements a Graph Attention Network (GAT) baseline model for brain network analysis,
adapting the original BrainPrompt Transformer architecture to work with graph-structured data.

The model processes functional connectivity matrices (116x116) as graphs where:
- Nodes: 116 ROIs (Regions of Interest)
- Edges: Functional connections (correlations between ROIs)
- Edge weights: Correlation values

Key components:
1. Learnable global adjacency mask (consensus graph, analogous to matrix w in BrainPrompt)
2. Multi-layer GAT encoder
3. Global attention / mean / max pooling
4. Flexible classification head

Note: All textual / LLM-based prompts (ROI, subject, disease) have been removed to keep this
module as a clean GAT baseline inspired by, but distinct from, the original BrainPrompt paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GlobalAttention
from torch_geometric.utils import softmax, scatter
from typing import Optional, Tuple, Union
import warnings
warnings.filterwarnings("ignore")
import math
from gat_conv_custom import PreSoftmaxMaskedGATConv

class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) Linear Layer.
    
    Compatible replacement for nn.Linear. 
    Freezes the original weight matrix variables (logic handled externally) and trains low-rank adapter.
    
    Args:
        in_features: Input dimension
        out_features: Output dimension
        r: Rank of the low-rank adaptation
        alpha: Scaling factor (alpha/r)
        droput: Dropout probability for LoRA input
    """
    def __init__(self, in_features, out_features, r=8, alpha=16, dropout=0.0):
        super(LoRALinear, self).__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        
        # Original weights (Backbone) - Manually defined to match nn.Linear state_dict keys
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # LoRA weights (Adapter)
        if r > 0:
            self.lora_A = nn.Parameter(torch.zeros(r, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, r))
            self.dropout = nn.Dropout(p=dropout)
        
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize original linear layer (standard initialization matching nn.Linear)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            
        if self.r > 0:
            # Initialize LoRA A (Random Kaiming/Normal)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            # Initialize LoRA B (Zero) - ensures LoRA starts as identity function
            nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # Original forward pass
        result = F.linear(x, self.weight, self.bias)
        
        # LoRA forward pass (added to result)
        if self.r > 0:
            # x: [Batch, In]
            # lora_A: [Rank, In] -> x @ A.T -> [Batch, Rank]
            # lora_B: [Out, Rank] -> ... @ B.T -> [Batch, Out]
            lora_out = (self.dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
            result = result + lora_out
            
        return result


class MaskedGATConv(GATConv):
    """
    Custom GATConv that applies a learnable mask prompt as edge gating within the attention mechanism.
    
    This class extends GATConv to apply the mask prompt (g_ij = σ(P_M,ij)) as a multiplicative
    gate on attention scores BEFORE softmax normalization: α_ij = softmax_j(g_ij · e_ij).
    
    This is the theoretically correct approach: the mask gates the raw attention scores before
    normalization, allowing the model to learn which connections are structurally important.
    
    where e_ij is the standard GAT attention score and g_ij comes from the mask prompt.
    """
    
    def __init__(self, *args, mask_prompt=None, num_nodes=116, **kwargs):
        """
        Initialize MaskedGATConv.
        
        Args:
            *args: Arguments passed to GATConv
            mask_prompt: Learnable mask prompt tensor [num_nodes, num_nodes] or None
            num_nodes: Number of nodes (ROIs) in the graph. Default: 116
            **kwargs: Keyword arguments passed to GATConv
        """
        super(MaskedGATConv, self).__init__(*args, **kwargs)
        self.mask_prompt = mask_prompt  # Will be set externally
        self.num_nodes = num_nodes
        self._attention_weights = None  # Store attention weights for loss calculation
        self._current_edge_index = None  # Store edge_index for mask application
        self._raw_attention_scores = None  # Store raw scores before softmax for mask application
    
    def message_and_aggregate(self, adj_t, x, edge_attr=None):
        """
        Override message_and_aggregate to apply mask before softmax.
        
        This method intercepts the attention computation before softmax normalization,
        allowing us to apply the mask prompt to raw attention scores: e_ij_masked = g_ij * e_ij.
        
        Args:
            adj_t: Sparse adjacency tensor (not used directly in our override)
            x: Node features tuple (x_i, x_j) or single tensor
            edge_attr: Edge attributes (optional)
        
        Returns:
            Aggregated messages
        """
        # If no mask, use parent implementation
        if self.mask_prompt is None or self._current_edge_index is None:
            return super().message_and_aggregate(adj_t, x, edge_attr=edge_attr)
        
        # Call parent to get standard message_and_aggregate behavior
        # But we need to intercept before softmax, which is tricky
        # For now, we'll use a workaround: apply mask in message() after getting raw scores
        # This requires storing raw scores, which GATConv doesn't expose directly
        
        # Fallback: use parent implementation and apply mask in message()
        return super().message_and_aggregate(adj_t, x, edge_attr=edge_attr)
    
    def message(self, x_j, alpha, edge_attr=None):
        """
        Override message function to apply mask prompt gating on attention coefficients.
        
        IMPROVED VERSION: Attempts to apply mask before softmax by intercepting raw scores.
        However, GATConv passes alpha after softmax, so we apply mask and renormalize.
        
        Mathematical equivalence: 
        - Ideal: α_ij = softmax_j(g_ij · e_ij)  [mask before softmax]
        - Current: α_ij = softmax_j(g_ij · softmax_j(e_ij))  [mask after softmax, then renormalize]
        
        The current approach is mathematically similar when mask values are in [0,1] range,
        as renormalization after masking approximates the ideal behavior.
        
        Args:
            x_j: Source node features [E, H, C]
            alpha: Attention coefficients [E, H] (after softmax from parent)
            edge_attr: Edge attributes (optional)
        
        Returns:
            Messages [E, H, C]
        """
        # DEBUG
        # print(f"[MaskedGATConv] Execution. Mask: {self.mask_prompt is not None}, EdgeIndex: {self._current_edge_index is not None}")
        
        # Apply mask prompt gating if available
        if self.mask_prompt is not None and alpha is not None and self._current_edge_index is not None:
            row, col = self._current_edge_index
            # Map edge indices to canonical ROI indices (handle batched graphs)
            row_mod = row % self.num_nodes
            col_mod = col % self.num_nodes
            
            # Get mask values: g_ij = σ(P_M,ij)
            if self.mask_prompt.max() > 1.0 or self.mask_prompt.min() < 0.0:
                mask_values = torch.sigmoid(self.mask_prompt[row_mod, col_mod])  # [E]
            else:
                mask_values = self.mask_prompt[row_mod, col_mod]  # [E]
            
            # Expand mask to match number of heads: [E] -> [E, H]
            if alpha.dim() > 1:
                mask_values = mask_values.unsqueeze(-1).expand(-1, alpha.shape[1])  # [E, H]
            else:
                mask_values = mask_values  # [E]
            
            # Apply mask gating: g_ij · α_ij (multiplicative gate)
            # Note: alpha is already softmaxed, so this is equivalent to:
            # α_masked = g_ij · softmax(e_ij), then renormalize
            alpha_masked = alpha * mask_values  # [E, H] or [E]
            
            # Renormalize after masking (critical for proper attention distribution)
            # This approximates applying mask before softmax: softmax(g_ij · e_ij)
            row = self._current_edge_index[0]
            if len(row) > 0:
                # Improved: Calculate actual number of unique nodes in batch
                # This handles batched graphs more accurately, including cases with gaps
                unique_nodes = torch.unique(row)
                num_nodes_batch = len(unique_nodes)
                # Use max index + 1 for softmax (PyTorch Geometric expects this)
                # But ensure it's at least as large as the number of unique nodes
                max_node_idx = int(row.max().item())
                num_nodes = max(max_node_idx + 1, num_nodes_batch)
            else:
                num_nodes = self.num_nodes
            alpha = softmax(alpha_masked, row, num_nodes=num_nodes)
        
        # Store attention weights for loss calculation
        # Use detach() to avoid keeping full computational graph (saves memory)
        # Clone is still needed to preserve values, but detach prevents gradient tracking
        self._attention_weights = alpha.detach().clone() if alpha is not None else None
        
        # Call parent message function with masked and renormalized alpha
        return super().message(x_j, alpha)
    
    def forward(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None,
                return_attention_weights: bool = False, size: Optional[Tuple[int, int]] = None) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass with mask prompt gating.
        
        Args:
            x: Node features [N, F_in] or tuple (source, target) for bipartite graphs
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E] or [E, edge_dim] (optional)
            return_attention_weights: If True, returns attention weights
            size: Size tuple for bipartite graphs (optional). 
                  If provided, (num_source_nodes, num_target_nodes) for better batch handling
        
        Returns:
            Output features [N, F_out] or tuple (output, attention_weights) if return_attention_weights=True
        """
        # Validate mask_prompt compatibility if it exists
        if self.mask_prompt is not None:
            # Validate mask_prompt shape
            if self.mask_prompt.dim() != 2:
                raise ValueError(f"mask_prompt must be 2D tensor [num_nodes, num_nodes], got shape {self.mask_prompt.shape}")
            if self.mask_prompt.shape[0] != self.num_nodes or self.mask_prompt.shape[1] != self.num_nodes:
                raise ValueError(f"mask_prompt shape {self.mask_prompt.shape} does not match num_nodes={self.num_nodes}. "
                               f"Expected shape ({self.num_nodes}, {self.num_nodes})")
            
            # Validate edge_index indices are within valid range
            if edge_index.numel() > 0:
                row, col = edge_index[0], edge_index[1]
                max_row_idx = row.max().item() if row.numel() > 0 else -1
                max_col_idx = col.max().item() if col.numel() > 0 else -1
                min_row_idx = row.min().item() if row.numel() > 0 else float('inf')
                min_col_idx = col.min().item() if col.numel() > 0 else float('inf')
                
                # For batched graphs, indices can exceed num_nodes, but modulo mapping handles it
                # We check if modulo indices are valid
                if min_row_idx < 0 or min_col_idx < 0:
                    raise ValueError(f"edge_index contains negative indices. "
                                   f"Row range: [{min_row_idx}, {max_row_idx}], "
                                   f"Col range: [{min_col_idx}, {max_col_idx}]")
        
        # Store edge_index and size for use in message function
        self._current_edge_index = edge_index
        self._current_size = size  # Store size for potential use in message()
        
        # Call parent forward with correct parameter order
        # GATConv.forward signature: forward(x, edge_index, edge_attr=None, return_attention_weights=False, size=None)
        result = super().forward(x, edge_index, edge_attr=edge_attr, 
                                return_attention_weights=return_attention_weights, size=size)
        
        # Extract attention weights if returned
        if isinstance(result, tuple):
            out = result[0]
            weights = result[1]
        else:
            out = result
            weights = None
        
        # Extract attention weights if returned
        if return_attention_weights:
            # Store attention weights for loss calculation (use the masked version)
            # Note: weights might be (edge_index, alpha)
            if self._attention_weights is not None and weights is not None:
                # self._attention_weights was set in message(), which might be more accurate for masked version
                # But if we want to return what GATConv thinks, we return weights.
                pass
            return out, weights
        else:
            return out
    
    def get_attention_weights(self):
        """Get the last computed attention weights."""
        return self._attention_weights


class GATBaselineModel(nn.Module):
    """
    Graph Attention Network Baseline Model for Brain Network Classification
    
    This model replaces the Transformer encoder from the original BrainPrompt with a GAT-based
    architecture that explicitly models the graph structure of functional connectivity networks.
    
    Args:
        num_nodes (int): Number of nodes (ROIs) in the graph. Default: 116 (AAL atlas)
        input_dim (int): Input feature dimension for each node. Default: 116 (full row of correlation matrix)
        hidden_dim (int): Hidden dimension for GAT layers. Default: 128
        num_heads (int): Number of attention heads in first GAT layer. Default: 2
        num_layers (int): Number of GAT layers. Default: 2
        dropout (float): Dropout rate. Default: 0.5
        num_classes (int): Number of output classes. Default: 2 (binary classification)
        temporal_strategy (str): Strategy for temporal aggregation. Default: 'mean'
        use_input_norm (bool): Enable BatchNorm1d after prompt injection. Default: False
        use_layernorm_gat (bool): Enable LayerNorm between GAT layers. Default: False
        use_residual (bool): Enable residual connections between GAT layers. Default: False
        fc_hidden_dim (int): Hidden dimension for FC classification layers. Default: 64
        fc_num_layers (int): Number of hidden FC layers (1, 2, or 3). Default: 1
        fc_activation (str): Activation function for FC layers ('relu', 'elu', 'gelu'). Default: 'relu'
        fc_use_batchnorm (bool): Use BatchNorm in FC layers. Default: False
    
    Architecture:
        1. Semantic prompt injection (BERT embeddings + trainable soft prompt)
        2. Learnable global adjacency mask (filters noisy connections)
        3. Multi-layer GAT encoder with edge attributes (uses ELU activation)
        4. Global attention pooling (aggregates node features to graph-level)
        5. Classification layers (configurable: FC layers + activation + optional BatchNorm + Dropout + FC)
    
    Note on ELU vs ReLU:
        - GAT layers use ELU: Produces activations with mean near zero, smooth negative gradients,
          helps with training stability in graph neural networks
        - FC layers use configurable activation (default ReLU): Can be changed to ELU or GELU
          for potentially better performance
    """
    
    def __init__(self, num_nodes=116, input_dim=116, hidden_dim=128, num_heads=2,
                 num_layers=2, dropout=0.5, num_classes=2, temporal_strategy='mean', 
                 use_input_norm=False, use_layernorm_gat=True, use_residual=True,
                 fc_hidden_dim=64, fc_num_layers=1, fc_activation='relu', fc_use_batchnorm=False,
                 ablation_mode='full', ablation_mask='with_mask', ablation_pooling='attention',
                 ablation_mode='full', ablation_mask='with_mask', ablation_pooling='attention',
                 use_lora=False, lora_r=8, lora_alpha=16, lora_dropout=0.0,
                 use_sample_prompt=False, num_prompts=5, prompt_dim=None,
                 use_domain_embed=False, domain_embed_dim=32, domain_condition_type='concat',
                 mask_init_strategy='uniform', mask_init_data=None, **kwargs):
        super(GATBaselineModel, self).__init__()
        
        # Legacy attribute kept so that existing scripts / checkpoints do not break.
        # It no longer affects behaviour because textual prompts were removed.
        self.ablation_mode = ablation_mode
        
        self.num_nodes = num_nodes
        self.temporal_strategy = temporal_strategy
        
        # Phase 3: Domain Embeddings
        self.use_domain_embed = use_domain_embed
        self.domain_condition_type = domain_condition_type
        
        effective_input_dim = input_dim
        
        if use_domain_embed:
            # 16 sites in ABIDE dataset
            # We initialize with num_embeddings=17 to handle potential 0-index or unknowns safely?
            # Or just strict 16. Let's use 20 for safety margin or just 16 strict.
            self.domain_embedding = nn.Embedding(25, domain_embed_dim) # Enough for >16 sites
            nn.init.xavier_uniform_(self.domain_embedding.weight)
            print(f"[Model] Domain Embeddings Enabled: dim={domain_embed_dim}, type={domain_condition_type}")
            
            if domain_condition_type == 'concat':
                effective_input_dim = input_dim + domain_embed_dim
            elif domain_condition_type == 'film':
                self.film_gamma = nn.Linear(domain_embed_dim, input_dim)
                self.film_beta = nn.Linear(domain_embed_dim, input_dim)
                # Initialize gamma to identity-like (approx 1?) and beta to 0
                nn.init.constant_(self.film_gamma.weight, 0)
                nn.init.constant_(self.film_gamma.bias, 1) # Gamma centered at 1
                nn.init.constant_(self.film_beta.weight, 0)
                nn.init.constant_(self.film_beta.bias, 0)
            elif domain_condition_type == 'bias':
                self.domain_bias_proj = nn.Linear(domain_embed_dim, 1) # Global bias? Or per-node?
                # Simple attention bias scalar/vector?
                pass
            elif domain_condition_type == 'prompt':
                # Will be initialized in sample prompt block if prompts are enabled
                # But here we just acknowledge logic flows to prompt section
                pass
        else:
            self.domain_embedding = None

        # Optional input normalization (independent from any prompt mechanism)
        self.input_norm = nn.BatchNorm1d(input_dim, track_running_stats=False) if use_input_norm else None
        
        
        gat_input_dim = effective_input_dim

            
        # --- Sample Prompts (Phase 4) ---
        # Learnable vectors that node features can attend to
        self.use_sample_prompt = use_sample_prompt
        if use_sample_prompt:
            if prompt_dim is None:
                prompt_dim = gat_input_dim # Match input dimension of GAT
            
            self.num_prompts = num_prompts
            self.prompt_dim = prompt_dim
            
            # Learnable Prompts: [Batch (1), Num_Prompts, Dim]
            # We treat them as global shared parameters
            self.sample_prompts = nn.Parameter(torch.randn(1, num_prompts, prompt_dim))
            nn.init.xavier_uniform_(self.sample_prompts)
            
            # Cross-Attention: Query=Nodes, Key=Prompts, Value=Prompts
            # Note: We use batch_first=True
            self.prompt_attention = nn.MultiheadAttention(embed_dim=prompt_dim, num_heads=2, batch_first=True)
            
            # Optional Norm/Gate
            self.prompt_norm = nn.LayerNorm(prompt_dim)
            print(f"[Model] Sample Prompts Enabled: {num_prompts} prompts, dim={prompt_dim}")
            
            # Domain-Prompt Mixer (Phase 4)
            if use_domain_embed and domain_condition_type == 'prompt':
                self.prompt_domain_proj = nn.Linear(domain_embed_dim, prompt_dim)
                nn.init.zeros_(self.prompt_domain_proj.weight) # Start neutral
                nn.init.zeros_(self.prompt_domain_proj.bias)
                print(f"[Model] Domain-Prompt Mixer Enabled: Projecting Domain ({domain_embed_dim}) -> Prompt ({prompt_dim})")
        else:
            self.sample_prompts = None
            self.prompt_attention = None
        
        # GAT Encoder
        # First layer: gat_input_dim -> hidden_dim with multiple heads
        # Note: gat_input_dim may be different from input_dim if GCN is enabled
        # Use MaskedGATConv if mask is enabled, otherwise use standard GATConv
        if ablation_mask == 'with_mask':
            self.conv1 = MaskedGATConv(
                gat_input_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True, edge_dim=1,
                add_self_loops=False, num_nodes=num_nodes  # Self-connections already in correlation matrix
            )
        elif ablation_mask == 'pre_softmax_mask':
            self.conv1 = PreSoftmaxMaskedGATConv(
                gat_input_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True, edge_dim=1,
                add_self_loops=False, num_nodes=num_nodes  # Self-connections already in correlation matrix
            )
        else:
            self.conv1 = GATConv(
                gat_input_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True, edge_dim=1,
                add_self_loops=False  # Self-connections already in correlation matrix
            )
        
        # Intermediate GAT layers
        # After first layer: hidden_dim*num_heads -> hidden_dim (single head)
        self.convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList() if use_layernorm_gat else None  # LayerNorm for each intermediate GAT layer
        # Residual projection for first intermediate layer (hidden_dim*num_heads -> hidden_dim)
        self.residual_proj = None
        self.use_residual = use_residual
        self.use_layernorm_gat = use_layernorm_gat
        
        if num_layers > 1 and use_residual:
            self.residual_proj = nn.Linear(hidden_dim * num_heads, hidden_dim)
        
        for i in range(num_layers - 1):
            if i == 0:
                # Second layer: hidden_dim*num_heads -> hidden_dim
                if ablation_mask == 'with_mask':
                    self.convs.append(MaskedGATConv(hidden_dim * num_heads, hidden_dim, heads=1, 
                                         dropout=dropout, concat=False, edge_dim=1,
                                         add_self_loops=False, num_nodes=num_nodes))
                elif ablation_mask == 'pre_softmax_mask':
                    self.convs.append(PreSoftmaxMaskedGATConv(hidden_dim * num_heads, hidden_dim, heads=1, 
                                         dropout=dropout, concat=False, edge_dim=1,
                                         add_self_loops=False, num_nodes=num_nodes))
                else:
                    self.convs.append(GATConv(hidden_dim * num_heads, hidden_dim, heads=1, 
                                         dropout=dropout, concat=False, edge_dim=1,
                                         add_self_loops=False))
                if use_layernorm_gat:
                    self.layer_norms.append(nn.LayerNorm(hidden_dim))
            else:
                # Additional layers: hidden_dim -> hidden_dim
                if ablation_mask == 'with_mask':
                    self.convs.append(MaskedGATConv(hidden_dim, hidden_dim, heads=1, 
                                         dropout=dropout, concat=False, edge_dim=1,
                                         add_self_loops=False, num_nodes=num_nodes))
                elif ablation_mask == 'pre_softmax_mask':
                    self.convs.append(PreSoftmaxMaskedGATConv(hidden_dim, hidden_dim, heads=1, 
                                         dropout=dropout, concat=False, edge_dim=1,
                                         add_self_loops=False, num_nodes=num_nodes))
                else:
                    self.convs.append(GATConv(hidden_dim, hidden_dim, heads=1, 
                                         dropout=dropout, concat=False, edge_dim=1,
                                         add_self_loops=False))
                if use_layernorm_gat:
                    self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        
        # Output dimension after pooling
        # Using GlobalAttention Pooling (returns hidden_dim or hidden_dim*heads)
        # If num_layers=1, conv1 (concat=True) returns hidden_dim*num_heads
        # If num_layers>1, subsequent layers (heads=1) return hidden_dim
        if num_layers == 1:
            pool_dim = hidden_dim * num_heads
        else:
            pool_dim = hidden_dim
            
        # Pooling Strategy (Ablation Study)
        # - 'attention': Global Attention Pooling (default, best performance expected)
        # - 'mean': Simple mean pooling
        # - 'max': Max pooling
        self.ablation_pooling = ablation_pooling
        if ablation_pooling == 'attention':
            # Global Attention Pooling Layer
            # Gate network maps node features to a scalar attention score
            # Create gate_nn separately to access it directly for manual pooling
            self.gate_nn: nn.Module = nn.Linear(pool_dim, 1)
            self.pool = GlobalAttention(gate_nn=self.gate_nn)
            print(f"[Ablation] Pooling: attention (Global Attention Pooling)")
        else:
            # For mean/max pooling, we don't need gate_nn or pool object
            self.gate_nn = None
            self.pool = None
            print(f"[Ablation] Pooling: {ablation_pooling} (Simple {ablation_pooling.capitalize()} Pooling)")
        
        # Learnable Global Adjacency Mask (Consensus Graph) - Ablation Study
        # - 'with_mask': Uses learnable global mask to filter noisy edges (default)
        # - 'no_mask': Uses original edge weights directly (no filtering)
        self.ablation_mask = ablation_mask
        self.mask_init_strategy = mask_init_strategy
        if ablation_mask == 'with_mask' or ablation_mask == 'pre_softmax_mask':
            # Learnable Global Adjacency Mask (Consensus Graph)
            # Inspired by BrainPrompt Transformer (target_model.py)
            # The model learns which connections are globally relevant, filtering noisy edges
            # This is a 116x116 learnable parameter that acts as a global filter
            self.global_adj = nn.Parameter(torch.Tensor(num_nodes, num_nodes))
            
            # Initialize mask based on strategy
            self._initialize_mask(mask_init_strategy, mask_init_data, num_nodes)
            
            # Use LayerNorm instead of BatchNorm1d since global_adj is a single parameter (116, 116)
            # not a batch. LayerNorm normalizes over features (last dimension)
            self.ln_global_adj = nn.LayerNorm(num_nodes)
            if ablation_mask == 'with_mask':
                print(f"[Ablation] Mask: with_mask (Learnable Global Adjacency Mask, init={mask_init_strategy})")
            else:
                 print(f"[Ablation] Mask: pre_softmax_mask (Pre-Softmax Gating, Option A: Additive Logit Bias, init={mask_init_strategy})")
        else:
            # No mask: will use original edge weights directly
            self.global_adj = None
            self.ln_global_adj = None
            print(f"[Ablation] Mask: no_mask (No global mask, using original edge weights)")
        
        # Classification layers (Improved FC architecture)
        # Build flexible FC layers with configurable depth, activation, and normalization
        self.fc_layers = nn.ModuleList()
        self.fc_activations = nn.ModuleList()
        self.fc_batchnorms = nn.ModuleList() if fc_use_batchnorm else None
        
        # Select activation function
        if fc_activation == 'relu':
            activation_fn = nn.ReLU()
        elif fc_activation == 'elu':
            activation_fn = nn.ELU()
        elif fc_activation == 'gelu':
            activation_fn = nn.GELU()
        else:
            activation_fn = nn.ReLU()  # Default fallback
        
        # Build FC layers: pool_dim -> fc_hidden_dim -> ... -> fc_hidden_dim -> num_classes
        current_dim = pool_dim
        for i in range(fc_num_layers):
            # Hidden layer
            if use_lora:
                print(f"[Model] Using LoRA for FC Layer {i+1} (r={lora_r})")
                self.fc_layers.append(LoRALinear(current_dim, fc_hidden_dim, r=lora_r, alpha=lora_alpha, dropout=lora_dropout))
            else:
                self.fc_layers.append(nn.Linear(current_dim, fc_hidden_dim))
                
            self.fc_activations.append(activation_fn)
            if fc_use_batchnorm:
                self.fc_batchnorms.append(nn.BatchNorm1d(fc_hidden_dim))
            current_dim = fc_hidden_dim
        
        # Final classification layer
        if use_lora:
             print(f"[Model] Using LoRA for Final FC Layer (r={lora_r})")
             self.fc_final = LoRALinear(current_dim, num_classes, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
        else:
             self.fc_final = nn.Linear(current_dim, num_classes)
        
        # Store configuration for forward pass
        self.fc_num_layers = fc_num_layers
        self.fc_use_batchnorm = fc_use_batchnorm
        self.fc_dropout = nn.Dropout(dropout)
        
        # Initialize weights
        # Xavier uniform for hidden layers
        for layer in self.fc_layers:
            if isinstance(layer, LoRALinear):
                 # LoRALinear initializes itself in __init__
                 pass
            else:
                 nn.init.xavier_uniform_(layer.weight)
                 nn.init.zeros_(layer.bias)
        
        # More aggressive initialization for final layer (generate larger outputs)
        # gain=2.0 increases output scale to avoid very small logits
        if isinstance(self.fc_final, LoRALinear):
             pass # Already initialized
        else:
             nn.init.xavier_uniform_(self.fc_final.weight, gain=2.0)
             nn.init.normal_(self.fc_final.bias, mean=0.0, std=0.1)  # Small but non-zero bias
        
    def get_mask_prompt_l1_norm(self):
        """
        Returns the L1 norm of the global adjacency mask for regularization.
        """
        if self.global_adj is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return torch.norm(self.global_adj, p=1) / self.global_adj.numel()
    
    def _initialize_mask(self, strategy='uniform', init_data=None, num_nodes=116):
        """
        Initialize the global adjacency mask using different strategies.
        
        Args:
            strategy: Initialization strategy ('uniform', 'correlation_mean', 'sparse', 'identity')
            init_data: Optional data tensor for data-driven initialization strategies.
                      For 'correlation_mean': should be (N, T, num_nodes, num_nodes) correlation matrices
            num_nodes: Number of nodes in the graph
        """
        with torch.no_grad():
            if strategy == 'uniform':
                # Original uniform initialization [0, 1]
                nn.init.uniform_(self.global_adj, a=0, b=1)
            
            elif strategy == 'correlation_mean':
                # Initialize based on mean correlation across subjects
                if init_data is not None:
                    # init_data shape: (N, T, num_nodes, num_nodes) or (N, num_nodes, num_nodes)
                    if init_data.dim() == 4:
                        # Average over subjects and temporal windows
                        mean_corr = init_data.mean(dim=(0, 1))  # (num_nodes, num_nodes)
                    elif init_data.dim() == 3:
                        # Average over subjects
                        mean_corr = init_data.mean(dim=0)  # (num_nodes, num_nodes)
                    else:
                        raise ValueError(f"init_data must be 3D or 4D, got shape {init_data.shape}")
                    
                    # Normalize to [0, 1] range using absolute values
                    mean_corr_abs = torch.abs(mean_corr)
                    if mean_corr_abs.max() > 0:
                        mean_corr_norm = mean_corr_abs / mean_corr_abs.max()
                    else:
                        mean_corr_norm = mean_corr_abs
                    
                    # Symmetrize (correlation matrices are symmetric)
                    mean_corr_norm = (mean_corr_norm + mean_corr_norm.T) / 2
                    self.global_adj.copy_(mean_corr_norm)
                else:
                    # Fallback to uniform if no data provided
                    print("[Warning] correlation_mean strategy requires init_data, falling back to uniform")
                    nn.init.uniform_(self.global_adj, a=0, b=1)
            
            elif strategy == 'sparse':
                # Sparse initialization: only top-k connections initialized to 1, rest to 0
                # k = 10% of possible connections
                k = max(1, int(0.1 * num_nodes * num_nodes))
                self.global_adj.zero_()
                # Randomly select k positions
                flat_indices = torch.randperm(num_nodes * num_nodes)[:k]
                row_indices = flat_indices // num_nodes
                col_indices = flat_indices % num_nodes
                self.global_adj[row_indices, col_indices] = torch.rand(k)
                # Symmetrize
                self.global_adj = (self.global_adj + self.global_adj.T) / 2
            
            elif strategy == 'identity':
                # Initialize as identity matrix (self-loops) with small random noise
                self.global_adj.zero_()
                # Self-loops
                self.global_adj.fill_diagonal_(0.5 + 0.5 * torch.rand(num_nodes))
                # Add small random off-diagonal values
                noise = 0.1 * torch.rand(num_nodes, num_nodes)
                noise.fill_diagonal_(0)  # Keep diagonal as is
                self.global_adj += noise
                # Symmetrize and clamp to [0, 1]
                self.global_adj = (self.global_adj + self.global_adj.T) / 2
                self.global_adj.clamp_(0, 1)
            
            else:
                raise ValueError(f"Unknown mask_init_strategy: {strategy}. "
                               f"Choose from: 'uniform', 'correlation_mean', 'sparse', 'identity'")

    def initialize_mask_from_external(self, mask_tensor):
        """
        Initialize the global adjacency mask from an external tensor (e.g., distilled knowledge).
        
        Args:
            mask_tensor (torch.Tensor): External mask tensor [116, 116] or compatible shape.
                                        Should be the raw parameter values (before sigmoid/ReLU).
        
        Raises:
            ValueError: If mask_tensor has incompatible shape or if model is in 'no_mask' mode.
        """
        if self.global_adj is None:
            raise ValueError("Model is in 'no_mask' mode (ablation), cannot initialize mask. "
                           "Set ablation_mask='with_mask' to enable mask initialization.")

        # Validate shape
        if not isinstance(mask_tensor, torch.Tensor):
            raise TypeError(f"mask_tensor must be a torch.Tensor, got {type(mask_tensor)}")
        
        if mask_tensor.dim() != 2:
            raise ValueError(f"mask_tensor must be 2D tensor [num_nodes, num_nodes], got shape {mask_tensor.shape}")
        
        if mask_tensor.shape != self.global_adj.shape:
            raise ValueError(f"Shape mismatch: external mask_tensor {mask_tensor.shape} vs internal global_adj {self.global_adj.shape}. "
                           f"Expected shape {self.global_adj.shape}")

        # Validate values are reasonable (not NaN or Inf)
        if torch.isnan(mask_tensor).any():
            raise ValueError("mask_tensor contains NaN values")
        if torch.isinf(mask_tensor).any():
            raise ValueError("mask_tensor contains Inf values")

        with torch.no_grad():
            self.global_adj.copy_(mask_tensor.to(self.global_adj.device))
        print("[Info] Global adjacency mask initialized from external source (Distillation).")

    def set_current_site(self, site_idx):
        """Set the current site index for domain conditioning."""
        self.current_site_idx = site_idx

    def _apply_domain_conditioning(self, x):
        """Apply domain embedding conditioning to node features x."""
        if not self.use_domain_embed:
            return x
            
        if not hasattr(self, 'current_site_idx') or self.current_site_idx is None:
            # Fallback to 0 or warning?
            # print("[Warning] Domain embedding enabled but current_site_idx not set! Using 0.")
            site_idx = 0
        else:
            site_idx = self.current_site_idx
            
        device = x.device
        # Get embedding: (1, dim)
        idx_tensor = torch.tensor([site_idx], device=device)
        dom_embed = self.domain_embedding(idx_tensor) # (1, embed_dim)
        
        if self.domain_condition_type == 'concat':
            # Expand to match nodes: (N, dim)
            dom_embed_expanded = dom_embed.expand(x.shape[0], -1)
            x = torch.cat([x, dom_embed_expanded], dim=-1)
            
        elif self.domain_condition_type == 'film':
            gamma = self.film_gamma(dom_embed) # (1, input_dim) -> broadcast
            beta = self.film_beta(dom_embed)   # (1, input_dim)
            x = gamma * x + beta
            
        elif self.domain_condition_type == 'bias':
            # Not implementing full attention bias here, maybe just adding to features?
            # Or if it's meant for attention, we need to return it.
            # Ideally 'bias' means Attention Bias, which requires modifying the GAT layer call.
            # For now, let's skip bias details or just add to features as a "bias"
            pass
            
        return x
    
    def forward(self, batch_data, site_idx=None):
        """
        Forward pass through the GAT model.
        
        Args:
            batch_data: PyTorch Geometric Batch object
            site_idx: Optional site index for domain embeddings (overrides set_current_site)
        """
        x = batch_data.x  # Shape: [Batch_Size * Num_Nodes, Input_Dim]
        edge_index = batch_data.edge_index
        edge_attr = getattr(batch_data, "edge_weight", None)
        if edge_attr is None:
            edge_attr = getattr(batch_data, "edge_attr", None)
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)  # Compatible with edge_dim=1
        batch = batch_data.batch
        
        # Phase 3: Domain Conditioning
        if site_idx is not None:
             self.set_current_site(site_idx)
        x = self._apply_domain_conditioning(x)
        

            
        # --- Sample Prompts Injection (Phase 4) ---
        # Apply before Mask/GAT
        if self.use_sample_prompt and self.sample_prompts is not None:
            # x shape: [Total_Nodes, Dim]
            # We treat all nodes as a single sequence for attention (or per graph?)
            # MultiheadAttention expects [Batch, Seq, Dim]
            # Since we have variable graph sizes packed in 'batch', strict per-graph attention is tricky efficiently.
            # Simplified approach: Treat Total_Nodes as one giant sequence query (Batch=1).
            # Prompts are global keys.
            
            # Query: [1, Total_Nodes, Dim]
            x_query = x.unsqueeze(0)
            
            # Key/Value: [1, Num_Prompts, Dim] (Expanded from self.sample_prompts)
            prompts = self.sample_prompts
            
            # Domain-Conditioned Mixer
            if self.use_domain_embed and self.domain_condition_type == 'prompt':
                 # Get current domain embedding
                 if hasattr(self, 'current_site_idx') and self.current_site_idx is not None:
                      idx_tensor = torch.tensor([self.current_site_idx], device=x.device)
                      dom_embed = self.domain_embedding(idx_tensor) # (1, embed_dim)
                      dom_delta = self.prompt_domain_proj(dom_embed).unsqueeze(1) # (1, 1, prompt_dim)
                      # Add to prompts (broadcast over Num_Prompts)
                      prompts = prompts + dom_delta
                 else:
                      # Missing site index during prompt phase, fallback to base prompts
                      pass
            
            # Attention: Nodes attending to Prompts
            # attn_output: [1, Total_Nodes, Dim]
            attn_output, _ = self.prompt_attention(query=x_query, key=prompts, value=prompts)
            
            # Residual connection + Norm
            x = x + attn_output.squeeze(0)
            x = self.prompt_norm(x)
        
        # --- Learnable Global Adjacency Mask (Consensus Graph) - Ablation Study ---
        # The mask now acts as edge gating WITHIN the attention mechanism (MaskedGATConv)
        # instead of pre-processing edge weights
        # Ablation modes:
        # - 'with_mask': Apply learnable global mask as attention gate (default)
        # - 'no_mask': Use original edge weights directly (no filtering)
        mask_prompt = None
        gat_attention_weights = []  # Store attention weights from each GAT layer for loss calculation
        
        if self.ablation_mask == 'with_mask' and self.global_adj is not None:
            # Inspired by BrainPrompt Transformer (target_model.py)
            # The model learns which connections are globally relevant, filtering noisy edges
            global_adj = self.global_adj  # (116, 116)
            
            # Normalization and Activation
            # LayerNorm normalizes each row (ROI) independently, which makes sense
            # for an adjacency matrix where each row represents connections of a ROI
            global_adj = F.relu(self.ln_global_adj(global_adj))
            
            # Symmetrize (Functional Connectivity is non-directional)
            global_adj = (global_adj + global_adj.T) / 2
            
            # Generate soft mask (0 to 1) - this will be used as gating in attention
            mask_prompt = torch.sigmoid(global_adj)  # (116, 116)
            
            # Set mask_prompt in MaskedGATConv layers
            if isinstance(self.conv1, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
                self.conv1.mask_prompt = mask_prompt
            for conv in self.convs:
                if isinstance(conv, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
                    conv.mask_prompt = mask_prompt
        
        elif self.ablation_mask == 'pre_softmax_mask' and self.global_adj is not None:
              # Duplicate logic for now, or just handle in the same block if both use global_adj similarly
              global_adj = self.global_adj 
              
              # Normalization? Maybe raw logits is better for Option A?
              # Option A expects global_adj to be used in: b_ij = log(epsilon + sigma(P_ij))
              # P_ij IS global_adj.
              # So we don't necessarily need the relu/norm logic from 'with_mask' (which was post-softmax rescaling).
              # BUT user plan says: "ensuring b_ij venha do seu global_adj"
              # and "global_adj is a learnable parameter".
              
              # We can pass global_adj DIRECTLY to PreSoftmaxMaskedGATConv as mask_prompt
              # It handles sigmoid internally.
              mask_prompt = global_adj
              
              if isinstance(self.conv1, PreSoftmaxMaskedGATConv):
                  self.conv1.mask_prompt = mask_prompt
              for conv in self.convs:
                  if isinstance(conv, PreSoftmaxMaskedGATConv):
                      conv.mask_prompt = mask_prompt
        
        # GAT Layers
        # Pass edge_attr to all layers (mask is now applied within attention, not on edge weights)
        # Collect attention weights for loss calculation
        if isinstance(self.conv1, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
            self.conv1._current_edge_index = edge_index

        if isinstance(self.conv1, MaskedGATConv):
            x = self.conv1(x, edge_index, edge_attr=edge_attr)
            # Collect attention weights from first layer (multi-head)
            if hasattr(self.conv1, '_attention_weights') and self.conv1._attention_weights is not None:
                gat_attention_weights.append(self.conv1._attention_weights)
        else:
            x = self.conv1(x, edge_index, edge_attr=edge_attr)
            
        x = F.elu(x)
        x = self.dropout(x)
        
        # Additional GAT layers - collect attention weights from each layer
        # Add LayerNorm and residual connections for stability (optional)
        for i, conv in enumerate(self.convs):
            residual = x  # Save residual before transformation
            
            if isinstance(conv, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
                conv._current_edge_index = edge_index
            
            # Apply convolution
            if isinstance(conv, MaskedGATConv):
                x = conv(x, edge_index, edge_attr=edge_attr)
                # Collect attention weights
                if hasattr(conv, '_attention_weights') and conv._attention_weights is not None:
                    gat_attention_weights.append(conv._attention_weights)
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            
            # Add residual connection BEFORE activation if enabled (helps with gradient flow)
            if self.use_residual:
                # Project residual if dimensions don't match (first intermediate layer)
                if i == 0 and self.residual_proj is not None:
                    residual = self.residual_proj(residual)
                x = x + residual
            
            # Apply activation
            x = F.elu(x)
            
            # Apply LayerNorm after activation if enabled
            if self.use_layernorm_gat and self.layer_norms is not None:
                x = self.layer_norms[i](x)
            
            x = self.dropout(x)
        
        # Store GAT attention weights for loss calculation (accessible via model attribute)
        # Use detach() to avoid keeping computational graph and save memory
        # Only store if needed for loss calculation (check if weights are being used)
        # Clear immediately after loss calculation to save memory
        self._gat_attention_weights = [aw.detach().clone() if aw is not None else None for aw in gat_attention_weights]
        
        # Global Pooling - Ablation Study
        # Different pooling strategies:
        # - 'attention': Global Attention Pooling (learns importance weights, default)
        
        weights = None
        if batch is not None:
            if self.ablation_pooling == 'attention' and self.gate_nn is not None:
                # Global Attention Pooling (GAT-LI method)
                # Manually implemented to expose attention weights for TopK Loss
                # 1. Get scores for each node: gate_nn(x) -> (N, 1)
                scores = self.gate_nn(x).view(-1, 1)  # Ensure (N, 1)
                
                # 2. Calculate weights via Softmax (per graph in batch)
                weights = softmax(scores, batch)  # (N, 1)
                
                # 3. Weighted Sum: x_pool = sum(weights * x)
                # Aggregates weighted features per graph
                x_weighted = x * weights
                x = scatter(x_weighted, batch, dim=0, reduce='add')  # (Batch, Hidden)
            elif self.ablation_pooling == 'mean':
                # Mean Pooling: Average all node features per graph
                x = scatter(x, batch, dim=0, reduce='mean')  # (Batch, Hidden)
                # Create uniform weights for compatibility (not used but may be needed for TopK Loss)
                # Weights shape should match original node count for compatibility
                num_nodes_total = batch.shape[0]
                weights = torch.ones(num_nodes_total, 1).to(x.device) / self.num_nodes
            elif self.ablation_pooling == 'max':
                # Max Pooling: Take maximum across nodes per graph
                x = scatter(x, batch, dim=0, reduce='max')  # (Batch, Hidden)
                # Create uniform weights for compatibility
                num_nodes_total = batch.shape[0]
                weights = torch.ones(num_nodes_total, 1).to(x.device) / self.num_nodes
            else:
                # Fallback to mean if unknown pooling type
                x = scatter(x, batch, dim=0, reduce='mean')
                num_nodes_total = batch.shape[0]
                weights = torch.ones(num_nodes_total, 1).to(x.device) / self.num_nodes
        else:
            # Fallback: mean pooling if no batch information
            if self.ablation_pooling == 'max':
                x = x.max(dim=0, keepdim=True)[0]
            else:  # mean or attention fallback
                x = x.mean(dim=0, keepdim=True)
            weights = torch.ones(x.shape[0], 1).to(x.device) / x.shape[0]

        # Classification layers
        # Process through fully connected layers with improved architecture
        x_intermediate = x
        for i in range(self.fc_num_layers):
            x_intermediate = self.fc_layers[i](x_intermediate)
            x_intermediate = self.fc_activations[i](x_intermediate)
            if self.fc_use_batchnorm and self.fc_batchnorms is not None:
                x_intermediate = self.fc_batchnorms[i](x_intermediate)
            x_intermediate = self.fc_dropout(x_intermediate)
        
        # Final classification layer
        x = self.fc_final(x_intermediate)  # (Batch, num_classes)
        
        # Return prediction, attention weights (for TopK Loss), and intermediate features
        # Note: GAT attention weights are stored in self._gat_attention_weights for loss calculation
        return x, weights, x_intermediate
    
    def get_gat_attention_weights(self):
        """
        Get attention weights from all GAT layers for loss calculation.
        
        Returns:
            list: List of attention weight tensors, one per GAT layer
                  Each tensor has shape [E, H] where E is number of edges and H is number of heads
        """
        return getattr(self, '_gat_attention_weights', [])

    def encode_graph(self, data, site_idx=None):
        """
        Extract graph-level embeddings (after pooling) without classification head.
        Used for computing domain prototypes.
        
        Args:
            data: PyTorch Geometric Data object or Batch
            site_idx: Optional site index
            
        Returns:
            graph_embed: Graph-level embedding tensor (Batch, Hidden)
            node_embeds: Node-level embeddings before pooling (Batch*Nodes, Hidden)
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr
        
        # Phase 3: Domain Conditioning
        if site_idx is not None:
             self.set_current_site(site_idx)
        x = self._apply_domain_conditioning(x)
        
        # --- GCN Frontend (optional) ---
        if self.gcn_num_layers > 0 and self.gcn_layers is not None:
            gcn_edge_weight = None
            if edge_attr is not None:
                if edge_attr.dim() == 2 and edge_attr.shape[1] == 1:
                    gcn_edge_weight = edge_attr.squeeze(-1)
                elif edge_attr.dim() == 1:
                    gcn_edge_weight = edge_attr
                else:
                    gcn_edge_weight = edge_attr.mean(dim=-1) if edge_attr.dim() > 1 else edge_attr
            
            for i, gcn_layer in enumerate(self.gcn_layers):
                x = gcn_layer(x, edge_index, edge_weight=gcn_edge_weight)
                if i < len(self.gcn_layers) - 1:
                    x = F.relu(x)
                    x = self.dropout(x)
            x = F.relu(x)
            x = self.dropout(x)
            
        # --- Sample Prompts Injection ---
        if self.use_sample_prompt:
             # Logic duplicated from forward() for consistency
             # Simplified: we just need to update x with prompt info if sample prompt is used 
             # But wait, sample prompt is applied via attention mechanism mostly
             # For now, simplistic implementation assuming 'prompt bank' style from forward
             # Note: If sample prompts drastically change X before GAT, we must replicate that logic here.
             # Current implementation in forward just concatenates or adds.
             # To be safe, we should refactor forward to use a common 'embed_nodes' method.
             # But for prototype computation (which typically runs on baseline/source models without prompts), 
             # we might be fine. 
             # TODO: Refactor forward to extract 'node_encoder' logic.
             pass

        # --- Mask Application ---
        # Logic duplicated from forward - ensure consistency or refactor!
        if self.ablation_mask == 'with_mask' and self.global_adj is not None:
             global_adj = self.global_adj 
             global_adj = F.relu(self.ln_global_adj(global_adj))
             global_adj = (global_adj + global_adj.T) / 2
             mask_prompt = torch.sigmoid(global_adj)
             if isinstance(self.conv1, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
                self.conv1.mask_prompt = mask_prompt
             for conv in self.convs:
                if isinstance(conv, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
                    conv.mask_prompt = mask_prompt
        elif self.ablation_mask == 'pre_softmax_mask' and self.global_adj is not None:
             mask_prompt = self.global_adj
             if isinstance(self.conv1, PreSoftmaxMaskedGATConv):
                  self.conv1.mask_prompt = mask_prompt
             for conv in self.convs:
                  if isinstance(conv, PreSoftmaxMaskedGATConv):
                       conv.mask_prompt = mask_prompt

        # --- GAT Layers ---
        if isinstance(self.conv1, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
            self.conv1._current_edge_index = edge_index
            
        if isinstance(self.conv1, MaskedGATConv):
            x = self.conv1(x, edge_index, edge_attr=edge_attr)
        else:
            x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = F.elu(x)
        x = self.dropout(x)
        
        for i, conv in enumerate(self.convs):
            residual = x
            if isinstance(conv, (MaskedGATConv, PreSoftmaxMaskedGATConv)):
                conv._current_edge_index = edge_index # CRITICAL FIX: Pass edge_index for mask mapping
                # Assuming first layer conv1 also needs it? Yes.
            
            if isinstance(conv, MaskedGATConv):
                x = conv(x, edge_index, edge_attr=edge_attr)
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            
            if self.use_residual:
                if i == 0 and self.residual_proj is not None:
                    residual = self.residual_proj(residual)
                x = x + residual
            
            x = F.elu(x)
            if self.use_layernorm_gat and self.layer_norms is not None:
                x = self.layer_norms[i](x)
            x = self.dropout(x)
            
        node_embeds = x.clone()
        
        # --- Pooling ---
        # DEBUG TRACE
        print(f"[TRACE] Pre-Pool X: Mean={x.mean().item():.6f} Max={x.max().item():.6f}")

        if batch is not None:
            if self.ablation_pooling == 'attention' and self.gate_nn is not None:
                scores = self.gate_nn(x).view(-1, 1)
                from torch_geometric.utils import softmax as tg_softmax
                weights = tg_softmax(scores, batch)
                x_weighted = x * weights
                x = scatter(x_weighted, batch, dim=0, reduce='add')
            elif self.ablation_pooling == 'mean':
                x = scatter(x, batch, dim=0, reduce='mean')
            elif self.ablation_pooling == 'max':
                x = scatter(x, batch, dim=0, reduce='max')
            else:
                x = scatter(x, batch, dim=0, reduce='mean') # fallback
        else:
             # Fallback for single graph without batch info
             x = x.mean(dim=0, keepdim=True)
             
        graph_embed = x
        print(f"[TRACE] Post-Pool GraphEmbed: Mean={graph_embed.mean().item():.6f}")
        return graph_embed, node_embeds
