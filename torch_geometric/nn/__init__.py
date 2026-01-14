
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..utils import softmax, scatter

class MessagePassing(nn.Module):
    def __init__(self, aggr='add', flow='source_to_target', node_dim=-2):
        super().__init__()
        self.aggr = aggr
        
    def propagate(self, edge_index, size=None, **kwargs):
        # kwargs has x, alpha, edge_attr etc.
        # size = (N, N)
        
        # 1. Message
        # We need to identify x_j (source) and x_i (target)
        # edge_index: [2, E]. 0 is source, 1 is target?
        # PyG: flow='source_to_target' means row=source, col=target.
        # But GAT usually uses j as neighbor (source) and i as target.
        # edge_index[0] is source (j), edge_index[1] is target (i).
        
        col, row = edge_index[0], edge_index[1] # j, i
        
        message_args = {}
        for k, v in kwargs.items():
            # Check if arg is node feature
            if isinstance(v, tuple) or isinstance(v, list):
                message_args[k + '_j'] = v[0][col]
                message_args[k + '_i'] = v[1][row]
            elif size is not None and torch.is_tensor(v) and v.size(0) == size[0]: # Heuristic check
                # If size matches nodes, map it.
                message_args[k + '_j'] = v[col]

                message_args[k + '_i'] = v[row]
            else:
                message_args[k] = v
                
        # Manually handling specific args for GAT
        if 'x' in kwargs:
             if isinstance(kwargs['x'], tuple):
                 x_j = kwargs['x'][0][col]
                 x_i = kwargs['x'][1][row]
             else:
                 x_j = kwargs['x'][col]
                 x_i = kwargs['x'][row]
             message_args['x_j'] = x_j
             message_args['x_i'] = x_i
             
        if 'alpha' in kwargs:
            message_args['alpha'] = kwargs['alpha']
        if 'edge_attr' in kwargs:
            message_args['edge_attr'] = kwargs['edge_attr']
            
        # Inspect message signature to pass only requested arguments
        import inspect
        msg_params = inspect.signature(self.message).parameters
        
        filtered_args = {}
        for param in msg_params:
            if param in message_args:
                filtered_args[param] = message_args[param]
                
        # call message
        msg_out = self.message(**filtered_args)
        
        # 2. Aggregate
        out = self.aggregate(msg_out, row, dim_size=size[1] if size else None)
        
        return out

    def message(self, x_j, **kwargs):
        return x_j

    def aggregate(self, inputs, index, dim_size=None):
        return scatter(inputs, index, dim=0, dim_size=dim_size, reduce=self.aggr)

class GATConv(MessagePassing):
    def __init__(self, in_channels, out_channels, heads=1, concat=True, negative_slope=0.2, dropout=0.0,
                 add_self_loops=True, edge_dim=None, fill_value='mean', bias=True, **kwargs):
        super().__init__(node_dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.edge_dim = edge_dim
        
        self.lin_src = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_dst = self.lin_src # Share weights
        
        self.att_src = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.Tensor(1, heads, out_channels))
        
        if bias and concat:
            self.bias = nn.Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
            
        if edge_dim is not None:
            self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
            self.att_edge = nn.Parameter(torch.Tensor(1, heads, out_channels))
        else:
            self.lin_edge = None
            
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        if self.lin_edge is not None:
            nn.init.xavier_uniform_(self.lin_edge.weight)
            nn.init.xavier_uniform_(self.att_edge)

    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=False, size=None):
        H, C = self.heads, self.out_channels
        
        # Linear Transform
        if isinstance(x, torch.Tensor):
             x_src = x_dst = self.lin_src(x).view(-1, H, C)
        else:
             x_src, x_dst = x
             x_src = self.lin_src(x_src).view(-1, H, C)
             x_dst = self.lin_dst(x_dst).view(-1, H, C)
             
        x = (x_src, x_dst)
        
        # Propagate to compute alpha and messages
        # We need to compute alpha inside message/propagate?
        # Standard GAT computes alpha using source and target features.
        
        # Since we use 'propagate', let's manually calculate alpha "e_ij" components here?
        # Or better: GAT computes alpha in 'message'.
        # But we need 'alpha' for 'softmax' over neighbors.
        # This requires grouping by target.
        
        # IMPLEMENTATION SHORTCUT: Compute 'alpha' for all edges here
        col, row = edge_index[0], edge_index[1]
        
        alpha_src = (x_src * self.att_src).sum(dim=-1) # [N, H]
        alpha_dst = (x_dst * self.att_dst).sum(dim=-1) # [N, H]
        
        # e_ij = LeakyReLU(a_src + a_dst + a_edge)
        alpha = alpha_src[col] + alpha_dst[row] # [E, H]
        
        if self.lin_edge is not None and edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            edge_feat = self.lin_edge(edge_attr).view(-1, H, C)
            alpha_edge = (edge_feat * self.att_edge).sum(dim=-1)
            alpha = alpha + alpha_edge
            
        alpha = F.leaky_relu(alpha, self.negative_slope)
        
        # Check if MaskedGATConv is trying to intervene effectively
        # MaskedGATConv calls super().forward.
        # Then it overrides message(). 
        # But if I compute alpha here and softmax it, message() gets the post-softmax alpha.
        
        # Softmax
        # alpha = softmax(alpha, row, num_nodes=size[1] if size else x_dst.size(0))
        # MaskedGATConv expects to receive 'alpha' in message.
        # And it does its own softmax? Yes, "alpha = softmax(alpha_masked, row, ...)"
        
        # Wait, the MaskedGATConv implementation says:
        # "GATConv passes alpha after softmax, so we apply mask and renormalize."
        # So I SHOULD softmax here.
        alpha = softmax(alpha, row)
        self.dropout_layer = nn.Dropout(self.dropout)
        alpha = self.dropout_layer(alpha) # Apply dropout
        
        if size is None:
            if isinstance(x, tuple):
                 size = (x[0].size(0), x[1].size(0))
            elif isinstance(x, torch.Tensor):
                 size = (x.size(0), x.size(0))
        
        # Propagate
        out = self.propagate(edge_index, x=x, alpha=alpha, edge_attr=edge_attr, size=size)
        
        if self.concat:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)
            
        if self.bias is not None:
            out = out + self.bias
            
        if return_attention_weights:
            return out, (edge_index, alpha)
        return out
        
    def message(self, x_j, alpha):
        # x_j: [E, H, C]
        # alpha: [E, H]
        return x_j * alpha.unsqueeze(-1)


class GCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels)
        
    def forward(self, x, edge_index, edge_weight=None):
        # Simplified GCN
        x = self.lin(x)
        return self.propagate(edge_index, x=x, edge_weight=edge_weight)
        
    def message(self, x_j, edge_weight=None):
        return x_j if edge_weight is None else x_j * edge_weight.unsqueeze(-1)

class GlobalAttention(nn.Module):
    def __init__(self, gate_nn, nn=None):
        super().__init__()
        self.gate_nn = gate_nn
        self.nn = nn
        
    def forward(self, x, batch, size=None):
        # x: [N, C]
        # batch: [N]
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        gates = self.gate_nn(x).view(-1, 1) # [N, 1]
        gates = softmax(gates, batch) # Softmax over graph nodes in batch?
        # Actually GlobalAttention typically defines softmax over the nodes of the graph.
        
        # Weighted sum
        out = scatter(gates * x, batch, dim=0, reduce='sum')
        
        if self.nn is not None:
             out = self.nn(out)
             
        return out
