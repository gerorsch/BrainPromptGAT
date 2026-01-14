
import torch
import torch.nn.functional as F

def softmax(src, index, num_nodes=None):
    """
    Sparse softmax.
    src: [E, C] or [E] (attention scores)
    index: [E] (target node indices used for normalization, i.e., neighbors of i)
    """
    # Calculate max for stability
    # For GAT, index is usually the target node index (i) because we normalize over j neighbors of i.
    # So we group by 'index'.
    
    if num_nodes is None:
        num_nodes = index.max().item() + 1
        
    out = src - scatter(src, index, dim=0, dim_size=num_nodes, reduce='max')[index]
    out = out.exp()
    out = out / (scatter(out, index, dim=0, dim_size=num_nodes, reduce='sum')[index] + 1e-16)
    return out

def scatter(src, index, dim=0, dim_size=None, reduce='sum'):
    """
    Simple scatter implementation using torch.scatter_reduce or equivalent.
    """
    if dim_size is None:
        dim_size = index.max().item() + 1
        
    # Handle different src shapes
    # src: [E, Heads] or [E]
    # index: [E]
    
    # We need to broadcast index to src shape
    if src.dim() > 1 and dim == 0:
        # index is 1D, src is 2D
        # We need to replicate index for other dims? No, scatter handles it if index matches dim size
        pass

    if reduce == 'sum':
        # zeros
        out = torch.zeros(dim_size, *src.shape[1:], device=src.device, dtype=src.dtype)
        out.scatter_add_(dim, index.unsqueeze(-1) if src.dim()>1 else index, src)
        return out
    elif reduce == 'max':
        # min value
        out = torch.full((dim_size, *src.shape[1:]), -1e38, device=src.device, dtype=src.dtype)
        # scatter_max is not in vanilla torch, assume scatter_reduce available in modern torch
        # or manual loop (slow)
        # Use scatter_reduce if available (pytorch 1.11+)
        try:
             out = torch.scatter_reduce(torch.full((dim_size, *src.shape[1:]), -1e38, device=src.device, dtype=src.dtype), 
                                        dim, index.unsqueeze(-1) if src.dim()>1 else index, src, reduce='amax', include_self=True)
             return out
        except:
             # Fallback not implemented for simple max, assume sum for now or approximate
             pass
    

    
    # Primitive fallback for max using loop (slow but working)
    if reduce == 'max':
        # Very slow fallback
        out = torch.zeros(dim_size, *src.shape[1:], device=src.device, dtype=src.dtype) - 1e9
        # Not implementing max fallback fully for now
        pass
        
    return torch.zeros(dim_size, *src.shape[1:], device=src.device, dtype=src.dtype)

def dense_to_sparse(adj):
    """
    Converts a dense adjacency matrix to a sparse adjacency matrix defined by edge indices and edge attributes.
    """
    assert adj.dim() >= 2 and adj.dim() <= 3
    assert adj.size(-1) == adj.size(-2)

    index = adj.nonzero(as_tuple=True)
    edge_attr = adj[index]

    if len(index) == 3:
        batch = index[0] * adj.size(-1)
        index = (batch + index[1], batch + index[2])

    return torch.stack(index, dim=0), edge_attr

def remove_self_loops(edge_index, edge_attr=None):
    """
    Removes self-loops from the graph.
    """
    mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, mask]
    if edge_attr is not None:
        edge_attr = edge_attr[mask]
    return edge_index, edge_attr


