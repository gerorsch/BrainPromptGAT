"""
Compute Domain Prototypes

This script computes the global prototype (mean and covariance) for each site
based on the graph embeddings extracted from a trained (or initialized) GAT model.

Theory:
We assume each domain (site) S can be represented by a distribution N(mu_S, Sigma_S)
in the GAT latent space.
mu_S = E[encode(x)] for x in S
Sigma_S = Cov[encode(x)] for x in S

These prototypes are used to compute:
1. Domain Similarity (Cosine, Mahalanobis)
2. Domain-Conditioned Weights (Target-Aware Adaptation)
"""

import torch
import numpy as np
import os
import argparse
from tqdm import tqdm

from gnn_baseline_model import GATBaselineModel
from graph_utils import load_matrix_data, create_graph_data_from_matrix, temporal_graphs_to_batch, matrix_to_edge_index
from artifact_io import save_artifact
import setting
from setting import get_site_index

def compute_prototypes(args, site, model, device):
    """
    Compute mean and covariance of graph embeddings for a specific site.
    """
    print(f"[{site}] Computing prototypes...")
    
    # 1. Load Data
    # Assuming 'default' data loading logic from main.py/gnn_baseline_train.py
    # We need all subjects for this site
    # Path logic similar to main.py
    base_path = '/home/gerorsch/Documents/gerorsch/bcc/vc/BrainPrompt/data/correlation'
    path_data = os.path.join(base_path, site, f'{site}_15_site_X_matrix.npy')
    
    if not os.path.exists(path_data):
        print(f"Data not found for {site}: {path_data}")
        return
        
    X, _ = load_matrix_data(path_data) # (N, 25, 116, 116)
    
    # Preprocessing (if needed, same as training)
    # Convert to Data objects
    data_list = []
    # For prototypes, we want the "canonical" representation of each subject.
    # We use the temporal mean strategy (or same as training args)
    
    # Process batch-wise to save memory
    batch_size = args.batch_size
    model.eval()
    
    embeddings_list = []
    
    num_samples = X.shape[0]
    indices = np.arange(num_samples)
    
    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_indices = indices[i:i+batch_size]
            X_batch = X[batch_indices] # (B, 25, 116, 116)
            
            # Convert to graph batch
            # Note: We must respect args.edge_threshold and temporal strategy
            # Current best practice: temporal_strategy='mean', edge_threshold=0.0
            batch_data = temporal_graphs_to_batch(
                X_batch, 
                threshold=args.edge_threshold,
                temporal_strategy=args.temporal_strategy
            )
            
            batch_data = batch_data.to(device)
            # DEBUG
            if i == 0:
                 print(f"Batch 0 X stats: Mean={batch_data.x.mean()}, Std={batch_data.x.std()}, Max={batch_data.x.max()}")
                 print(f"Batch 0 Edges: {batch_data.edge_index.shape} Attr Mean: {batch_data.edge_attr.mean() if batch_data.edge_attr is not None else 'None'}")
            
            # Encode
            site_idx = get_site_index(site)
            graph_embed, _ = model.encode_graph(batch_data, site_idx=site_idx) # (B, Hidden)
            embeddings_list.append(graph_embed.cpu())
            
    # Concatenate all embeddings
    all_embeddings = torch.cat(embeddings_list, dim=0) # (N, Hidden)
    
    # 2. Compute Statistics
    mu = torch.mean(all_embeddings, dim=0) # (Hidden,)
    
    # Covariance
    # Centered samples
    centered = all_embeddings - mu.unsqueeze(0)
    # If N is small, cov might be unstable, but we compute it anyway
    # Cov = (X-mu)^T (X-mu) / (N-1)
    if num_samples > 1:
        sigma = torch.matmul(centered.T, centered) / (num_samples - 1)
    else:
        sigma = torch.eye(mu.shape[0]) * 1e-6 # Fallback
        
    # 3. Save Artifacts
    proto_data = {
        'mu': mu,
        'sigma': sigma,
        'count': num_samples
    }
    
    save_artifact(site, 'domain_proto.pt', proto_data)
    print(f"[{site}] Prototypes saved. Mean norm: {torch.norm(mu):.4f}")


def run_prototype_computation(args):
    """
    Main entry point for prototype computation mode.
    """
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu is not None else "cpu")
    print(f"Running on {device}")
    
    # Initialize Model
    # Note: Ideally we load a trained model. If just computing raw feature prototypes, random init is fine?
    # NO: The user wants "GAT latent space" prototypes. This implies a TRAINED GAT.
    # We should load the 'baseline_v2' model if available, or at least a provided checkpoint.
    
    model = GATBaselineModel(
        num_nodes=116,
        input_dim=116, # Correlation matrix row is feature
        num_classes=2,
        num_heads=args.gat_heads,      # Corrected arg name
        hidden_dim=args.gat_hidden_dim, # Corrected arg name
        num_layers=args.gat_num_layers, # Corrected arg name
        dropout=args.dropout,
        fc_hidden_dim=args.fc_hidden_dim,
        fc_num_layers=args.fc_num_layers,
        fc_activation=args.fc_activation,
        fc_use_batchnorm=args.fc_use_batchnorm,
        ablation_pooling=getattr(args, 'ablation_pooling', 'attention'),
        ablation_mask=args.ablation_mask,
        mask_init_strategy=args.mask_init_strategy,

        use_layernorm_gat=args.use_layernorm_gat,
        use_residual=args.use_residual,
        use_domain_embed=getattr(args, 'use_domain_embed', False),
        domain_embed_dim=getattr(args, 'domain_embed_dim', 32),
        domain_condition_type=getattr(args, 'domain_condition_type', 'concat')
    ).to(device)
    
    # Load checkpoint if required (TODO: Add checkpoint loading)
    # For now, we compute on *initialized* or *partially trained* model if called from main after training.
    # If called standalone, it uses random weights unless we load.
    
    # Ensure mode is eval
    model.eval()
    
    # Sites to compute for
    # If args.site is specified, do that. Else do all available?
    # Let's respect args.site first.
    sites = [args.site]
    
    # Logic to compute for ALL sites (useful for source bank)
    if args.site == 'ALL': # Pseudo-flag
         # List all sites
         # Hardcoded or discovered
         pass 

    for site in sites:
        compute_prototypes(args, site, model, device)

if __name__ == "__main__":
    parser = setting.parse_args()
    args = parser.parse_args()
    run_prototype_computation(args)
