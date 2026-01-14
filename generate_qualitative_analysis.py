"""
Generate Qualitative Analysis for BrainPromptGAT

This script generates qualitative visualizations and analyses for trained models:
- Heatmaps of learned global masks
- Attention weight visualizations
- ROI importance rankings
- Subgraph visualizations
- Cross-fold stability analysis

Usage:
    python generate_qualitative_analysis.py --site UCLA --model_dir ./gnn_baseline_model/UCLA/15_site/
    python generate_qualitative_analysis.py --site UCLA --fold 1 --epoch 25
"""

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Optional, Tuple
try:
    import pandas as pd
except ImportError:
    print("[Warning] pandas not installed. Some features may be limited.")
    pd = None

try:
    from scipy.stats import spearmanr
except ImportError:
    print("[Warning] scipy not installed. Stability analysis will be limited.")
    spearmanr = None

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import setting
from gnn_baseline_model import GATBaselineModel
from gnn_baseline_train import make_model_baseline_model, load_matrix_data
from graph_utils import temporal_graphs_to_batch
from visualization import (
    visualize_mask, 
    visualize_attention_weights, 
    visualize_attention_per_head,
    visualize_mask_evolution
)

# AAL 116 ROI names (simplified - you may want to load full names from a file)
AAL_ROI_NAMES = [f"ROI_{i+1:03d}" for i in range(116)]


def load_trained_model(model_path: str, args, device: torch.device) -> GATBaselineModel:
    """
    Load a trained model from checkpoint.
    
    Args:
        model_path: Path to model checkpoint (.pt file)
        args: Arguments object with model configuration
        device: Torch device
    
    Returns:
        Loaded model
    """
    # Create model with same architecture as training
    model = make_model_baseline_model(
        num_nodes=116,
        input_dim=116,
        hidden_dim=args.gat_hidden_dim,
        num_heads=args.gat_heads,
        num_layers=args.gat_num_layers,
        dropout=args.dropout,
        num_classes=2,
        temporal_strategy=args.temporal_strategy,
        device=device,
        use_input_norm=getattr(args, 'use_input_norm', False),
        use_layernorm_gat=getattr(args, 'use_layernorm_gat', False),
        use_residual=getattr(args, 'use_residual', False),
        fc_hidden_dim=getattr(args, 'fc_hidden_dim', 32),
        fc_num_layers=getattr(args, 'fc_num_layers', 1),
        fc_activation=getattr(args, 'fc_activation', 'relu'),
        fc_use_batchnorm=getattr(args, 'fc_use_batchnorm', False),
        ablation_mode=getattr(args, 'ablation_mode', 'full'),
        ablation_mask=getattr(args, 'ablation_mask', 'with_mask'),
        ablation_pooling=getattr(args, 'ablation_pooling', 'attention'),

        mask_init_strategy=getattr(args, 'mask_init_strategy', 'uniform'),
        mask_init_data=None
    )
    
    # Load state dict
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"[Load] Loaded model from {model_path}")
    else:
        print(f"[Warning] Model path {model_path} does not exist. Using randomly initialized model.")
    
    model.eval()
    return model


def extract_roi_importance(model: GATBaselineModel, batch_data, device: torch.device) -> np.ndarray:
    """
    Extract ROI importance scores from global attention pooling.
    
    Args:
        model: Trained model
        batch_data: Batch of graph data
        device: Torch device
    
    Returns:
        ROI importance scores [116]
    """
    model.eval()
    with torch.no_grad():
        # Use model's forward pass to get pooling weights
        outputs, weights, _ = model(batch_data)
        
        # weights shape: [Total_Nodes, 1] after softmax per graph
        # We need to aggregate per ROI across all graphs in batch
        batch = batch_data.batch.cpu().numpy()
        weights_np = weights.cpu().numpy().flatten()
        
        # Aggregate weights per ROI (average across all graphs)
        num_nodes = 116
        roi_weights = np.zeros(num_nodes)
        roi_counts = np.zeros(num_nodes)
        
        for i, (node_batch, weight) in enumerate(zip(batch, weights_np)):
            roi_idx = i % num_nodes
            roi_weights[roi_idx] += weight
            roi_counts[roi_idx] += 1
        
        # Average per ROI
        roi_weights = roi_weights / (roi_counts + 1e-10)
        
        # Normalize to sum to 1
        if roi_weights.sum() > 0:
            roi_weights = roi_weights / roi_weights.sum()
        
        return roi_weights


def generate_roi_ranking(roi_importances: List[np.ndarray], top_k: int = 20):
    """
    Generate ROI ranking table from importance scores.
    
    Args:
        roi_importances: List of ROI importance arrays (one per fold)
        top_k: Number of top ROIs to include
    
    Returns:
        DataFrame with ROI rankings
    """
    # Average importance across folds
    avg_importance = np.mean(roi_importances, axis=0)
    std_importance = np.std(roi_importances, axis=0)
    
    # Get top K ROIs
    top_indices = np.argsort(avg_importance)[::-1][:top_k]
    
    # Create DataFrame or dict
    data = {
        'Rank': range(1, top_k + 1),
        'ROI_Index': top_indices.tolist(),
        'ROI_Name': [AAL_ROI_NAMES[i] for i in top_indices],
        'Avg_Importance': avg_importance[top_indices].tolist(),
        'Std_Importance': std_importance[top_indices].tolist()
    }
    
    if pd is not None:
        df = pd.DataFrame(data)
        return df
    else:
        return data


def analyze_cross_fold_stability(roi_importances: List[np.ndarray]) -> Dict:
    """
    Analyze stability of ROI rankings across folds.
    
    Args:
        roi_importances: List of ROI importance arrays (one per fold)
    
    Returns:
        Dictionary with stability metrics
    """
    n_folds = len(roi_importances)
    if n_folds < 2:
        return {'spearman_corr': None, 'top10_overlap': None}
    
    # Calculate Spearman correlations between all pairs of folds
    correlations = []
    if spearmanr is not None:
        for i in range(n_folds):
            for j in range(i + 1, n_folds):
                corr, _ = spearmanr(roi_importances[i], roi_importances[j])
                correlations.append(corr)
    else:
        # Fallback: use Pearson correlation
        for i in range(n_folds):
            for j in range(i + 1, n_folds):
                corr = np.corrcoef(roi_importances[i], roi_importances[j])[0, 1]
                correlations.append(corr)
    
    # Calculate top-10 ROI overlap between folds
    top10_overlaps = []
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            top10_i = set(np.argsort(roi_importances[i])[::-1][:10])
            top10_j = set(np.argsort(roi_importances[j])[::-1][:10])
            overlap = len(top10_i & top10_j) / 10.0
            top10_overlaps.append(overlap)
    
    return {
        'spearman_corr_mean': np.mean(correlations),
        'spearman_corr_std': np.std(correlations),
        'top10_overlap_mean': np.mean(top10_overlaps),
        'top10_overlap_std': np.std(top10_overlaps)
    }


def visualize_subgraph(mask: torch.Tensor, attention_weights: Optional[torch.Tensor],
                       edge_index: torch.Tensor, top_k_edges: int = 50,
                       save_path: Optional[str] = None, figsize: Tuple[int, int] = (12, 10)):
    """
    Visualize subgraph with top-K most important connections.
    
    Args:
        mask: Global mask [116, 116]
        attention_weights: Attention weights [E, H] or None
        edge_index: Edge connectivity [2, E]
        top_k_edges: Number of top edges to visualize
        save_path: Path to save figure
        figsize: Figure size
    """
    try:
        import networkx as nx
    except ImportError:
        print("[Warning] NetworkX not installed. Skipping subgraph visualization.")
        return None
    
    # Convert to numpy
    if isinstance(mask, torch.Tensor):
        mask_np = mask.detach().cpu().numpy()
    else:
        mask_np = np.array(mask)
    
    # Create edge importance scores (combine mask and attention if available)
    edge_importance = np.zeros((116, 116))
    
    if attention_weights is not None:
        # Use attention weights
        if isinstance(attention_weights, torch.Tensor):
            attn_np = attention_weights.detach().cpu().numpy()
        else:
            attn_np = np.array(attention_weights)
        
        # Average over heads if multi-head
        if attn_np.ndim > 1:
            attn_np = attn_np.mean(axis=-1)
        
        # Map to matrix
        edge_idx_np = edge_index.cpu().numpy() if isinstance(edge_index, torch.Tensor) else edge_index
        row, col = edge_idx_np[0] % 116, edge_idx_np[1] % 116
        for i in range(len(row)):
            edge_importance[row[i], col[i]] = attn_np[i]
    else:
        # Use mask only
        edge_importance = mask_np
    
    # Get top-K edges
    # Flatten and get indices
    flat_importance = edge_importance.flatten()
    top_k_indices = np.argsort(flat_importance)[::-1][:top_k_edges]
    top_k_rows = top_k_indices // 116
    top_k_cols = top_k_indices % 116
    
    # Create graph
    G = nx.Graph()
    for i in range(len(top_k_rows)):
        r, c = top_k_rows[i], top_k_cols[i]
        if r != c:  # Skip self-loops for cleaner visualization
            weight = edge_importance[r, c]
            G.add_edge(r, c, weight=weight)
    
    # Create layout (circular for brain networks)
    pos = nx.spring_layout(G, k=2, iterations=50)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Draw edges
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    nx.draw_networkx_edges(G, pos, alpha=0.6, width=[w*3 for w in weights], ax=ax)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                          node_size=300, alpha=0.9, ax=ax)
    
    # Labels (only for important nodes to avoid clutter)
    important_nodes = set(top_k_rows[:20]) | set(top_k_cols[:20])
    labels = {i: f"ROI{i}" for i in important_nodes if i in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
    
    ax.set_title(f"Top-{top_k_edges} Most Important Connections", fontsize=14)
    ax.axis('off')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[Visualization] Saved subgraph to {save_path}")
        plt.close(fig)
    else:
        plt.show()
    
    return fig


def main():
    parser = argparse.ArgumentParser(description='Generate Qualitative Analysis for BrainPromptGAT')
    parser.add_argument('--site', type=str, required=True,
                       choices=['NYU', 'UCLA', 'UM', 'USM', 'KKI', 'Leuven', 'MaxMun', 'Pitt',
                               'Trinity', 'Yale', 'Caltech', 'CMU', 'Olin', 'SBL', 'SDSU', 'Stanford'],
                       help='Site to analyze')
    parser.add_argument('--model_dir', type=str, default=None,
                       help='Directory containing model checkpoints (default: ./gnn_baseline_model/{site}/15_site/)')
    parser.add_argument('--fold', type=int, default=None,
                       help='Specific fold to analyze (default: analyze all folds)')
    parser.add_argument('--epoch', type=int, default=None,
                       help='Specific epoch to analyze (default: use best model)')
    parser.add_argument('--output_dir', type=str, default='./qualitative_analysis',
                       help='Output directory for visualizations')
    parser.add_argument('--top_k_rois', type=int, default=20,
                       help='Number of top ROIs to include in ranking')
    parser.add_argument('--top_k_edges', type=int, default=50,
                       help='Number of top edges to visualize in subgraph')
    parser.add_argument('--gpu', type=str, default='0', help='GPU device number')
    
    args_analysis = parser.parse_args()
    
    # Get model configuration from setting
    args = setting.get_args()
    args.site = args_analysis.site
    args.gpu = args_analysis.gpu
    
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using device: {device}")
    
    # Determine model directory
    if args_analysis.model_dir is None:
        model_dir = f'./gnn_baseline_model/{args_analysis.site}/15_site/'
    else:
        model_dir = args_analysis.model_dir
    
    # Create output directory
    output_dir = os.path.join(args_analysis.output_dir, args_analysis.site)
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Output] Saving visualizations to {output_dir}")
    
    # Load data for inference
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'BrainPrompt', 'data', 'correlation', args_analysis.site)
    if not os.path.exists(data_dir):
        data_dir = os.path.join(base_dir, 'data', 'correlation', args_analysis.site)
    
    path_data = os.path.join(data_dir, f'{args_analysis.site}_15_site_X_matrix.npy')
    path_mask = os.path.join(data_dir, f'{args_analysis.site}_15_site_X1_mask.npy')
    path_label = os.path.join(data_dir, f'{args_analysis.site}_15_site_Y1.npy')
    
    if not os.path.exists(path_data):
        print(f"[Error] Data file not found: {path_data}")
        return
    
    # Load a sample of data for visualization
    X, X_mask = load_matrix_data(path_data, path_mask)
    Y = np.load(path_label)
    
    # Use first 10 samples for visualization
    sample_data = torch.from_numpy(X[:10]).float()
    sample_mask = X_mask[:10] if X_mask is not None else None
    
    batch_data = temporal_graphs_to_batch(
        sample_data,
        threshold=args.edge_threshold if args.edge_threshold > 0.0 else None,
        temporal_strategy=args.temporal_strategy,
        window_mask=sample_mask
    )
    batch_data = batch_data.to(device)
    
    # Find model files
    import glob
    model_files = []
    if args_analysis.fold is not None:
        # Specific fold
        if args_analysis.epoch is not None:
            pattern = f'*fold_{args_analysis.fold}_epoch_{args_analysis.epoch}.pt'
        else:
            pattern = f'*fold_{args_analysis.fold}*.pt'
        model_files = glob.glob(os.path.join(model_dir, pattern))
        if not model_files:
            # Try without fold prefix
            model_files = glob.glob(os.path.join(model_dir, f'{args_analysis.fold}.pt'))
    else:
        # All folds - try different patterns
        # First try: best model checkpoints
        best_models = sorted(glob.glob(os.path.join(model_dir, 'best_*.pt')))
        # Second try: fold-specific models
        fold_models = sorted(glob.glob(os.path.join(model_dir, '*fold_*.pt')))
        # Third try: numbered models (1.pt, 2.pt, etc.)
        numbered_models = sorted([f for f in glob.glob(os.path.join(model_dir, '*.pt')) 
                                 if os.path.basename(f).replace('.pt', '').isdigit()])
        
        # Prefer best models, then fold models, then numbered
        if best_models:
            model_files = best_models[:5]  # Limit to 5
        elif fold_models:
            model_files = fold_models[:5]
        else:
            model_files = numbered_models[:5]
        
        # Filter out best model checkpoints if epoch is specified
        if args_analysis.epoch is not None:
            model_files = [f for f in model_files if f'epoch_{args_analysis.epoch}' in f]
    
    if not model_files:
        print(f"[Warning] No model files found in {model_dir}")
        print(f"[Info] Attempting to use any .pt files...")
        all_pt_files = sorted(glob.glob(os.path.join(model_dir, '*.pt')))
        model_files = all_pt_files[:5]  # Take first 5
    
    if not model_files:
        print(f"[Error] No model files found. Please check --model_dir")
        return
    
    print(f"[Info] Found {len(model_files)} model file(s)")
    
    # Analyze each model
    learned_masks = []
    roi_importances = []
    attention_weights_list = []
    
    for i, model_path in enumerate(model_files[:5]):  # Limit to 5 folds
        print(f"\n[Analysis] Processing {os.path.basename(model_path)} ({i+1}/{min(len(model_files), 5)})")
        
        # Load model
        model = load_trained_model(model_path, args, device)
        
        # Extract mask
        if model.global_adj is not None:
            mask = model.global_adj.detach().cpu()
            learned_masks.append(mask)
            
            # Visualize mask
            fold_num = i + 1
            mask_path = os.path.join(output_dir, f'mask_fold{fold_num}.png')
            visualize_mask(mask, save_path=mask_path, 
                          title=f"Global Adjacency Mask - Fold {fold_num}")
        
        # Extract ROI importance
        roi_importance = extract_roi_importance(model, batch_data, device)
        roi_importances.append(roi_importance)
        
        # Extract attention weights if available
        # Run forward pass to populate attention weights
        with torch.no_grad():
            _ = model(batch_data)
        
        gat_attn_weights = model.get_gat_attention_weights()
        if len(gat_attn_weights) > 0 and gat_attn_weights[0] is not None:
            attn_weights = gat_attn_weights[0]  # First layer attention
            attention_weights_list.append(attn_weights)
            
            # Visualize attention
            attn_path = os.path.join(output_dir, f'attention_fold{fold_num}.png')
            visualize_attention_weights(
                attn_weights, batch_data.edge_index, 
                num_nodes=116, save_path=attn_path,
                title=f"Attention Weights - Fold {fold_num}"
            )
            
            # Visualize per head if multi-head
            if attn_weights.dim() > 1 and attn_weights.shape[1] > 1:
                attn_per_head_path = os.path.join(output_dir, f'attention_per_head_fold{fold_num}.png')
                visualize_attention_per_head(
                    attn_weights, batch_data.edge_index,
                    num_nodes=116, num_heads=attn_weights.shape[1],
                    save_path=attn_per_head_path,
                    title=f"Attention Weights per Head - Fold {fold_num}"
                )
        
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Generate ROI ranking
    if len(roi_importances) > 0:
        print("\n[Analysis] Generating ROI ranking...")
        roi_ranking = generate_roi_ranking(roi_importances, top_k=args_analysis.top_k_rois)
        ranking_path = os.path.join(output_dir, 'roi_ranking.csv')
        if pd is not None:
            roi_ranking.to_csv(ranking_path, index=False)
            print(f"[Output] Saved ROI ranking to {ranking_path}")
            print("\nTop 10 ROIs:")
            print(roi_ranking.head(10).to_string(index=False))
        else:
            # Save as text file
            with open(ranking_path.replace('.csv', '.txt'), 'w') as f:
                f.write("ROI Ranking\n")
                f.write("=" * 60 + "\n")
                f.write(f"{'Rank':<6} {'ROI_Index':<12} {'ROI_Name':<15} {'Avg_Importance':<15} {'Std_Importance':<15}\n")
                f.write("-" * 60 + "\n")
                for i in range(min(10, len(roi_ranking['Rank']))):
                    f.write(f"{roi_ranking['Rank'][i]:<6} {roi_ranking['ROI_Index'][i]:<12} "
                           f"{roi_ranking['ROI_Name'][i]:<15} {roi_ranking['Avg_Importance'][i]:<15.6f} "
                           f"{roi_ranking['Std_Importance'][i]:<15.6f}\n")
            print(f"[Output] Saved ROI ranking to {ranking_path.replace('.csv', '.txt')}")
            print("\nTop 10 ROIs:")
            for i in range(min(10, len(roi_ranking['Rank']))):
                print(f"Rank {roi_ranking['Rank'][i]}: {roi_ranking['ROI_Name'][i]} "
                     f"(Importance: {roi_ranking['Avg_Importance'][i]:.4f} ± {roi_ranking['Std_Importance'][i]:.4f})")
        
        # Analyze stability
        if len(roi_importances) > 1:
            print("\n[Analysis] Analyzing cross-fold stability...")
            stability = analyze_cross_fold_stability(roi_importances)
            print(f"Spearman Correlation (mean ± std): {stability['spearman_corr_mean']:.3f} ± {stability['spearman_corr_std']:.3f}")
            print(f"Top-10 Overlap (mean ± std): {stability['top10_overlap_mean']:.3f} ± {stability['top10_overlap_std']:.3f}")
            
            # Save stability report
            stability_path = os.path.join(output_dir, 'stability_report.txt')
            with open(stability_path, 'w') as f:
                f.write("Cross-Fold Stability Analysis\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"Spearman Correlation (mean ± std): {stability['spearman_corr_mean']:.3f} ± {stability['spearman_corr_std']:.3f}\n")
                f.write(f"Top-10 ROI Overlap (mean ± std): {stability['top10_overlap_mean']:.3f} ± {stability['top10_overlap_std']:.3f}\n")
            print(f"[Output] Saved stability report to {stability_path}")
    
    # Visualize mask evolution if multiple masks available
    if len(learned_masks) > 1:
        print("\n[Analysis] Visualizing mask evolution...")
        evolution_path = os.path.join(output_dir, 'mask_evolution.png')
        epochs = list(range(1, len(learned_masks) + 1))
        visualize_mask_evolution(learned_masks, epochs, save_path=evolution_path)
    
    # Visualize average mask
    if len(learned_masks) > 0:
        print("\n[Analysis] Visualizing average mask...")
        avg_mask = torch.stack(learned_masks).mean(dim=0)
        avg_mask_path = os.path.join(output_dir, 'mask_average.png')
        visualize_mask(avg_mask, save_path=avg_mask_path,
                      title="Average Global Adjacency Mask (All Folds)")
    
    # Visualize subgraph
    if len(learned_masks) > 0:
        print("\n[Analysis] Visualizing subgraph...")
        avg_mask = torch.stack(learned_masks).mean(dim=0)
        
        # Use mask for edge importance if attention weights not available
        if len(attention_weights_list) > 0:
            # Average attention weights
            attn_tensors = []
            for aw in attention_weights_list:
                if isinstance(aw, torch.Tensor):
                    if aw.dim() > 1:
                        aw = aw.mean(dim=-1)  # Average over heads
                    attn_tensors.append(aw)
            if attn_tensors:
                avg_attn = torch.stack(attn_tensors).mean(dim=0)
            else:
                avg_attn = None
        else:
            avg_attn = None
        
        subgraph_path = os.path.join(output_dir, 'subgraph_top_connections.png')
        visualize_subgraph(avg_mask, avg_attn, batch_data.edge_index,
                          top_k_edges=args_analysis.top_k_edges,
                          save_path=subgraph_path)
    
    print(f"\n[Complete] Qualitative analysis saved to {output_dir}")


if __name__ == '__main__':
    main()
