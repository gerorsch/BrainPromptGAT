"""
Main entry point for BrainPromptGAT experiments.

This module provides:
- Single experiment execution with fixed hyperparameters
- Optuna-based hyperparameter optimization
- Data path resolution and loading

Usage:
    python main.py --model gnn_baseline_model --site UCLA --use_optuna 0
    python main.py --model gnn_baseline_model --site UCLA --use_optuna 1  # Optuna optimization
"""

import setting
try:
    import optuna
except ImportError:
    optuna = None
import os
import sys
import torch
import numpy as np

# Add parent directory to path to access data from BrainPrompt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

args = setting.get_args()
from utils import setup_seed
setup_seed(args.seed)

import gnn_baseline_train
# Note: Other training modules (source1, source2, target) will be added as they are implemented

def get_data_paths(args, site_name=None):
    """
    Get data file paths for the specified site.
    
    Args:
        args: Arguments object
        site_name: Optional override for site name (default: args.site)
    
    Returns:
        tuple: (path_list, path_list_mask, path_label)
    """
    target_site = site_name if site_name else args.site
    
    # Get absolute path to data directory (shared with BrainPrompt)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir_brainprompt = os.path.join(base_dir, 'BrainPrompt', 'data', 'correlation', target_site)
    data_dir_root = os.path.join(base_dir, 'data', 'correlation', target_site)
    
    # Use BrainPrompt directory if it exists, otherwise use root
    if os.path.exists(data_dir_brainprompt):
        data_dir = data_dir_brainprompt
    else:
        data_dir = data_dir_root
    
    # Try matrix format first, fallback to vector format
    path_list_matrix = os.path.join(data_dir, f'{target_site}_15_site_X_matrix.npy')
    path_list_vector = os.path.join(data_dir, f'{target_site}_15_site_X1.npy')
    path_list_mask = os.path.join(data_dir, f'{target_site}_15_site_X1_mask.npy')
    path_label = os.path.join(data_dir, f'{target_site}_15_site_Y1.npy')
    
    # Use matrix path, but load_matrix_data will fallback to vector if needed
    path_list = path_list_matrix
    print(f'[Data] Site: {target_site} | Data: {path_list}')
    
    return path_list, path_list_mask, path_label


def save_learned_masks(site, learned_masks):
    """Save learned masks from a site to disk."""
    save_dir = f'./checkpoints/{site}/masks'
    os.makedirs(save_dir, exist_ok=True)
    for i, mask in enumerate(learned_masks):
        if mask is not None:
            torch.save(mask, f'{save_dir}/fold_{i}_mask.pt')
    print(f"[Pretrain] Saved learned masks for {site} to {save_dir}")


from distill_utils import load_teacher_masks, compute_consensus_mask

def load_distilled_mask(source_sites):
    """
    Load masks from multiple source sites and distill them using Phase 2 strategies.
    Uses args.distill_strategy and args.distill_top_k.
    """
    # Phase 2: Robust Distillation
    mask_data_list = load_teacher_masks(source_sites)
    
    if not mask_data_list:
        return None
        
    strategy = getattr(args, 'distill_strategy', 'mean')
    top_k = getattr(args, 'distill_top_k', None)
    sim_metric = getattr(args, 'distill_sim_metric', 'cosine')
    sim_temp = getattr(args, 'distill_sim_temp', 1.0)
    
    consensus_mask = compute_consensus_mask(mask_data_list, strategy=strategy, top_k=top_k, 
                                            target_site=args.site, sim_metric=sim_metric, sim_temp=sim_temp)
    return consensus_mask


def run_single_experiment():
    """
    Run a single experiment with fixed hyperparameters.
    Supports 'pretrain' and 'adapt' modes.
    """
    print(f"Running experiment mode: {getattr(args, 'mode', 'default')}")
    print(f"Hyperparameters: Heads={args.gat_heads}, Dim={args.gat_hidden_dim}, Layers={args.gat_num_layers}, LR={args.lr}")
    
    mode = getattr(args, 'mode', 'default') # 'pretrain', 'adapt', or 'default' (legacy)
    
    if args.model == 'gnn_baseline_model':
        
        if mode == 'pretrain':
            # Pretrain on the specified site (Source)
            # Just runs training and saves the learned mask
            path_list, path_list_mask, path_label = get_data_paths(args)
            acc, learned_masks = gnn_baseline_train.train_and_test_baseline_model(
                args, path_list, path_list_mask, path_label, args.lr, args.decay
            )
            save_learned_masks(args.site, learned_masks)
            print(f"[Pretrain] Completed for {args.site}. Acc: {acc}")
            return acc
            
        elif mode == 'adapt':
            # Adapt to Target Site using Distilled Mask from Source Sites
            # Requires --source_sites argument (comma-separated list)
            source_sites = getattr(args, 'source_sites', '').split(',')
            source_sites = [s.strip() for s in source_sites if s.strip()]
            
            if not source_sites:
                print("[Error] Mode 'adapt' requires --source_sites argument (e.g., --source_sites NYU,USM)")
                return 0
                
            # 1. Distill Knowledge (Mask)
            distilled_mask = load_distilled_mask(source_sites)
            
            # 2. Train Target Model initialized with Distilled Mask
            path_list, path_list_mask, path_label = get_data_paths(args) # Target data
            
            print(f"[Adapt] Starting training on Target {args.site} with Distilled Mask...")
            acc, _ = gnn_baseline_train.train_and_test_baseline_model(
                args, path_list, path_list_mask, path_label, args.lr, args.decay,
                external_mask=distilled_mask
            )
            print(f"[Adapt] Completed for {args.site}. Acc: {acc}")
            return acc
            
        elif mode == 'compute_prototypes':
            # Compute Domain Prototypes (Mean/Cov of graph embeddings)
            from compute_domain_prototypes import run_prototype_computation
            run_prototype_computation(args)
            return 0
            
        else:
            # Default/Legacy Mode (Single Site Training)
            path_list, path_list_mask, path_label = get_data_paths(args)
            
            acc, _ = gnn_baseline_train.train_and_test_baseline_model(
                args, path_list, path_list_mask, path_label, args.lr, args.decay
            )
            print(f"Final Accuracy: {acc}")
            return acc
    
    return 0


def objective(trial):
    """
    Optuna objective function for hyperparameter optimization.
    """
    # Clear CUDA memory before each trial
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Hyperparameter suggestions (more conservative values)
    lr = trial.suggest_categorical("lr", [
        0.00001, 0.00002, 0.00003, 0.00004, 0.00006, 0.0000851,
        0.0001, 0.0002, 0.0004, 0.0006, 0.0008, 0.001
    ])
    
    weight_decay = trial.suggest_categorical("weight_decay", [
        0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.01
    ])
    
    gat_heads = trial.suggest_categorical("gat_heads", [1, 2, 4])  # Removed 8
    gat_hidden_dim = trial.suggest_categorical("gat_hidden_dim", [64, 128, 256])
    gat_num_layers = trial.suggest_categorical("gat_num_layers", [1, 2, 3])
    
    if gat_hidden_dim == 256 and gat_num_layers == 3:
        return 0.0
    
    if args.model == 'gnn_baseline_model':
        path_list, path_list_mask, path_label = get_data_paths(args)
        
        args.gat_heads = gat_heads
        args.gat_hidden_dim = gat_hidden_dim
        args.gat_num_layers = gat_num_layers
        
        try:
            # Optuna currently only supports default mode (no pretrain/adapt complex flow)
            acc, _ = gnn_baseline_train.train_and_test_baseline_model(
                args, path_list, path_list_mask, path_label, lr, weight_decay
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"OOM error with params: gat_heads={gat_heads}, hidden_dim={gat_hidden_dim}, layers={gat_num_layers}")
                return 0.0
            else:
                raise
    
    return acc


if __name__ == '__main__':
    if args.use_optuna == 1:
        print("Starting Optuna optimization...")
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=200)
        print(study.best_params)
    else:
        run_single_experiment()
