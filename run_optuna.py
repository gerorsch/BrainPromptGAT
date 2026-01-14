
import optuna
import torch
import setting
import sys
import os
import numpy as np

# Add parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import setup_seed
import gnn_baseline_train

def get_data_paths(args, site_name=None):
    # Quick fix to get paths using logic from main.py
    target_site = site_name if site_name else args.site
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir_brainprompt = os.path.join(base_dir, 'BrainPrompt', 'data', 'correlation', target_site)
    data_dir_root = os.path.join(base_dir, 'data', 'correlation', target_site)
    
    if os.path.exists(data_dir_brainprompt):
        data_dir = data_dir_brainprompt
    else:
        data_dir = data_dir_root
    
    path_list_matrix = os.path.join(data_dir, f'{target_site}_15_site_X_matrix.npy')
    return path_list_matrix, None, os.path.join(data_dir, f'{target_site}_15_site_Y1.npy')

import copy

def objective(trial):
    # Get base args
    base_args = setting.get_args()
    args = copy.deepcopy(base_args)
    
    # Overwrite with trial params
    args.site = 'NYU' # Fixed for now
    args.model = 'gnn_baseline_model'
    args.gpu = 0
    args.seed = 0
    args.epoch_cf = 50 # Speed up tuning
    setup_seed(args.seed)
    
    # Search Space
    # Search for robust baseline params
    args.lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    args.weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
    args.dropout = trial.suggest_float("dropout", 0.0, 0.7)
    
    args.gat_heads = trial.suggest_categorical("gat_heads", [1, 2, 4])
    args.gat_hidden_dim = trial.suggest_categorical("gat_hidden_dim", [16, 32, 64]) # Smaller dims for stability?
    args.gat_num_layers = trial.suggest_categorical("gat_num_layers", [1, 2])
    
    
    # Mask?
    args.ablation_mask = 'pre_softmax_mask' # Our target architecture
    
    path_list, path_list_mask, path_label = get_data_paths(args)
    
    try:
        # We need to capture AUC, not just Acc.
        # train_and_test_baseline_model returns (max_acc, learned_masks)
        # We need to modify/wrap it or access the logs?
        # Actually gnn_baseline_train prints metrics but returns acc.
        # Let's rely on ACC for now, as AUC 0.5 usually correlates with Acc ~ 0.5.
        # If Acc > 0.6, AUC is usually > 0.5.
        
        # NOTE: To optimize AUC directly, we'd need to change the return signature of train_and_test...
        # But let's start with Acc.
        
        acc, _ = gnn_baseline_train.train_and_test_baseline_model(
            args, path_list, path_list_mask, path_label, args.lr, args.weight_decay
        )
        return acc
    except RuntimeError as e:
        print(f"Trial failed: {e}")
        return 0.0

if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50) # Fast sweep
    
    print("Best params:")
    print(study.best_params)
    print("Best value:", study.best_value)
    
    # Save to file
    with open("best_params_nyu.json", "w") as f:
        import json
        json.dump(study.best_params, f, indent=4)
