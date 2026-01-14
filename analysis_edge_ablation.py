
import torch
import numpy as np
import argparse
import os
import sys
import copy
from setting import get_args
from gnn_baseline_model import GATBaselineModel
from gnn_baseline_train import make_model_baseline_model, load_matrix_data, temporal_graphs_to_batch, setup_seed
import sklearn.metrics as metrics
import torch.nn.functional as F

def evaluate_model(model, X, Y, X_mask, args, device, mask_override=None):
    """
    Evaluates the model on the given data.
    If mask_override is provided, it temporarily replaces the model's global_adj.
    """
    model.eval()
    
    # Temporarily override mask if provided
    original_mask = None
    if mask_override is not None and model.global_adj is not None:
        original_mask = model.global_adj.data.clone()
        model.global_adj.data = mask_override.to(device)
        
    num_samples = len(Y)
    batch_size = args.batch_size
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    acc_sum = 0.0
    prob_list = []
    label_list = []
    
    with torch.no_grad():
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, num_samples)
            
            batch_X = X[start_idx:end_idx]
            batch_Y = Y[start_idx:end_idx]
            batch_Mask = X_mask[start_idx:end_idx]
            
            if isinstance(batch_X, np.ndarray):
                data_batch = torch.from_numpy(batch_X).float().to(device)
            else:
                data_batch = batch_X.float().to(device)
                
            if isinstance(batch_Mask, np.ndarray):
                mask_batch = torch.from_numpy(batch_Mask).float().to(device)
            else:
                mask_batch = batch_Mask.float().to(device)
            
            batch_data = temporal_graphs_to_batch(
                data_batch,
                threshold=args.edge_threshold if args.edge_threshold > 0.0 else None,
                temporal_strategy=args.temporal_strategy,
                window_mask=mask_batch
            )
            batch_data = batch_data.to(device)
            batch_data.y = torch.from_numpy(batch_Y).long().to(device)
            
            outputs, _, _ = model(batch_data)
            probs = F.softmax(outputs, dim=1)
            _, indices = torch.max(probs, dim=1)
            
            y_true = batch_Y
            if isinstance(y_true, torch.Tensor):
                y_true = y_true.cpu().numpy()
                
            acc_sum += metrics.accuracy_score(y_true, indices.cpu().numpy()) * (end_idx - start_idx)
            
            if probs.shape[1] == 2:
                prob_list.extend(probs[:, 1].cpu().numpy())
            else:
                prob_list.extend(probs[:, 1].cpu().numpy()) # Fallback
            label_list.extend(y_true)
            
    # Restore mask
    if original_mask is not None:
        model.global_adj.data = original_mask
        
    avg_acc = acc_sum / num_samples
    try:
        auc = metrics.roc_auc_score(label_list, prob_list)
    except:
        auc = 0.5
        
    return avg_acc, auc

def run_edge_ablation(args):
    # Setup
    setup_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    
    print(f"[Analysis] Site: {args.site}")
    
    # Load data (Test set of the specific fold? Or full dataset?)
    # Ideally we evaluate on the Test set of the fold we are analyzing.
    # We need to recreate the split.
    from sklearn.model_selection import KFold
    
    path_data = f'../BrainPrompt/data/correlation/{args.site}/{args.site}_15_site_X_matrix.npy'
    
    # Try different mask/label suffixes as they vary by site processing
    path_data_mask = f'../BrainPrompt/data/correlation/{args.site}/{args.site}_15_site_X1_mask.npy'
    if not os.path.exists(path_data_mask):
         path_data_mask = f'../BrainPrompt/data/correlation/{args.site}/{args.site}_15_site_X_mask_matrix.npy'
         
    path_label = f'../BrainPrompt/data/correlation/{args.site}/{args.site}_15_site_Y1.npy'
    if not os.path.exists(path_label):
        path_label = f'../BrainPrompt/data/correlation/{args.site}/{args.site}_15_site_Y.npy'
        
    print(f"[Analysis] Loading Data: {path_data}")
    print(f"[Analysis] Loading Labels: {path_label}")
    
    X, X_mask = load_matrix_data(path_data, path_data_mask)
    if not os.path.exists(path_label):
         print(f"[Error] Label file not found: {path_label}")
         return
    Y = np.load(path_label)
    
    # Split
    kf = KFold(n_splits=5, random_state=args.seed, shuffle=True)
    splits = list(kf.split(X))
    
    # Which fold to analyze? Default to fold 1 (index 0) or avg over all?
    # Let's do Fold 1 for demonstration if not specified.
    fold_idx = 0 # Fold 1
    train_index, test_index = splits[fold_idx]
    
    X_test = X[test_index]
    X_mask_test = X_mask[test_index] if X_mask is not None else np.ones((len(test_index), 25, 25))
    Y_test = Y[test_index]
    
    # Load Model
    # Need to construct model first
    model = make_model_baseline_model(
        num_nodes=116,
        input_dim=116,
        hidden_dim=args.gat_hidden_dim, 
        num_heads=args.gat_heads,
        num_layers=args.gat_num_layers,
        dropout=args.dropout,
        num_classes=2,
        temporal_strategy='mean',
        device=device,
        ablation_mask='pre_softmax_mask',
        fc_hidden_dim=args.fc_hidden_dim,
        fc_num_layers=args.fc_num_layers,
        fc_use_batchnorm=args.fc_use_batchnorm,
        fc_activation=args.fc_activation
    )
    
    # Load best checkpoint for this fold
    # Path: ./gnn_baseline_model/{site}/15_site/best_fold_{fold_idx+1}_epoch_{epoch}.pt
    # We need to find the file
    checkpoint_dir = f'./gnn_baseline_model/{args.site}/15_site/'
    files = os.listdir(checkpoint_dir)
    # Find best epoch for fold 1
    best_file = None
    for f in files:
        if f.startswith(f'best_fold_{fold_idx+1}_'):
            best_file = f
            break
            
    if not best_file:
         # Fallback to standard name
         fallback = f'{fold_idx+1}.pt'
         if fallback in files:
             best_file = fallback
             print(f"[Analysis] 'best_fold' not found. Using fallback: {best_file}")
             
    if not best_file:
        print(f"[Error] No checkpoint found for Fold {fold_idx+1} in {checkpoint_dir}")
        return
        
    print(f"[Analysis] Loading checkpoint: {best_file}")
    checkpoint = torch.load(os.path.join(checkpoint_dir, best_file), map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
         model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
         # Fallback for raw state dict (saved via save_model_with_checks)
         model.load_state_dict(checkpoint, strict=False)
         
    model.to(device)
    
    # Check if model has a mask
    if model.global_adj is None:
        print("[Error] Model has no global_adj mask!")
        return

    mask = model.global_adj.detach().clone()
    # Apply symmetry if logic dictates (model usually does it in forward, but the parameter might not be?)
    # The loaded parameter is what it is. The forward pass symmetrizes it.
    # To remove edges effectively, we should modify the parameter such that P_sym has zeros.
    # P_sym = (P + P.T)/2. If we zero out P, P_sym zeroes out.
    
    # We analyze the absolute strength of connections
    # Mask values are logits. High value = strong connection.
    # We apply sigmoid to get probabilities/gates for ranking.
    mask_prob = torch.sigmoid(mask)
    mask_sym = (mask_prob + mask_prob.T) / 2.0
    
    # Flatten upper triangle
    num_nodes = 116
    triu_idx = torch.triu_indices(num_nodes, num_nodes, offset=1).to(device)
    edge_values = mask_sym[triu_idx[0], triu_idx[1]]
    
    # Sort edges by strength
    sorted_values, sorted_indices = torch.sort(edge_values, descending=True)
    num_edges = len(edge_values)
    
    # Define Removal Ratios
    ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    results = {'ratio': [], 'acc_top': [], 'auc_top': [], 'acc_rand': [], 'auc_rand': []}
    
    print("\n[Ablation] Starting Edge Removal Analysis...")
    print(f"{'Ratio':<10} | {'Acc Top':<10} | {'Acc Rand':<10}")
    
    for r in ratios:
        k = int(num_edges * r)
        
        # --- Top-K Removal ---
        # Identify top k edges to remove (set to very negative value in mask logits)
        mask_top = mask.clone()
        
        if k > 0:
            indices_to_remove = sorted_indices[:k]
            # Map back to (row, col)
            rows = triu_idx[0][indices_to_remove]
            cols = triu_idx[1][indices_to_remove]
            
            # Set to -inf logic (or just -100)
            # Since forward does (P+P.T)/2, we need to set both (i,j) and (j,i)
            with torch.no_grad():
                mask_top[rows, cols] = -100.0
                mask_top[cols, rows] = -100.0
        
        acc_top, auc_top = evaluate_model(model, X_test, Y_test, X_mask_test, args, device, mask_override=mask_top)
        
        # --- Random Removal ---
        mask_rand = mask.clone()
        if k > 0:
            rand_perm = torch.randperm(num_edges)
            rand_indices = rand_perm[:k]
            rows_r = triu_idx[0][rand_indices]
            cols_r = triu_idx[1][rand_indices]
            
            with torch.no_grad():
                mask_rand[rows_r, cols_r] = -100.0
                mask_rand[cols_r, rows_r] = -100.0
                
        acc_rand, auc_rand = evaluate_model(model, X_test, Y_test, X_mask_test, args, device, mask_override=mask_rand)
        
        results['ratio'].append(r)
        results['acc_top'].append(acc_top)
        results['auc_top'].append(auc_top)
        results['acc_rand'].append(acc_rand)
        results['auc_rand'].append(auc_rand)
        
        print(f"{r:<10.2f} | {acc_top:<10.4f} | {acc_rand:<10.4f}")
        
    # Save results
    import pandas as pd
    df = pd.DataFrame(results)
    out_file = f"results_ablation_{args.site}.csv"
    df.to_csv(out_file, index=False)
    print(f"\n[Analysis] Results saved to {out_file}")

if __name__ == "__main__":
    args = get_args()
    import traceback
    try:
        run_edge_ablation(args)
    except Exception as e:
        traceback.print_exc()
        print(f"[Error] {e}")
