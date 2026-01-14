
import torch
import numpy as np
import os
import glob
import argparse
from setting import get_args

def jaccard_similarity(mask1, mask2, top_k_percent=0.1):
    """
    Compute Jaccard similarity between top-k edges of two masks.
    """
    # Flatten and get top-k indices
    k = int(mask1.numel() * top_k_percent)
    
    _, idx1 = torch.topk(mask1.flatten(), k)
    _, idx2 = torch.topk(mask2.flatten(), k)
    
    set1 = set(idx1.tolist())
    set2 = set(idx2.tolist())
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    return intersection / union if union > 0 else 0.0

def cosine_similarity(mask1, mask2):
    return torch.nn.functional.cosine_similarity(mask1.flatten(), mask2.flatten(), dim=0).item()

def run_stability_analysis(args):
    print(f"[Stability] Site: {args.site}")
    checkpoint_dir = f'./gnn_baseline_model/{args.site}/15_site/'
    
    if not os.path.exists(checkpoint_dir):
        print(f"[Error] Directory not found: {checkpoint_dir}")
        return

    # Find checkpoints
    # Look for best_fold_*.pt first, fallback to {fold}.pt
    masks = []
    
    folds = getattr(args, 'folds', 5)
    
    for i in range(1, folds + 1):
        # Pattern 1: best_fold_{i}_epoch_*.pt
        patterns = [
            f'best_fold_{i}_epoch_*.pt',
            f'{i}.pt'
        ]
        
        found_file = None
        for p in patterns:
            matches = glob.glob(os.path.join(checkpoint_dir, p))
            if matches:
                 # If multiple matches (multiple epochs saved), take the last one (assumed best or latest)
                 # Actually, best_fold implies best. If multiple best_fold files exist (different epochs), take highest epoch?
                 # Usually only one exists if cleanup works, or multiple if incremental.
                 # Let's sort and take last.
                 matches.sort()
                 found_file = matches[-1]
                 break
        
        if found_file:
            print(f"[Stability] Loading {found_file}...")
            try:
                ckpt = torch.load(found_file, map_location='cpu')
                
                # Extract mask
                mask = None
                
                # Check directly in dict if saved there
                if isinstance(ckpt, dict):
                    if 'global_adj' in ckpt:
                        mask = ckpt['global_adj']
                    elif 'model_state_dict' in ckpt:
                        sd = ckpt['model_state_dict']
                        if 'global_adj' in sd:
                            mask = sd['global_adj']
                    else:
                         # Maybe raw state dict
                         if 'global_adj' in ckpt:
                             mask = ckpt['global_adj']
                
                if mask is not None:
                     # Symmetrize and Sigmoid (to get actual functional mask P_sym)
                     # Valid values are logits.
                     mask_prob = torch.sigmoid(mask)
                     mask_sym = (mask_prob + mask_prob.T) / 2.0
                     
                     # Get upper triangle only for analysis
                     num_nodes = mask_sym.shape[0]
                     triu_idx = torch.triu_indices(num_nodes, num_nodes, offset=1)
                     mask_flat = mask_sym[triu_idx[0], triu_idx[1]]
                     
                     masks.append(mask_flat)
                else:
                    print(f"[Warning] No global_adj found in {found_file}")
            except Exception as e:
                print(f"[Error] Failed to load {found_file}: {e}")
        else:
             print(f"[Warning] No checkpoint found for Fold {i}")

    if len(masks) < 2:
        print("[Error] Need at least 2 masks to compare stability.")
        return
    
    print(f"\n[Stability] Comparing {len(masks)} masks...")
    
    correlations = []
    jaccards = []
    
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            m1 = masks[i]
            m2 = masks[j]
            
            # Correlation (Pearson)
            corr = torch.corrcoef(torch.stack([m1, m2]))[0, 1].item()
            correlations.append(corr)
            
            # Jaccard (Top 10%)
            jac = jaccard_similarity(m1, m2, top_k_percent=0.1)
            jaccards.append(jac)
            
    avg_corr = np.mean(correlations)
    std_corr = np.std(correlations)
    avg_jac = np.mean(jaccards)
    std_jac = np.std(jaccards)
    
    print("\n=== Results ===")
    print(f"Pairwise Correlation: {avg_corr:.4f} ± {std_corr:.4f}")
    print(f"Jaccard Index (Top 10%): {avg_jac:.4f} ± {std_jac:.4f}")
    
    # Save to file
    with open(f"results_stability_{args.site}.txt", "w") as f:
        f.write(f"Site: {args.site}\n")
        f.write(f"Metrics: correlation, jaccard_0.1\n")
        f.write(f"Correlation: {avg_corr:.6f} +/- {std_corr:.6f}\n")
        f.write(f"Jaccard: {avg_jac:.6f} +/- {std_jac:.6f}\n")

if __name__ == "__main__":
    args = get_args()
    run_stability_analysis(args)
