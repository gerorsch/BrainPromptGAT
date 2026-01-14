
import torch
import os
import numpy as np

def load_teacher_masks(source_sites, checkpoint_dir='./checkpoints'):
    """
    Load learned masks from source sites, including metadata (metrics) if available.
    
    Args:
        source_sites: List of site names (e.g., ['NYU', 'UCLA'])
        checkpoint_dir: Base directory for checkpoints
        
    Returns:
        List of dictionaries: {'site': str, 'mask': tensor, 'auc': float, 'acc': float}
    """
    print(f"[Distill] Aggregating masks from sources: {source_sites}")
    all_mask_data = []
    
    for site in source_sites:
        mask_dir = os.path.join(checkpoint_dir, site, 'masks')
        if not os.path.exists(mask_dir):
            print(f"[Warning] No masks found for source site {site} at {mask_dir}")
            continue
            
        # Load all fold masks for this site
        site_masks = []
        site_aucs = []
        site_accs = []
        
        for file in os.listdir(mask_dir):
            if file.endswith('.pt'):
                try:
                    data = torch.load(os.path.join(mask_dir, file), map_location='cpu')
                    
                    if isinstance(data, dict) and 'mask' in data:
                        # New format with metadata
                        metrics = data.get('metrics', {})
                        site_masks.append(data['mask'])
                        
                        # Phase 1: Robust Weighted Consensus - Strict AUC usage
                        if 'auc' in metrics:
                            auc = metrics['auc']
                        elif 'val_auc' in metrics:
                            auc = metrics['val_auc']
                        else:
                            print(f"[Warning] Mask from {site} (File: {file}) missing 'auc' or 'val_auc'! Falling back to 0.5.")
                            auc = 0.5
                            
                        site_aucs.append(auc)
                        site_accs.append(metrics.get('acc', metrics.get('val_acc', 0.5)))
                    elif torch.is_tensor(data):
                        # Legacy format (raw tensor)
                        site_masks.append(data)
                        site_aucs.append(0.5) # Default fallback
                        site_accs.append(0.5)
                except Exception as e:
                    print(f"[Error] Failed to load {file}: {e}")
        
        if site_masks:
            # Average masks/metrics for this site (to represent the site as one "teacher")
            # Or keep folds separate? 
            # Strategy: Average fold masks to get a stable "Site Prototype"
            avg_site_mask = torch.stack(site_masks).mean(dim=0)
            avg_site_auc = np.mean(site_aucs)
            avg_site_acc = np.mean(site_accs)
            
            all_mask_data.append({
                'site': site,
                'mask': avg_site_mask,
                'auc': avg_site_auc,
                'acc': avg_site_acc
            })
            print(f"[Distill] Loaded {site}: Avg AUC={avg_site_auc:.4f}, Acc={avg_site_acc:.4f} (from {len(site_masks)} folds)")
            
    return all_mask_data

from artifact_io import load_artifact
import torch.nn.functional as F

def compute_similarity(proto_s, proto_t, metric='cosine', sigma_s=None, sigma_t=None):
    """
    Compute similarity between source and target prototypes.
    """
    mu_s = proto_s['mu']
    mu_t = proto_t['mu']
    
    if metric == 'cosine':
        sim = F.cosine_similarity(mu_s.unsqueeze(0), mu_t.unsqueeze(0)).item()
        # Remap [-1, 1] to [0, 1] for weights? Or simple clamp?
        # Cosine can be negative. Softmax handles negatives, but we want higher sim -> higher weight.
        return sim
        
    elif metric == 'mahalanobis':
        # Distance: sqrt((mu_s - mu_t)T * Sigma^-1 * (mu_s - mu_t))
        # Use average covariance or target covariance?
        # Symmetric: Sigma = (Sigma_s + Sigma_t) / 2
        sig_s = proto_s['sigma']
        sig_t = proto_t['sigma']
        sigma_avg = (sig_s + sig_t) / 2
        diff = (mu_s - mu_t).unsqueeze(1) # (D, 1)
        
        try:
            # Pseudo-inverse for stability
            inv_sigma = torch.linalg.pinv(sigma_avg) 
            dist = torch.sqrt(diff.T @ inv_sigma @ diff).item()
            # Convert distance to similarity: exp(-dist)
            return torch.exp(torch.tensor(-dist)).item()
        except Exception as e:
            print(f"[Warning] Mahalanobis calc failed: {e}. Fallback to cosine.")
            return F.cosine_similarity(mu_s.unsqueeze(0), mu_t.unsqueeze(0)).item()
            
    else:
        return 0.0

def compute_consensus_mask(mask_data_list, strategy='weighted', top_k=None, target_site=None, sim_metric='cosine', sim_temp=1.0):
    """
    Compute a consensus mask from multiple teachers.
    
    Args:
        mask_data_list: List of dicts returned by load_teacher_masks
        strategy: 'mean', 'weighted', 'median', 'trimmed_mean', or 'sim_weighted'
        top_k: If set, only use the top K teachers
        target_site: Target site name (required for 'sim_weighted')
        sim_metric: 'cosine' or 'mahalanobis'
        sim_temp: Temperature for softmax scaling of similarity
    """
    if not mask_data_list:
        print("[Error] No masks provided for consensus!")
        return None
        
    # Phase 2: Similarity Logic
    if strategy == 'sim_weighted':
        if target_site is None:
            print("[Error] 'sim_weighted' strategy requires target_site!")
            return compute_consensus_mask(mask_data_list, strategy='weighted', top_k=top_k)
            
        # Load Target Prototype
        target_proto = load_artifact(target_site, 'domain_proto.pt')
        if target_proto is None:
            print(f"[Warning] Target prototype for {target_site} not found! Fallback to weighted.")
            return compute_consensus_mask(mask_data_list, strategy='weighted', top_k=top_k)
            
        # Compute Similarities
        similarities = []
        for d in mask_data_list:
            source_site = d['site']
            source_proto = load_artifact(source_site, 'domain_proto.pt')
            
            if source_proto is None:
                sim = 0.0 # Penalty for missing proto
            else:
                sim = compute_similarity(source_proto, target_proto, metric=sim_metric)
            
            d['similarity'] = sim
            similarities.append(sim)
            
        print(f"[Distill] Similarities to {target_site} ({sim_metric}): {dict(zip([d['site'] for d in mask_data_list], [f'{s:.2f}' for s in similarities]))}")
        
        # Sort by Similarity if top_k is used
        if top_k is not None:
             mask_data_list = sorted(mask_data_list, key=lambda x: x['similarity'], reverse=True)

    else:
        # Sort by AUC descending (default behavior)
        mask_data_list = sorted(mask_data_list, key=lambda x: x['auc'], reverse=True)
    
    # Filter Top-K
    if top_k is not None and top_k > 0:
        if top_k < len(mask_data_list):
            print(f"[Distill] Top-K Selection: Using top {top_k} out of {len(mask_data_list)} teachers")
            mask_data_list = mask_data_list[:top_k]
        else:
            print(f"[Distill] Top-K ({top_k}) >= available teachers ({len(mask_data_list)}), using all.")
            
    masks = torch.stack([d['mask'] for d in mask_data_list])
    aucs = torch.tensor([d['auc'] for d in mask_data_list], dtype=torch.float32)
    
    # Handle NaNs in AUC
    if torch.isnan(aucs).any():
        aucs = torch.nan_to_num(aucs, nan=0.5)
    
    if strategy == 'mean':
        print("[Distill] Consensus Strategy: Mean (equal weights)")
        consensus = masks.mean(dim=0)
        
    elif strategy == 'weighted':
        print("[Distill] Consensus Strategy: Weighted by AUC")
        weights = (aucs - 0.5).clamp(min=0.0)
        if weights.sum() == 0: weights = torch.ones_like(weights)
        weights = weights / weights.sum()
        
        weights_reshaped = weights.view(-1, 1, 1)
        consensus = (masks * weights_reshaped).sum(dim=0)
        log_weights(mask_data_list, weights, strategy)
        
    elif strategy == 'sim_weighted':
        print(f"[Distill] Consensus Strategy: Weighted by Similarity ({sim_metric})")
        # Calc weights: Softmax(sim / temp)
        sims = torch.tensor([d['similarity'] for d in mask_data_list], dtype=torch.float32)
        weights = F.softmax(sims / sim_temp, dim=0)
        
        # Option to combine with AUC?
        # For now, pure similarity.
        
        weights_reshaped = weights.view(-1, 1, 1)
        consensus = (masks * weights_reshaped).sum(dim=0)
        log_weights(mask_data_list, weights, strategy)
        
    elif strategy == 'median':
        print("[Distill] Consensus Strategy: Median (Robust to outliers)")
        consensus = masks.median(dim=0).values
        log_weights(mask_data_list, None, strategy)
        
    elif strategy == 'trimmed_mean':
        print("[Distill] Consensus Strategy: Trimmed Mean")
        if len(masks) < 3:
             consensus = masks.mean(dim=0)
        else:
             sorted_masks, _ = masks.sort(dim=0)
             trim_k = max(1, int(len(masks) * 0.2))
             trimmed = sorted_masks[trim_k:-trim_k]
             if trimmed.size(0) == 0: consensus = masks.mean(dim=0)
             else: consensus = trimmed.mean(dim=0)
        log_weights(mask_data_list, None, strategy)
        
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
        
    return consensus

def log_weights(teacher_data, weights, strategy):
    """Save distillation weights for reproducibility."""
    import json
    
    log_file = "teacher_weights.json"
    
    entry = {
       "strategy": strategy,
       "num_teachers": len(teacher_data),
       "teachers": []
    }
    
    for i, d in enumerate(teacher_data):
        w = weights[i].item() if weights is not None else (1.0 / len(teacher_data))
        sim = d.get('similarity', None)
        t_entry = {
            "site": d['site'],
            "auc": float(d['auc']),
            "weight": float(w)
        }
        if sim is not None: t_entry['similarity'] = float(sim)
        entry["teachers"].append(t_entry)
        
    history = []
    if os.path.exists(log_file):
        try:
            with open(log_file, 'r') as f:
                history = json.load(f)
                if not isinstance(history, list): history = []
        except:
            history = []
            
    history.append(entry)
    
    with open(log_file, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"[Distill] Logged teacher weights to {log_file}")
