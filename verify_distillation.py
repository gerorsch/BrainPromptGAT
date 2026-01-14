
import torch
import os
import shutil
from distill_utils import load_teacher_masks, compute_consensus_mask

def test_distillation_logic():
    print("=== Testing Distillation Logic (Phase 2) ===")
    
    # 1. Setup Mock Checkpoints
    mock_dir = './mock_checkpoints'
    if os.path.exists(mock_dir):
        shutil.rmtree(mock_dir)
    os.makedirs(mock_dir)
    
    sites = ['SiteA', 'SiteB', 'SiteC']
    aucs = [0.9, 0.6, 0.4] # High, Mid, Low
    
    # Create distinct masks
    # Mask A: All 1s
    # Mask B: All 0.5s
    # Mask C: All 0s
    masks = [torch.ones(116, 116), torch.ones(116, 116)*0.5, torch.zeros(116, 116)]
    
    for site, auc, mask in zip(sites, aucs, masks):
        site_dir = os.path.join(mock_dir, site, 'masks')
        os.makedirs(site_dir)
        
        # Save mock mask file
        data = {
            'mask': mask,
            'metrics': {'auc': auc, 'acc': 0.8} # ACC dummy
        }
        torch.save(data, os.path.join(site_dir, 'fold_0_mask.pt'))
        print(f"Created mock {site}: AUC={auc}")

    # 2. Load Masks
    print("\n--- Loading Masks ---")
    loaded_data = load_teacher_masks(sites, checkpoint_dir=mock_dir)
    assert len(loaded_data) == 3
    
    # 3. Test Weighted Consensus
    print("\n--- Testing Weighted Consensus ---")
    consensus = compute_consensus_mask(loaded_data, strategy='weighted')
    
    # Expected: (0.9-0.5)=0.4, (0.6-0.5)=0.1, (0.4-0.5)=0.0 (clamped)
    # Weights sum = 0.5
    # Norm weights: A=0.8, B=0.2, C=0.0
    # Expected Value = 0.8*1.0 + 0.2*0.5 + 0.0*0.0 = 0.9 + 0.1 = 0.9?
    # Wait, 0.8*1 = 0.8. 0.2*0.5 = 0.1. Sum = 0.9.
    
    mean_val = consensus.mean().item()
    print(f"Consensus Mean Value: {mean_val:.4f} (Expected approx 0.9)")
    
    assert abs(mean_val - 0.9) < 0.01
    print("PASS: Weighted Consensus Logic")
    
    # 4. Test Top-K
    print("\n--- Testing Top-K (K=1) ---")
    consensus_k1 = compute_consensus_mask(loaded_data, strategy='mean', top_k=1)
    # Should be just SiteA (1.0)
    print(f"Top-1 Mean: {consensus_k1.mean().item()}")
    assert abs(consensus_k1.mean().item() - 1.0) < 0.001
    print("PASS: Top-K Logic")
    
    # Cleanup
    shutil.rmtree(mock_dir)
    print("\nAll Tests Passed!")

if __name__ == "__main__":
    test_distillation_logic()
