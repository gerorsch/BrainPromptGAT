
import torch
import os
import distill_utils
import shutil

def test_distillation():
    print("Testing Distillation Strategies...")
    
    # Mock data: 5 teachers
    # Teacher 1: High AUC, Pattern A
    # Teacher 2: High AUC, Pattern A
    # Teacher 3: Med AUC, Pattern A
    # Teacher 4: Low AUC, Random/Noise
    # Teacher 5: Med AUC, Outlier Pattern B
    
    masks = []
    # Pattern A: Ones on diagonal (just for check)
    p_a = torch.eye(10)
    p_b = torch.ones(10, 10) # Full ones
    p_noise = torch.rand(10, 10)
    
    data = [
        {'site': 'T1', 'mask': p_a, 'auc': 0.85},
        {'site': 'T2', 'mask': p_a, 'auc': 0.82},
        {'site': 'T3', 'mask': p_a, 'auc': 0.65},
        {'site': 'T4', 'mask': p_noise, 'auc': 0.51}, # Weak
        {'site': 'T5', 'mask': p_b, 'auc': 0.60}  # Outlier
    ]
    
    # 1. Weighted (Should favor Pattern A)
    print("\n--- Weighted ---")
    c_weighted = distill_utils.compute_consensus_mask(data, strategy='weighted')
    # Check diagonal element (should be high)
    print(f"Weighted Diag: {c_weighted[0,0]:.4f}")
    assert c_weighted[0,0] > 0.5
    
    # 2. Median (Should reject Outlier P_b and Noise)
    print("\n--- Median ---")
    c_median = distill_utils.compute_consensus_mask(data, strategy='median')
    print(f"Median Diag: {c_median[0,0]:.4f}")
    print(f"Median Off-Diag: {c_median[0,1]:.4f}")
    # Median of [1, 1, 1, rand, 1] is 1. 
    # Median of [0, 0, 0, rand, 1] is 0.
    assert c_median[0,0] == 1.0
    assert c_median[0,1] < 0.5 # Should rely on majority zeros
    
    # 3. Trimmed Mean
    print("\n--- Trimmed Mean ---")
    c_trimmed = distill_utils.compute_consensus_mask(data, strategy='trimmed_mean')
    print(f"Trimmed Diag: {c_trimmed[0,0]:.4f}")
    
    # Check log file
    if os.path.exists('teacher_weights.json'):
        print("\n[Success] teacher_weights.json created.")
        with open('teacher_weights.json', 'r') as f:
            print(f.read())
        os.remove('teacher_weights.json')
    else:
        print("\n[Fail] teacher_weights.json not created.")

if __name__ == "__main__":
    test_distillation()
