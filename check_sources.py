import numpy as np
import os
import sys
from scipy.spatial.distance import cosine
from scipy.special import softmax

# Add parent dir to path to import local modules if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Define Sites
sites = ['KKI', 'Leuven', 'MaxMun', 'Pitt', 'Trinity', 'Yale', 
         'UM', 'UCLA', 'USM', 'NYU',
         'Caltech', 'CMU', 'Olin', 'SBL', 'SDSU', 'Stanford']

# Path to the generated correlation matrices
# Note: data_process.py saves as [Site]_15_site_X_matrix.npy in data/correlation/[Site]/
base_data_dir = "./data/correlation"

def load_site_data(site_name):
    """Load the site data. Returns the feature matrix X."""
    # Try different potential paths
    path1 = os.path.join(base_data_dir, site_name, f"{site_name}_15_site_X_matrix.npy")
    path2 = os.path.join(base_data_dir, f"{site_name}_X.npy") # Fallback for similarity1_16 style
    
    if os.path.exists(path1):
        return np.load(path1)
    elif os.path.exists(path2):
        return np.load(path2)
    else:
        # Check if we can find it in parent dir structure
        path3 = os.path.join("../BrainPrompt/data/correlation", site_name, f"{site_name}_15_site_X_matrix.npy")
        if os.path.exists(path3):
            return np.load(path3)
        
    raise FileNotFoundError(f"Could not find data for {site_name}")

def calculate_site_average(X, num_samples=110):
    """Calculate the average feature vector/matrix for a site."""
    # X shape is usually (N, 25, 116, 116) or (N, 25, 6670)
    # The original similarity code takes mean of first num_samples
    
    # Ensure we use at most available samples
    n = min(len(X), num_samples)
    X_subset = X[:n]
    
    # Mean across samples -> (25, 116, 116)
    X_avg = np.mean(X_subset, axis=0)
    
    # Mean across time/views -> (116, 116) or (6670)
    # Original code does mean axis=0 then mean axis=0 again? 
    # Let's look at similarity1_16.py: 
    # KKI_X_avg = np.mean(KKI_X[:num_samples], axis=0) -> if KKI_X is (N, D), this gets (D,)
    
    # Our data is 4D (N, 25, 116, 116).
    # Mean axis 0 -> (25, 116, 116)
    # Mean axis 0 again (temporal/view) -> (116, 116)
    
    X_avg_final = np.mean(X_avg, axis=0)
    
    # Flatten if it's a matrix
    if len(X_avg_final.shape) > 1:
        X_avg_final = X_avg_final.flatten()
        
    return X_avg_final

def calculate_all_sources(site_avg_dict, target_site, all_sites):
    """Return all other sites as sources, except the target site."""
    candidates = []
    
    # We still calculate similarity just for info/logging
    target_vec = site_avg_dict[target_site]
    
    for site in all_sites:
        if site != target_site:
            source_vec = site_avg_dict[site]
            sim = 1 - cosine(target_vec, source_vec)
            candidates.append((sim, site))
    
    # Sort by similarity desc (optional, but good for consistent ordering)
    candidates.sort(key=lambda x: x[0], reverse=True)
    
    return candidates

def main():
    print("="*80)
    print("DETERMINING SIMILARITY-BASED SOURCE SITES (Sources -> Target)")
    print("="*80)
    
    # 1. Load and Average Data
    print("\n[Step 1] Loading and calculating site averages...")
    site_avg = {}
    
    for site in sites:
        try:
            X = load_site_data(site)
            avg = calculate_site_average(X)
            site_avg[site] = avg
            # print(f"  Loaded {site}: shape {X.shape} -> mean shape {avg.shape}")
        except Exception as e:
            print(f"  Error loading {site}: {e}")
            return
            
    print("✓ All site averages calculated.\n")
    
    # 2. Calculate Similarities
    print(f"{'TARGET':<10} | {'ALL SOURCES (Sorted by Similarity)':<60} | {'SIMILARITY SCORES'}")
    print("-" * 120)
    
    batch_commands = []
    
    for target in sites:
        # Use all other sites
        sources_list = calculate_all_sources(site_avg, target, sites)
        
        source_names = [s[1] for s in sources_list]
        scores = [f"{s[0]:.3f}" for s in sources_list]
        
        # Truncate for display if too long
        display_sources = ",".join(source_names)
        if len(display_sources) > 55:
            display_sources = display_sources[:52] + "..."
            
        print(f"{target:<10} | {display_sources:<60} | {scores[0]} ... {scores[-1]}")
        
        # Generate command for this row
        sources_str = ",".join(source_names)
        # Use 'uv run' to ensure dependencies are found, or specific venv python
        cmd = f"../.venv/bin/python run_pipeline.py --target {target} --sources {sources_str} --epochs 100 --gpu 0"
        batch_commands.append(cmd)
        
    # 3. Save commands to script
    print("\n" + "="*80)
    print("Generating batch execution script 'run_all_experiments.sh'...")
    
    with open("run_all_experiments.sh", "w") as f:
        f.write("#!/bin/bash\n\n")
        f.write("# Full 16-Site Leave-One-Site-Out Experiment Batch\n")
        f.write("# Generated automatically by check_sources.py\n\n")
        
        for cmd in batch_commands:
            f.write(f"echo 'Running Target: {cmd.split('--target ')[1].split(' ')[0]}'\n")
            f.write(cmd + "\n\n")
            
    print("✓ Script saved! You can run: bash run_all_experiments.sh")
    print("="*80)

if __name__ == "__main__":
    main()
