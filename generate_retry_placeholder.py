
import json
import os
import argparse
from generate_manifest import generate_manifest as get_full_commands

def generate_retry():
    # 1. Get all expected commands
    # We need to reconstruct the list. 
    # To avoid code duplication, I'll import the logic or just copy-paste the structure if import is hard.
    # I'll modify generate_manifest.py to verify existence first.
    
    with open('experiments_manifest.json', 'r') as f:
        all_commands = json.load(f)
        
    retry_commands = []
    
    print(f"Checking {len(all_commands)} experiments...")
    
    for cmd in all_commands:
        site = cmd['site']
        seed = cmd['seed']
        
        # Construct expected path pattern
        # Directory: ./gnn_baseline_model/{site}/15_site/
        # File: best_fold_*_metrics.json
        # Wait, metrics are per-fold. If ANY fold is missing? Or if NO folds exist?
        # A successful run should produce 5 metrics files (one per fold).
        
        target_dir = f"./gnn_baseline_model/{site}/15_site"
        
        # Check if we have at least one metrics file for this configuration?
        # The metrics file name doesn't contain the seed or strategy info unfortunately!
        # This is a FLAW in my saving logic. I saved as `best_fold_{fold}_metrics.json`.
        # This overwrites previous runs! 
        
        # CRITICAL REALIZATION:
        # If I run Pretrain -> Save metrics
        # Then run Adapt -> Save metrics (same filename!)
        # I am overwriting my results!
        
        # I MUST fix the saving logic to include the experiment ID or at least the mode/strategy in the filename.
        pass

if __name__ == "__main__":
    generate_retry()
