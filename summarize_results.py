
import os
import json
import pandas as pd
import glob
import numpy as np

def summarize_results(base_dir='./gnn_baseline_model'):
    """
    Walks through the base_dir to find *_metrics.json files and aggregates them.
    """
    print(f"Scanning for metrics.json files in {base_dir}...")
    
    # Recursive search
    json_files = glob.glob(f"{base_dir}/**/*_metrics.json", recursive=True)
    
    if not json_files:
        print("No metrics.json files found.")
        return

    data = []
    
    for f in json_files:
        try:
            with open(f, 'r') as jf:
                d = json.load(jf)
                # Flatten config if needed, or just keep key metrics
                row = {
                    'site': d.get('site'),
                    'fold': d.get('fold'),
                    'val_acc': d.get('val_acc'),
                    'val_auc': d.get('val_auc'),
                    'val_loss': d.get('val_loss'),
                    'epoch': d.get('epoch'),
                    'file': f
                }
                
                # Add config items of interest
                if 'config' in d:
                    cfg = d['config']
                    row['model'] = cfg.get('model')
                    row['mode'] = cfg.get('mode')
                    row['ablation'] = cfg.get('ablation_mask')
                    row['distill'] = cfg.get('distill_strategy', 'N/A')
                    row['k_shot'] = cfg.get('k_shot', 0)
                    row['seed'] = cfg.get('seed')
                    
                data.append(row)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    df = pd.DataFrame(data)
    
    # Save raw
    df.to_csv("results_raw.csv", index=False)
    print(f"Saved raw results to results_raw.csv ({len(df)} rows)")
    
    # Group and Aggregate
    # Group by: Site, Ablation, TopK, Distill, K-shot
    # We want mean/std across Folds (and Seeds?)
    
    group_cols = ['site', 'mode', 'ablation', 'distill', 'k_shot']
    # Filter only cols that exist
    group_cols = [c for c in group_cols if c in df.columns]
    
    if not df.empty:
        summary = df.groupby(group_cols).agg({
            'val_acc': ['mean', 'std', 'count'],
            'val_auc': ['mean', 'std']
        }).reset_index()
        
        # Flatten columns
        summary.columns = ['_'.join(col).strip() if col[1] else col[0] for col in summary.columns.values]
        
        summary.to_csv("results_summary.csv", index=False)
        print("Saved summary to results_summary.csv")
        print("\n=== Summary Pivot ===")
        print(summary)

if __name__ == "__main__":
    summarize_results()
