
import json
import subprocess
import argparse
import os
import time

def run_experiments(filter_str=None, limit=None, dry_run=False):
    with open("experiments_manifest.json", "r") as f:
        experiments = json.load(f)
    
    # Filter
    if filter_str:
        experiments = [e for e in experiments if filter_str in e['id'] or filter_str in e['command']]
    
    if limit:
        experiments = experiments[:limit]
        
    print(f"Found {len(experiments)} experiments to run.")
    
    failed = []
    
    for i, exp in enumerate(experiments):
        print(f"\n[{i+1}/{len(experiments)}] Running {exp['id']}...")
        print(f"Command: {exp['command']}")
        
        if dry_run:
            continue
            
        start_time = time.time()
        try:
            # We use shell=True to handle the complex command string properly
            # Be careful with security if input is untrusted, but this is local.
            result = subprocess.run(exp['command'], shell=True, check=True, text=True) # capture_output=False to show in terminal
            duration = time.time() - start_time
            print(f"-> Completed in {duration:.2f}s")
        except subprocess.CalledProcessError as e:
            print(f"-> FAILED with exit code {e.returncode}")
            failed.append(exp['id'])
            
    if failed:
        print(f"\n{len(failed)} Experiments Failed: {failed}")
    else:
        print("\nAll experiments completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", type=str, help="Filter string for experiment IDs")
    parser.add_argument("--limit", type=int, help="Max number of experiments to run")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running")
    args = parser.parse_args()
    
    run_experiments(args.filter, args.limit, args.dry_run)
