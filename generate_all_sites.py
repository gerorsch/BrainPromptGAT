import os
import subprocess
import sys

# List of all 16 sites
sites = ['KKI', 'Leuven', 'MaxMun', 'Pitt', 'Trinity', 'Yale', 
         'UM', 'UCLA', 'USM', 'NYU',
         'Caltech', 'CMU', 'Olin', 'SBL', 'SDSU', 'Stanford']

base_dir = "../BrainPrompt"
script_path = os.path.join(base_dir, "data_process.py")

print("="*60)
print(f"Generating data for all {len(sites)} sites...")
print("="*60)

for site in sites:
    print(f"\nProcessing site: {site}...")
    cmd = [sys.executable, script_path, "--site", site]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"✓ Generated {site}")
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to generate {site}: {e}")
        # Continue to next site? Or exit?
        # Let's verify if file exists to decide
        expected_file = f"../BrainPrompt/data/correlation/{site}/{site}_15_site_X_matrix.npy"
        if os.path.exists(expected_file):
             print(f"  (File seems to exist anyway: {expected_file})")
        else:
             print(f"  (Critical failure for {site})")

print("\nAll done.")
