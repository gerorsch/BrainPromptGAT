
import json
import subprocess
import os
import time

def run_experiments(manifest_path="experiments_manifest.json"):
    if not os.path.exists(manifest_path):
        print(f"Manifest file {manifest_path} not found.")
        return

    with open(manifest_path, 'r') as f:
        experiments = json.load(f)

    print(f"Loaded {len(experiments)} experiments from manifest.")
    
    # Create logs directory
    os.makedirs("experiment_logs", exist_ok=True)

    for i, exp in enumerate(experiments):
        exp_id = exp['id']
        cmd = exp['command']
        
        print(f"\n[{i+1}/{len(experiments)}] Running: {exp_id}")
        print(f"Command: {cmd}")
        
        # Check if already done? 
        # (Naive check: log file exists? Or result file?)
        # For now, just run.
        
        log_file = f"experiment_logs/{exp_id}.log"
        
        start_time = time.time()
        
        try:
            # Run command and pipe output to log file
            # Run command and pipe output to log file AND terminal using tee
            # We use shell pipe logic: cmd 2>&1 | tee log_file
            full_cmd = f"set -o pipefail; {cmd} 2>&1 | tee {log_file}"
            
            # Note: set -o pipefail is important so that if cmd fails, the whole pipeline fails
            # But python's shell=True uses /bin/sh by default which might not support set -o pipefail on some systems (like Dash)
            # Let's use a simpler python-side approach to avoid shell compatibility issues?
            # Actually, simply reading stdout and printing it is safer and cross-platform (ish).
            
            process = subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1 # Line buffered
            )
            
            with open(log_file, "w") as f_log:
                for line in process.stdout:
                    print(line, end='') # Print to terminal
                    f_log.write(line)   # Write to file
            
            process.wait()
                
            duration = time.time() - start_time
            
            if process.returncode == 0:
                print(f"✅ Success in {duration:.1f}s")
            else:
                print(f"❌ Failed with code {process.returncode}. See {log_file}")
                
        except Exception as e:
            print(f"❌ Exception: {e}")

if __name__ == "__main__":
    run_experiments()
