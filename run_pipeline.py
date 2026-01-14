import os
import subprocess
import argparse
import sys

def run_command(command):
    """Run a shell command and handle errors."""
    print(f"\n[Pipeline] Executing: {command}")
    process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    # Streaming output
    while True:
        output = process.stdout.readline()
        if output == '' and process.poll() is not None:
            break
        if output:
            print(output.strip())
    
    rc = process.poll()
    if rc != 0:
        err = process.stderr.read()
        print(f"[Pipeline] Error occurred: {err}")
        return False
    return True

def main():
    parser = argparse.ArgumentParser(description="Multi-Site BrainPrompt Pipeline Orchestrator")
    parser.add_argument("--sources", type=str, default="auto", help="Source sites (comma-separated or 'auto' for LOSO)")
    parser.add_argument("--target", type=str, default="UM", help="Target site")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per stage (for testing/demo)")
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--folds', type=int, default=5, help='Number of folds')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch Size')
    args = parser.parse_args()
    
    all_sites = ['NYU', 'UCLA', 'UM', 'USM']
    
    if args.sources == "auto":
        # Strict LOSO: Sources are all sites except the target
        source_sites = [s for s in all_sites if s != args.target]
        print(f"[Pipeline] Auto-detected LOSO sources for target {args.target}: {source_sites}")
    else:
        source_sites = [s.strip() for s in args.sources.split(',')]
    target_site = args.target
    
    print("=" * 60)
    print(f"Starting Multi-Site Pipeline")
    print(f"Sources: {source_sites}")
    print(f"Target:  {target_site}")
    print("=" * 60)
    
    # 1. Pre-train Teachers (Source Sites)
    print("\n" + "-" * 40)
    print(f"PHASE 1: Pre-training Teachers (Source Sites)")
    print("-" * 40)
    
    for site in source_sites:
        print(f"\n[Phase 1] Pre-training on Source Site: {site}...")
        # Command: Pretrain mode, save mask, reduced epochs for demo
        cmd = (
            f"{sys.executable} main.py "
            f"--model gnn_baseline_model "
            f"--site {site} "
            f"--mode pretrain "
            f"--epoch_cf {args.epochs} --batch_size {args.batch_size} "
            f"--gpu {args.gpu} "
            f"--best_epoch {max(1, args.epochs // 2)} " # Save model halfway if needed
            f"--save_model 1 --folds {args.folds} " # Ensure we save expected artifacts
            f"--ablation_mask with_mask" # Ensure mask learning is enabled
        )
        if not run_command(cmd):
            print(f"[Phase 1] Failed to pretrain on {site}. Aborting.")
            sys.exit(1)
            
    # 2. Distill & Adapt (Target Site)
    print("\n" + "-" * 40)
    print(f"PHASE 2: Distillation & Adaptation (Target Site)")
    print("-" * 40)
    
    print(f"\n[Phase 2] Adapting to Target Site: {target_site} using sources {source_sites}...")
    source_str = ",".join(source_sites)
    
    # Command: Adapt mode (loads masks from sources), use LoRA + Sample Prompts
    cmd = (
        f"{sys.executable} main.py "
        f"--model gnn_baseline_model "
        f"--site {target_site} "
        f"--mode adapt "
        f"--source_sites {source_str} "
        f"--epoch_cf {args.epochs} --batch_size {args.batch_size} "
        f"--gpu {args.gpu} "
        f"--save_model 0 --folds {args.folds} "
        f"--ablation_mask with_mask "
        f"--use_lora True " # Enable LoRA for adaptation
        f"--lora_r 8 "
        f"--use_sample_prompt True " # Enable Phase 4 features
        f"--num_prompts 5 "
    )
    
    if not run_command(cmd):
        print(f"[Phase 2] Failed to adapt to {target_site}. Aborting.")
        sys.exit(1)
        
    print("\n" + "=" * 60)
    print("Pipeline Completed Successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
