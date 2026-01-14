
import json
import itertools

def generate_manifest():
    sites = ["NYU", "UM", "USM", "UCLA"] # Main sites for LOSO (or all 16?)
    seeds = [0, 1, 2]
    
    # Ablations
    # 1. Baseline (No mask)
    # 2. Pre-softmax Mask (Pretrain) -> Adapt with Mean
    # 3. Pre-softmax Mask (Pretrain) -> Adapt with Weighted
    
    commands = []
    
    # Pretraining Commands (needed for adaption)
    # We pretrain on ALL sites just in case, or at least the sources.
    # Let's pivot: Pretrain on all 16 sites is best practice for later flexibility.
    all_sites = ["Caltech", "CMU", "KKI", "Leuven", "MaxMun", "NYU", "Olin", "Pitt", "SBL", "SDSU", "Stanford", "Trinity", "UCLA", "UM", "USM", "Yale"]
    
    # Pretrain Phase
    for site in all_sites:
        for seed in seeds:
            cmd = {
                "id": f"pretrain_{site}_seed{seed}",
                "type": "pretrain",
                "site": site,
                "seed": seed,
                "command": f"python main.py --model gnn_baseline_model --site {site} --mode pretrain --ablation_mask pre_softmax_mask --seed {seed} --gpu 0 --save_model 1 --save_best_model"
            }
            commands.append(cmd)
            
    # Adaptation Phase (LOSO - Leave One Site Out for the 4 main sites)
    # Target: NYU. Sources: All others? Or a subset?
    # Usually we pick a set of sources. Let's assume all other 15 sites are sources?
    # Or strict 3-source setup? Let's use All-to-One for robust eval.
    
    target_sites = ["NYU", "UM", "USM", "UCLA"]
    
    ablation_configs = [
        {"name": "mean_distill", "strategy": "mean", "top_k": 0, "sim_metric": "cosine", "temp": 1.0},
        {"name": "weighted_distill", "strategy": "weighted", "top_k": 0, "sim_metric": "cosine", "temp": 1.0},
        {"name": "median_distill", "strategy": "median", "top_k": 0, "sim_metric": "cosine", "temp": 1.0},
        {"name": "trimmed_mean_distill", "strategy": "trimmed_mean", "top_k": 0, "sim_metric": "cosine", "temp": 1.0},
        {"name": "sim_cosine_distill", "strategy": "sim_weighted", "top_k": 0, "sim_metric": "cosine", "temp": 1.0},
        {"name": "sim_mahalanobis_distill", "strategy": "sim_weighted", "top_k": 0, "sim_metric": "mahalanobis", "temp": 1.0},
        {"name": "sim_cosine_temp2_distill", "strategy": "sim_weighted", "top_k": 0, "sim_metric": "cosine", "temp": 2.0},
        {"name": "top3_sim_cosine", "strategy": "sim_weighted", "top_k": 3, "sim_metric": "cosine", "temp": 1.0},
        
        # Phase 3 & 4: Domain Embeddings
        {"name": "dom_concat", "strategy": "mean", "top_k": 0, "sim_metric": "cosine", "temp": 1.0, 
         "use_dom": True, "dom_type": "concat"},
        {"name": "dom_film", "strategy": "mean", "top_k": 0, "sim_metric": "cosine", "temp": 1.0, 
         "use_dom": True, "dom_type": "film"},
        {"name": "dom_prompt_mix", "strategy": "mean", "top_k": 0, "sim_metric": "cosine", "temp": 1.0, 
         "use_dom": True, "dom_type": "prompt", "use_prompt": True}
    ]

    # Compute Prototypes Step (Phase 1)
    # This uses initialized (random) GAT to project domains into latent space
    # Run once per site per seed (though seed dependent if random init)
    for site in all_sites:
        for seed in seeds:
            cmd = {
                "id": f"proto_{site}_seed{seed}",
                "type": "prototype",
                "site": site,
                "seed": seed,
                "command": f"python main.py --model gnn_baseline_model --site {site} --mode compute_prototypes --seed {seed} --gpu 0"
            }
            commands.append(cmd)
    
    for target in target_sites:
        # Sources = all_sites - target
        sources = [s for s in all_sites if s != target]
        source_str = ",".join(sources)
        
        for seed in seeds:
            for conf in ablation_configs:
                cmd_str = f"python main.py --model gnn_baseline_model --site {target} --mode adapt --source_sites {source_str} --distill_strategy {conf['strategy']} --distill_top_k {conf['top_k']} --distill_sim_metric {conf['sim_metric']} --distill_sim_temp {conf['temp']} --ablation_mask pre_softmax_mask --seed {seed} --gpu 0 --save_model 1 --save_best_model"
                
                if conf.get('use_dom'):
                    cmd_str += f" --use_domain_embed True --domain_condition_type {conf['dom_type']}"
                if conf.get('use_prompt'):
                    cmd_str += f" --use_sample_prompt True --num_prompts 5"
                
                cmd = {
                    "id": f"adapt_{target}_{conf['name']}_seed{seed}",
                    "type": "adapt",
                    "site": target,
                    "seed": seed,
                    "strategy": conf['name'],
                    "command": cmd_str
                }
                commands.append(cmd)
                
    # Baseline (Scratch)
    for target in target_sites:
        for seed in seeds:
            cmd = {
                "id": f"baseline_{target}_seed{seed}",
                "type": "baseline",
                "site": target,
                "seed": seed,
                "command": f"python main.py --model gnn_baseline_model --site {target} --mode default --ablation_mask no_mask --seed {seed} --gpu 0 --save_model 1 --save_best_model"
            }
            commands.append(cmd)

    with open("experiments_manifest.json", "w") as f:
        json.dump(commands, f, indent=4)
        
    print(f"Generated {len(commands)} experiment commands.")

if __name__ == "__main__":
    generate_manifest()
