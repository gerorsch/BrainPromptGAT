"""
Configuration and argument parsing for BrainPromptGAT.

This module defines all command-line arguments and hyperparameters for the
BrainPromptGAT framework, including model architecture, training settings,
and loss function parameters.
"""

import argparse


# Global Site List for consistent indexing
SITE_LIST = sorted(["Caltech", "CMU", "KKI", "Leuven", "MaxMun", "NYU", "Olin", "Pitt", "SBL", "SDSU", "Stanford", "Trinity", "UCLA", "UM", "USM", "Yale"])

def get_site_index(site_name):
    try:
        return SITE_LIST.index(site_name)
    except ValueError:
        print(f"[Warning] Site {site_name} not found in SITE_LIST. Using 0.")
        return 0

def get_args():
    """
    Parse command-line arguments for BrainPromptGAT.
    
    Returns:
        argparse.Namespace: Parsed arguments object
    """
    parser = argparse.ArgumentParser(description="BrainPromptGAT - GAT-based Domain Adaptation")
    parser.add_argument("--gpu", type=str, default=0, help='GPU device number')
    parser.add_argument("--seed", type=int, default=123, help='Random seed for reproducibility')

    # Training configuration
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Physical batch size (reduced from 8 to prevent OOM)")
    parser.add_argument("--accumulation_steps", type=int, default=8, 
                        help="Gradient accumulation steps (effective batch_size = batch_size * accumulation_steps). Increased to maintain effective batch size.")
    parser.add_argument("--kFold", type=int, default=5, help="Number of folds for cross-validation")
    parser.add_argument("--epoch_cf", type=int, default=200, help="Maximum number of training epochs")
    
    # Model saving
    parser.add_argument("--best_epoch", type=int, default=25, 
                        help="Epoch at which to save model (if save_model=1 and save_best_model=False)")
    parser.add_argument("--save_model", type=int, default=0, 
                        help="0: don't save, 1: save model at best_epoch or best validation (if save_best_model=True)")
    parser.add_argument("--save_best_model", action='store_true',
                        help="Save best model based on validation loss (overrides best_epoch behavior)")
    parser.add_argument("--use_optuna", type=int, default=0, 
                        help="1 to use Optuna for hyperparameter optimization, 0 for single run")

    # Model selection
    parser.add_argument('--model', type=str, 
                        choices=['gnn_target_model', 'gnn_source_model1', 'gnn_source_model2', 
                                'gnn_source_model12', 'gnn_baseline_model'], 
                        default='gnn_baseline_model',
                        help="Choose the model to use")
    
    # Dataset selection
    parser.add_argument('--site', type=str, 
                        choices=['NYU', 'UCLA', 'UM', 'USM', 'KKI', 'Leuven', 'MaxMun', 'Pitt', 
                                'Trinity', 'Yale', 'Caltech', 'CMU', 'Olin', 'SBL', 'SDSU', 'Stanford'], 
                        default='NYU',
                        help="Choose the target site for evaluation")
    
    # Ablation study
    parser.add_argument("--ablation_mode", type=str, 
                        choices=['full', 'no_prompt', 'random_prompt', 'static_prompt'],
                        default='full',
                        help="(Deprecated) Legacy prompt ablation flag. Kept only for backward compatibility and has no effect in the current GAT baseline (textual prompts were removed).")
    parser.add_argument("--ablation_mask", type=str,
                        choices=['with_mask', 'no_mask', 'pre_softmax_mask'],
                        default='with_mask',
                        help="Global adjacency mask ablation: 'with_mask' (post-softmax), 'pre_softmax_mask' (pre-softmax gating), 'no_mask' (none)")
    parser.add_argument("--ablation_pooling", type=str,
                        choices=['attention', 'mean', 'max'],
                        default='attention',
                        help="Pooling strategy ablation: 'attention' (global attention), 'mean' (mean pooling), 'max' (max pooling)")
    
    # Number of source domains for prompt fusion (only for target_model)
    parser.add_argument('--num_sources', type=int, choices=[1, 3, 6, 10, 12, 15], default=1,
                        help="Number of source domains to use for prompt fusion")
    
    # Source domain for source prompt training
    parser.add_argument('--site_source', type=str, 
                        choices=['NYU', 'UCLA', 'UM', 'USM', 'KKI', 'Leuven', 'MaxMun', 'Pitt', 
                                'Trinity', 'Yale', 'Caltech', 'CMU', 'Olin', 'SBL', 'SDSU', 'Stanford'], 
                        default='CMU',
                        help="Source site for prompt training")
    
    # Basic hyperparameters
    parser.add_argument("--lr", type=float, default=0.0065, 
                        help="Learning rate (increased from original for better learning)")
    parser.add_argument("--decay", type=float, default=0.007, 
                        help="Weight decay (L2 regularization)")
    parser.add_argument("--dropout", type=float, default=0.36, help="Dropout rate")
    parser.add_argument('--temperature', type=int, default=8, 
                        help="Temperature parameter for prompt fusion (target model)")
    
    # Target domain learning rates (for future target model implementation)
    parser.add_argument("--prompt_lr", type=float, default=0.0000851, 
                        help="Learning rate for prompt parameters")
    parser.add_argument("--model_lr", type=float, default=0.0001, 
                        help="Learning rate for model parameters")
    
    # GAT-specific    # GAT Arguments
    parser.add_argument("--gat_heads", type=int, default=1,
                        help="Number of attention heads (reduced from 4 to prevent OOM)")
    parser.add_argument("--gat_hidden_dim", type=int, default=64,
                        help="Hidden dimension for GAT layers")
    parser.add_argument("--gat_num_layers", type=int, default=2,
                        help="Number of GAT layers")
    parser.add_argument("--temporal_strategy", type=str, default='mean', choices=['mean', 'separate'],
                        help="Strategy for handling temporal dimension")
    parser.add_argument("--edge_threshold", type=float, default=0.0,
                        help="Threshold for graph sparsification (0.0=dense, >0.0=sparse). Keep 0.0 to avoid isolated nodes with GCN.")


    
    # GAT Architecture Options
    parser.add_argument("--use_layernorm_gat", action='store_true',
                        help="Enable LayerNorm between GAT layers")
    parser.add_argument("--use_residual", action='store_true',
                        help="Enable residual connections between GAT layers")
                        
    # FC layer improvements
    parser.add_argument("--fc_hidden_dim", type=int, default=32,
                        help="Hidden dimension for FC classification layers (reduced from 64 to prevent OOM)")
    parser.add_argument("--fc_num_layers", type=int, default=1, choices=[1, 2, 3],
                        help="Number of FC layers in classification head")
    parser.add_argument("--fc_activation", type=str, default='relu', choices=['relu', 'elu', 'gelu'],
                        help="Activation function for FC layers")
    parser.add_argument("--fc_use_batchnorm", action='store_true',
                        help="Enable BatchNorm in FC layers")

    # Regularization
    parser.add_argument("--l1_weight", type=float, default=1e-5,
                        help="L1 regularization weight for the global mask")

    # Training settings
    parser.add_argument("--warmup_epochs", type=int, default=10,
                        help="Number of warmup epochs")
    parser.add_argument("--scheduler_step_size", type=int, default=10,
                        help="Step size for scheduler")
    parser.add_argument("--scheduler_gamma", type=float, default=0.5,
                        help="Gamma for scheduler")
    parser.add_argument("--early_stopping_patience", type=int, default=30,
                        help="Patience for early stopping")
    parser.add_argument("--clear_cache_epochs", type=int, default=5,
                        help="Clear CUDA cache every N epochs")
    
    # Loss Function
    parser.add_argument("--loss_type", type=str, default='bce', choices=['focal', 'bce'],
                        help="Loss function to use: 'focal' (default) or 'bce' (CrossEntropy)")
    parser.add_argument("--focal_gamma", type=float, default=1.0,
                        help="Gamma parameter for Focal Loss (0.0=CE, >0.0=Focal, higher=focus on hard examples)")
    parser.add_argument("--lambda_tpk", type=float, default=0.1,
                        help="Weight for TopK Loss (interpretable regularization, encourages sparse attention)")
    parser.add_argument("--attention_entropy_weight", type=float, default=0.01,
                        help="Weight for attention entropy loss (forces sparse attention per node, lower=more focused)")
    parser.add_argument("--head_diversity_weight", type=float, default=0.01,
                        help="Weight for head diversity loss (forces different heads to learn distinct patterns, higher=more diverse)")
    parser.add_argument("--mask_consistency_weight", type=float, default=0.0,
                        help="Weight for mask consistency loss (forces similar masks for same-class subjects, currently placeholder)")
    
    # Mask initialization strategy
    parser.add_argument("--mask_init_strategy", type=str, 
                        choices=['uniform', 'correlation_mean', 'sparse', 'identity'],
                        default='uniform',
                        help="Mask initialization strategy: 'uniform' (uniform [0,1]), 'correlation_mean' (based on mean correlation), 'sparse' (top-k connections), 'identity' (self-loops)")

    # --- New BrainPrompt Features Arguments ---
    
    # Phase 1 & 2: Execution Mode and Distillation
    parser.add_argument("--mode", type=str, choices=['default', 'pretrain', 'adapt', 'compute_prototypes'], default='default',
                        help="Execution mode: 'default' (single run), 'pretrain' (save masks), 'adapt' (load masks/distill), 'compute_prototypes' (save domain stats)")
    parser.add_argument("--source_sites", type=str, default="",
                        help="Comma-separated list of source sites for adaptation (e.g., 'NYU,UM')")
    parser.add_argument("--distill_strategy", type=str, choices=['mean', 'weighted', 'median', 'trimmed_mean', 'sim_weighted'], default='mean',
                        help="Distillation strategy: 'mean', 'weighted', 'median', 'trimmed_mean', 'sim_weighted'")
    parser.add_argument("--distill_top_k", type=int, default=None,
                        help="Top-K teachers to use for consensus (0 or None to use all)")
    parser.add_argument("--distill_sim_metric", type=str, choices=['cosine', 'mahalanobis'], default='cosine',
                        help="Metric for domain similarity (used with sim_weighted)")
    parser.add_argument("--distill_sim_temp", type=float, default=1.0,
                        help="Temperature for Softmax over similarities")
    
    # Phase 3: Domain Embeddings & LoRA
    parser.add_argument("--use_lora", type=str, default='False', 
                        help="Enable LoRA for FC layers (pass 'True' to enable)")
    parser.add_argument("--use_domain_embed", type=str, default='False',
                        help="Enable learnable domain embeddings (pass 'True' to enable)")
    parser.add_argument("--domain_embed_dim", type=int, default=32,
                        help="Dimension of domain embeddings")
    parser.add_argument("--domain_condition_type", type=str, choices=['concat', 'film', 'bias', 'prompt'], default='concat',
                        help="How to condition the model on domain embedding: 'concat' (input), 'film' (feature modulation), 'bias' (attention bias), 'prompt' (prompt mixing)")
    
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling")
    parser.add_argument("--lora_dropout", type=float, default=0.0, help="LoRA dropout")
    
    # Phase 4: Sample Prompts
    parser.add_argument("--use_sample_prompt", type=str, default='False',
                        help="Enable Sample Prompts (Cross-Attention). Pass 'True' to enable.")
    parser.add_argument("--num_prompts", type=int, default=5, help="Number of learnable sample prompts")
    parser.add_argument("--prompt_dim", type=int, default=None, help="Dimension of prompts (default: match model input)")
    
    parser.add_argument("--folds", type=int, default=5, help="number of folds to run (default: 5)")
    
    # Phase 3: Few-shot Learning
    parser.add_argument("--k_shot", type=int, default=0, help="Number of samples per class for few-shot learning (0 = use full dataset)")
    
    # Logging and debugging
    parser.add_argument("--verbose", action='store_true',
                        help="Enable verbose logging with detailed metrics (mask stats, attention entropy, head diversity)")
    parser.add_argument("--save_visualizations", action='store_true',
                        help="Save visualization plots (mask heatmaps, attention weights) during training")
    parser.add_argument("--viz_save_dir", type=str, default="./visualizations",
                        help="Directory to save visualization plots")

    # Helper to fix bool args if passed as strings
    args = parser.parse_args()
    
    # Post-processing boolean strings
    if isinstance(args.use_sample_prompt, str):
        args.use_sample_prompt = args.use_sample_prompt.lower() in ('true', '1', 'yes')
    
    if isinstance(args.use_lora, str):
        args.use_lora = args.use_lora.lower() in ('true', '1', 'yes')
    
    return args
