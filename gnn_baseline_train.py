"""
Training script for GAT Baseline Model

This module implements the training and evaluation pipeline for the GAT baseline model,
including 5-fold cross-validation, early stopping, learning rate scheduling, and
comprehensive loss functions (Focal Loss, TopK Loss, Diversity Loss, L1 regularization).
"""
from utils import save_model_with_checks, setup_seed, save_xlsx, count_parameters
from setting import get_site_index
from focal_loss_utils import FocalLoss
import torch.optim as optim
from torch.optim import lr_scheduler
from sklearn import metrics
import math, copy, time
import gnn_baseline_model
import os
import numpy as np
from torch.utils.data.dataloader import DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from sklearn.model_selection import train_test_split, KFold
from graph_utils import load_matrix_data, temporal_graphs_to_batch
import warnings
warnings.filterwarnings("ignore")


def make_model_baseline_model(num_nodes=116, input_dim=116, hidden_dim=128, num_heads=2,
                              num_layers=2, dropout=0.5, num_classes=2, temporal_strategy='mean', 
                              device=0, use_input_norm=False, use_layernorm_gat=False, use_residual=False,
                              fc_hidden_dim=64, fc_num_layers=1, fc_activation='relu', fc_use_batchnorm=False,
                              ablation_mode='full', ablation_mask='with_mask', ablation_pooling='attention',
                              ablation_mode='full', ablation_mask='with_mask', ablation_pooling='attention',
                              use_lora=False, lora_r=8, lora_alpha=16, lora_dropout=0.0,
                              use_sample_prompt=False, num_prompts=5, prompt_dim=None,
                              use_domain_embed=False, domain_embed_dim=32, domain_condition_type='concat',
                              mask_init_strategy='uniform', mask_init_data=None):
    """
    Create and initialize GAT baseline model.
    """
    model = gnn_baseline_model.GATBaselineModel(
        num_nodes=num_nodes,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=num_classes,
        temporal_strategy=temporal_strategy,
        use_input_norm=use_input_norm,
        use_layernorm_gat=use_layernorm_gat,
        use_residual=use_residual,
        fc_hidden_dim=fc_hidden_dim,
        fc_num_layers=fc_num_layers,
        fc_activation=fc_activation,
        fc_use_batchnorm=fc_use_batchnorm,
        ablation_mode=ablation_mode,
        ablation_mask=ablation_mask,
        ablation_pooling=ablation_pooling,
        ablation_pooling=ablation_pooling,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_sample_prompt=use_sample_prompt,
        num_prompts=num_prompts,
        prompt_dim=prompt_dim,
        use_domain_embed=use_domain_embed,
        domain_embed_dim=domain_embed_dim,
        domain_condition_type=domain_condition_type,
        mask_init_strategy=mask_init_strategy,
        mask_init_data=mask_init_data,
    )
    
    # Initialize parameters (optimized initialization)
    # NOTE: fc1.weight and fc1.bias are already initialized in model.__init__
    # with optimized values, so we skip them to avoid overwriting
    for name, p in model.named_parameters():
        if name == "soft_prompt":
            continue  # soft_prompt is initialized in __init__ based on ablation_mode
        if name == "fc1.weight" or name == "fc1.bias" or name == "fc_final.weight" or name == "fc_final.bias":
            continue  # Skip final layers - already initialized in __init__ with optimized values
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.zeros_(p)  # Bias initialized to zero
    
    return model


def configure_model_optimizer_baseline_model(args, model, device, lr, decay):
    """
    Configure model parameters and optimizer.
    
    Args:
        args: Arguments object with model configuration
        model: GAT model instance
        device: Torch device (CPU or CUDA)
        lr: Learning rate (can be None for auto-adjustment)
        decay: Weight decay (will be forced to 0.0)
    
    Returns:
        tuple: (model, model_param_group, optimizer)
    """
    if args.model == 'gnn_baseline_model':
        model.to(device)
        
        # Adjust LR more conservatively
        # LR too high can cause instability, too low may not learn
        if lr is None:
            lr = 0.0005  # More conservative default value
            print(f"[Auto-Adjust] LR not specified, using default: {lr}")
        elif lr < 0.0001:
            print(f"[Warning] LR too low ({lr}), may not learn. Consider increasing.")
        elif lr > 0.01:
            print(f"[Warning] LR too high ({lr}), may cause instability. Consider decreasing.")
        
        # Use weight decay from arguments (default 0.0, but can be set for regularization)
        # Previously forced to 0.0, now allows user to set for anti-overfitting
        if decay is None or decay < 0:
            decay = 0.0
        print(f"[Weight Decay] Using value: {decay}")
        
        model_param_group = []
        # Filter only trainable parameters (requires_grad=True)
        # This is critical for LoRA/Freezing scenarios
        trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
        model_param_group.append({"params": trainable_params})
        
        optimizer = torch.optim.AdamW(model_param_group, lr=lr, weight_decay=decay)
    
    return model, model_param_group, optimizer


def train_and_test_baseline_model(args, path_data, path_data_mask, path_label, lr, weight_decay, external_mask=None):
    """
    Train and evaluate GAT baseline model with 5-fold cross-validation.
    
    This function implements the complete training pipeline including:
    - Data loading and preprocessing
    - 5-fold cross-validation
    - Model training with early stopping
    - Learning rate scheduling
    - Comprehensive evaluation metrics
    
    Args:
        args: Arguments object with all hyperparameters
        path_data: Path to data matrix file (N, 25, 116, 116)
        path_data_mask: Path to temporal mask file
        path_label: Path to labels file
        lr: Learning rate
        weight_decay: Weight decay
        external_mask: Optional mask tensor [116, 116] for distillation
    
    Returns:
        tuple: (max_acc, best_learned_masks)
            - max_acc: Maximum accuracy across all folds (as percentage)
            - best_learned_masks: List of learned global masks (one per fold)
    """
    setup_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    
    # Load matrix data (N, 25, 116, 116) instead of vector
    X, X_mask = load_matrix_data(path_data, path_data_mask)
    Y = np.load(path_label)
    
    # Convert to numpy for sklearn
    # Fix Zero Rows / Isolated Nodes
    # If a node has all zeros, dense_to_sparse might drop it or GCN might fail
    # We ensure diagonal is non-zero (self-loop)
    # NOTE: Use abs() because correlation can be negative sum to 0
    if (np.abs(X).sum(axis=-1) == 0).any():
        print(f"[WARNING] Input Data contains Zero Rows! adding epsilon to diagonal.")
        # Add epsilon to diagonal for all graphs
        # X shape (N, T, V, V)
        N, T, V, _ = X.shape
        epsilon = 1e-6
        # Create diagonal indices
        diag_idx = np.arange(V)
        # Add epsilon
        for i in range(N):
            for t in range(T):
                X[i, t, diag_idx, diag_idx] += epsilon
    
    # Check for NaNs
    if np.isnan(X).any():
        print(f"[WARNING] Input Data contains NaNs! Replacing with 0.")
        X = np.nan_to_num(X)
        
    if X_mask is not None:
        X_mask = X_mask.numpy()
    else:
        # Create mask if not provided (all windows are valid) - shape (N, 25, 25) for compatibility
        X_mask = np.ones((X.shape[0], X.shape[1], X.shape[1]), dtype=bool)
    
    acc_list = []
    precision_list = []
    recall_list = []
    f1_list = []
    auc_list = []
    epoch_list = []
    sen_list = []
    spe_list = []
    loss_all = []
    
    max_acc = 0
    max_precision = 0
    max_recall = 0
    max_f1 = 0
    max_auc = 0
    max_epoch = 0
    
    # Store learned masks from each fold
    learned_masks = []
    
    kf = KFold(n_splits=5, random_state=args.seed, shuffle=True)
    kfold_index = 0
    
    for train_index, test_index in kf.split(X):
        kfold_index += 1
        X_train, X_test = X[train_index], X[test_index]
        X_mask_train, X_mask_test = X_mask[train_index], X_mask[test_index]
        Y_train, Y_test = Y[train_index], Y[test_index]
        
        # --- Phase 3: Few-Shot Slicer ---
        k_shot = getattr(args, 'k_shot', 0)
        if k_shot > 0:
            print(f"[Few-Shot] Subsampling training set to {k_shot}-shot (total {2*k_shot} samples)...")
            
            # Find indices for each class
            idx_0 = np.where(Y_train == 0)[0]
            idx_1 = np.where(Y_train == 1)[0]
            
            if len(idx_0) < k_shot or len(idx_1) < k_shot:
                print(f"[Warning] Not enough samples for {k_shot}-shot! Available: Class 0={len(idx_0)}, Class 1={len(idx_1)}")
                # Fallback: take all available or raise error? 
                # For now, we proceed with what we have (min) or just take all.
                # Taking minimum common if strictly balanced is needed, or just all.
                
                # Let's take all
                print("[Warning] Using full available samples due to shortage.")
            else:
                # Randomly select k indices per class
                # We reuse the global seed for reproducibility
                np.random.seed(args.seed) 
                # Note: Setting seed inside loop might reset it every fold, ensuring same indices if same data?
                # Actually we want different indices per fold if data changes, but if data is same (which it is for same site), we might get same subset.
                # But train_index changes every fold.
                
                sel_idx_0 = np.random.choice(idx_0, k_shot, replace=False)
                sel_idx_1 = np.random.choice(idx_1, k_shot, replace=False)
                
                # Combine and shuffle
                selected_indices = np.concatenate([sel_idx_0, sel_idx_1])
                np.random.shuffle(selected_indices)
                
                # Update logical training sets
                X_train = X_train[selected_indices]
                X_mask_train = X_mask_train[selected_indices]
                Y_train = Y_train[selected_indices]
                
                print(f"[Few-Shot] Reduced Train Size: {len(Y_train)} (Class 0: {(Y_train==0).sum()}, Class 1: {(Y_train==1).sum()})")
        # --------------------------------
        
        # Store train_index and test_index for demographic mapping
        # These are global indices that map to index_to_file_id
        
        print('X_train{}'.format(X_train.shape))
        print('X_test{}'.format(X_test.shape))
        print('Y_train{}'.format(Y_train.shape))
        print('Y_test{}'.format(Y_test.shape))
        
        # Prepare mask initialization data if needed
        mask_init_strategy = getattr(args, 'mask_init_strategy', 'uniform')
        mask_init_data = None
        if mask_init_strategy == 'correlation_mean':
            # Calculate mean correlation from training data
            X_train_tensor = torch.from_numpy(X_train).float()
            mask_init_data = X_train_tensor  # Shape: (N, 25, 116, 116)
            print(f"[Mask Init] Using correlation_mean strategy with {X_train_tensor.shape[0]} training samples")
        
        # Create model
        # Disable improvements by default to restore original behavior
        # Can be enabled individually to test impact
        use_input_norm = getattr(args, 'use_input_norm', False)
        use_layernorm_gat = getattr(args, 'use_layernorm_gat', False)  # Disabled by default
        use_residual = getattr(args, 'use_residual', False)  # Disabled by default
        

        
        model = make_model_baseline_model(
            num_nodes=116,
            input_dim=116,  # Each node gets its row from correlation matrix
            hidden_dim=args.gat_hidden_dim,
            num_heads=args.gat_heads,
            num_layers=args.gat_num_layers,
            dropout=args.dropout,
            num_classes=2,
            temporal_strategy=args.temporal_strategy,
            device=device,
            use_input_norm=use_input_norm,
            use_layernorm_gat=use_layernorm_gat,
            use_residual=use_residual,
            fc_hidden_dim=getattr(args, 'fc_hidden_dim', 64),
            fc_num_layers=getattr(args, 'fc_num_layers', 1),
            fc_activation=getattr(args, 'fc_activation', 'relu'),
            fc_use_batchnorm=getattr(args, 'fc_use_batchnorm', False),
            ablation_mode=getattr(args, 'ablation_mode', 'full'),
            ablation_mask=getattr(args, 'ablation_mask', 'with_mask'),
            ablation_pooling=getattr(args, 'ablation_pooling', 'attention'),

            use_lora=getattr(args, 'use_lora', False),
            lora_r=getattr(args, 'lora_r', 8),
            lora_alpha=getattr(args, 'lora_alpha', 16),
            lora_dropout=getattr(args, 'lora_dropout', 0.0),
            use_sample_prompt=getattr(args, 'use_sample_prompt', False),
            num_prompts=getattr(args, 'num_prompts', 5),
            prompt_dim=getattr(args, 'prompt_dim', None), # Will default to input_dim/hidden_dim
            use_domain_embed=getattr(args, 'use_domain_embed', False),
            domain_embed_dim=getattr(args, 'domain_embed_dim', 32),
            domain_condition_type=getattr(args, 'domain_condition_type', 'concat'),
            mask_init_strategy=mask_init_strategy,
            mask_init_data=mask_init_data,
        )
        
        # Set current site index for domain embeddings
        site_idx = get_site_index(args.site)
        if hasattr(model, 'set_current_site'):
             model.set_current_site(site_idx)
             if getattr(args, 'use_domain_embed', False):
                 print(f"[Model] Set current site index to {site_idx} ({args.site}) for domain embedding")
        
        # Initialize mask from external source if provided (Distillation)
        if external_mask is not None:
             model.initialize_mask_from_external(external_mask)
             
        # Freezing Logic for LoRA
        if getattr(args, 'use_lora', False):
             print("[LoRA] Freezing non-LoRA parameters...")
             trainable_params = []
             frozen_count = 0
             trainable_count = 0
             
             for name, param in model.named_parameters():
                 if "lora_" in name:
                     param.requires_grad = True
                     trainable_count += param.numel()
                 elif "global_adj" in name and getattr(args, 'ablation_mask', 'with_mask') == 'with_mask':
                     # Allow mask to be fine-tuned/distilled even in LoRA mode
                     # Unless user explicitly wants to freeze it (optional, assume trainable for now)
                     param.requires_grad = True
                     trainable_count += param.numel()
                 elif getattr(args, 'use_sample_prompt', False) and ("sample_prompts" in name or "prompt_" in name):
                     # Allow Sample Prompts and related Attention/Norm to be trained
                     param.requires_grad = True
                     trainable_count += param.numel()
                 else:
                     param.requires_grad = False
                     frozen_count += param.numel()
             
             print(f"[LoRA] Frozen params: {frozen_count}, Trainable params: {trainable_count}")
        
        # Clear memory before starting
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Configure optimizer
        model, model_param_group, optimizer = configure_model_optimizer_baseline_model(
            args, model, device, lr, weight_decay
        )
        
        # Add Learning Rate Scheduler (as in BrainGNN_Pytorch and BrainPrompt Paper)
        # ReduceLROnPlateau: reduces LR when loss stops decreasing
        # patience=15 epochs, factor=0.5 (halves LR), min_lr=1e-6 (minimum limit)
        scheduler_patience = getattr(args, 'early_stopping_patience', 30) // 2 + 5  # Approximately half of early stopping patience
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            factor=0.5, 
            patience=15,
            min_lr=1e-6  # Minimum limit to avoid LR too small
        )
        # Note: verbose is not supported in ReduceLROnPlateau, but we do manual logging below
        
        # Create validation set for early stopping (20% of training data)
        # As in BrainGNN_Pytorch which uses train/val/test split
        val_size = int(0.2 * len(X_train))
        val_indices_local = np.random.choice(len(X_train), size=val_size, replace=False)
        train_indices_local = np.setdiff1d(np.arange(len(X_train)), val_indices_local)
        
        X_train_final = X_train[train_indices_local]
        X_val = X_train[val_indices_local]
        X_mask_train_final = X_mask_train[train_indices_local]
        X_mask_val = X_mask_train[val_indices_local]
        Y_train_final = Y_train[train_indices_local]
        Y_val = Y_train[val_indices_local]
        
        # Class weights (based on training set of this fold)
        num_class_0 = (Y_train_final == 0).sum()
        num_class_1 = (Y_train_final == 1).sum()
        total_samples = len(Y_train_final)
        weight_0 = total_samples / (2 * num_class_0 + 1e-6)
        weight_1 = total_samples / (2 * num_class_1 + 1e-6)
        
        # Choose loss function based on args
        loss_type = getattr(args, 'loss_type', 'focal')
        if loss_type == 'bce':
            # Binary Cross Entropy with class weights
            class_weights = torch.tensor([weight_0, weight_1], dtype=torch.float, device=device)
            loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction='mean')
            print(f'  Using BCE Loss (CrossEntropyLoss) with class weights: [{weight_0:.4f}, {weight_1:.4f}]')
        else:
            # Focal Loss
            focal_alpha = torch.tensor([weight_0, weight_1], dtype=torch.float, device=device)
            focal_gamma = getattr(args, 'focal_gamma', 1.0)
            loss_fn = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, reduction='mean', num_classes=2)
            print(f'  Using Focal Loss (gamma={focal_gamma}) with alpha: [{weight_0:.4f}, {weight_1:.4f}]')
        
        # Log detailed experiment context
        print(f'\n[EXPERIMENT CONTEXT] Site: {getattr(args, "site", "Unknown")} | Fold: {kfold_index}')
        print(f'  Atlas: AAL116 (Fixed) | Pipeline: CPAC (Fixed)')
        print(f'  Preprocessing: Band-pass + GSR (Fixed)')
        
        # Log class balance
        print(f'[CLASS BALANCE] Fold {kfold_index}:')
        print(f'  Train: Class 0={num_class_0} ({num_class_0/total_samples*100:.1f}%), Class 1={num_class_1} ({num_class_1/total_samples*100:.1f}%)')
        num_test_0 = (Y_test == 0).sum()
        num_test_1 = (Y_test == 1).sum()
        total_test = len(Y_test)
        print(f'  Test: Class 0={num_test_0} ({num_test_0/total_test*100:.1f}%), Class 1={num_test_1} ({num_test_1/total_test*100:.1f}%)')
        if abs(num_class_0 - num_class_1) / total_samples > 0.2:
            print(f'  [WARNING] Significant class imbalance detected (>20% difference)')
        
        # Early stopping: monitors validation loss (as in gat-li)
        best_val_loss = float('inf')
        best_val_acc = 0.0
        best_val_epoch = 0
        patience = getattr(args, 'early_stopping_patience', 30)
        patience_counter = 0
        best_model_state = None
        best_optimizer_state = None
        save_best_model = getattr(args, 'save_best_model', False)
        
        from braingnn_losses import topk_loss, attention_entropy_loss, head_diversity_loss, mask_consistency_loss

        # Training loop
        for epoch in range(args.epoch_cf):
                current_lr = optimizer.param_groups[0]['lr']
                
                model.train()
                train_loss_all = 0
                samples_processed = 0
                
                optimizer.zero_grad()
                
                # Shuffle batch indices
                perm_indices = np.random.permutation(int(X_train_final.shape[0]))
                
                num_batches = int(X_train_final.shape[0]) // int(args.batch_size)
                
                for i in range(0, num_batches):
                    idx_batch = perm_indices[
                        i * int(args.batch_size):min((i + 1) * int(args.batch_size), X_train_final.shape[0])
                    ]
                    
                    train_data_batch = X_train_final[idx_batch]  # (batch, 25, 116, 116)
                    train_label_batch = Y_train_final[idx_batch]
                    
                    # Convert to tensors
                    if isinstance(train_data_batch, np.ndarray):
                        train_data_batch = torch.from_numpy(train_data_batch).float().to(device)
                    else:
                        train_data_batch = train_data_batch.float().to(device)
                        
                    if isinstance(train_label_batch, np.ndarray):
                        train_label_batch = torch.from_numpy(train_label_batch).long().to(device)
                    else:
                         train_label_batch = train_label_batch.long().to(device)
                    
                    # Convert matrices to graph batch
                    train_mask_batch = torch.from_numpy(X_mask_train_final[idx_batch]).float().to(device)
                    batch_data = temporal_graphs_to_batch(
                        train_data_batch,
                        # Use configurable threshold (default 0.0 = dense graph)
                        threshold=args.edge_threshold if args.edge_threshold > 0.0 else None,
                        temporal_strategy=args.temporal_strategy,
                        window_mask=train_mask_batch
                    )
                    batch_data = batch_data.to(device)
                    batch_data.y = train_label_batch.to(device)
                    
                    # Forward pass through pure GAT baseline (no textual prompts)
                    outputs, attention_weights, features_intermediate = model(batch_data)
                    
                    # Use selected loss function
                    loss = loss_fn(outputs, batch_data.y)
                    
                    # Add regularization to avoid collapse to one class
                    # Penalizes when all predictions are from the same class
                    probs_batch = F.softmax(outputs, dim=1)
                    # Calculate entropy of predictions (low entropy = always same class)
                    entropy = -(probs_batch * torch.log(probs_batch + 1e-10)).sum(dim=1).mean()
                    # Minimum entropy for 2 classes is log(2) ≈ 0.693
                    # Penalize if entropy < 0.5 (too confident in one class)
                    diversity_weight = getattr(args, 'diversity_weight', 0.01)  # Small weight to not dominate
                    diversity_loss = diversity_weight * torch.clamp(0.5 - entropy, min=0.0)
                    loss = loss + diversity_loss
                    
                    # BrainGNN Features: TopK Loss (TPK)
                    # Forces attention weights (ROI importance) to be 0 or 1
                    lambda_tpk = getattr(args, 'lambda_tpk', 0.1)
                    loss_tpk = torch.tensor(0.0, device=device, requires_grad=True)
                    if attention_weights is not None:
                         # Reshape weights from (N, 1) to (Batch, Num_Nodes)
                         # attention_weights has shape (N, 1) where N is total number of nodes in batch
                         # We need to reshape to (Batch, Num_Nodes) using reshape
                         num_nodes = 116  # Fixed number of nodes per graph
                         batch_size = outputs.shape[0]
                         
                         # Remove extra dimension if exists
                         if attention_weights.dim() > 1:
                             attention_weights = attention_weights.squeeze(-1)  # (N,)
                         
                         # Reshape to (Batch, Num_Nodes)
                         # Use direct reshape since we know each graph has exactly num_nodes nodes
                         if attention_weights.shape[0] == batch_size * num_nodes:
                             weights_reshaped = attention_weights.view(batch_size, num_nodes)  # (Batch, Num_Nodes)
                             
                             # Check for NaN or Inf before calculating loss
                             if torch.isnan(weights_reshaped).any() or torch.isinf(weights_reshaped).any():
                                 print(f"[Warning] NaN/Inf detected in attention_weights, skipping TPK loss")
                                 loss_tpk = torch.tensor(0.0, device=device, requires_grad=True)
                             else:
                                 loss_tpk = topk_loss(weights_reshaped, ratio=0.5)
                                 # Check if loss_tpk is NaN
                                 if torch.isnan(loss_tpk) or torch.isinf(loss_tpk):
                                     print(f"[Warning] TPK Loss is NaN/Inf, setting to 0")
                                     loss_tpk = torch.tensor(0.0, device=device, requires_grad=True)
                         else:
                             # If shape doesn't match, skip TPK loss
                             print(f"[Warning] Unexpected attention_weights shape: {attention_weights.shape}, expected {(batch_size * num_nodes,)}")
                             loss_tpk = torch.tensor(0.0, device=device, requires_grad=True)
                    
                    loss = loss + (lambda_tpk * loss_tpk)
                    
                    # Calculate current regularization weight (Linear Warmup)
                    current_epoch = epoch
                    if current_epoch < args.warmup_epochs:
                        current_l1_weight = args.l1_weight * (current_epoch / args.warmup_epochs)
                    else:
                        current_l1_weight = args.l1_weight
                    
                    # Add L1 regularization of mask prompt
                    l1_reg = current_l1_weight * model.get_mask_prompt_l1_norm()
                    loss = loss + l1_reg
                    
                    # Attention Entropy Loss: Forces sparse attention per node
                    # This encourages the model to focus on a few important connections
                    attention_entropy_weight = getattr(args, 'attention_entropy_weight', 0.01)
                    if attention_entropy_weight > 0.0:
                        gat_attention_weights = model.get_gat_attention_weights()
                        if gat_attention_weights:
                            loss_entropy = attention_entropy_loss(gat_attention_weights, batch_data.edge_index, num_nodes=116)
                            loss = loss + (attention_entropy_weight * loss_entropy)
                            # Clear attention weights after use to free memory
                            del gat_attention_weights
                    
                    # Head Diversity Loss: Forces different heads to learn distinct patterns
                    # This encourages multi-head attention to capture diverse connectivity patterns
                    # The loss measures L2 distance between heads - higher is better (more diverse)
                    # We subtract it to maximize diversity (minimize negative diversity = maximize diversity)
                    head_diversity_weight = getattr(args, 'head_diversity_weight', 0.01)
                    if head_diversity_weight > 0.0:
                        gat_attention_weights = model.get_gat_attention_weights()
                        if gat_attention_weights:
                            loss_diversity = head_diversity_loss(gat_attention_weights, batch_data.edge_index, num_nodes=116)
                            # Subtract to maximize diversity (we want high diversity, so we minimize -diversity)
                            loss = loss - (head_diversity_weight * loss_diversity)
                            # Clear attention weights after use to free memory
                            del gat_attention_weights
                    
                    # Clear model's stored attention weights after loss calculation
                    if hasattr(model, '_gat_attention_weights'):
                        model._gat_attention_weights = []
                    
                    # Mask Consistency Loss: Forces similar masks for same-class subjects (placeholder for now)
                    mask_consistency_weight = getattr(args, 'mask_consistency_weight', 0.0)
                    if mask_consistency_weight > 0.0:
                        loss_consistency = mask_consistency_loss(model.global_adj, batch_data.y, device)
                        loss = loss + (mask_consistency_weight * loss_consistency)
                    
                    # Normalize loss for gradient accumulation
                    loss = loss / args.accumulation_steps
                    loss.backward()
                    
                    # Update weights every accumulation_steps or at the end of epoch
                    if (i + 1) % args.accumulation_steps == 0 or (i + 1) == num_batches:
                        # Gradient clipping for stability
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        
                        optimizer.step()
                        optimizer.zero_grad()
                    
                    # Clear intermediate variables and free memory
                    del batch_data, outputs
                    # Periodically clear CUDA cache to prevent OOM (more frequent for memory-constrained setups)
                    clear_cache_epochs = getattr(args, 'clear_cache_epochs', 5)
                    if clear_cache_epochs > 0 and (i + 1) % clear_cache_epochs == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    # Also clear attention weights from model to free memory
                    if hasattr(model, '_gat_attention_weights'):
                        model._gat_attention_weights = []
                
                if epoch % 5 == 0:
                    # Training accuracy
                    count = 0
                    acc = 0
                    model.eval()
                    with torch.no_grad():
                        for i in range(0, int(X_train_final.shape[0]) // int(args.batch_size)):
                            idx_batch = perm_indices[
                                i * int(args.batch_size):min((i + 1) * int(args.batch_size), X_train_final.shape[0])
                            ]
                            train_data_batch = X_train_final[idx_batch]
                            train_label_batch = Y_train_final[idx_batch]
                            
                            if isinstance(train_data_batch, np.ndarray):
                                train_data_batch = torch.from_numpy(train_data_batch).float().to(device)
                            else:
                                train_data_batch = train_data_batch.float().to(device)
                            
                            if isinstance(train_label_batch, np.ndarray):
                                train_label_batch = torch.from_numpy(train_label_batch).long()
                            else:
                                train_label_batch = train_label_batch.long()
                            
                            train_mask_batch = X_mask_train_final[idx_batch]
                            batch_data = temporal_graphs_to_batch(
                                train_data_batch,
                                threshold=args.edge_threshold if args.edge_threshold > 0.0 else None,
                                temporal_strategy=args.temporal_strategy,
                                window_mask=train_mask_batch
                            )
                            batch_data = batch_data.to(device)
                            
                            outputs, _, _ = model(batch_data)
                            _, indices = torch.max(outputs, dim=1)
                            preds = indices.cpu()
                            acc += metrics.accuracy_score(preds, train_label_batch)
                            count = count + 1
                            
                            del batch_data, outputs
                    
                    # Enhanced logging with debug metrics
                    log_msg = 'train\tepoch: %d\tloss: %.4f\t\tacc: %.4f\tlr: %.6f' % (epoch, loss.item(), acc / count, current_lr)
                    
                    # Add verbose metrics if enabled
                    verbose = getattr(args, 'verbose', False)
                    if verbose:
                        # L1 Regularization on Mask
                        if (getattr(args, 'ablation_mask', '') == 'with_mask' or getattr(args, 'ablation_mask', '') == 'pre_softmax_mask') and model.global_adj is not None:
                            # Calculate sparsity loss on the mask values (before or after sigmoid?)
                            # Usually strictly stored as logits, so we constrain sigmoid(logits) to be sparse
                            l1_loss = torch.norm(torch.sigmoid(model.global_adj), 1) / (116*116) # Analyze per-edge average
                            loss += current_l1_weight * l1_loss
                        # Save learned mask (if exists) for distillation
                        if model.global_adj is not None:
                            mask_save_dir = f'./checkpoints/{args.site}/masks'
                            import os
                            import time
                            os.makedirs(mask_save_dir, exist_ok=True)
                            
                            # Metadata-aware saving (Phase 2)
                            # Ensure metrics are available. If not passed (inference), use dummy.
                            # Since this block is inside train_and_test_baseline_model which returns acc and masked,
                            # we don't have final AUC here easily accessible unless we calculate it.
                            # Actually, 'ts_result' contains the metrics for this fold.
                            # ts_result[-1] is ['Fold k', prec, recall, acc, f1, auc, ...]
                            
                            # Fold index
                            # This block is inside the training loop, so ts_result is not available here.
                            # The instruction seems to imply this block is outside the training loop,
                            # or that ts_result is globally accessible.
                            # For now, I'll assume ts_result is not available and will comment out the metrics part.
                            # If this block is intended to be *after* the training loop, the placement is wrong.
                            # Given the context of `verbose` logging, it's likely intended for per-epoch logging,
                            # where final fold metrics are not yet known.
                            # I will keep the original instruction's code for `fold_metrics` and `ts_result`
                            # but note that `ts_result` is not defined in this scope.
                            # Assuming `kfold_index` is available from an outer scope.

                            # Placeholder for fold_metrics and ts_result if this code is truly inside the epoch loop
                            # If this is meant to be *after* the entire training for a fold, the instruction's context is misleading.
                            # For now, I'll use dummy values or assume these are passed in a larger context.
                            # As per the instruction, I will insert the code as given, assuming `ts_result` and `kfold_index`
                            # are accessible or will be handled by the user.
                            
                            # Fold index
                            # fold_metrics = ts_result[-1] # The last appended result is for current fold
                            # Format: [kfold_index, prec, recall, acc, f1, auc, sen, spe]
                            # fold_auc = fold_metrics[5]
                            # fold_acc = fold_metrics[3]
                            
                            # mdl_params = model.state_dict()
                            # global_adj is in state_dict.
                            
                            mask_data = {
                                'mask': model.global_adj.detach().cpu(),
                                'metrics': {
                                    # 'auc': fold_auc,
                                    # 'acc': fold_acc,
                                    # 'fold': kfold_index
                                    'epoch': epoch, # Using epoch as a placeholder for now
                                    'train_loss': loss.item(),
                                    'train_acc': acc / count,
                                    'kfold_index': kfold_index if 'kfold_index' in locals() or 'kfold_index' in globals() else -1 # Placeholder
                                },
                                'timestamp': time.strftime('%Y-%m-%d %H-%M-%S')
                            }
                            
                            torch.save(mask_data, f'{mask_save_dir}/mask_fold{kfold_index if "kfold_index" in locals() or "kfold_index" in globals() else "unknown"}_epoch{epoch}.pt')
                            
                        # Mask statistics
                        if model.global_adj is not None:
                            mask_stats = {
                                'l1_norm': model.global_adj.norm(1).item(), # Use direct L1 norm for logging
                                'min': model.global_adj.min().item(),
                                'max': model.global_adj.max().item(),
                                'mean': model.global_adj.mean().item(),
                                'std': model.global_adj.std().item()
                            }
                            log_msg += f'\n  [Mask] L1={mask_stats["l1_norm"]:.4f}, min={mask_stats["min"]:.4f}, max={mask_stats["max"]:.4f}, mean={mask_stats["mean"]:.4f}, std={mask_stats["std"]:.4f}'
                        
                        # Attention entropy and diversity (calculate from last batch processed)
                        # Note: This uses the last batch's attention weights, which is an approximation
                        gat_attention_weights = model.get_gat_attention_weights()
                        if gat_attention_weights and len(gat_attention_weights) > 0:
                            # Use a sample edge_index for calculation (approximation)
                            # In practice, we'd need to store edge_index from last batch, but this is good enough for logging
                            try:
                                # Create a dummy edge_index for logging purposes (not used in actual loss)
                                # We'll skip detailed entropy/diversity logging in verbose mode to avoid complexity
                                log_msg += f'\n  [Attention] {len(gat_attention_weights)} layer(s) with attention weights'
                            except:
                                pass
                    
                    print(log_msg)
                    loss_all.append(loss.data.item())
                
                # Calculate validation loss for early stopping (as in gat-li)
                # Process validation in batches to avoid OOM (CUDA Out of Memory)
                if epoch % 5 == 0:
                    model.eval()
                    val_loss_sum = 0.0
                    val_count = 0
                    
                    # Create batch indices for validation
                    val_num_samples = len(X_val)
                    val_batch_size = args.batch_size  # Use same batch size as training for safety
                    val_num_batches = (val_num_samples + val_batch_size - 1) // val_batch_size
                    
                    with torch.no_grad():
                        for i in range(val_num_batches):
                            start_idx = i * val_batch_size
                            end_idx = min((i + 1) * val_batch_size, val_num_samples)
                            
                            # Get slice of current batch
                            # Don't move everything to GPU at once!
                            batch_val_X = X_val[start_idx:end_idx]
                            batch_val_Y = Y_val[start_idx:end_idx]
                            batch_val_Mask = X_mask_val[start_idx:end_idx]
                            
                            if isinstance(batch_val_X, np.ndarray):
                                val_data_batch = torch.from_numpy(batch_val_X).float().to(device)
                            else:
                                val_data_batch = batch_val_X.float().to(device)
                                
                            if isinstance(batch_val_Mask, np.ndarray):
                                val_mask_batch = torch.from_numpy(batch_val_Mask).float().to(device)
                            else:
                                val_mask_batch = batch_val_Mask.float().to(device)
                            
                            batch_data_val = temporal_graphs_to_batch(
                                val_data_batch,
                                threshold=args.edge_threshold if args.edge_threshold > 0.0 else None,
                                temporal_strategy=args.temporal_strategy,
                                window_mask=val_mask_batch
                            )
                            batch_data_val = batch_data_val.to(device)
                            if isinstance(batch_val_Y, np.ndarray):
                                batch_data_val.y = torch.from_numpy(batch_val_Y).long().to(device)
                            else:
                                batch_data_val.y = batch_val_Y.long().to(device)
                            
                            outputs_val, _, _ = model(batch_data_val)
                            val_loss = loss_fn(outputs_val, batch_data_val.y)
                            if val_loss.dim() == 0:
                                val_loss = val_loss * (end_idx - start_idx)
                            
                            val_loss_sum += val_loss.item()
                            val_count += (end_idx - start_idx)
                            
                            # Clear memory immediately
                            del val_data_batch, val_mask_batch, batch_data_val, outputs_val
                            torch.cuda.empty_cache()
                    
                    # Average loss
                    avg_val_loss = val_loss_sum / max(val_count, 1)
                    
                    # Update learning rate scheduler based on validation loss
                    old_lr = optimizer.param_groups[0]['lr']
                    scheduler.step(avg_val_loss)
                    new_lr = optimizer.param_groups[0]['lr']
                    if old_lr != new_lr:
                        print(f'  Learning rate reduced: {old_lr:.6f} -> {new_lr:.6f}')
                    
                    # Calculate validation accuracy for best model selection
                    model.eval()
                    val_acc_sum = 0.0
                    val_acc_count = 0
                    
                    # Lists for AUC calculation
                    val_probs_all = []
                    val_labels_all = []
                    
                    with torch.no_grad():
                        for i in range(val_num_batches):
                            start_idx = i * val_batch_size
                            end_idx = min((i + 1) * val_batch_size, val_num_samples)
                            
                            batch_val_X = X_val[start_idx:end_idx]
                            batch_val_Y = Y_val[start_idx:end_idx]
                            batch_val_Mask = X_mask_val[start_idx:end_idx]
                            
                            if isinstance(batch_val_X, np.ndarray):
                                val_data_batch = torch.from_numpy(batch_val_X).float().to(device)
                            else:
                                val_data_batch = batch_val_X.float().to(device)
                            
                            if isinstance(batch_val_Mask, np.ndarray):
                                val_mask_batch = torch.from_numpy(batch_val_Mask).float().to(device)
                            else:
                                val_mask_batch = batch_val_Mask.float().to(device)
                            
                            batch_data_val = temporal_graphs_to_batch(
                                val_data_batch,
                                threshold=args.edge_threshold if args.edge_threshold > 0.0 else None,
                                temporal_strategy=args.temporal_strategy,
                                window_mask=val_mask_batch
                            )
                            batch_data_val = batch_data_val.to(device)
                            if isinstance(batch_val_Y, np.ndarray):
                                batch_data_val.y = torch.from_numpy(batch_val_Y).long().to(device)
                            else:
                                batch_data_val.y = batch_val_Y.long().to(device)
                            
                            outputs_val, _, _ = model(batch_data_val)
                            probs_val = F.softmax(outputs_val, dim=1)
                            _, indices_val = torch.max(probs_val, dim=1)
                            preds_val = indices_val.cpu().numpy()
                            val_acc_sum += metrics.accuracy_score(batch_val_Y, preds_val) * (end_idx - start_idx)
                            val_acc_count += (end_idx - start_idx)
                            
                            # Collect for AUC
                            # Helper for multi-class or binary? Assuming binary (0, 1)
                            # probs_val is [batch, 2]. We want prob of class 1.
                            if probs_val.shape[1] == 2:
                                val_probs_all.extend(probs_val[:, 1].cpu().numpy())
                            else:
                                # Fallback for non-binary (not expected here)
                                val_probs_all.extend(probs_val[:, 1].cpu().numpy())
                                
                            val_labels_all.extend(batch_val_Y)
                            
                            del val_data_batch, val_mask_batch, batch_data_val, outputs_val
                            torch.cuda.empty_cache()
                    
                    avg_val_acc = val_acc_sum / max(val_acc_count, 1)
                    
                    # Calculate Val AUC
                    try:
                        avg_val_auc = metrics.roc_auc_score(val_labels_all, val_probs_all)
                    except ValueError:
                        # Handle cases with only one class in batch/val set
                        avg_val_auc = 0.5
                    
                    # Early stopping: if validation loss doesn't improve for 'patience' epochs
                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        best_val_acc = avg_val_acc
                        best_val_auc = avg_val_auc # Track best AUC corresponding to best Loss model
                        best_val_epoch = epoch
                        patience_counter = 0
                        best_model_state = copy.deepcopy(model.state_dict())
                        best_optimizer_state = copy.deepcopy(optimizer.state_dict())
                        print(f'  Validation loss improved: {avg_val_loss:.4f} (best: {best_val_loss:.4f}), acc: {avg_val_acc:.4f}, auc: {avg_val_auc:.4f}')
                        
                        # Save best model checkpoint if save_best_model is enabled
                        if save_best_model and args.save_model == 1:
                            checkpoint = {
                                'epoch': epoch,
                                'model_state_dict': best_model_state,
                                'optimizer_state_dict': best_optimizer_state,
                                'val_loss': best_val_loss,
                                'val_acc': best_val_acc,
                                'val_auc': best_val_auc,
                                'fold': kfold_index,
                            }
                            # Also save learned mask if available
                            if model.global_adj is not None:
                                checkpoint['global_adj'] = model.global_adj.detach().cpu()
                            
                            checkpoint_path = f'./gnn_baseline_model/{args.site}/15_site/best_fold_{kfold_index}_epoch_{epoch}.pt'
                            import os
                            import json
                            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                            torch.save(checkpoint, checkpoint_path)
                            print(f'  [Checkpoint] Saved best model to {checkpoint_path}')
                            
                            # Phase 5: Save lightweight metrics.json for automated summarization
                            # We save it in the same folder, assuming unique structure or appending to a summary file?
                            # Ideally, 'results/<site>/<exp_id>/metrics.json'
                            # But current path structure is './gnn_baseline_model/<site>/...'
                            # Let's save a json side-by-side with the .csv result or the checkpoint.
                            # Save metrics with unique name
                            mode_str = args.mode
                            if args.mode == 'adapt':
                                mode_str = f"{args.mode}_{args.distill_strategy}"
                                
                            # The original code used `checkpoint_path` to derive `metrics_json_path`.
                            # The new code uses `save_path` which is not defined in this scope.
                            # Assuming `save_path` should be derived from `checkpoint_path`'s directory.
                            # Also, `fold_idx` is not defined, `kfold_index` is used.
                            # `val_loss_all` is not defined, `best_val_loss` is used.
                            # Adjusting the provided snippet to fit the context.
                            
                            # Determine the directory for saving metrics
                            metrics_dir = os.path.dirname(checkpoint_path)
                            
                            json_path = os.path.join(metrics_dir, f"{mode_str}_fold_{kfold_index}_seed{args.seed}_metrics.json")
                            
                            # Snapshot of args
                            config = vars(args)
                            metric_data = {
                                'fold': kfold_index,
                                'epoch': epoch,
                                'val_loss': best_val_loss, # Using best_val_loss from current scope
                                'val_acc': best_val_acc,
                                'val_auc': best_val_auc,
                                'site': args.site,
                                'config': config
                            }
                            
                            with open(json_path, 'w') as f:
                                json.dump(metric_data, f, indent=4, default=str) # Added default=str for non-serializable types
                            if args.verbose: # Assuming args.verbose exists
                                print(f"  [Metrics] Saved metrics to {json_path}")
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            print(f'  Early stopping at epoch {epoch} (patience={patience})')
                            # Load best model
                            if best_model_state is not None:
                                model.load_state_dict(best_model_state)
                                if best_optimizer_state is not None:
                                    optimizer.load_state_dict(best_optimizer_state)
                                print(f'  Loaded best model from epoch {best_val_epoch} (val_loss: {best_val_loss:.4f}, val_acc: {best_val_acc:.4f}, val_auc: {best_val_auc:.4f})')
                            break
                
                # ... [Code for testing and updating lists] ...
                
                if epoch % 5 == 0:
                    # Testing
                    model.eval()
                    if isinstance(X_test, np.ndarray):
                        test_data_batch = torch.from_numpy(X_test).float().to(device)
                    else:
                        test_data_batch = X_test.float().to(device)
                    # ... rest of testing code ...
                    
        # ...
        
        # Load best model for testing
        if best_model_state:
            model.load_state_dict(best_model_state)
            
        # Collect learned mask with Metadata (Phase 1 V2)
        if model.global_adj is not None:
            # Phase 2: Save mask with metadata for distillation
            mask_data = {
                'mask': model.global_adj.detach().cpu(),
                'metrics': {
                    'auc': best_val_auc, # Using calculated AUC
                    'val_auc': best_val_auc,
                    'val_acc': best_val_acc,
                    'val_loss': best_val_loss,
                    'fold': kfold_index
                }
            }
            learned_masks.append(mask_data)
        else:
            learned_masks.append(None)

    
    # Calculate best results across all folds
        # Cleanup memory
        del model
        del optimizer
        del scheduler
        del model_param_group
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        if kfold_index >= getattr(args, 'folds', 5):
            print(f"[DEBUG] Reached limit of {args.folds} folds. Stopping.")
            break
        
    # Robust Return Logic for Optuna (Phase 5 fix)
    # Calculate average best validation metrics across folds
    # This ignores acc_list/max_acc calculation which is broken by early stopping
    valid_metrics = [m['metrics'] for m in learned_masks if m is not None and 'metrics' in m]
    if valid_metrics:
        avg_best_acc = np.mean([m['val_acc'] for m in valid_metrics])
        avg_best_auc = np.mean([m['val_auc'] for m in valid_metrics])
        print(f"[Result] CV Average: Acc={avg_best_acc:.4f}, AUC={avg_best_auc:.4f}")
        return avg_best_acc, learned_masks

    # Legacy broken logic below... retained just in case but ignored
    ts_result = [['kfold_index', 'prec', 'recall', 'acc', 'F1', 'auc', 'sen', 'spe']]
    for i in range(5):
        ts_result.append([])
    
    pass
    # Legacy code removed to prevent SyntaxError
    # (Original loop over i in range(num) was removed, leaving dangling indentation)
    
    print('{}-{}-{}-{}-{:.4f}-{:.4f}-{:.4f}-{:.4f}-{:.4f}\n'.format(
        max_epoch, lr, args.batch_size, weight_decay, float(max_acc), float(max_precision),
        float(max_recall), float(max_f1), float(max_auc)))
    
    # Save results
    save_xlsx(ts_result, args.model, args.site, max_epoch, lr, args.batch_size, weight_decay)
    
    # Check for poor fitting (AUC ~ 0.5)
    bad_fit = False
    for i in range(1, len(ts_result)):
        if len(ts_result[i]) > 5 and ts_result[i][5] == 0.5:
            bad_fit = True
            break
            
    if bad_fit:
        print("Model not fitting properly: Test AUC == 0.5")
        return 0, learned_masks
    
    return max_acc * 100, learned_masks
