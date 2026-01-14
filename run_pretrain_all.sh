#!/bin/bash

# Script to pretrain Global Adjacency Masks on all 16 ABIDE sites
# Each site will learn its own mask, which is saved to ./checkpoints/SITE/masks

# List of all sites
SITES=("Caltech" "CMU" "KKI" "Leuven" "MaxMun" "NYU" "Olin" "Pitt" "SBL" "SDSU" "Stanford" "Trinity" "UCLA" "UM" "USM" "Yale")

# Parameters
EPOCHS=50
BATCH_SIZE=4
L1_WEIGHT=0.01
GPU=0

echo "========================================================"
echo "Starting Pretraining on all 16 sites..."
echo "Mode: pretrain | Mask: pre_softmax_mask | Epochs: $EPOCHS"
echo "========================================================"

for SITE in "${SITES[@]}"; do
    echo ""
    echo "--------------------------------------------------------"
    echo ">>> Pretraining on Site: $SITE"
    echo "--------------------------------------------------------"
    
    python3 main.py \
        --model gnn_baseline_model \
        --site "$SITE" \
        --mode pretrain \
        --ablation_mask pre_softmax_mask \
        --l1_weight $L1_WEIGHT \
        --epoch_cf $EPOCHS \
        --batch_size $BATCH_SIZE \
        --gpu $GPU \
        --folds 5  # Standard 5-fold CV to get masks for all folds
        
    if [ $? -eq 0 ]; then
        echo ">>> Successfully finished $SITE"
    else
        echo "!!! Failed on $SITE"
        # Option: exit on error or continue? 
        # exit 1 
    fi
done

echo ""
echo "========================================================"
echo "All pretraining tasks completed."
echo "You can now run 'adapt' mode using these checkpoints."
echo "========================================================"
