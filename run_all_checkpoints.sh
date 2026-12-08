#!/bin/bash
# Run proxy_training_data.py for each 100-step window across 2000 steps
# Usage: bash run_all_checkpoints.sh <blimp_file> <c4_file>

BLIMP_FILE=$1
C4_FILE=$2

for start in $(seq 0 100 1900); do
    end=$((start + 100))
    echo "Running steps $start to $end..."
    python proxy_training_data.py --blimp_file $BLIMP_FILE --c4_file $C4_FILE --step_start $start --step_end $end
done
