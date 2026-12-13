
#!/bin/bash

#SBATCH --job-name=praxis_train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/SEAS/groups/seas_online/ryoung/praxis/logs/%x_%j.out
#SBATCH --error=/SEAS/groups/seas_online/ryoung/praxis/logs/%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT
#SBATCH --mail-user=ryoung0108@yahoo.com

set -euo pipefail

# Project configuration

PROJECT=/SEAS/groups/seas_online/ryoung/praxis

MODEL="${1:?Specify model n, s, m or l}"

case "$MODEL" in
    n|s|m|l) ;;
    *) echo "Invalid model: $MODEL"; exit 1 ;;
esac

RUN_ID="Production_YOLOv8${MODEL}_${SLURM_JOB_ID}"

OUTPUT="$PROJECT/runs/$RUN_ID"

echo "GWU PRAXIS PRODUCTION TRAINING"
echo "========================================"

echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"
echo "Model: yolov8${MODEL}"
echo "Start time: $(date)"
echo "Output: $OUTPUT"

# Configure Python environment.

module load python3/3.13.3

source "$PROJECT/environment/venv/bin/activate"

export YOLO_CONFIG_DIR="$PROJECT/environment/ultralytics_config"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

cd "$PROJECT/GWU_Praxis"

echo
echo "SOFTWARE CONFIGURATION"
echo "========================================"

git rev-parse HEAD
python --version

# Verify GPU allocation and CUDA execution.

echo
echo "GPU COMPATIBILITY"
echo "========================================"

nvidia-smi

python -u tests/verify_gpu.py

# Verify pretrained checkpoint.

test -s "$PROJECT/pretrained/yolov8${MODEL}.pt"

# Monitor GPU utilization and memory.

GPU_LOG="$PROJECT/logs/gpu_${MODEL}_${SLURM_JOB_ID}.csv"

nvidia-smi \
    --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw \
    --format=csv \
    -l 10 > "$GPU_LOG" &

MONITOR_PID=$!

trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

# Execute training from the pretrained directory
# so the pipeline finds the existing model weights.

cd "$PROJECT/pretrained"

python -u "$PROJECT/GWU_Praxis/training/train_pipeline.py" \
    --model "$MODEL" \
    --config "$PROJECT/GWU_Praxis/configs/training.yaml" \
    --generic-root "$PROJECT/datasets/generic_digits" \
    --field-root "$PROJECT/datasets/field_crops" \
    --board-root "$PROJECT/datasets/full_board" \
    --output "$OUTPUT" \
    --device 0 \
    --workers 4 \
    --train

echo
echo "PRODUCTION TRAINING COMPLETE"
echo "========================================"

echo "Model: yolov8${MODEL}"
echo "Completion time: $(date)"
echo "Results: $OUTPUT"

echo "PASS: Production training completed."

