
#!/bin/bash

#SBATCH --job-name=praxis_gpu_test
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/SEAS/groups/seas_online/ryoung/praxis/logs/gpu_test_%j.out
#SBATCH --error=/SEAS/groups/seas_online/ryoung/praxis/logs/gpu_test_%j.err

set -euo pipefail

PROJECT=/SEAS/groups/seas_online/ryoung/praxis

echo "GWU PRAXIS GPU COMPATIBILITY TEST"
echo "========================================"

echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"
echo "Start time: $(date)"

module load python3/3.13.3

source "$PROJECT/environment/venv/bin/activate"

cd "$PROJECT/GWU_Praxis"

echo
echo "PYTHON ENVIRONMENT"
echo "========================================"

which python
python --version

echo
echo "NVIDIA GPU INFORMATION"
echo "========================================"

nvidia-smi

echo
echo "PYTORCH GPU VERIFICATION"
echo "========================================"

python -u tests/verify_gpu.py

echo
echo "Completion time: $(date)"
echo "PASS: SLURM GPU compatibility job completed."

