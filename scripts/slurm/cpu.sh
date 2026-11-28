#!/bin/bash
# Run every line of a command list in sequence on one CPU node (synthetic data generation, data prep).
# Usage: sbatch --dependency=singleton scripts/slurm/cpu.sh <commands.txt>
#SBATCH -p compute
#SBATCH -N 1 -c 32
#SBATCH -t 4:00:00
#SBATCH -A lt200304
#SBATCH -J sss
#SBATCH -o /scratch/lt200304-dipmt/paweekorn/logs/cpu_%j.out

set -uo pipefail
ml Mamba/23.11.0-0
# sbatch --export=ALL carries the submitting shell's conda state; if unsloth_env was already active there,
# `conda activate` is a no-op while `ml` put the base python first on PATH. Reset, then activate.
while [ "${CONDA_SHLVL:-0}" -gt 0 ]; do conda deactivate; done
conda activate unsloth_env
python -c "import cv2, torch" || { echo "unsloth_env is not usable in this job"; exit 1; }
cd /project/lt200304-dipmt/paweekorn/sss-project
while read -r cmd; do
    [ -z "$cmd" ] && continue
    echo "+ $cmd"
    eval "$cmd" || echo "FAILED: $cmd"
done < "$1"
