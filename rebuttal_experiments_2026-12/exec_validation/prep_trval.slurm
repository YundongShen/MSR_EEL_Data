#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=1-00:00:00
#SBATCH --job-name=hunksub_prep_trval
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Hunk substitution for the train + val splits: tasks_hunksub_trval.jsonl + hunksub_trval_ids{0..31}.txt (hunksub_prepare.py).
set -uo pipefail
E=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation
echo "===== prep trval job $SLURM_JOB_ID node $(hostname) $(date)"
cd $E && SPLITS=train,val TAG=trval NSHARD=32 $E/venv/bin/python hunksub_prepare.py
echo "Done $(date)"
