#!/bin/bash
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --mem=8G
#SBATCH --time=120
#SBATCH --job-name=vfl_security
#SBATCH --output=output_%x_%j.out
#SBATCH --error=error_%x_%j.err

module load anaconda
source activate vanguard
cd "$SLURM_SUBMIT_DIR"
python -u experiments/compare_security.py "$@"
python -u experiments/clip_convergence.py
