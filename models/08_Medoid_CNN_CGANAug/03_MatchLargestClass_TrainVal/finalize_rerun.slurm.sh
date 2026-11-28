#!/bin/bash
#SBATCH -p jic-compute
#SBATCH --cpus-per-task=1
#SBATCH --mem 4000
#SBATCH --time=00:30:00
#SBATCH --job-name="cnn_ganaug_tv_finalize"
#SBATCH -o logs/slurm.finalize.out
#SBATCH -e logs/slurm.finalize.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jowillia@nbi.ac.uk

# Runs after every task of rerun_missing.slurm.sh has succeeded (submit_rerun.sh sets the
# dependency). Merges the killed tasks' parts/*.csv into random_search_results.csv,
# checks that grid indices 0-8639 each appear exactly once, then removes parts/ and
# next_rerun.txt and moves the killed tasks' logs into logs/. See src/finalize_grid.py.
#
img="$HOME/singularity/TensorFlow/TensorFlowGPU_2_21_0.img"
singularity exec ${img} python3.12 ../../../src/finalize_grid.py . --total 8640
