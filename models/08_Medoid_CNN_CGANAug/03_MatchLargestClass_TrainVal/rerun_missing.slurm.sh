#!/bin/bash
#SBATCH -p jic-compute
#SBATCH --cpus-per-task=4
#SBATCH --mem 48000
#SBATCH --time=12:00:00
#SBATCH --job-name="cnn_ganaug_tv_rerun"
#SBATCH -o slurm.rerun_%a.out
#SBATCH -e slurm.rerun_%a.err
#SBATCH --array=1-32
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jowillia@nbi.ac.uk

# Retrains the 32 configs that array 25251830 claimed but never trained. Each of its 32
# TIMEOUT tasks was killed mid-config at the 2-day limit, and claim() had already
# advanced next.txt past that config. missing_indices.txt lists them: the grid indices
# 0-8639 absent from random_search_results.csv and from every parts/*.csv.
#
# One config per task (max_configs=1), drawn through next_rerun.txt, so next.txt is not
# touched. The slowest config of the main pass took 4.4 h, so 12 h leaves room.
#
# --slurm_array is offset by 1000. The run id names the part file, and a task deletes
# its own part file on start. The killed tasks' parts/<1-200>.csv still hold their
# trained rows, so the rerun must not reuse those names. The offset also marks rerun
# rows in the task column. In grid mode the id seeds nothing, so results are unaffected.
#
img="$HOME/singularity/TensorFlow/TensorFlowGPU_2_21_0.img"
run_id=$((1000 + SLURM_ARRAY_TASK_ID))

singularity exec ${img} python3.12 run_search.py \
    --slurm_array ${run_id} --per_class 0 --n_configs 0 --top_n 100 \
    --max_configs 1 --max_rss_mb 32000 --indices missing_indices.txt \
    --pool ../../../data/datasets/medoid_64_cgan_trainval/medoid_64_cgan.npz
rc=$?
[ ${rc} -ne 0 ] && echo "!!! run_search.py FAILED with exit code ${rc}"

mkdir -p logs
mv slurm.rerun_${SLURM_ARRAY_TASK_ID}.out logs/ 2>/dev/null || true
mv slurm.rerun_${SLURM_ARRAY_TASK_ID}.err logs/ 2>/dev/null || true

exit ${rc}
