#!/bin/bash
# Submit the 32-config rerun, then the finalize job, which waits for every rerun task to
# succeed (afterok). If any rerun task fails, finalize stays pending with reason
# DependencyNeverSatisfied and nothing is merged.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
rerun=$(sbatch --parsable rerun_missing.slurm.sh)
rerun=${rerun%%;*}
final=$(sbatch --parsable --dependency=afterok:${rerun} finalize_rerun.slurm.sh)
echo "rerun array ${rerun} (32 tasks); finalize job ${final%%;*} runs after it"
