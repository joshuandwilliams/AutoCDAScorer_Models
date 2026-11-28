"""Fold a self-scheduled grid's leftovers into its results CSV once every task has ended.

A task killed at the SLURM time limit never runs ``_merge_part``, so its rows stay in
``parts/<task>.csv`` and its logs stay beside the job script. Once the configs it lost
have been retrained (``run_grid(indices=...)``), this merges every remaining part file,
checks that each grid index appears exactly once, and tidies up. The folder is then
laid out as if every task had exited cleanly.

    python src/finalize_grid.py models/08_Medoid_CNN_CGANAug/03_MatchLargestClass_TrainVal
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from results_store import RESULTS_CSV, append_rows_to_csv


def finalize(root, total: int) -> int:
    """Merge ``parts/*.csv``, verify the grid is complete, tidy up; return the row count.

    Raises ``SystemExit`` if any index in ``0..total-1`` is missing or duplicated. The
    part files are merged before the check, so a failed check loses nothing.
    """
    root = Path(root)
    parts_dir = root / "parts"
    for part in sorted(parts_dir.glob("*.csv")) if parts_dir.exists() else []:
        append_rows_to_csv(str(root), pd.read_csv(part))
        part.unlink()
        print(f"merged {part.name}")
    if parts_dir.exists() and not any(parts_dir.iterdir()):
        parts_dir.rmdir()

    ids = pd.read_csv(root / RESULTS_CSV)["model_id"].astype(int)
    duplicated = sorted(set(ids[ids.duplicated()]))
    missing = sorted(set(range(total)) - set(ids))
    if duplicated or missing:
        raise SystemExit(f"grid incomplete: missing {missing}, duplicated {duplicated}")

    (root / "next_rerun.txt").unlink(missing_ok=True)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    for log in [*root.glob("slurm.*.out"), *root.glob("slurm.*.err")]:
        shutil.move(str(log), str(logs / log.name))
    print(f"{RESULTS_CSV}: {len(ids)} rows, every index 0-{total - 1} exactly once")
    return len(ids)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("root", help="the grid's run folder")
    p.add_argument("--total", type=int, default=8640, help="number of grid indices")
    args = p.parse_args(argv)
    finalize(args.root, args.total)


if __name__ == "__main__":
    main()
