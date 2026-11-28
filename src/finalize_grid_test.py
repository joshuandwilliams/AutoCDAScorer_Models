import pandas as pd
import pytest

from finalize_grid import finalize, main


def _write(path, ids):
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame({"model_id": ids, "avg_vaf": [i / 10 for i in ids]}).to_csv(path, index=False)


def test_merges_parts_and_tidies(tmp_path):
    _write(tmp_path / "random_search_results.csv", [0, 1])
    _write(tmp_path / "parts" / "2.csv", [2])
    _write(tmp_path / "parts" / "1003.csv", [3])
    (tmp_path / "next_rerun.txt").write_text("1")
    (tmp_path / "slurm.run_search_2.out").write_text("log")
    (tmp_path / "slurm.run_search_2.err").write_text("log")

    assert finalize(tmp_path, total=4) == 4
    df = pd.read_csv(tmp_path / "random_search_results.csv")
    assert list(df["model_id"]) == [3, 2, 1, 0]  # sorted by avg_vaf, as the merge leaves it
    assert not (tmp_path / "parts").exists()
    assert not (tmp_path / "next_rerun.txt").exists()
    assert sorted(p.name for p in (tmp_path / "logs").iterdir()) == [
        "slurm.run_search_2.err",
        "slurm.run_search_2.out",
    ]


def test_missing_index_stops_but_keeps_rows(tmp_path):
    _write(tmp_path / "random_search_results.csv", [0])
    _write(tmp_path / "parts" / "2.csv", [2])
    with pytest.raises(SystemExit, match=r"missing \[1\], duplicated \[\]"):
        finalize(tmp_path, total=3)
    assert len(pd.read_csv(tmp_path / "random_search_results.csv")) == 2


def test_duplicate_index_stops(tmp_path):
    _write(tmp_path / "random_search_results.csv", [0, 0])
    with pytest.raises(SystemExit, match=r"duplicated \[0\]"):
        finalize(tmp_path, total=1)


def test_cli(tmp_path, capsys):
    _write(tmp_path / "random_search_results.csv", [0, 1])
    main([str(tmp_path), "--total", "2"])
    assert "2 rows, every index 0-1 exactly once" in capsys.readouterr().out


def test_runs_as_script(tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    _write(tmp_path / "random_search_results.csv", [0])
    monkeypatch.setattr(sys, "argv", ["finalize_grid.py", str(tmp_path), "--total", "1"])
    runpy.run_module("finalize_grid", run_name="__main__")
    assert "1 rows" in capsys.readouterr().out
