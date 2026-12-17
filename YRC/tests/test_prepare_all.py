import sys
from pathlib import Path

import pytest

YRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(YRC / "scripts"))
import prepare_all


def test_batch_skips_only_verified_cases(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    existing = root / "case_a"
    existing.mkdir(parents=True)
    sibling = root / ".prep-in-progress"
    sibling.mkdir()
    actions = []
    monkeypatch.setattr(prepare_all, "cases", ("case_a", "case_b"))
    monkeypatch.setattr(prepare_all, "verify_prepared", lambda *args: actions.append(("verify", args)))
    monkeypatch.setattr(prepare_all, "prepare", lambda *args: actions.append(("prepare", args)))
    prepare_all.run_batch(tmp_path, root, True)
    assert actions == [
        ("verify", (tmp_path, existing, "case_a", True)),
        ("prepare", (tmp_path, root / "case_b", "case_b", True)),
    ]
    assert sibling.is_dir()


def test_batch_stops_at_incomplete_case(tmp_path, monkeypatch):
    case = tmp_path / "case_a"
    case.mkdir()
    monkeypatch.setattr(prepare_all, "cases", ("case_a", "case_b"))
    with pytest.raises(ValueError, match="Invalid existing case"):
        prepare_all.run_batch(tmp_path, tmp_path, False)
    assert case.is_dir() and not (tmp_path / "case_b").exists()
