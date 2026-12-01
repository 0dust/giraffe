"""is_baseline_path compares directories by identity, not spelling (PR 239)."""

import os

import pytest

from giraffe import storage


def case_insensitive(path):
    probe = path / "CaseProbe"
    probe.mkdir()
    try:
        return (path / "caseprobe").exists()
    finally:
        probe.rmdir()


def test_other_case_spelling_is_the_baselines_directory(tmp_path):
    (tmp_path / ".baselines" / "r").mkdir(parents=True)
    if not case_insensitive(tmp_path):
        pytest.skip("needs a case-insensitive volume")
    assert storage.is_baseline_path(tmp_path / ".BASELINES" / "r")
    assert storage.is_baseline_path(tmp_path / ".Baselines" / "r" / ".web.json")
    with pytest.raises(PermissionError):
        storage.write_metadata(tmp_path / ".BASELINES" / "r", {"id": "r"})
    assert not (tmp_path / ".baselines" / "r" / ".web.json").exists()


def test_symlinked_parent_and_dotdot(tmp_path):
    (tmp_path / ".baselines" / "r").mkdir(parents=True)
    os.symlink(tmp_path / ".baselines", tmp_path / "alias")
    assert storage.is_baseline_path(tmp_path / "alias" / "r")
    assert storage.is_baseline_path(tmp_path / "x" / ".." / ".baselines" / "r")


def test_lookalike_on_a_case_sensitive_spelling_is_not_a_baseline(tmp_path):
    (tmp_path / "runs" / "r").mkdir(parents=True)
    assert not storage.is_baseline_path(tmp_path / "runs" / "r")
    assert not storage.is_baseline_path(tmp_path / ".BASELINES" / "r")  # no real .baselines here
