"""journal_intact probes an unchanged journal once; an append re-probes (PR 239)."""

from giraffe import evidence, storage


def test_unchanged_garbage_journal_is_read_once(tmp_path, monkeypatch):
    journal = tmp_path / "evidence.jsonl"
    journal.write_text("not json\n" * (5 * 1024 * 1024 // 9))
    opened = []
    original = evidence.open_journal
    monkeypatch.setattr(evidence, "open_journal", lambda path: opened.append(path) or original(path))
    assert storage.journal_intact(tmp_path) is False
    assert storage.journal_intact(tmp_path) is False
    assert len(opened) == 1
    with journal.open("a") as stream:
        stream.write("more garbage\n")
    assert storage.journal_intact(tmp_path) is False
    assert len(opened) == 2
