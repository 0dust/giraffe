"""journal_intact accepts exactly the journals recover_evidence can rebuild (PR 239)."""


import pytest

from giraffe import storage
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.models import RunConfig
from tests.test_web import config, report

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def lines(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    writer = EvidenceWriter(source, manifest={"config": config()})
    writer.record_finished(report(RunConfig.model_validate(config())).requests[0])
    writer.close()
    header, record = (source / "evidence.jsonl").read_text().splitlines()[:2]
    return header, record


CASES = {
    "valid": lambda h, r: h + "\n" + r + "\n",
    "bom_header": lambda h, r: "﻿" + h + "\n",
    "empty_record": lambda h, r: '{"type":"record","record":{}}\n',
    "string_manifest": lambda h, r: '{"type":"header","manifest":"x"}\n',
    "string_config": lambda h, r: '{"type":"header","manifest":{"config":"x"}}\n',
    "blank_then_header": lambda h, r: "\n" + h + "\n",
    "garbage_then_record": lambda h, r: "not json\n" + r + "\n",
    "truncated_header": lambda h, r: h[:20],
    "record_only": lambda h, r: r + "\n",
    "empty": lambda h, r: "",
    "older_schema_header": lambda h, r: h.replace('"schema_version":"8"', '"schema_version":"7"') + "\n" + r + "\n",
    "header_without_schema": lambda h, r: h.replace('"schema_version":"8",', "") + "\n" + r + "\n",
    "invalid_header_then_record": lambda h, r: '{"type":"header","schema_version":"8","manifest":"x"}\n' + r + "\n",
    "record_then_header": lambda h, r: r + "\n" + h + "\n",
}
# Only a journal that starts with a current-schema header is usable as a whole.
USABLE = {"valid"}


@pytest.mark.parametrize("case", sorted(CASES))
def test_probe_matches_recovery(tmp_path, case):
    header, record = lines(tmp_path)
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "evidence.jsonl").write_text(CASES[case](header, record), encoding="utf-8")
    recovered = recover_evidence(directory, {})  # never raises
    assert storage.journal_intact(directory) is (recovered is not None), case
    assert (recovered is not None) is (case in USABLE), case


def test_writer_header_carries_the_report_schema(tmp_path):
    import json

    from giraffe.models import CURRENT_SCHEMA

    header, record = lines(tmp_path)
    assert '"schema_version":"8"' in header and json.loads(header)["schema_version"] == CURRENT_SCHEMA == "8"
    assert json.loads(record)["type"] == "record"
