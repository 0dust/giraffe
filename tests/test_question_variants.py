"""Question variants: naming, change summaries, family rules, run exclusion, CLI and web."""

import json
import os
import stat

import pytest
from pydantic import ValidationError

from giraffe import question_variants as qv
from giraffe.cli import main
from giraffe.dataset_import import preview_dataset, try_example_config
from giraffe.models import ConfigDraft, RequestPack, RunConfig, request_pack_bytes
from giraffe.request_pack import load_request_pack, pack_identity, pack_preview, pack_settings, pack_specs
from tests.test_web import browser

WEB_REALTIME = pytest.mark.realtime(reason="web server: sync endpoints run in run_in_threadpool workers and the app "
                                            "lifespan uses real-loop timers")


def case(fixture_id="refund", content="Can I get a refund?", **updates):
    return {"fixture_id": fixture_id, "messages": [{"role": "system", "content": "Be brief"},
                                                   {"role": "user", "content": content}],
            "scorer": "exact", "expected": "Yes", **updates}


def variant(fixture_id="refund.v2", parent="refund", content="Refund now?", **updates):
    return case(fixture_id, content, parent=parent, **updates)


def pack(*cases):
    return {"version": 1, "cases": list(cases) or [case()]}


def config(cases, checks=("load", "correctness")):
    return RunConfig(targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
                     checks=list(checks), request_source="request_pack",
                     request_pack=pack(*cases),
                     load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                                "patterns": {"concurrent": {"enabled": False}, "constant": {"enabled": True},
                                             "poisson": {"enabled": False}, "rates": [1]},
                                "schedule": {"duration_seconds": 1}})


def error_text(error):
    return qv.validation_message(error.value)


# Naming

def test_variant_names_use_the_family_root_and_first_free_number():
    cases = [case(), variant(), variant("refund.v4", content="Other")]
    assert qv.next_variant_name(cases, "refund") == "refund.v3"
    # A variant of a variant still belongs to the original's family.
    assert qv.next_variant_name(cases, "refund.v2") == "refund.v3"
    assert qv.next_variant_name([case()], "refund") == "refund.v2"
    made = qv.make_variant(pack(case(), variant()), "refund.v2", edits={"max_tokens": 9})
    assert made["cases"][-1]["fixture_id"] == "refund.v3"
    assert made["cases"][-1]["parent"] == "refund.v2"


def test_make_variant_copies_missing_fields_and_accepts_name_note_and_switch():
    made = qv.make_variant(pack(case(max_tokens=7)), "refund", name="short", note="  shorter prompt ",
                           include_in_runs=True,
                           edits={"messages": [{"role": "user", "content": "Refund?"}]})
    item = made["cases"][-1]
    assert item["fixture_id"] == "short" and item["parent"] == "refund"
    assert item["max_tokens"] == 7 and item["expected"] == "Yes"
    assert item["note"] == "shorter prompt" and item["include_in_runs"] is True
    with pytest.raises(ValueError, match="A question named 'refund' already exists"):
        qv.make_variant(pack(case()), "refund", name="refund", edits={"max_tokens": 3})
    with pytest.raises(ValueError, match="No saved question named 'missing'"):
        qv.make_variant(pack(case()), "missing", edits={"max_tokens": 3})
    with pytest.raises(ValueError, match="unsupported fields: fixture_id"):
        qv.make_variant(pack(case()), "refund", edits={"fixture_id": "x"})


# Change summaries

def test_change_summary_texts_and_message_statuses():
    parent = {"fixture_id": "p", "scorer": "none", "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}
    child = {"fixture_id": "c", "parent": "p", "scorer": "none", "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "a"},
        {"role": "assistant", "content": "B"}, {"role": "user", "content": "c"},
        {"role": "user", "content": "d"}]}
    changes = qv.variant_changes(parent, child)
    assert changes == {"identical": False, "summary": ["message [2] edited", "message added at [4]"],
                       "messages": ["same", "same", "edited", "same", "added"], "removed": []}
    removed = qv.variant_changes(parent, {**parent, "messages": [parent["messages"][0], *parent["messages"][2:]]})
    assert removed["summary"] == ["message [1] removed"] and removed["removed"] == [1]
    fields = qv.variant_changes(case(), {**case(), "scorer": "contains", "max_tokens": 5,
                                         "options": {"temperature": 0}, "weight": 2, "rubric": None})
    assert fields["summary"] == ["answer check changed", "output limit changed",
                                 "request settings changed", "Load test frequency changed"]
    assert qv.variant_changes(case(), {**case(), "extra": 1})["summary"] == ["extra changed"]


TOOLS = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object", "properties": {}}}}]
CALL = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
    "name": "lookup_order", "arguments": "{\"order_id\": \"1234\"}"}}]}
RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "{\"status\": \"refunded\"}"}


def tool_case(fixture_id="order", **updates):
    return {"fixture_id": fixture_id, "scorer": "none", "tools": TOOLS, "messages": [
        {"role": "user", "content": "Where is my refund?"}, CALL, RESULT,
        {"role": "user", "content": "When will it arrive?"}], **updates}


def test_change_summary_labels_tool_calls_tool_results_and_fields():
    assert qv.message_label(CALL) == "tool call"
    assert qv.message_label(RESULT) == "tool result"
    assert qv.message_label({"role": "assistant", "content": "Hi"}) == "message"
    assert qv.message_label({"role": "assistant", "content": "Hi", "tool_calls": []}) == "message"
    parent = tool_case()
    edited_call = {**CALL, "tool_calls": [{**CALL["tool_calls"][0], "function": {
        "name": "lookup_order", "arguments": "{\"order_id\": \"9\"}"}}]}
    result_2 = {**RESULT, "tool_call_id": "call_2"}
    call_2 = {**CALL, "tool_calls": [{**CALL["tool_calls"][0], "id": "call_2"}]}
    child = {**parent, "messages": [parent["messages"][0], edited_call, RESULT, call_2, result_2,
                                    parent["messages"][3]]}
    changes = qv.variant_changes(parent, child)
    assert changes["summary"] == ["tool call [1] edited", "tool call added at [3]", "tool result added at [4]"]
    assert changes["messages"] == ["same", "edited", "same", "added", "added", "same"]
    dropped = qv.variant_changes(parent, {**parent, "messages": [parent["messages"][0], parent["messages"][3]]})
    assert dropped["summary"] == ["tool call [1] removed", "tool result [2] removed"]
    assert dropped["removed"] == [1, 2]
    result = qv.variant_changes(parent, {**parent, "messages": [*parent["messages"][:2], {**RESULT, "content": "{}"},
                                                                parent["messages"][3]]})
    assert result["summary"] == ["tool result [2] edited"]
    fields = qv.variant_changes(parent, {**parent, "tools": [*TOOLS, {**TOOLS[0], "function": {
        "name": "cancel", "parameters": {"type": "object"}}}], "max_completion_tokens": 64})
    assert fields["summary"] == ["output limit changed", "tools changed"]
    assert qv.variant_changes(parent, {**parent, "tools": None})["summary"] == ["tools changed"]


def test_make_variant_copies_and_edits_tool_messages_and_tools():
    saved = pack(tool_case(max_completion_tokens=32))
    draft = qv.variant_draft(saved, "order")
    assert draft["tools"] == TOOLS and draft["messages"] == saved["cases"][0]["messages"]
    assert draft["max_completion_tokens"] == 32
    with pytest.raises(ValueError, match="^No changes from order$"):
        qv.make_variant(saved, "order", edits={"messages": draft["messages"], "tools": TOOLS})
    edits = {"messages": [*draft["messages"][:2], {**RESULT, "content": "{\"status\": \"pending\"}"},
                          draft["messages"][3]], "tools": [{**TOOLS[0], "function": {**TOOLS[0]["function"],
                                                                                    "description": "Find"}}]}
    made = qv.make_variant(saved, "order", edits=edits)
    item = made["cases"][-1]
    assert item["fixture_id"] == "order.v2" and item["parent"] == "order"
    assert item["messages"][2]["content"] == "{\"status\": \"pending\"}" and item["tools"] == edits["tools"]
    assert item["max_completion_tokens"] == 32
    assert qv.variant_changes(saved["cases"][0], item)["summary"] == ["tool result [2] edited", "tools changed"]
    without = qv.make_variant(saved, "order", edits={"tools": None, "messages": [draft["messages"][0]]})
    assert "tools" not in without["cases"][-1]
    assert qv.variant_changes(saved["cases"][0], without["cases"][-1])["summary"] == [
        "tool call [1] removed", "tool result [2] removed", "message [3] removed", "tools changed"]


def test_pasted_question_joins_families_and_gets_variants():
    from giraffe.paste_request import preview_paste

    body = {"model": "m", "messages": tool_case()["messages"], "tools": TOOLS, "max_completion_tokens": 64}
    saved = pack(case(), variant())
    preview = preview_paste(config(saved["cases"]), json.dumps(body), ["refund.v3"])
    assert preview["can_save"], preview["errors"]
    pasted = preview["cases"][0]
    assert not set(qv.FAMILY_FIELDS) & set(pasted)
    # A default paste name never takes a variant name.
    assert preview_paste(config(saved["cases"]), json.dumps(body))["cases"][0]["fixture_id"] == "request-1"
    cases = [*saved["cases"], pasted]
    stored = RequestPack.model_validate({"version": 1, "cases": cases}).model_dump(mode="json")
    assert qv.next_variant_name(stored["cases"], "refund.v3") == "refund.v3.v2"
    assert qv.next_variant_name(stored["cases"], "refund") == "refund.v4"
    made = qv.make_variant(stored, "refund.v3", edits={"max_completion_tokens": 8})
    item = made["cases"][-1]
    assert item["fixture_id"] == "refund.v3.v2" and item["parent"] == "refund.v3" and item["tools"] == TOOLS
    assert [(entry["fixture_id"], depth) for entry, depth in qv.family_order(made["cases"])] == [
        ("refund", 0), ("refund.v2", 1), ("refund.v3", 0), ("refund.v3.v2", 1)]
    assert [entry["fixture_id"] for entry in qv.run_cases(made)] == ["refund", "refund.v3"]
    included = qv.set_include_in_runs(made, "refund.v3.v2", True)
    assert [entry["fixture_id"] for entry in qv.run_cases(included)] == ["refund", "refund.v3", "refund.v3.v2"]


def test_change_summary_accepts_draft_shapes_and_ignores_family_fields():
    same = qv.variant_changes(case(), {**case("x"), "parent": "refund", "note": "n", "include_in_runs": True,
                                       "weight": 1, "options": {}})
    assert same["identical"] and same["summary"] == []
    draft = qv.variant_changes(case(), {"messages": [{"role": "user", "content": ""}, {"odd": [1]}]})
    assert "message [0] edited" in draft["summary"] and "message [1] edited" in draft["summary"]
    assert qv.message_label({"role": "user"}) == "message"
    assert qv.message_label("not a dict") == "message"


# Validation

def test_identical_variant_is_refused_with_the_parent_name():
    with pytest.raises(ValueError) as refused:
        qv.make_variant(pack(case()), "refund", edits={})
    assert str(refused.value) == "No changes from refund"


def test_no_changes_rule_only_applies_when_a_variant_is_made_or_saved(tmp_path, capsys):
    # Editing the parent until a variant matches it is not a pack-wide error.
    assert RequestPack.model_validate(pack(case(), variant(content="Can I get a refund?")))
    edited = qv.make_variant(pack(case(scorer="contains")), "refund", edits={"scorer": "exact"})
    assert edited["cases"][-1]["scorer"] == "exact"
    # PR2's answer check on the parent makes the parent equal to its variant, and still saves.
    path, settings = tmp_path / "pack.json", tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    path.write_text(json.dumps(edited))
    assert main(["questions", "answer-check", "--config", str(settings), "--request-pack", str(path),
                 "--case", "refund", "--scorer", "exact", "--expected", "Yes"]) == 0, capsys.readouterr().err
    assert [item["scorer"] for item in json.loads(path.read_text())["cases"]] == ["exact", "exact"]


@pytest.mark.parametrize("cases,message", [
    ([case(), variant(parent="refund.v2")], "Question 'refund.v2' cannot be a variant of itself"),
    ([case(), variant("a", parent="b", content="1"), variant("b", parent="a", content="2")],
     "Question 'a' is part of a variant loop"),
    ([case(note="x")], "What changed and Include in runs are only allowed on question variants"),
    ([case(include_in_runs=True)], "What changed and Include in runs are only allowed on question variants"),
    ([case(), variant(note="x" * 201)], "What changed note must be at most 200 characters"),
])
def test_family_links_are_validated(cases, message):
    with pytest.raises(ValidationError) as error:
        RequestPack.model_validate(pack(*cases))
    assert message in error_text(error)


def identical_config():
    values = config([case()]).model_dump(mode="json")
    values["request_pack"] = pack(case(), variant(content="Can I get a refund?"))
    return values


def big_case(fixture_id="big", size=600_000):
    return case(fixture_id, "x" * size)


@WEB_REALTIME
@pytest.mark.usefixtures("local_tokenizer")
async def test_config_draft_accepts_identical_variant_and_refuses_oversize_with_numbers(tmp_path):
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/draft", json=identical_config())
        assert response.status_code == 200
        values = config([case()]).model_dump(mode="json")
        values["request_pack"] = pack(big_case(), variant("big.v2", parent="big", content="x" * 599_000))
        oversized = await client.post("/api/config/draft", json=values)
    assert oversized.status_code == 422
    size = qv.pack_bytes(values["request_pack"]["cases"])
    assert oversized.json()["detail"][0]["msg"] == f"Saved questions would use {size:,} of 1,048,576 allowed bytes."


def test_validate_accepts_a_parent_edited_to_match_its_variant(tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(identical_config()))
    assert main(["validate", "--config", str(path)]) == 0


def test_inline_config_converts_missing_parents_like_files(tmp_path, capsys):
    values = config([case()]).model_dump(mode="json")
    values["request_pack"] = pack(case(), variant("orphan", parent="gone", note="n"))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    assert main(["validate", "--config", str(path)]) == 0
    assert "Warning: Question 'orphan': parent 'gone' not found; imported as an ordinary question." in capsys.readouterr().out
    loaded = RunConfig.model_validate(values)
    assert loaded.request_pack.cases[1].parent is None and loaded.request_pack.cases[1].note is None
    # PR2's question commands read the same conversion and warning.
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    packed = tmp_path / "pack.json"
    packed.write_text(json.dumps(values["request_pack"]))
    from giraffe.paste_request import QuestionFile
    for arguments in ((path, None), (settings, str(packed))):
        source = QuestionFile(*arguments)
        assert "parent" not in source.cases[1]
        assert "parent 'gone' not found; imported as an ordinary question." in capsys.readouterr().err
        assert source.config().request_pack.cases[1].parent is None


def test_make_variant_trims_a_big_question_and_checks_size_after_edits():
    saved = pack(big_case())
    draft = qv.variant_draft(saved, "big")  # The unedited copy would not fit; the draft still opens.
    assert draft["fixture_id"] == "big.v2"
    trimmed = qv.make_variant(saved, "big", edits={"messages": [{"role": "user", "content": "short"}]})
    assert trimmed["cases"][-1]["messages"] == [{"role": "user", "content": "short"}]
    with pytest.raises(ValueError) as error:
        qv.make_variant(saved, "big", edits={"expected": "No"})
    size = qv.pack_bytes([*saved["cases"], {**draft, "expected": "No"}])
    assert str(error.value) == f"Cannot make variant: Saved questions would use {size:,} of 1,048,576 allowed bytes."


def test_make_variant_output_limit_uses_the_existing_field():
    made = qv.make_variant(pack(tool_case(max_completion_tokens=32)), "order", edits={"max_tokens": 8})
    item = made["cases"][-1]
    assert item["max_completion_tokens"] == 8 and item.get("max_tokens") is None
    made = qv.make_variant(pack(case(max_tokens=32)), "refund", edits={"max_completion_tokens": 8})
    assert made["cases"][-1]["max_tokens"] == 8 and made["cases"][-1].get("max_completion_tokens") is None
    made = qv.make_variant(pack(case()), "refund", edits={"max_completion_tokens": 8})
    assert made["cases"][-1]["max_completion_tokens"] == 8


def test_make_variant_help_lists_every_editable_field(capsys):
    with pytest.raises(SystemExit):
        main(["questions", "make-variant", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    for name in qv.CASE_FIELDS:
        assert name in text


def test_note_only_edits_keep_arrival_history_keys():
    from giraffe.arrival_history import workload_keys

    plain = config([case(), case("other")])
    included = config([case(), case("other"), variant(include_in_runs=True)])
    noted = config([case(), case("other"), variant(include_in_runs=True, note="Shorter")])
    assert workload_keys(included) == workload_keys(noted)
    assert workload_keys(config([case(), case("other"), variant()])) == workload_keys(plain)
    # An included variant hashes as the same question saved without family fields.
    assert workload_keys(config([case(), case("other"), case("refund.v2", "Refund now?")])) == workload_keys(included)


# Rename / remove

def test_rename_keeps_links_and_refuses_clashes():
    renamed = qv.rename_question(pack(case(), variant(), variant("refund.v3", parent="refund.v2", content="3")),
                                 "refund", "money")
    assert [(item["fixture_id"], item.get("parent")) for item in renamed["cases"]] == [
        ("money", None), ("refund.v2", "money"), ("refund.v3", "refund.v2")]
    with pytest.raises(ValueError, match="A question named 'refund.v2' already exists"):
        qv.rename_question(pack(case(), variant()), "refund", "refund.v2")


def test_removing_a_variant_links_its_variants_to_its_parent():
    result = qv.remove_questions(pack(case(), variant(note="mine"),
                                      variant("refund.v3", parent="refund.v2", content="3", note="kept")),
                                 ["refund.v2"])
    assert [(item["fixture_id"], item.get("parent"), item.get("note")) for item in result["cases"]] == [
        ("refund", None, None), ("refund.v3", "refund", "kept")]


def test_removing_an_original_makes_its_variants_originals():
    result = qv.remove_questions(pack(case(), variant(note="n", include_in_runs=True),
                                      variant("refund.v3", parent="refund.v2", content="3")), ["refund"])
    first, second = result["cases"]
    assert first["fixture_id"] == "refund.v2" and not {"parent", "note", "include_in_runs"} & set(first)
    assert second["parent"] == "refund.v2"
    assert qv.remove_questions(pack(case()), ["refund"]) is None
    with pytest.raises(ValueError, match="No saved question named 'x'"):
        qv.remove_questions(pack(case()), ["x"])


def test_removing_a_middle_variant_succeeds_when_the_child_matches_the_grandparent():
    # refund.v3 differs from refund.v2 but equals refund; removing refund.v2 still succeeds.
    source = pack(case(), variant(), variant("refund.v3", parent="refund.v2", content="Can I get a refund?"))
    result = qv.remove_questions(source, ["refund.v2"])
    assert [(item["fixture_id"], item.get("parent")) for item in result["cases"]] == [
        ("refund", None), ("refund.v3", "refund")]


def test_note_and_switch_only_on_variants():
    noted = qv.set_note(pack(case(), variant()), "refund.v2", "why")
    assert noted["cases"][1]["note"] == "why"
    assert "note" not in qv.set_note(noted, "refund.v2", "")["cases"][1]
    on = qv.set_include_in_runs(noted, "refund.v2", True)
    assert on["cases"][1]["include_in_runs"] is True
    assert "include_in_runs" not in qv.set_include_in_runs(on, "refund.v2", False)["cases"][1]
    with pytest.raises(ValueError, match="original question"):
        qv.set_note(noted, "refund", "x")


def test_family_order_lists_variants_after_their_parent():
    cases = [case(), case("other"), variant("refund.v3", parent="refund.v2", content="3"), variant()]
    assert [(item["fixture_id"], depth) for item, depth in qv.family_order(cases)] == [
        ("refund", 0), ("refund.v2", 1), ("refund.v3", 2), ("other", 0)]


# Imports

def test_json_import_detaches_missing_parents_with_a_warning():
    text = json.dumps(pack(case(), variant("orphan", parent="gone", note="n", include_in_runs=True)))
    result = preview_dataset(text, "json")
    assert result["errors"] == []
    assert "Question 'orphan': parent 'gone' not found; imported as an ordinary question." in result["warnings"]
    orphan = result["request_pack"]["cases"][1]
    assert not {"parent", "note", "include_in_runs"} & set(orphan)


def test_request_pack_file_detaches_missing_parents_with_a_warning(tmp_path, capsys):
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(case(), variant("orphan", parent="gone"))))
    warnings = []
    loaded = load_request_pack(path, warnings)
    assert loaded.cases[1].parent is None
    assert warnings == ["Question 'orphan': parent 'gone' not found; imported as an ordinary question."]
    from giraffe.cli_parser import embed_request_pack_file
    values = {}
    embed_request_pack_file(values, str(path))
    assert "parent 'gone' not found" in capsys.readouterr().err
    assert "parent" not in values["request_pack"]["cases"][1]


def test_try_one_works_on_an_excluded_variant():
    draft = ConfigDraft.model_validate(config([case(), variant(note="n")]).model_dump(mode="json"))
    tried = try_example_config(draft, "refund.v2", "local")
    only = tried.request_pack.cases
    assert len(only) == 1 and only[0].fixture_id == "refund.v2" and only[0].parent is None
    assert [spec.workload["case_id"] for spec in pack_specs(tried)] == ["refund.v2"]


# Runs

def test_excluded_variants_stay_out_of_runs_and_included_ones_run():
    excluded = config([case(), variant(), case("other")])
    assert [spec.workload["case_id"] for spec in pack_specs(excluded)] == ["other", "refund"]
    preview = pack_preview(excluded)
    assert [row["fixture_id"] for row in preview["cases"]] == ["other", "refund"]
    assert preview["identity"]["case_ids"] == ["other", "refund"]
    assert "1 question variant is left out of runs (Include in runs is off)." in preview["warnings"]
    included = config([case(), variant(include_in_runs=True), case("other")])
    assert [spec.workload["case_id"] for spec in pack_specs(included)] == ["other", "refund", "refund.v2"]
    assert not any("left out of runs" in warning for warning in pack_preview(included)["warnings"])
    two = config([case(), variant(), variant("refund.v3", content="3")])
    assert "2 question variants are left out of runs (Include in runs is off)." in pack_preview(two)["warnings"]


def test_source_paths_keep_the_real_index():
    configured = config([case(), variant(max_tokens=3), variant("refund.v3", content="3", include_in_runs=True,
                                                                 max_tokens=4)], checks=["correctness"])
    limits = pack_settings(configured)["execution"]["case_output_limits"]
    assert [(row["fixture_id"], row["source"]) for row in limits] == [
        ("refund", "max_output_tokens"), ("refund.v3", "request_pack.cases.2.max_tokens")]


def test_load_test_selection_skips_excluded_variants():
    from giraffe.load_test import build_spec, test_points
    from giraffe.runner import _Run

    for include, expected in ((False, {"refund"}), (True, {"refund", "refund.v2"})):
        configured = config([case(), variant(include_in_runs=include)])
        run = _Run(configured, None, None)
        point = test_points(configured.load_test)[0]
        chosen = {build_spec(run, configured.load_test, point, "short_short", {}).workload["case_id"]
                  for _ in range(40)}
        assert chosen == expected


def test_variant_free_packs_serialize_and_identify_exactly_as_before():
    plain = pack(case(), case("other"))
    dumped = RequestPack.model_validate(plain).model_dump(mode="json")
    assert all(set(item) == {"fixture_id", "messages", "weight", "scorer", "expected", "rubric",
                             "schema", "max_tokens", "options"} for item in dumped["cases"])
    compact = RequestPack.model_validate(plain).model_dump(by_alias=True, exclude_defaults=True)
    assert compact == plain
    before = pack_identity(config([case(), case("other")]))
    assert pack_identity(config([case(), case("other"), variant()])) == before
    assert pack_identity(config([case(), case("other"), variant(include_in_runs=True)])) != before


# Limits

def test_capacity_messages_name_the_numbers(monkeypatch):
    many = pack(*[case(f"q{index}") for index in range(1000)])
    with pytest.raises(ValueError) as error:
        qv.variant_draft(many, "q0")
    assert str(error.value) == "Cannot make variant: Saved questions would hold 1,001 of 1,000 allowed questions."
    small = pack(case())
    draft = qv.variant_draft(small, "refund")
    size = qv.pack_bytes([*small["cases"], {**draft, "max_tokens": 5}])
    assert qv.pack_bytes(small["cases"]) == request_pack_bytes(RequestPack.model_validate(small))
    monkeypatch.setattr(qv, "MAX_REQUEST_PACK_BYTES", size - 1)
    assert qv.variant_draft(small, "refund") == draft  # Size is checked after the edits.
    with pytest.raises(ValueError) as error:
        qv.make_variant(small, "refund", edits={"max_tokens": 5})
    assert str(error.value) == f"Cannot make variant: Saved questions would use {size:,} of {size - 1:,} allowed bytes."
    assert qv.capacity_error(small["cases"], "make variant") is None
    # Paste request shares the same check and numbers, with its own prefix.
    assert qv.capacity_error([*many["cases"], case("new")], "paste request") == (
        "Cannot paste request: Saved questions would hold 1,001 of 1,000 allowed questions.")
    assert qv.capacity_error([*small["cases"], {**draft, "max_tokens": 5}], "paste request") == (
        f"Cannot paste request: Saved questions would use {size:,} of {size - 1:,} allowed bytes.")


# CLI

def run_cli(capsys, *arguments):
    code = main(["questions", *map(str, arguments)])
    out = capsys.readouterr()
    return code, out.out, out.err


TARGETS = [{"name": "local", "url": "http://localhost", "model": "test"}]


def test_cli_make_variant_list_and_edit_a_request_pack_file(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    before = settings.read_bytes()
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(case())))
    source = ("--config", settings, "--request-pack", path)
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps({"messages": [{"role": "system", "content": "Be kind"},
                                               {"role": "user", "content": "Can I get a refund?"}]}))
    code, out, _ = run_cli(capsys, "make-variant", *source, "--case", "refund", "--from", edited, "--note", "kinder")
    assert code == 0 and out.strip() == "Saved refund.v2 (variant of refund): message [0] edited"
    code, out, _ = run_cli(capsys, "list", *source)
    assert code == 0
    assert out.splitlines() == ["refund", "  refund.v2 · variant of refund · Include in runs: off",
                                "    What changed: kinder", "    Changes: message [0] edited"]
    code, out, _ = run_cli(capsys, "list", *source, "--output-format", "json")
    assert json.loads(out) == [
        {"fixture_id": "refund", "parent": None, "depth": 0, "note": None, "include_in_runs": None, "changes": []},
        {"fixture_id": "refund.v2", "parent": "refund", "depth": 1, "note": "kinder", "include_in_runs": False,
         "changes": ["message [0] edited"]}]
    assert run_cli(capsys, "include-in-runs", *source, "--case", "refund.v2", "--state", "on")[1].strip() == (
        "Include in runs: on for refund.v2")
    assert run_cli(capsys, "note", *source, "--case", "refund.v2", "--text", "")[0] == 0
    saved = json.loads(path.read_text())["cases"][1]
    assert saved["include_in_runs"] is True and "note" not in saved
    assert run_cli(capsys, "rename", *source, "--case", "refund", "--new-name", "money")[0] == 0
    assert json.loads(path.read_text())["cases"][1]["parent"] == "money"
    code, _, err = run_cli(capsys, "make-variant", *source, "--case", "money", "--from", tmp_path / "missing.json")
    assert code != 0 and "Cannot read" in err
    assert run_cli(capsys, "remove", *source, "--case", "money")[0] == 0
    assert json.loads(path.read_text()) == {"version": 1, "cases": [
        {"fixture_id": "refund.v2", "messages": json.loads(edited.read_text())["messages"],
         "scorer": "exact", "expected": "Yes"}]}
    # The YAML configuration is only read: every edit went to the --request-pack file.
    assert settings.read_bytes() == before


def test_cli_make_variant_edits_tool_messages_and_tools(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(tool_case())))
    source = ("--config", settings, "--request-pack", path)
    edited = tmp_path / "edited.json"
    messages = tool_case()["messages"]
    edited.write_text(json.dumps({"messages": [*messages[:3], {**CALL, "content": "Checking", "tool_calls": [
        {**CALL["tool_calls"][0], "id": "call_2"}]}, {**RESULT, "tool_call_id": "call_2"}, messages[3]],
                                  "tools": [*TOOLS, {"type": "function", "function": {"name": "cancel"}}]}))
    code, out, err = run_cli(capsys, "make-variant", *source, "--case", "order", "--from", edited)
    assert code == 0, err
    assert out.strip() == ("Saved order.v2 (variant of order): tool call added at [3], tool result added at [4], "
                           "tools changed")
    original, item = json.loads(path.read_text())["cases"]
    # Saving keeps a tool call's explicit "content": null, so the original still sends exactly what it did.
    assert original["messages"][1] == CALL
    assert item["parent"] == "order" and len(item["tools"]) == 2 and item["messages"][3]["content"] == "Checking"
    edited.write_text(json.dumps({"messages": messages, "tools": TOOLS}))
    code, _, err = run_cli(capsys, "make-variant", *source, "--case", "order", "--from", edited)
    assert code != 0 and "No changes from order" in err


def test_cli_request_pack_conflicts_match_run(tmp_path, capsys):
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(case())))
    inline = tmp_path / "inline.json"
    inline.write_text(json.dumps({"targets": TARGETS, "request_pack": pack(case())}))
    code, _, err = run_cli(capsys, "list", "--config", inline, "--request-pack", path)
    assert code != 0 and "Do not combine an inline request_pack with --request-pack" in err
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"targets": TARGETS}))
    code, _, err = run_cli(capsys, "list", "--config", bare)
    assert code != 0 and "has no saved questions (request_pack)" in err and "--request-pack PATH" in err
    code, _, err = run_cli(capsys, "list", "--config", bare, "--request-pack", bare)
    assert code != 0 and "expected a request-pack JSON object" in err
    code, _, err = run_cli(capsys, "list", "--config", tmp_path / "missing.json", "--request-pack", path)
    assert code != 0 and "config file not found" in err


def test_cli_edits_config_json_and_keeps_other_keys(tmp_path, capsys, monkeypatch):
    path = tmp_path / "config.json"
    values = {"targets": [{"name": "local"}], "request_pack": pack(case(), variant("orphan", parent="gone"))}
    path.write_text(json.dumps(values))
    source = ("--config", path)
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"max_tokens": 5})))
    code, out, err = run_cli(capsys, "make-variant", *source, "--case", "refund", "--from", "-", "--include-in-runs")
    assert code == 0 and out.strip() == "Saved refund.v2 (variant of refund): output limit changed"
    assert "parent 'gone' not found; imported as an ordinary question." in err
    saved = json.loads(path.read_text())
    assert saved["targets"] == [{"name": "local"}]
    assert [item.get("parent") for item in saved["request_pack"]["cases"]] == [None, None, "refund"]
    code, _, err = run_cli(capsys, "make-variant", *source, "--case", "refund", "--from", "-")
    assert code != 0
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    code, _, err = run_cli(capsys, "make-variant", *source, "--case", "refund", "--from", "-")
    assert code != 0 and "No changes from refund" in err
    code, out, _ = run_cli(capsys, "remove", *source, "--case", "orphan", "--case", "refund.v2", "--case", "orphan")
    assert code == 0 and out.strip() == "Removed orphan, refund.v2"
    saved = json.loads(path.read_text())
    assert saved["targets"] == [{"name": "local"}]
    assert [item["fixture_id"] for item in saved["request_pack"]["cases"]] == ["refund"]
    # Removing every question empties the list, as in the web UI.
    code, out, err = run_cli(capsys, "remove", *source, "--case", "refund")
    assert code == 0 and out.strip() == "Removed refund", err
    saved = json.loads(path.read_text())
    assert saved["targets"] == [{"name": "local"}] and saved["request_pack"] is None


def test_cli_remove_every_question_empties_a_request_pack_file(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(case(), variant())))
    source = ("--config", settings, "--request-pack", path)
    code, out, err = run_cli(capsys, "remove", *source, "--case", "refund", "--case", "refund.v2")
    assert code == 0 and out.strip() == "Removed refund, refund.v2", err
    assert json.loads(path.read_text()) == {"version": 1, "cases": []}
    code, out, _ = run_cli(capsys, "list", *source)
    assert code == 0 and out == ""
    from giraffe.paste_request import QuestionFile
    assert QuestionFile(settings, str(path)).cases == []


def test_cli_writes_through_a_symlinked_request_pack_and_keeps_its_mode(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    (tmp_path / "real").mkdir()
    real = tmp_path / "real" / "pack.json"
    real.write_text(json.dumps(pack(case(), variant())))
    real.chmod(0o640)
    link = tmp_path / "pack.json"
    link.symlink_to("real/pack.json")
    code, _, err = run_cli(capsys, "note", "--config", settings, "--request-pack", link,
                           "--case", "refund.v2", "--text", "linked")
    assert code == 0, err
    assert link.is_symlink() and os.readlink(link) == "real/pack.json"
    assert json.loads(real.read_text())["cases"][1]["note"] == "linked"
    assert stat.S_IMODE(real.stat().st_mode) == 0o640


def test_cli_lists_but_does_not_rewrite_a_yaml_config(tmp_path, capsys):
    path = tmp_path / "giraffe.yaml"
    path.write_text("# my settings\ntargets: [{name: local}]\nrequest_pack:\n  version: 1\n  cases:\n"
                    "    - fixture_id: refund\n      messages: [{role: user, content: 'Refund?'}]\n"
                    "      scorer: exact\n      expected: 'Yes'\n"
                    "    - fixture_id: refund.v2\n      parent: refund\n"
                    "      messages: [{role: user, content: 'Refund now?'}]\n      scorer: exact\n      expected: 'Yes'\n")
    before = path.read_bytes()
    code, out, _ = run_cli(capsys, "list", "--config", path)
    assert code == 0 and out.splitlines() == ["refund", "  refund.v2 · variant of refund · Include in runs: off",
                                              "    Changes: message [0] edited"]
    for arguments in (("rename", "--case", "refund", "--new-name", "money"), ("remove", "--case", "refund.v2"),
                      ("note", "--case", "refund.v2", "--text", "x"),
                      ("include-in-runs", "--case", "refund.v2", "--state", "on"),
                      ("make-variant", "--case", "refund", "--from", path)):
        code, _, err = run_cli(capsys, arguments[0], "--config", path, *arguments[1:])
        assert code != 0
        # Each error names a route that works: --request-pack cannot be combined with the inline questions.
        assert ("Saving rewrites the configuration file, which must be JSON; pass --output PATH to write the "
                "configuration with its saved questions to a JSON file instead") in err
        code, _, err = run_cli(capsys, arguments[0], "--config", path, "--request-pack", tmp_path / "pack.json",
                               *arguments[1:])
        assert code != 0 and "pass --output PATH to write the configuration with its saved questions" in err
    assert path.read_bytes() == before


def test_cli_variant_actions_write_a_yaml_config_to_output(tmp_path, capsys):
    path = tmp_path / "giraffe.yaml"
    path.write_text("targets: [{name: local, url: 'http://localhost', model: test}]\nrequest_pack:\n  version: 1\n"
                    "  cases:\n    - fixture_id: refund\n      messages: [{role: user, content: 'Refund?'}]\n"
                    "      scorer: none\n")
    before = path.read_bytes()
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps({"messages": [{"role": "user", "content": "Refund now?"}]}))
    output = tmp_path / "giraffe.json"
    code, out, err = run_cli(capsys, "make-variant", "--config", path, "--output", output,
                             "--case", "refund", "--from", edited)
    assert code == 0 and out.strip() == "Saved refund.v2 (variant of refund): message [0] edited", err
    assert path.read_bytes() == before
    saved = json.loads(output.read_text())
    assert saved["targets"] == [{"name": "local", "url": "http://localhost", "model": "test"}]
    assert [item.get("parent") for item in saved["request_pack"]["cases"]] == [None, "refund"]
    # Later commands edit the written JSON configuration.
    for arguments in (("note", "--case", "refund.v2", "--text", "x"),
                      ("include-in-runs", "--case", "refund.v2", "--state", "on")):
        code, _, err = run_cli(capsys, arguments[0], "--config", output, *arguments[1:])
        assert code == 0, err
    assert json.loads(output.read_text())["request_pack"]["cases"][1] | {"note": "x", "include_in_runs": True} == \
        json.loads(output.read_text())["request_pack"]["cases"][1]
    for arguments in (("rename", "--case", "refund", "--new-name", "money"), ("remove", "--case", "refund")):
        target = tmp_path / f"{arguments[0]}.json"
        code, _, err = run_cli(capsys, arguments[0], "--config", path, "--output", target, *arguments[1:])
        assert code == 0, err
    assert [item["fixture_id"] for item in json.loads((tmp_path / "rename.json").read_text())["request_pack"]["cases"]] \
        == ["money"]
    assert json.loads((tmp_path / "remove.json").read_text())["request_pack"] is None
    assert path.read_bytes() == before
    # --output only creates a file: an existing one is refused untouched, pointing at --config.
    written = output.read_bytes()
    code, _, err = run_cli(capsys, "note", "--config", path, "--output", output, "--case", "refund", "--text", "y")
    assert code != 0 and f"Configuration already exists: {output}" in err and f"pass --config {output}" in err
    assert output.read_bytes() == written
    code, _, err = run_cli(capsys, "note", "--config", path, "--output", output, "--request-pack", edited,
                           "--case", "refund.v2", "--text", "x")
    assert code != 0 and "Pass --request-pack or --output, not both" in err


def test_validate_counts_only_questions_that_run(tmp_path, capsys):
    path = tmp_path / "config.json"
    values = config([case(), variant(), variant("refund.v3", content="3"),
                     variant("refund.v4", content="4", include_in_runs=True)]).model_dump(mode="json")
    path.write_text(json.dumps(values))
    assert main(["validate", "--config", str(path)]) == 0
    assert "Request pack: 2 cases (2 question variants left out of runs)" in capsys.readouterr().out.splitlines()
    values["request_pack"]["cases"] = values["request_pack"]["cases"][:2]
    path.write_text(json.dumps(values))
    assert main(["validate", "--config", str(path)]) == 0
    assert "Request pack: 1 cases (1 question variant left out of runs)" in capsys.readouterr().out.splitlines()
    values["request_pack"]["cases"][1]["include_in_runs"] = True
    path.write_text(json.dumps(values))
    assert main(["validate", "--config", str(path)]) == 0
    assert "Request pack: 2 cases" in capsys.readouterr().out.splitlines()


# Web endpoints

@WEB_REALTIME
@pytest.mark.usefixtures("local_tokenizer")
async def test_web_question_endpoints(tmp_path, monkeypatch):
    async with browser(tmp_path) as client:
        changes = await client.post("/api/questions/changes", json={
            "parent": case(), "variant": {**case(), "messages": [{"role": "user", "content": ""}]}})
        assert changes.status_code == 200
        assert changes.json()["summary"] == ["message [0] edited", "message [1] removed"]
        made = await client.post("/api/questions/make-variant",
                                 json={"request_pack": pack(case(), variant(note="n")), "fixture_id": "refund.v2"})
        assert made.status_code == 200
        item = made.json()["item"]
        assert item["fixture_id"] == "refund.v3" and item["parent"] == "refund.v2"
        assert "note" not in item and not item.get("include_in_runs")
        tool_draft = await client.post("/api/questions/make-variant",
                                       json={"request_pack": pack(tool_case()), "fixture_id": "order"})
        assert tool_draft.status_code == 200
        assert tool_draft.json()["item"]["tools"] == TOOLS
        assert tool_draft.json()["item"]["messages"] == tool_case()["messages"]
        tool_changes = await client.post("/api/questions/changes", json={
            "parent": tool_case(), "variant": {**tool_draft.json()["item"], "tools": None,
                                               "messages": [*tool_case()["messages"][:2], {**RESULT, "content": "x"}]}})
        assert tool_changes.json()["summary"] == ["tool result [2] edited", "message [3] removed", "tools changed"]
        unknown = await client.post("/api/questions/make-variant",
                                    json={"request_pack": pack(case()), "fixture_id": "nope"})
        assert unknown.status_code == 422 and unknown.json()["detail"] == "No saved question named 'nope'"
        # A big question's draft opens; size is checked when the edited variant is saved.
        big = await client.post("/api/questions/make-variant", json={"request_pack": pack(big_case()),
                                                                     "fixture_id": "big"})
        assert big.status_code == 200 and big.json()["item"]["fixture_id"] == "big.v2"
        monkeypatch.setattr(qv, "MAX_REQUEST_PACK_CASES", 1)
        full = await client.post("/api/questions/make-variant", json={"request_pack": pack(case()), "fixture_id": "refund"})
        assert full.status_code == 422
        assert full.json()["detail"] == "Cannot make variant: Saved questions would hold 2 of 1 allowed questions."
        removed = await client.post("/api/questions/remove", json={"request_pack": pack(case(), variant()),
                                                                   "fixture_ids": ["refund"]})
        assert removed.status_code == 200
        assert removed.json()["request_pack"]["cases"][0]["fixture_id"] == "refund.v2"
        assert "parent" not in removed.json()["request_pack"]["cases"][0]
        empty = await client.post("/api/questions/remove", json={"request_pack": pack(case()), "fixture_ids": ["refund"]})
        assert empty.json() == {"request_pack": None}
        relinked = await client.post("/api/questions/remove", json={
            "request_pack": pack(case(), variant(), variant("refund.v3", parent="refund.v2", content="Can I get a refund?")),
            "fixture_ids": ["refund.v2"]})
        assert relinked.status_code == 200
        assert relinked.json()["request_pack"]["cases"][1]["parent"] == "refund"



def test_cli_answer_check_refuses_a_variant_identical_to_its_parent(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(case(), variant(content="Can I get a refund?", scorer="contains"))))
    before = path.read_bytes()
    code, _, err = run_cli(capsys, "answer-check", "--config", settings, "--request-pack", path,
                           "--case", "refund.v2", "--scorer", "exact", "--expected", "Yes")
    assert code != 0 and "No changes from refund" in err
    assert path.read_bytes() == before


def test_cli_saves_whole_numbers_as_the_web_ui_does(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(case())))
    edited = tmp_path / "edited.json"
    edited.write_text('{"options": {"temperature": 0.0, "top_p": 0.5}}')
    code, _, err = run_cli(capsys, "make-variant", "--config", settings, "--request-pack", path,
                           "--case", "refund", "--from", edited)
    assert code == 0, err
    saved = json.loads(path.read_text())
    assert saved["cases"][1]["options"] == {"temperature": 0, "top_p": 0.5}
    assert '"temperature": 0,' in path.read_text()
    # The web UI saves JSON.parse('0.0') as 0: both give the same pack identity.
    ui = qv.make_variant(pack(case()), "refund", edits={"options": {"temperature": 0, "top_p": 0.5}})
    assert pack_identity(config(saved["cases"])) == pack_identity(config(ui["cases"]))


def test_ui_config_prints_missing_parent_warnings(tmp_path, capsys, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"targets": TARGETS, "request_pack": pack(case(), variant("orphan", parent="gone"))}))

    def create_app(**kwargs):
        raise ValueError("stopped before serving")

    monkeypatch.setattr("giraffe.web.create_app", create_app)
    monkeypatch.setattr("giraffe.cli.socket.socket", lambda *args: __import__("contextlib").nullcontext(
        type("Listener", (), {"setsockopt": lambda *a: None, "bind": lambda *a: None, "listen": lambda *a: None})()))
    assert main(["ui", "--config", str(path), "--no-browser", "--port", "8765", "--runs-dir", str(tmp_path)]) != 0
    assert ("Warning: Question 'orphan': parent 'gone' not found; imported as an ordinary question."
            in capsys.readouterr().err)


def test_cli_make_variant_keeps_untouched_questions_values(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    untouched = case("other", options={"temperature": 1.0})
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(untouched, case())))
    before = pack_identity(config([untouched, case()]))
    edited = tmp_path / "edited.json"
    edited.write_text('{"options": {"temperature": 0.0}}')
    code, _, err = run_cli(capsys, "make-variant", "--config", settings, "--request-pack", path,
                           "--case", "refund", "--from", edited)
    assert code == 0, err
    saved = json.loads(path.read_text())
    assert '"temperature": 1.0' in path.read_text() and saved["cases"][2]["options"] == {"temperature": 0}
    # A baseline made before the variant stays comparable: the untouched questions keep their identity.
    assert pack_identity(config(saved["cases"][:2])) == before
    code, _, err = run_cli(capsys, "note", "--config", settings, "--request-pack", path,
                           "--case", "refund.v2", "--text", "colder")
    assert code == 0 and '"temperature": 1.0' in path.read_text(), err


def test_cli_answer_check_saves_whole_numbers_only_in_the_edited_question(tmp_path, capsys):
    settings = tmp_path / "giraffe.yaml"
    settings.write_text("targets:\n  - name: local\n    url: http://localhost\n    model: test\n")
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack(case("other", options={"temperature": 1.0}), case())))
    schema = tmp_path / "schema.json"
    schema.write_text('{"type": "object"}')
    code, _, err = run_cli(capsys, "answer-check", "--config", settings, "--request-pack", path,
                           "--case", "refund", "--scorer", "json", "--expected", '{"days": 30.0}', "--schema", schema)
    assert code == 0, err
    saved = json.loads(path.read_text())
    assert saved["cases"][1]["expected"] == {"days": 30} and '"days": 30\n' in path.read_text()
    assert '"temperature": 1.0' in path.read_text()
