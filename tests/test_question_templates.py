"""Built-in question templates accept only the arguments supplied by their owner."""

import runpy

import pytest

from giraffe import question_data, workloads
from giraffe.question_templates import fragment, template


@pytest.mark.parametrize("pattern", [
    "Session_{index:04d}",
    "Session_{index:04d}_{other}",
    "Session_{index:04d}_{mode!r}",
    "Session_{index:04d}_{mode.name}",
    "Session_{index:{mode}}_{mode}",
    "Session_{index:03d}_{mode}",
    "Session_{index:04d}_{mode}{mode}",
])
def test_templates_require_known_placeholders(pattern):
    with pytest.raises(ValueError, match="Built-in question|built-in question"):
        template(pattern, index="04d", mode="")


@pytest.mark.parametrize("text", ["", " \n", None, 17])
def test_fragments_require_nonempty_text(text):
    with pytest.raises(ValueError, match="must contain text"):
        fragment(text)


def test_literal_fragments_reject_placeholders():
    with pytest.raises(ValueError, match="Unsupported built-in question placeholder"):
        fragment(" The box is {unknown}.")


def test_packaged_prefix_instruction_does_not_change_long_consistency(monkeypatch):
    original = question_data.data

    def changed(name):
        source = original(name)
        if name == "prefix.json":
            source["instruction"] = "\nReturn {label}."
        return source

    monkeypatch.setattr(question_data, "data", changed)
    variant = runpy.run_path(workloads.__file__)
    assert variant["label_prompt"](96).endswith("\nReturn K7P4.")
    assert variant["consistency_text"]("long", 0, 1024) == workloads.consistency_text("long", 0, 1024)
