"""Private associations between public checks and their workload owners."""

from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class CheckDefinition:
    id: str
    work: tuple[str, ...]
    evaluation_family: str
    settings_fields: tuple[str, ...] = ()


# Work lists the providers that can serve a check. Each provider keeps its own
# enablement rules and order, including the built-in/pack choice for correctness.
# Keep settings-bearing entries in the order used by the manifest and reports.
_CHECK_DEFINITIONS = (
    CheckDefinition("access", ("initial",), "responses"),
    CheckDefinition("serving", ("initial", "warm"), "responses"),
    CheckDefinition("first_output", ("initial", "warm"), "responses"),
    CheckDefinition("generation", ("initial", "generation"), "responses"),
    CheckDefinition("context", ("context",), "context"),
    CheckDefinition("correctness", ("correctness", "pack_control", "pack_loaded"), "answers"),
    CheckDefinition("json", ("json",), "answers"),
    CheckDefinition("cancellation", ("cancellation",), "stress"),
    CheckDefinition("recovery", ("recovery",), "stress"),
    CheckDefinition("gpu", ("gpu",), "stress"),
    CheckDefinition("prefix", ("prefix",), "stress", ("prefix",)),
    CheckDefinition("prefill", ("prefill",), "stress", ("prefill",)),
    CheckDefinition("sessions", ("sessions",), "interactions", ("sessions",)),
    CheckDefinition("multi_user", ("multi_user",), "interactions", ("multi_user",)),
    CheckDefinition("gateway_access", ("gateway_access",), "gateway", ("gateway_access",)),
    CheckDefinition("gateway_policy", ("gateway_policy",), "gateway", ("gateway_policy",)),
    CheckDefinition("gateway_attribution", ("gateway_attribution",), "gateway", ("gateway_attribution",)),
    CheckDefinition("consistency", ("consistency",), "interactions", ("consistency",)),
    CheckDefinition("tools", ("tools",), "interactions",
                    ("tool_calling", "forced_tool_diagnostic", "tool_checks")),
    CheckDefinition("load", ("load_test",), "stress", ("load_test",)),
    CheckDefinition("knee", ("knee",), "stress"),
    CheckDefinition("scale_down", ("scale_down",), "stress", ("scale_down",)),
)


def _index_checks(definitions: tuple[CheckDefinition, ...]) -> MappingProxyType[str, CheckDefinition]:
    indexed = {check.id: check for check in definitions}
    if len(indexed) != len(definitions):
        raise ValueError("Duplicate check ID in the check catalog")
    return MappingProxyType(indexed)


CHECK_CATALOG = _index_checks(_CHECK_DEFINITIONS)


def selected_work(checks: Iterable[str]) -> frozenset[str]:
    """Find shared providers without imposing any order on dispatch."""
    return frozenset(work for check in checks for work in CHECK_CATALOG[check].work)
