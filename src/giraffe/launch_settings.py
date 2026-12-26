"""Compare bounded launch settings as data, without interpreting or executing shell code."""

import json
import re
import shlex

from .caps import MAX_LAUNCH_ARGUMENTS, MAX_SANITIZE_KEY_CHARS, MAX_SANITIZE_STRING_CHARS


LAUNCH_FIELD = "serving.launch_arguments"
SETTING_FIELDS = {
    "--speculative-config": "extension.requested_speculative_config",
    "--max-num-seqs": "serving.max_num_seqs",
    "--max-num-batched-tokens": "serving.max_num_batched_tokens",
}
WHOLE_FIELD_WARNING = (
    "The whole serving.launch_arguments field was declared intended; additional changes "
    "within that field are not checked separately."
)
LAUNCH_SIZE_LIMIT = "[launch evidence exceeds size limit]"
LAUNCH_SIZE_WARNING = "Launch evidence reached the size limit; equivalence is unverified."
MASKED_CHANGE_WARNING = "Launch evidence differs and redaction prevents a full comparison."
REDACTED_LAUNCH_WARNING = "Launch evidence is redacted; its equivalence is unverified."
REDACTED_MODEL_WARNING = "The launch model operand is redacted; its equivalence is unverified."
REDACTED_POSITIONAL_WARNING = "Additional launch arguments are redacted; their equivalence is unverified."
TENSOR_PARALLEL_FLAG = "--tensor-parallel-size"
_TENSOR_PARALLEL_ALIAS = "-tp"
_SPECULATIVE_ALIAS = re.compile(r"^-sc(?=[.=]|$)")
_OPTION_NAME = re.compile(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*(?:\.[a-zA-Z0-9][a-zA-Z0-9_-]*)*")
BOOLEAN_FLAGS = {"--enable-prefix-caching", "--no-enable-prefix-caching", "--enforce-eager"}
SPECULATIVE_METHODS = {"eagle", "eagle3", "ngram", "mtp", "draft_model"}


def launch_option_name(name, *, vllm):
    """Return a safe option name, allowing vLLM's documented nested JSON keys."""
    if vllm and name == _TENSOR_PARALLEL_ALIAS:
        return TENSOR_PARALLEL_FLAG
    name = _SPECULATIVE_ALIAS.sub("--speculative-config", name)
    option = name.removesuffix("+") if vllm and "." in name else name
    if len(name) <= MAX_SANITIZE_KEY_CHARS and _OPTION_NAME.fullmatch(option):
        return name
    return None


def looks_like_launch_option(token, *, vllm):
    # Keep malformed option-like arguments separate so they cannot become another flag's value.
    return token.lstrip().startswith("--") or bool(_SPECULATIVE_ALIAS.match(token)) or (
        vllm and (token == _TENSOR_PARALLEL_ALIAS or token.startswith(_TENSOR_PARALLEL_ALIAS + "=")))


def positive_launch_integer(value):
    if not isinstance(value, str) or not value.isascii() or not value.isdigit():
        raise ValueError("unsupported integer")
    count = int(value)
    if count <= 0:
        raise ValueError("unsupported integer")
    return count


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _speculation(value, *, metadata=False):
    if metadata and value is None:
        return None
    if isinstance(value, str) and len(value) <= MAX_SANITIZE_STRING_CHARS:
        value = json.loads(value, object_pairs_hook=_unique_keys)
    allowed = {"method", "num_speculative_tokens", "k"} if metadata else {"method", "num_speculative_tokens"}
    if not isinstance(value, dict) or set(value) - allowed or value.get("method") not in SPECULATIVE_METHODS:
        raise ValueError("unsupported speculative configuration")
    if "k" in value and "num_speculative_tokens" in value:
        raise ValueError("ambiguous speculative token count")
    count = value.get("num_speculative_tokens", value.get("k"))
    if type(count) is not int or not 0 < count < 2**53:
        raise ValueError("unsupported speculative token count")
    return {"method": value["method"], "num_speculative_tokens": count}


def safe_speculation(value):
    """Retain only the supported non-secret representation; redact everything else."""
    try:
        return json.dumps(_speculation(value), sort_keys=True, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError):
        return "[redacted]"


def comparison_warnings(diff):
    """Also qualify old reports that predate launch_comparison."""
    warnings = list((diff.get("launch_comparison") or {}).get("warnings", []))
    intended = diff.get("intended_change")
    fields = intended if isinstance(intended, list) else [intended]
    if LAUNCH_FIELD in fields and WHOLE_FIELD_WARNING not in warnings:
        warnings.append(WHOLE_FIELD_WARNING)
    return warnings


def setting_change_text(row):
    before = json.dumps(row["baseline"], sort_keys=True)
    after = json.dumps(row["current"], sort_keys=True)
    scope = ("equivalence unverified" if row["change"] == "unverified"
             else "intended" if row["intended"] else "additional change")
    return f'{row["flag"]} ({row["source"]}): {before} → {after} ({row["change"]}; {scope})'


def _redacted(value):
    return (isinstance(value, str) and "[redacted]" in value
            or isinstance(value, list) and any(_redacted(item) for item in value))


def launch_evidence_at_limit(value):
    # Older reports sliced strings, individual tokens and argv at these caps.
    # Evidence exactly at a cap may therefore already contain a partial value.
    if isinstance(value, str):
        return len(value) >= MAX_SANITIZE_STRING_CHARS
    return isinstance(value, list) and (
        value == [LAUNCH_SIZE_LIMIT]
        or len(value) >= MAX_LAUNCH_ARGUMENTS
        or any(isinstance(arg, str) and len(arg) >= MAX_SANITIZE_STRING_CHARS for arg in value)
    )


def _parse(value, allowed_flags):
    """Return parsed settings, their order, parse warnings, and retained evidence warnings."""
    warnings, redactions, settings, order = [], [], {}, []
    if launch_evidence_at_limit(value):
        return None, [], [], [LAUNCH_SIZE_WARNING]
    try:
        args = shlex.split(value) if isinstance(value, str) else value
    except ValueError:
        args = None
    if launch_evidence_at_limit(args):
        return None, [], [], [LAUNCH_SIZE_WARNING]
    # Shell quoting can split a redaction marker across adjacent string fragments.
    has_redaction = _redacted(value if args is None else args)
    if args == ["[redacted]"]:
        return None, [], [], [REDACTED_LAUNCH_WARNING]
    if (not isinstance(args, list)
            or not all(isinstance(arg, str) for arg in args)
            or args[:2] != ["vllm", "serve"] or len(args) < 3
            or looks_like_launch_option(args[2], vllm=True)):
        return None, [], [
            "Individual launch comparison requires a bounded vllm serve command with a model operand."
        ], [REDACTED_LAUNCH_WARNING] if has_redaction else []
    settings["model operand"] = [args[2]]
    if _redacted(args[2]):
        redactions.append(REDACTED_MODEL_WARNING)
    index = 3
    while index < len(args):
        name, equals, value = args[index].partition("=")
        flag = launch_option_name(name, vllm=True)
        if flag is None:
            if _redacted(args[index]):
                redactions.append(REDACTED_POSITIONAL_WARNING)
            elif looks_like_launch_option(args[index], vllm=True):
                warnings.append(REDACTED_POSITIONAL_WARNING)
            else:
                warnings.append("Additional positional launch arguments are unverified.")
            index += 1
            continue
        if not equals:
            value = True
            if index + 1 < len(args) and not looks_like_launch_option(args[index + 1], vllm=True) and (
                    flag not in BOOLEAN_FLAGS or args[index + 1] != "[redacted]"):
                index += 1
                value = args[index]
        if flag in settings:
            warnings.append(f"Duplicate launch flag {flag}; precedence is unverified.")
        order.append(flag)
        retained_redaction = _redacted(value)
        if flag not in allowed_flags and flag != "--speculative-config":
            warnings.append(f"Unknown launch option {flag}; its value and effects are unverified.")
            value = "[redacted]"
        elif flag == "--config":
            warnings.append("Launch configuration-file merging and defaults are unverified.")
        elif flag in BOOLEAN_FLAGS and value is not True:
            warnings.append(f"Unsupported boolean representation for {flag}.")
        elif flag not in BOOLEAN_FLAGS and value is True:
            warnings.append(f"Missing launch value for {flag}.")
        if _redacted(value):
            (redactions if retained_redaction else warnings).append(
                f"The value of {flag} is redacted; equivalence is unverified.")
        else:
            try:
                if flag == "--speculative-config":
                    value = _speculation(value)
                elif flag in SETTING_FIELDS or flag == TENSOR_PARALLEL_FLAG:
                    value = positive_launch_integer(value)
                elif flag == "--gpu-memory-utilization":
                    if not isinstance(value, str):
                        raise ValueError("missing GPU memory utilization")
                    value = float(value)
                    if not 0 <= value <= 1:
                        raise ValueError("unsupported GPU memory utilization")
            except (ValueError, TypeError, RecursionError):
                value = "[redacted]"
                warnings.append(f"Unsupported or redacted value for {flag}; equivalence is unverified.")
        settings.setdefault(flag, []).append(value)
        index += 1
    if {"--enable-prefix-caching", "--no-enable-prefix-caching"} <= settings.keys():
        warnings.append("Competing prefix-caching flags; precedence is unverified.")
    if has_redaction and not redactions:
        redactions.append(REDACTED_LAUNCH_WARNING)
    parsed = {flag: values[0] if len(values) == 1 else values for flag, values in settings.items()}
    return parsed, order, warnings, redactions


def _sources(snapshot, field):
    row = snapshot.get("fields", {}).get(field) or {}
    return {key: value for key, value in row.items() if isinstance(value, dict)}


def requested_speculation(deployment):
    """Return the one readable recorded request, and whether an option is recorded without one."""
    snapshot, declared, launched = deployment or {}, [], []

    def read(value, **kwargs):
        try:
            return _speculation(value, **kwargs)
        except (ValueError, TypeError, RecursionError):
            return None

    for row in _sources(snapshot, SETTING_FIELDS["--speculative-config"]).values():
        if row.get("value") is not None:
            declared.append(read(row["value"], metadata=True))
    for row in _sources(snapshot, LAUNCH_FIELD).values():
        args = row.get("value")
        try:
            args = shlex.split(args) if isinstance(args, str) else args
        except ValueError:
            launched.append(None)
            continue
        options = [str(arg).partition("=") for arg in args] if isinstance(args, list) else []
        # "--specu" also covers the shortened forms of --speculative-config that vLLM's parser accepts.
        options = [(name.replace("_", "-"), value) for name, _, value in options
                   if name.replace("_", "-").startswith(("--specu", "--spec-"))]
        # vLLM rejects a --spec-* option that repeats a config key, so beside a config it changes nothing read here.
        configs = [read(value) if name == "--speculative-config" else None
                   for name, value in options if name.startswith("--specu")]
        # One unreadable option may override the readable ones in the same command, but says nothing about another source.
        launched += [None] if options and (not configs or None in configs) else configs
    # Only a readable declaration can settle an unreadable fact, and never against another readable one.
    facts = declared + launched
    readable = [value for value in facts if value]
    settled = any(declared) or None not in facts
    request = readable[0] if readable and settled and all(value == readable[0] for value in readable) else None
    return request, bool(facts) and request is None


def _same_context(before, after, *, allow_metadata_file_provenance=False):
    provenance = (before.get("provenance"), after.get("provenance"))
    user_declared_provenances = ("user-supplied", "user-supplied metadata file")
    return (provenance[0] == provenance[1]
            or allow_metadata_file_provenance
            and all(value in user_declared_provenances for value in provenance)) and all(
        before.get(key) == after.get(key) for key in ("scope", "status"))


def _with_legacy_speculation_redacted(before, after):
    redacted = "--speculative-config=[redacted]"
    if not isinstance(before, list) or before.count(redacted) != 1 or not isinstance(after, list):
        return None
    positions = [index for index, arg in enumerate(after)
                 if isinstance(arg, str) and arg.startswith("--speculative-config=")]
    if len(positions) != 1:
        return None
    index = positions[0]
    try:
        _speculation(after[index].partition("=")[2])
    except (ValueError, TypeError, RecursionError):
        return None
    restored = list(after)
    restored[index] = redacted
    return restored


def compare_launch_settings(current, baseline, intended, allowed_flags, *, masked_launch_change=False):
    """Return the comparison, covered whole fields, and observed additional settings."""
    declared = {flag for flag in SETTING_FIELDS if f"{LAUNCH_FIELD}.{flag}" in intended}
    whole_field = LAUNCH_FIELD in intended
    result = {"status": "not_requested", "settings": [], "warnings": []}
    if whole_field:
        result.update(status="whole_field", warnings=[WHOLE_FIELD_WARNING])
    unsupported = [field for field in intended if isinstance(field, str)
                   and field.startswith(LAUNCH_FIELD + ".")
                   and field not in {f"{LAUNCH_FIELD}.{flag}" for flag in SETTING_FIELDS}]
    if unsupported:
        result.update(status="unverified", warnings=result["warnings"] + [
            "Unsupported individual launch setting declaration; equivalence is unverified."])
    if masked_launch_change and any(intended) and (not whole_field or declared or unsupported):
        result["warnings"].append(MASKED_CHANGE_WARNING)
    before, after = _sources(baseline, LAUNCH_FIELD), _sources(current, LAUNCH_FIELD)
    legacy_redacted_args = {
        source: _with_legacy_speculation_redacted(before[source].get("value"), after[source].get("value"))
        for source in before.keys() & after.keys()
    } if not declared and not whole_field else {}
    if not declared and not any(value is not None for value in legacy_redacted_args.values()):
        check_redaction = not whole_field and any(intended)
        for row in (*before.values(), *after.values()):
            value = row.get("value")
            if check_redaction:
                # Masked values cannot establish equivalence, even for identical retained commands.
                _, _, _, evidence_warnings = _parse(value, allowed_flags)
                result["warnings"].extend(evidence_warnings)
            elif launch_evidence_at_limit(value):
                result["warnings"].append(LAUNCH_SIZE_WARNING)
        result["warnings"] = list(dict.fromkeys(result["warnings"]))
        if result["warnings"] and result["warnings"] != [WHOLE_FIELD_WARNING]:
            result["status"] = "unverified"
        return result, set(), False
    result["status"] = "checked"
    covered, parsed, extra = set(), {}, False
    comparable = bool(before and after and before.keys() == after.keys())
    for source in sorted(before.keys() | after.keys()):
        old, new = before.get(source, {}), after.get(source, {})
        left, left_order, old_warnings, old_evidence = _parse(old.get("value"), allowed_flags)
        right, right_order, new_warnings, new_evidence = _parse(new.get("value"), allowed_flags)
        result["warnings"].extend(old_warnings + old_evidence + new_warnings + new_evidence)
        parsed[source] = (left, right)
        if not _same_context(old, new):
            comparable = False
            result["warnings"].append("Launch evidence provenance, scope or status changed; equivalence is unverified.")
        if left is None or right is None:
            comparable &= (
                not declared and old.get("value") == new.get("value")
                and LAUNCH_SIZE_WARNING not in old_evidence and LAUNCH_SIZE_WARNING not in new_evidence
            )
            continue
        if [flag for flag in left_order if flag in right] != [flag for flag in right_order if flag in left]:
            result["warnings"].append("Launch argument order changed; precedence is unverified.")
        for flag in sorted(left.keys() | right.keys()):
            if flag in left and flag in right and left[flag] == right[flag]:
                continue
            change = ("added" if flag not in left else "removed" if flag not in right
                      else "unverified" if _redacted(left[flag]) or _redacted(right[flag]) else "changed")
            is_intended = flag in declared or whole_field
            result["settings"].append({"flag": flag, "source": source, "change": change,
                                       "baseline": left.get(flag), "current": right.get(flag),
                                       "intended": is_intended})
            extra |= not is_intended and change != "unverified"
    if comparable:
        if declared or (not masked_launch_change and all(
                old.get("value") == after[source].get("value")
                or old.get("value") == legacy_redacted_args.get(source)
                for source, old in before.items())):
            covered.add(LAUNCH_FIELD)
    else:
        result["warnings"].append("Launch evidence is missing or not comparable in both runs.")
    for flag in declared:
        field = SETTING_FIELDS[flag]
        old_meta, new_meta = _sources(baseline, field), _sources(current, field)
        if not old_meta and not new_meta:
            continue
        equivalent = comparable
        for source in old_meta.keys() | new_meta.keys():
            old, new = old_meta.get(source), new_meta.get(source)
            if old is not None and new is not None:
                equivalent &= _same_context(old, new)
            for row, command, launch in zip(
                    (old, new), parsed.get(source, (None, None)),
                    (before.get(source, {}), after.get(source, {})), strict=True):
                if row is None:
                    continue
                equivalent &= "value" in row and _same_context(
                    row, launch, allow_metadata_file_provenance=True)
                value = row.get("value")
                try:
                    if flag == "--speculative-config":
                        value = _speculation(value, metadata=True)
                    elif value is not None and (type(value) is not int or value <= 0):
                        raise ValueError("unsupported metadata integer")
                    equivalent &= command is not None and value == command.get(flag)
                except (ValueError, TypeError, RecursionError):
                    equivalent = False
        if equivalent:
            covered.add(field)
        else:
            result["warnings"].append(f"Launch/metadata equivalence for {field} could not be established.")
    result["warnings"] = list(dict.fromkeys(result["warnings"]))
    if result["warnings"]:
        result["status"] = ("whole_field" if whole_field and result["warnings"] == [WHOLE_FIELD_WARNING]
                            else "unverified")
    return result, covered, extra
