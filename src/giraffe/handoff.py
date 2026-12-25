"""Portable, copyable CLI commands for an already configured run."""

from __future__ import annotations

import os
import re
import shlex
import subprocess

from giraffe.models import RunConfig, RunReport


POWERSHELL = os.name == "nt"


def powershell_literal(value: str) -> str:
    # PowerShell recognizes typographic apostrophes as string delimiters too.
    return "'" + re.sub("['‘’‚‛]", lambda m: m[0] * 2, value) + "'"


def shell_word(value: str) -> str:
    """Quote one argument for the shell used by this Giraffe installation."""
    if not POWERSHELL:
        return shlex.quote(value)
    if re.fullmatch(r"[a-zA-Z0-9_./:\\=-]+", value):
        return value
    if '"' in value:
        # Windows PowerShell 5.1 builds a single native command line. Modern
        # PowerShell passes argv directly unless the caller selected Legacy.
        legacy = subprocess.list2cmdline([value])
        return (f"$(if ($PSVersionTable.PSVersion -lt [version]'7.3' -or "
                f"$PSNativeCommandArgumentPassing -eq 'Legacy') {{ {powershell_literal(legacy)} }} "
                f"else {{ {powershell_literal(value)} }})")
    return powershell_literal(value)


def run_program(restart_target: str | None) -> str:
    if restart_target is None:
        return "giraffe run"
    if POWERSHELL:
        return "giraffe cold-start " + shell_word("--restart=" + restart_target)
    return "giraffe cold-start --restart=" + shell_word(restart_target)


def powershell_config_script(config: str, baseline: str | None = None) -> tuple[str, str]:
    """Surround the invocation with private temp files written as UTF-8 without a BOM.

    JSON escapes embedded newlines, so its data cannot begin a line with the
    closing here-string delimiter. File IO avoids the native pipe code page
    changing non-ASCII config or evidence on Windows PowerShell.
    """
    files = [("giraffeConfig", config)]
    if baseline is not None:
        files.append(("giraffeBaseline", baseline))
    before = ["& {", "  $ErrorActionPreference = 'Stop'", "  $PSNativeCommandUseErrorActionPreference = $false"]
    before.extend(f"  ${name} = $null" for name, _ in files)
    before.append("  try {")
    for name, payload in files:
        before.extend([f"    ${name} = [IO.Path]::GetTempFileName()",
                       f"    [IO.File]::WriteAllText(${name}, @'", payload, "'@)"])
    after = ["", "  } finally {"]
    after.extend(f"    if (${name}) {{ [IO.File]::Delete(${name}) }}" for name, _ in files)
    after.extend(["  }", "}", ""])
    return "\n".join(before) + "\n    ", "\n".join(after)


def heredoc_delimiter(label: str, payload: str) -> str:
    """Keep data from ever closing its own quoted here-document."""
    base = f"GIRAFFE_{label}_EOF"
    delimiter = base
    lines = set(payload.splitlines())
    suffix = 0
    while delimiter in lines:
        suffix += 1
        delimiter = f"{base}_{suffix}"
    return delimiter


def cli_command(
    config: RunConfig,
    *,
    mode: str = "normal",
    restart_target: str | None = None,
    baseline: RunReport | None = None,
) -> str:
    """Return a copyable native shell command without creating files or processes."""
    if mode not in {"normal", "cold-start"}:
        raise ValueError("Unsupported run mode")
    if mode == "normal":
        if restart_target is not None or config.restart_target is not None:
            raise ValueError("Restart requires explicit cold-start mode and target")
    else:
        target = next((target for target in config.targets if target.name == restart_target), None)
        if target is None or not target.restart_command:
            raise ValueError("Cold start requires a named target with a restart command")
        if "\x00" in target.name:
            raise ValueError("Restart target must not contain a NUL character")
        if config.restart_target not in {None, restart_target}:
            raise ValueError("Restart targets must match")
    command = run_program(restart_target)
    config_json = config.model_dump_json(indent=2)
    if POWERSHELL:
        before, after = powershell_config_script(config_json, baseline.model_dump_json(indent=2) if baseline else None)
        command += " --config $giraffeConfig --output-format json"
        if baseline is not None:
            command += " --baseline $giraffeBaseline"
        return before + command + after
    command += " --config - --output-format json"
    config_delimiter = heredoc_delimiter("CONFIG", config_json)
    if baseline is None:
        return f"{command} <<'{config_delimiter}'\n{config_json}\n{config_delimiter}\n"

    baseline_json = baseline.model_dump_json(indent=2)
    baseline_delimiter = heredoc_delimiter("BASELINE", baseline_json)
    return (
        "(\n"
        '  giraffe_baseline=$(mktemp "${TMPDIR:-/tmp}/giraffe-baseline.XXXXXX") || exit 1\n'
        "  trap 'giraffe_status=$?; rm -f -- \"$giraffe_baseline\"; "
        "exit \"$giraffe_status\"' 0\n"
        f'  cat >"$giraffe_baseline" <<\'{baseline_delimiter}\' || exit 1\n'
        f"{baseline_json}\n{baseline_delimiter}\n"
        f'  {command} --baseline "$giraffe_baseline" <<\'{config_delimiter}\'\n'
        f"{config_json}\n{config_delimiter}\n"
        ")\n"
    )
