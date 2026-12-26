"""Validate the known fields in built-in question fragments."""

from string import Formatter


def fragment(text: str) -> str:
    """Read literal content and reject malformed or empty fragments."""
    return template(text)


def template(text: str, **fields: str) -> str:
    """Permit only the listed field names and format specifications."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Built-in question fragments must contain text")
    found = []
    for _, field, spec, conversion in Formatter().parse(text):
        if field is not None:
            if conversion is not None or field not in fields or fields[field] != spec:
                raise ValueError(f"Unsupported built-in question placeholder {field!r}")
            found.append(field)
    if sorted(found) != sorted(fields):
        raise ValueError("Built-in question template must contain each required field exactly once")
    return text
