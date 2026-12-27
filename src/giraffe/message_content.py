"""Chat message content: a string, or OpenAI-style parts that include inline images.

Image data is needed only to send the request. Everything saved, printed or shown to a
judge holds the omitted form: the media type, size and SHA-256 of the image file.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from array import array
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

_IMAGE_SHAPE = '{"type": "image_url", "image_url": {"url": "data:image/<type>;base64,<data>"}}'
_DATA_URL = re.compile(r"data:(image/[A-Za-z0-9.+-]+);base64,")
_OMITTED = re.compile(r"omitted:image/[A-Za-z0-9.+-]+;bytes=\d+;sha256=[0-9a-f]{64}")
IMAGE_DATA_OMITTED = "[image data omitted]"
# "+", "/" and "=" as JSON or a URL may escape them.
_ESCAPED_PLUS = re.compile(r"(?:\\{1,8}u00|%)2[bB]")
_ESCAPED_SLASH = re.compile(r"\\{1,8}/|(?:\\{1,8}u00|%)2[fF]")
_ESCAPED_PADDING = re.compile(r"(?:\\{1,8}u00|%)3[dD]")
_BASE64 = rf"(?:[A-Za-z0-9+/]|{_ESCAPED_PLUS.pattern}|{_ESCAPED_SLASH.pattern})"
_PADDING = rf"(?:=|{_ESCAPED_PADDING.pattern})"
_QUOTE_CHARS = 20  # Too many to match by chance. Padding counts.
# Text to look up in the image data: anything after a data URL prefix, or enough characters for a quote.
# Any other escape, such as a line break, is matched whole so that its letters are not read as image data.
_QUOTED_DATA = re.compile(rf"(?P<data>(?:(?P<url>(?<=;base64,){_BASE64}+)|{_BASE64}{{{_QUOTE_CHARS - 2},}}){_PADDING}{{0,2}})"
                          r"|\\{1,8}(?:u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|[a-z])|%[0-9a-fA-F]{2}")


def _image_file(url: str) -> tuple[str, bytes]:
    prefix = _DATA_URL.match(url)
    if prefix is None:
        raise ValueError("images must be embedded as data:image/<type>;base64,<data>; remote and other URLs are not supported")
    try:
        data = base64.b64decode(url[prefix.end():], validate=True)
    except (binascii.Error, ValueError):
        data = b""
    if not data:
        raise ValueError("image data must be non-empty, valid base64")
    return prefix[1], data


def _text_part(part: dict[str, Any]) -> str:
    if set(part) != {"type", "text"} or not isinstance(part["text"], str):
        raise ValueError('a text content part must be exactly {"type": "text", "text": "..."}')
    return part["text"]


def _check_image_part(part: dict[str, Any]) -> None:
    image = part.get("image_url")
    if (set(part) != {"type", "image_url"} or not isinstance(image, dict) or not {"url"} <= set(image) <= {"url", "detail"}
            or not all(isinstance(value, str) for value in image.values())):
        raise ValueError(f"an image content part must be {_IMAGE_SHAPE}, with an optional text detail beside url")
    if not _OMITTED.fullmatch(image["url"]):
        _image_file(image["url"])


def accepted_content(parts: list[Any]) -> str | list[dict[str, Any]]:
    """Parts that include an image, as given. Without one, the text of a single text part."""
    if not parts or any(not isinstance(part, dict) or part.get("type") not in ("text", "image_url") for part in parts):
        raise ValueError("message content parts must be text or image_url")
    if image_count(parts):
        for part in parts:
            _text_part(part) if part["type"] == "text" else _check_image_part(part)
        return parts
    if len(parts) > 1:
        raise ValueError("servers join content parts differently; combine them into one text")
    return _text_part(parts[0])


def content_text(content: Any) -> str:
    """The text of a message, without its images."""
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content if part["type"] == "text")
    return content or ""


def text_chars(content: Any) -> int:
    """The characters of text in a message, without the line breaks that content_text adds between parts."""
    return sum(len(part["text"]) for part in content if part["type"] == "text") if isinstance(content, list) else len(content or "")


def image_count(content: Any) -> int:
    return sum(part["type"] == "image_url" for part in content) if isinstance(content, list) else 0


def images_label(count: int) -> str:
    return f"{count} image{'' if count == 1 else 's'}"


def _omitted(url: str) -> str:
    if _OMITTED.fullmatch(url):
        return url
    media_type, data = _image_file(url)
    return f"omitted:{media_type};bytes={len(data)};sha256={hashlib.sha256(data).hexdigest()}"


def without_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages with image data replaced by its type, size and SHA-256. Text is unchanged."""
    return [{**message, "content": [
        {**part, "image_url": {**part["image_url"], "url": _omitted(part["image_url"]["url"])}}
        if part["type"] == "image_url" else part for part in message["content"]]}
        if image_count(message.get("content")) else message for message in messages]


def without_pack_images(config: dict[str, Any]) -> dict[str, Any]:
    """A dumped run configuration whose request pack holds no image data, whether or not the pack is in use."""
    pack = config.get("request_pack")
    if not pack or not pack.get("cases"):
        return config
    return {**config, "request_pack": {**pack, "cases": [
        {**case, "messages": without_images(case["messages"])} if "messages" in case else case
        for case in pack["cases"]]}}


def images_omitted(content: Any) -> bool:
    """Whether the content comes from a saved run, which does not keep image data."""
    return image_count(content) > 0 and any(
        part["type"] == "image_url" and _OMITTED.fullmatch(part["image_url"]["url"]) for part in content)


class ImageData:
    """The base64 data of the images a run sends, prepared for looking up text in it.

    Every response is looked up while other requests are being timed, so the time may depend only on the length of
    the response. An index holds the position of every 20 characters that start at a multiple of 4, as base64 is
    written in groups of 4. Any 23 characters of an image contain such a part. The index takes about twice the
    memory of the images."""

    def __init__(self, images: list[str]):
        self._data = "\n".join(images)
        self._beginnings = {image[:size] for image in images for size in range(1, _QUOTE_CHARS)}
        # A hash table with open addressing: one more than each position, or 0 in a free place.
        self._index = array("I", bytes(4 * (len(self._data) // 2 + 1)))
        begin = 0
        for image in images:
            for at in range(begin, begin + len(image) - _QUOTE_CHARS + 1, 4):
                place, known = self._look_up(self._data[at:at + _QUOTE_CHARS])
                if known < 0:
                    self._index[place] = at + 1
            begin += len(image) + 1

    def __bool__(self) -> bool:
        return bool(self._data)

    def _look_up(self, part: str) -> tuple[int, int]:
        """The place of these 20 characters in the index, and their first position in the data or -1."""
        index, data = self._index, self._data
        place = hash(part) % len(index)
        while entry := index[place]:
            if data.startswith(part, entry - 1):
                return place, entry - 1
            place = (place + 1) % len(index)
        return place, -1

    def quotes_in(self, text: str, *, after_url: bool = False) -> list[tuple[int, int]]:
        """The parts of the text that come from an image. Shorter ones count only as the beginning of a data URL."""
        if len(text) < _QUOTE_CHARS:
            return [(0, len(text))] if after_url and text in self._beginnings else []
        quotes: list[tuple[int, int]] = []
        start = end = 0
        while start <= len(text) - _QUOTE_CHARS:
            at = self._look_up(text[start:start + _QUOTE_CHARS])[1]
            if at < 0:
                start += 1
                continue
            stop = start + _shared_length(text, start, self._data, at)
            while start > end and at and text[start - 1] == self._data[at - 1]:
                start, at = start - 1, at - 1
            quotes.append((quotes.pop()[0] if quotes and start <= end else start, stop))
            # The same characters can be in several places, and another one may hold more of the text.
            start, end = max(start + 1, stop - _QUOTE_CHARS + 1), stop
        return quotes


def _shared_length(text: str, start: int, data: str, at: int) -> int:
    """How many characters are the same in both from these positions on."""
    size, step, limit = 0, 32, min(len(text) - start, len(data) - at)
    while size < limit:
        step = min(step, limit - size)
        if text[start + size:start + size + step] == data[at + size:at + size + step]:
            size, step = size + step, step * 2
        else:
            limit, step = size + step - 1, max(1, step // 2)
    return size


def image_data(messages: Iterable[dict[str, Any]]) -> ImageData:
    """The data of every different image in these messages."""
    return ImageData(list(dict.fromkeys(
        part["image_url"]["url"].partition(",")[2] for message in messages if image_count(message.get("content"))
        for part in message["content"] if part["type"] == "image_url")))


def without_quoted_images(value: Any, images: ImageData | None) -> Any:
    """Text or JSON a server returned, without data it quoted from these images. The rest is unchanged."""
    if not images or value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            name = new = without_quoted_images(key, images) if isinstance(key, str) else key
            number = 1
            while new in cleaned:  # Two keys can differ only in their image data. Keep both entries.
                number += 1
                new = f"{name} ({number})"
            cleaned[new] = without_quoted_images(item, images)
        return cleaned
    if isinstance(value, (list, tuple)):
        items = [without_quoted_images(item, images) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, BaseModel):
        return value.model_copy(update={name: without_quoted_images(getattr(value, name), images)
                                        for name in type(value).model_fields})
    if not isinstance(value, str) or len(value) < 20:  # Too short for a match or a data URL.
        return value

    def replace(match: re.Match[str]) -> str:
        if match["data"] is None:
            return match[0]
        characters = re.findall(f"{_BASE64}|{_PADDING}", match[0]) if "\\" in match[0] or "%" in match[0] else match[0]
        data = _ESCAPED_PADDING.sub("=", _ESCAPED_PLUS.sub("+", _ESCAPED_SLASH.sub("/", match[0])))
        kept, end = [], 0
        # Only what comes from the image: an answer can hold another file that starts with the same header.
        for start, stop in images.quotes_in(data, after_url=match["url"] is not None):
            kept += ["".join(characters[end:start]), IMAGE_DATA_OMITTED]
            end = stop
        return "".join([*kept, *characters[end:]])

    return _QUOTED_DATA.sub(replace, value)
