"""Chat message content: a string, or OpenAI-style parts that include inline images.

Image data is needed only to send the request. Everything saved, printed or shown to a
judge holds the omitted form: the media type, size and SHA-256 of the image file.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

_IMAGE_SHAPE = '{"type": "image_url", "image_url": {"url": "data:image/<type>;base64,<data>"}}'
_DATA_URL = re.compile(r"data:(image/[A-Za-z0-9.+-]+);base64,")
_OMITTED = re.compile(r"omitted:image/[A-Za-z0-9.+-]+;bytes=\d+;sha256=[0-9a-f]{64}")
IMAGE_DATA_OMITTED = "[image data omitted]"
# "+" and "/" as JSON or a URL may escape them.
_ESCAPED_PLUS = re.compile(r"(?:\\{1,8}u00|%)2[bB]")
_ESCAPED_SLASH = re.compile(r"\\{1,8}/|(?:\\{1,8}u00|%)2[fF]")
_BASE64 = rf"(?:[A-Za-z0-9+/]|{_ESCAPED_PLUS.pattern}|{_ESCAPED_SLASH.pattern})"
# Text to look up in the image data: anything after a data URL prefix, or 20 characters, which cannot match by chance.
# Any other escape, such as a line break, is matched whole so that its letters are not read as image data.
_QUOTED_DATA = re.compile(rf"(?P<data>(?:(?<=;base64,){_BASE64}+|{_BASE64}{{20,}})={{0,2}})"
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

    Every response is searched while other requests are being timed, so a lookup must not read all images.
    A bitmap of their 8-character pieces rules out nearly all other text, such as hashes and paths. It takes at
    most as much memory as the images."""

    def __init__(self, images: list[str]):
        self._images = images
        pieces = sum(len(image) // 8 for image in images)
        self._mask = (1 << (32 * pieces).bit_length()) - 1  # 32 to 64 bits for each piece, of which 4 are set.
        self._bitmap = bytearray((self._mask >> 3) + 1)
        for image in images:
            for start in range(0, len(image) - 7, 8):
                for bit in self._bits(image[start:start + 8]):
                    self._bitmap[bit >> 3] |= 1 << (bit & 7)

    def __bool__(self) -> bool:
        return bool(self._images)

    def _bits(self, piece: str) -> tuple[int, int, int, int]:
        value = hash(piece)
        return value & self._mask, value >> 12 & self._mask, value >> 24 & self._mask, value >> 36 & self._mask

    def parts_in(self, text: str) -> list[tuple[int, int]]:
        """Where 20 or more characters in a row come from an image. Shorter text must match whole."""
        if len(text) < 20:
            return [(0, len(text))] if any(text in image for image in self._images) else []
        bitmap, mask = self._bitmap, self._mask
        found: dict[str, list[tuple[str, int]]] = {}  # A repetitive answer asks for the same characters again and again.

        def find(part: str, images: Iterable[str]) -> list[tuple[str, int]]:
            if part not in found:
                found[part] = [(image, at) for image in images if (at := image.find(part)) >= 0]
            return found[part]

        parts: list[tuple[int, int]] = []
        end = 0
        # Any 20 characters of an image hold one of its pieces whole, at most 7 characters from their start.
        for start in range(len(text) - 12):
            if start < end - 19:
                continue
            piece = text[start:start + 8]
            bit = hash(piece) & mask  # The first of its bits is enough to rule out most text.
            if not (bitmap[bit >> 3] >> (bit & 7) & 1 and all(bitmap[bit >> 3] >> (bit & 7) & 1 for bit in self._bits(piece))):
                continue
            images = [image for image, _ in find(text[start:start + 13], self._images)]
            for first in range(max(0, start - 7), min(start, len(text) - 20) + 1):
                if images and first + 20 > end and (places := find(text[first:first + 20], images)):
                    begin = parts.pop()[0] if parts and first <= end else first
                    end = first + max(_shared_length(text, first, image, at) for image, at in places)
                    parts.append((begin, end))
        return parts


def _shared_length(text: str, start: int, image: str, at: int) -> int:
    """How many characters are the same in both from these positions on."""
    size, step, limit = 0, 32, min(len(text) - start, len(image) - at)
    while size < limit:
        step = min(step, limit - size)
        if text[start + size:start + size + step] == image[at + size:at + size + step]:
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
        return {key: without_quoted_images(item, images) for key, item in value.items()}
    if isinstance(value, list):
        return [without_quoted_images(item, images) for item in value]
    if isinstance(value, BaseModel):
        return value.model_copy(update={name: without_quoted_images(getattr(value, name), images)
                                        for name in type(value).model_fields})
    if not isinstance(value, str) or len(value) < 20:  # Too short for a match or a data URL.
        return value

    def replace(match: re.Match[str]) -> str:
        if match["data"] is None:
            return match[0]
        quoted = match[0].rstrip("=")
        characters = re.findall(_BASE64, quoted) if "\\" in quoted or "%" in quoted else quoted
        data = _ESCAPED_PLUS.sub("+", _ESCAPED_SLASH.sub("/", quoted))
        kept, end = [], 0
        # Only what comes from the image: an answer can hold another file that starts with the same header.
        for start, stop in images.parts_in(data):
            kept += ["".join(characters[end:start]), IMAGE_DATA_OMITTED]
            end = stop
        rest = "".join(characters[end:])
        return "".join(kept) + (rest + match[0][len(quoted):] if rest or not kept else "")

    return _QUOTED_DATA.sub(replace, value)
