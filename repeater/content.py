from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

from .text import extract_keywords

PAYLOAD_VERSION = 1
SUPPORTED_SEGMENTS = frozenset({"plain", "image", "face"})
MEDIA_PLACEHOLDERS = frozenset({"[表情]", "【表情】"})


@dataclass(frozen=True, slots=True)
class MessageSegment:
    kind: str
    value: str | int

    def __post_init__(self) -> None:
        if self.kind not in SUPPORTED_SEGMENTS:
            raise ValueError(f"unsupported message segment: {self.kind}")
        if self.kind == "face":
            if not isinstance(self.value, int) or self.value < 0:
                raise ValueError("face id must be a non-negative integer")
        elif not isinstance(self.value, str) or not self.value:
            raise ValueError(f"{self.kind} value must be a non-empty string")

    def to_dict(self) -> dict[str, str | int]:
        return {"type": self.kind, "value": self.value}

    @classmethod
    def from_dict(cls, data: Any) -> "MessageSegment":
        if not isinstance(data, dict):
            raise ValueError("message segment must be an object")
        return cls(kind=str(data.get("type", "")), value=data.get("value"))


@dataclass(frozen=True, slots=True, eq=False)
class RepeaterMessage:
    segments: tuple[MessageSegment, ...]
    key: str

    @classmethod
    def create(cls, segments: Iterable[MessageSegment]) -> "RepeaterMessage":
        values = tuple(segments)
        if not values:
            raise ValueError("message must contain at least one segment")
        canonical = _canonical_segments(values)
        key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return cls(segments=values, key=key)

    @classmethod
    def from_text(cls, text: str) -> "RepeaterMessage":
        return cls.create((MessageSegment("plain", text),))

    @property
    def plain_text(self) -> str:
        return " ".join(
            str(segment.value)
            for segment in self.delivery_segments
            if segment.kind == "plain"
        )

    @property
    def has_media(self) -> bool:
        return any(segment.kind != "plain" for segment in self.segments)

    @property
    def delivery_segments(self) -> tuple[MessageSegment, ...]:
        """Return segments safe to send, including compatibility for old payloads."""
        if not self.has_media:
            return self.segments
        return tuple(
            segment
            for segment in self.segments
            if not (
                segment.kind == "plain"
                and str(segment.value).strip() in MEDIA_PLACEHOLDERS
            )
        )

    @property
    def keywords(self) -> str:
        return extract_keywords(self.plain_text) if self.plain_text else f"media:{self.key}"

    @property
    def media_files(self) -> tuple[str, ...]:
        return tuple(
            str(segment.value) for segment in self.segments if segment.kind == "image"
        )

    def __str__(self) -> str:
        return self.plain_text

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RepeaterMessage):
            return self.key == other.key
        if isinstance(other, str):
            return (
                len(self.segments) == 1
                and self.segments[0].kind == "plain"
                and self.segments[0].value == other
            )
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.key)

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": PAYLOAD_VERSION,
                "segments": [segment.to_dict() for segment in self.segments],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> "RepeaterMessage":
        data = json.loads(payload)
        if not isinstance(data, dict) or data.get("version") != PAYLOAD_VERSION:
            raise ValueError("unsupported repeater message payload")
        segments = data.get("segments")
        if not isinstance(segments, list):
            raise ValueError("message payload segments must be a list")
        return cls.create(MessageSegment.from_dict(item) for item in segments)


def ensure_message(value: RepeaterMessage | str) -> RepeaterMessage:
    if isinstance(value, RepeaterMessage):
        return value
    if isinstance(value, str):
        return RepeaterMessage.from_text(value)
    raise TypeError("expected RepeaterMessage or str")


def _canonical_segments(segments: tuple[MessageSegment, ...]) -> str:
    return json.dumps(
        [segment.to_dict() for segment in segments],
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
