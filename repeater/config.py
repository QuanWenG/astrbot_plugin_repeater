from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


def _clamp(value: Any, default: int | float, minimum: int | float, maximum: int | float):
    try:
        converted = type(default)(value)
    except (TypeError, ValueError):
        converted = default
    return max(minimum, min(maximum, converted))


@dataclass(frozen=True, slots=True)
class RepeaterConfig:
    enabled: bool = True
    enabled_default: bool = True
    repeat_ignore_user_ids: tuple[int, ...] = ()
    learn_queue_max_size: int = 2048
    min_text_length: int = 2
    max_text_length: int = 120
    answer_threshold: int = 3
    answer_threshold_weights: tuple[int, ...] = (7, 23, 70)
    topics_size: int = 16
    topics_importance: int = 10_000
    cross_group_threshold: int = 2
    repeat_threshold: int = 3
    speak_check_interval_seconds: int = 60
    speak_base_delay_seconds: int = 600
    speak_activity_factor: float = 5.0
    proactive_recent_messages: int = 100
    duplicate_window: int = 10
    reply_cooldown_seconds: int = 5
    reply_delay_min_seconds: int = 2
    reply_delay_max_seconds: int = 5
    reply_burst_window_seconds: int = 180
    reply_burst_limit: int = 3
    max_messages_per_group: int = 10_000
    stale_relation_days: int = 90
    multimodal_enabled: bool = True
    max_media_segments: int = 4
    max_image_size_mb: int = 10
    media_download_timeout_seconds: int = 15

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "RepeaterConfig":
        data = data or {}
        raw_weights = data.get("answer_threshold_weights", [7, 23, 70])
        if not isinstance(raw_weights, (list, tuple)) or not raw_weights:
            raw_weights = [7, 23, 70]
        weights = tuple(max(0, int(item)) for item in raw_weights if str(item).lstrip("-").isdigit())
        if not weights or sum(weights) <= 0:
            weights = (7, 23, 70)
        raw_ignored = data.get("repeat_ignore_user_ids", ())
        if not isinstance(raw_ignored, (list, tuple, set)):
            raw_ignored = ()
        ignored_users = tuple(
            sorted({int(item) for item in raw_ignored if str(item).lstrip("-").isdigit()})
        )
        threshold = int(_clamp(data.get("answer_threshold"), 3, len(weights), 100))
        min_length = int(_clamp(data.get("min_text_length"), 2, 1, 1000))
        max_length = int(_clamp(data.get("max_text_length"), 120, min_length, 4000))
        reply_delay_min = int(_clamp(data.get("reply_delay_min_seconds"), 2, 0, 60))
        reply_delay_max = int(
            _clamp(data.get("reply_delay_max_seconds"), 5, reply_delay_min, 60)
        )
        return cls(
            enabled=bool(data.get("enabled", True)),
            enabled_default=bool(data.get("enabled_default", True)),
            repeat_ignore_user_ids=ignored_users,
            learn_queue_max_size=int(_clamp(data.get("learn_queue_max_size"), 2048, 64, 20_000)),
            min_text_length=min_length,
            max_text_length=max_length,
            answer_threshold=threshold,
            answer_threshold_weights=weights,
            topics_size=int(_clamp(data.get("topics_size"), 16, 1, 1000)),
            topics_importance=int(_clamp(data.get("topics_importance"), 10_000, 0, 1_000_000)),
            cross_group_threshold=int(_clamp(data.get("cross_group_threshold"), 2, 1, 100)),
            repeat_threshold=int(_clamp(data.get("repeat_threshold"), 3, 2, 20)),
            speak_check_interval_seconds=int(
                _clamp(data.get("speak_check_interval_seconds"), 60, 10, 3600)
            ),
            speak_base_delay_seconds=int(
                _clamp(data.get("speak_base_delay_seconds"), 600, 0, 86400)
            ),
            speak_activity_factor=float(
                _clamp(data.get("speak_activity_factor"), 5.0, 0.0, 100.0)
            ),
            proactive_recent_messages=int(
                _clamp(data.get("proactive_recent_messages"), 100, 10, 1000)
            ),
            duplicate_window=int(_clamp(data.get("duplicate_window"), 10, 1, 100)),
            reply_cooldown_seconds=int(
                _clamp(data.get("reply_cooldown_seconds"), 5, 0, 86_400)
            ),
            reply_delay_min_seconds=reply_delay_min,
            reply_delay_max_seconds=reply_delay_max,
            reply_burst_window_seconds=int(
                _clamp(data.get("reply_burst_window_seconds"), 180, 1, 86_400)
            ),
            reply_burst_limit=int(_clamp(data.get("reply_burst_limit"), 3, 1, 100)),
            max_messages_per_group=int(
                _clamp(data.get("max_messages_per_group"), 10_000, 100, 1_000_000)
            ),
            stale_relation_days=int(_clamp(data.get("stale_relation_days"), 90, 1, 3650)),
            multimodal_enabled=bool(data.get("multimodal_enabled", True)),
            max_media_segments=int(_clamp(data.get("max_media_segments"), 4, 1, 20)),
            max_image_size_mb=int(_clamp(data.get("max_image_size_mb"), 10, 1, 100)),
            media_download_timeout_seconds=int(
                _clamp(data.get("media_download_timeout_seconds"), 15, 1, 120)
            ),
        )

    def is_ignored_user(self, user_id: str | int | None) -> bool:
        if user_id is None:
            return False
        try:
            return int(user_id) in self.repeat_ignore_user_ids
        except (TypeError, ValueError):
            return False

    @property
    def threshold_choices(self) -> tuple[int, ...]:
        start = self.answer_threshold - len(self.answer_threshold_weights) + 1
        return tuple(range(start, self.answer_threshold + 1))
