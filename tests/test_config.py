from __future__ import annotations

import json
from pathlib import Path

from repeater.config import RepeaterConfig


def test_defaults_match_pallas_frequency_without_multi_message_output():
    config = RepeaterConfig()

    assert config.repeat_ignore_user_ids == ()
    assert config.learn_queue_max_size == 2048
    assert config.proactive_recent_messages == 100
    assert config.answer_threshold == 3
    assert config.answer_threshold_weights == (7, 23, 70)
    assert config.threshold_choices == (1, 2, 3)
    assert config.repeat_threshold == 3
    assert config.duplicate_window == 10
    assert config.reply_cooldown_seconds == 5
    assert (config.reply_delay_min_seconds, config.reply_delay_max_seconds) == (2, 5)
    assert config.speak_base_delay_seconds == 600
    assert config.speak_activity_factor == 5.0
    assert config.reply_burst_window_seconds == 180
    assert config.reply_burst_limit == 3
    assert not hasattr(config, "speak_continuous_probability")
    assert not hasattr(config, "speak_continuous_max")


def test_bot_filters_parse_and_ignore_configured_users():
    config = RepeaterConfig.from_mapping({
        "repeat_ignore_user_ids": [123, "456", "bad"],
        "learn_queue_max_size": 128,
        "proactive_recent_messages": 12,
    })

    assert config.repeat_ignore_user_ids == (123, 456)
    assert config.is_ignored_user("123")
    assert not config.is_ignored_user("789")
    assert config.learn_queue_max_size == 128
    assert config.proactive_recent_messages == 12


def test_legacy_multi_message_settings_are_ignored():
    config = RepeaterConfig.from_mapping({
        "speak_continuous_probability": 1,
        "speak_continuous_max": 10,
    })

    assert config == RepeaterConfig()


def test_reply_delay_range_is_clamped_in_order():
    config = RepeaterConfig.from_mapping({
        "reply_delay_min_seconds": 7,
        "reply_delay_max_seconds": 3,
    })

    assert config.reply_delay_min_seconds == 7
    assert config.reply_delay_max_seconds == 7


def test_schema_exposes_the_same_frequency_defaults():
    schema = json.loads((Path(__file__).parents[1] / "_conf_schema.json").read_text("utf-8"))

    assert schema["reply_cooldown_seconds"]["default"] == 5
    assert schema["reply_delay_min_seconds"]["default"] == 2
    assert schema["reply_delay_max_seconds"]["default"] == 5
    assert schema["reply_burst_window_seconds"]["default"] == 180
    assert schema["reply_burst_limit"]["default"] == 3
    assert "speak_continuous_probability" not in schema
    assert "speak_continuous_max" not in schema
