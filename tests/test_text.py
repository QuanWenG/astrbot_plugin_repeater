from types import SimpleNamespace

import pytest

from repeater.text import safe_text, should_skip_context_lookup


class Plain:
    def __init__(self, text: str):
        self.text = text


class Image:
    pass


def test_safe_text_accepts_plain_short_message():
    assert safe_text("  今天 好冷  ", [Plain("今天 好冷")], is_wake=False, min_length=2, max_length=120) == "今天 好冷"


@pytest.mark.parametrize(
    ("text", "components", "is_wake"),
    [
        ("/help", [Plain("/help")], False),
        ("看看 https://example.com", [Plain("链接")], False),
        ("@机器人 你好", [Plain("@机器人 你好")], False),
        ("第一行\n第二行", [Plain("多行")], False),
        ("@机器人 你好", [Plain("文本"), SimpleNamespace()], False),
        ("普通文本", [Image()], False),
        ("普通文本", [Plain("普通文本")], True),
    ],
)
def test_safe_text_rejects_unsafe_messages(text, components, is_wake):
    assert safe_text(text, components, is_wake=is_wake, min_length=2, max_length=120) is None


def test_safe_text_rejects_length_boundaries():
    assert safe_text("一", [Plain("一")], is_wake=False, min_length=2, max_length=4) is None
    assert safe_text("一二三四五", [Plain("长")], is_wake=False, min_length=2, max_length=4) is None


@pytest.mark.parametrize(
    ("plain_text", "keywords", "expected"),
    [
        ("可以", "可以", True),
        ("可以什么", "可以", False),
        ("什么可以", "可以", False),
        ("短语", "短 语", False),
        ("啊？", "", True),
    ],
)
def test_context_lookup_noise_gate_matches_pallas(
    plain_text: str, keywords: str, expected: bool
):
    assert should_skip_context_lookup(plain_text, keywords) is expected

