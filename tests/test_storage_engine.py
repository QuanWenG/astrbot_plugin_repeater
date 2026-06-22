from __future__ import annotations

import asyncio

import pytest
import pytest_asyncio

from repeater.config import RepeaterConfig
from repeater.engine import RepeaterEngine
from repeater.storage import RepeaterStorage


class FirstRng:
    def choices(self, population, weights=None, k=1):
        return [population[0]]

    def random(self):
        return 1.0


@pytest_asyncio.fixture
async def storage(tmp_path):
    value = RepeaterStorage(tmp_path / "repeater.sqlite3")
    await value.open()
    yield value
    await value.close()


def engine_for(storage, **overrides):
    values = {"answer_threshold": 1, "answer_threshold_weights": (1,), **overrides}
    return RepeaterEngine(storage, RepeaterConfig(**values), rng=FirstRng())


@pytest.mark.asyncio
async def test_learns_context_and_replies_after_training(storage):
    engine = engine_for(storage)
    for index in range(3):
        await engine.learn("g1", "umo:g1", "你好", now=100 + index * 2)
        await engine.learn("g1", "umo:g1", "你好呀", now=101 + index * 2)
    assert await engine.choose_reply("g1", "你好") == "你好呀"


@pytest.mark.asyncio
async def test_cross_group_answer_requires_distinct_group_threshold(storage):
    engine = engine_for(storage, cross_group_threshold=2)
    await engine.learn("g1", "umo:g1", "下雨了", now=100)
    await engine.learn("g1", "umo:g1", "记得带伞", now=101)
    assert await engine.choose_reply("g3", "下雨了") is None

    await engine.learn("g2", "umo:g2", "下雨了", now=102)
    await engine.learn("g2", "umo:g2", "记得带伞", now=103)
    assert await engine.choose_reply("g3", "下雨了") == "记得带伞"


@pytest.mark.asyncio
async def test_repeat_triggers_once_on_third_identical_message(storage):
    engine = engine_for(storage, repeat_threshold=3)
    await engine.learn("g1", "umo:g1", "复读这句", now=100)
    await engine.learn("g1", "umo:g1", "复读这句", now=101)
    assert await engine.choose_reply("g1", "复读这句") == "复读这句"
    await engine.record_sent("g1", "复读这句", now=102)
    assert await engine.choose_reply("g1", "复读这句") is None


@pytest.mark.asyncio
async def test_proactive_speaking_waits_for_activity_and_does_not_repeat_without_new_chat(storage):
    engine = engine_for(
        storage,
        speak_base_delay_seconds=0,
        speak_activity_factor=0,
        speak_continuous_probability=0,
    )
    for index in range(10):
        await engine.learn("g1", "umo:g1", f"第{index}句话", now=100 + index)
    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None
    assert proactive.group_key == "g1"
    assert proactive.umo == "umo:g1"
    assert len(proactive.texts) == 1

    await engine.record_sent("g1", proactive.texts[0], now=200)
    assert await engine.choose_proactive(now=300) is None


@pytest.mark.asyncio
async def test_group_disable_forget_clear_and_stats(storage):
    engine = engine_for(storage)
    await engine.learn("g1", "umo:g1", "第一句话", now=100)
    await engine.learn("g1", "umo:g1", "第二句话", now=101)
    await engine.record_sent("g1", "第二句话", now=102)
    assert (await storage.stats("g1", "umo:g1")).message_count == 2

    assert await storage.forget_last("g1") == "第二句话"
    assert await storage.random_group_message("g1", []) == "第一句话"
    await storage.set_enabled("g1", "umo:g1", False)
    assert await storage.is_enabled("g1", "umo:g1") is False

    await storage.clear_group("g1")
    stats = await storage.stats("g1", "umo:g1")
    assert stats.message_count == 0
    assert stats.relation_count == 0
    assert stats.enabled is False


@pytest.mark.asyncio
async def test_message_cap_cleanup_and_concurrent_writes(storage):
    for index in range(5):
        await storage.record_message("cap", "umo:cap", str(index), str(index), now=10 + index, max_messages=3)
    assert await storage.recent_messages("cap", 10) == ["4", "3", "2"]

    await asyncio.gather(*[
        storage.record_message("busy", "umo:busy", f"消息{index}", f"词{index}", now=100 + index)
        for index in range(20)
    ])
    assert (await storage.stats("busy", "umo:busy")).message_count == 20

    removed = await storage.cleanup(stale_days=1)
    assert removed > 0
