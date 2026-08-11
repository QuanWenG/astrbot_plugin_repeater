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


class MaxWeightRng(FirstRng):
    def choices(self, population, weights=None, k=1):
        if weights:
            return [population[max(range(len(population)), key=lambda index: weights[index])]]
        return super().choices(population, weights, k)


class ContinuousRng(FirstRng):
    def random(self):
        return 0.0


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
async def test_proactive_continuous_messages_respect_burst_capacity(storage):
    config = RepeaterConfig(
        answer_threshold=1,
        answer_threshold_weights=(1,),
        speak_base_delay_seconds=0,
        speak_activity_factor=0,
        speak_continuous_probability=1,
        speak_continuous_max=2,
        reply_burst_limit=1,
    )
    engine = RepeaterEngine(storage, config, rng=ContinuousRng())
    for index in range(10):
        await engine.learn("g1", "umo:g1", f"第{index}句话", now=100 + index)

    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None
    assert len(proactive.texts) == 1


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


@pytest.mark.asyncio
async def test_text_answers_share_keyword_signature_and_keep_variants(storage, monkeypatch):
    import repeater.content as content_module

    monkeypatch.setattr(
        content_module,
        "extract_keywords",
        lambda text: "prompt-key" if text == "触发" else "answer-key",
    )
    engine = engine_for(storage)
    answers = ["答案一", "答案二", "答案一"]
    for index, answer in enumerate(answers):
        await engine.learn("g1", "umo:g1", "触发", now=100 + index * 3)
        await engine.learn("g1", "umo:g1", answer, now=101 + index * 3)

    candidates = await storage.find_candidates("prompt-key", "g1", 2)
    assert len(candidates) == 1
    assert candidates[0].count == 3
    assert {variant.message.plain_text for variant in candidates[0].variants} == {"答案一", "答案二"}
    assert sum(variant.count for variant in candidates[0].variants) == 3


@pytest.mark.asyncio
async def test_recent_topic_weight_prefers_coherent_answer(storage, monkeypatch):
    import repeater.content as content_module

    keyword_map = {
        "触发": "prompt-key",
        "主题答案": "topic-key",
        "普通答案": "plain-key",
        "主题词": "topic-key",
        "填充": "filler-key",
    }
    monkeypatch.setattr(content_module, "extract_keywords", keyword_map.__getitem__)
    config = RepeaterConfig(
        answer_threshold=1,
        answer_threshold_weights=(1,),
        duplicate_window=1,
        topics_size=2,
        topics_importance=10_000,
    )
    engine = RepeaterEngine(storage, config, rng=MaxWeightRng())
    await engine.learn("g1", "umo:g1", "触发", now=100)
    await engine.learn("g1", "umo:g1", "主题答案", now=101)
    for index in range(3):
        await engine.learn("g1", "umo:g1", "触发", now=110 + index * 2)
        await engine.learn("g1", "umo:g1", "普通答案", now=111 + index * 2)
    await engine.learn("g1", "umo:g1", "主题词", now=120)
    await engine.learn("g1", "umo:g1", "填充", now=121)

    assert await engine.choose_reply("g1", "触发") == "主题答案"


@pytest.mark.asyncio
async def test_two_keyword_prompt_lowers_reply_threshold(storage, monkeypatch):
    keyword_map = {"触发": "one two", "答案": "answer", "填充": "filler"}
    import repeater.content as content_module

    monkeypatch.setattr(content_module, "extract_keywords", keyword_map.__getitem__)
    config = RepeaterConfig(
        answer_threshold=3,
        answer_threshold_weights=(1,),
        duplicate_window=1,
    )
    engine = RepeaterEngine(storage, config, rng=FirstRng())
    for index in range(2):
        await engine.learn("g1", "umo:g1", "触发", now=100 + index * 3)
        await engine.learn("g1", "umo:g1", "答案", now=101 + index * 3)
    await engine.learn("g1", "umo:g1", "填充", now=110)

    assert await engine.choose_reply("g1", "触发") == "答案"


@pytest.mark.asyncio
async def test_learning_barrier_skips_cross_event_relation(storage):
    engine = engine_for(storage)
    await engine.learn("g1", "umo:g1", "第一句", now=100)
    await storage.break_context("g1", "umo:g1")
    await engine.learn("g1", "umo:g1", "第二句", now=101)
    assert await storage.find_candidates("第一句", "g1", 1) == []


@pytest.mark.asyncio
async def test_reply_allowed_enforces_cooldown_and_burst_limit(storage):
    await storage.record_sent("g1", "第一句", now=100)
    assert not await storage.reply_allowed(
        "g1", now=110, cooldown_seconds=15, burst_window_seconds=180, burst_limit=3
    )
    assert await storage.reply_allowed(
        "g1",
        now=110,
        cooldown_seconds=15,
        burst_window_seconds=180,
        burst_limit=3,
        bypass_cooldown=True,
    )
    assert await storage.reply_allowed(
        "g1", now=116, cooldown_seconds=15, burst_window_seconds=180, burst_limit=3
    )
    await storage.record_sent("g1", "第二句", now=116)
    await storage.record_sent("g1", "第三句", now=132)
    assert not await storage.reply_allowed(
        "g1", now=148, cooldown_seconds=15, burst_window_seconds=180, burst_limit=3
    )
    assert await storage.reply_allowed(
        "g1",
        now=148,
        cooldown_seconds=15,
        burst_window_seconds=180,
        burst_limit=3,
        bypass_cooldown=True,
    ) is False
