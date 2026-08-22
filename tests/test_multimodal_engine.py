from __future__ import annotations

import pytest
import pytest_asyncio

from repeater.config import RepeaterConfig
from repeater.content import MessageSegment, RepeaterMessage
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


def image(name: str) -> RepeaterMessage:
    return RepeaterMessage.create((MessageSegment("image", name),))


def mixed(text: str, name: str) -> RepeaterMessage:
    return RepeaterMessage.create(
        (MessageSegment("plain", text), MessageSegment("image", name))
    )


@pytest.mark.asyncio
async def test_multimodal_context_is_local_but_text_still_crosses_groups(storage):
    engine = engine_for(storage, cross_group_threshold=2)
    prompt = mixed("这个表情", "prompt.png")
    answer = image("answer.gif")
    for group in ("g1", "g2"):
        for _ in range(3):
            await engine.learn(group, f"umo:{group}", prompt)
            await engine.learn(group, f"umo:{group}", answer)

    assert await engine.choose_reply("g1", prompt) == answer
    assert await engine.choose_reply("g3", prompt) is None

    for group in ("g1", "g2"):
        await engine.learn(group, f"umo:{group}", "下雨了")
        await engine.learn(group, f"umo:{group}", "记得带伞")
    assert await engine.choose_reply("g3", "下雨了") == "记得带伞"


@pytest.mark.asyncio
async def test_media_candidate_count_does_not_include_other_groups(storage):
    engine = engine_for(storage, cross_group_threshold=2)
    prompt = mixed("同一标题", "prompt.png")
    answer = image("answer.gif")
    await engine.learn("g1", "umo:g1", prompt, now=100)
    await engine.learn("g1", "umo:g1", answer, now=101)
    for index in range(5):
        await engine.learn("g2", "umo:g2", prompt, now=200 + index * 2)
        await engine.learn("g2", "umo:g2", answer, now=201 + index * 2)

    candidates = await storage.find_candidates(prompt.keywords, "g1", 2)
    assert len(candidates) == 1
    assert candidates[0].count == 1
    assert candidates[0].group_count == 1


@pytest.mark.asyncio
async def test_media_only_context_does_not_trigger_unrelated_expression(storage):
    engine = engine_for(storage)
    prompt = image("prompt.png")
    answer = image("answer.gif")
    for _ in range(3):
        await engine.learn("g1", "umo:g1", prompt)
        await engine.learn("g1", "umo:g1", answer)

    assert await engine.choose_reply("g1", prompt) is None


@pytest.mark.asyncio
async def test_captioned_media_only_matches_media_answers(storage):
    engine = engine_for(storage)
    prompt = mixed("发生什么事了", "prompt.png")
    for _ in range(3):
        await engine.learn("g1", "umo:g1", prompt)
        await engine.learn("g1", "umo:g1", "不知道")
        await engine.learn("g1", "umo:g1", prompt)
        await engine.learn("g1", "umo:g1", image("answer.gif"))

    assert await engine.choose_reply("g1", prompt) == image("answer.gif")


@pytest.mark.asyncio
async def test_multimodal_repeat_deduplicates_by_complete_chain(storage):
    engine = engine_for(storage, repeat_threshold=3)
    message = mixed("同一张", "same.png")
    await engine.learn("g1", "umo:g1", "铺垫", now=90)
    await engine.record_sent("g1", "机器人说过话", now=91)
    await engine.learn("g1", "umo:g1", message, now=100)
    await engine.learn("g1", "umo:g1", message, now=101)
    assert await engine.choose_reply("g1", message, now=102) == message
    await engine.record_sent("g1", message, now=102)
    assert await engine.choose_reply("g1", message, now=108) is None


@pytest.mark.asyncio
async def test_proactive_can_return_media_and_tracks_references(storage):
    engine = engine_for(
        storage,
        speak_base_delay_seconds=0,
        speak_activity_factor=0,
    )
    await engine.learn("g1", "umo:g1", image("0.png"), now=100)
    await engine.record_sent("g1", "机器人说过话", now=100)
    for index in range(1, 10):
        await engine.learn("g1", "umo:g1", image(f"{index}.png"), now=100 + index)
    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None and proactive.message.has_media
    assert await storage.referenced_media() == {f"{index}.png" for index in range(10)}

    await engine.record_sent("g1", proactive.message, now=200)
    assert await storage.forget_last("g1") == proactive.message
