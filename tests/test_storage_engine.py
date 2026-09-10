from __future__ import annotations

import asyncio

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
        await engine.learn("g1", "umo:g1", "今天天气", now=100 + index * 2)
        await engine.learn("g1", "umo:g1", "记得带伞", now=101 + index * 2)
    assert await engine.choose_reply("g1", "今天天气") == "记得带伞"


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
async def test_short_single_keyword_prompt_skips_context_lookup(storage):
    engine = engine_for(storage)
    await engine.learn("g1", "umo:g1", "可以", now=100)
    await engine.learn("g1", "umo:g1", "答案", now=101)

    # Pallas treats a two-character, one-keyword message as conversational
    # noise for ordinary context replies. The repeat branch is checked first.
    assert await engine.choose_reply("g1", "可以", now=200) is None


@pytest.mark.asyncio
async def test_similar_phrases_use_their_exact_keyword_context(storage, monkeypatch):
    import repeater.content as content_module

    keyword_map = {
        "可以什么": "可以什么",
        "什么可以": "什么可以",
        "对应一": "对应一",
        "对应二": "对应二",
        "填充": "填充",
    }
    monkeypatch.setattr(content_module, "extract_keywords", keyword_map.__getitem__)
    engine = engine_for(storage, duplicate_window=1)

    await engine.learn("g1", "umo:g1", "可以什么", now=100)
    await engine.learn("g1", "umo:g1", "对应一", now=101)
    await engine.learn("g1", "umo:g1", "填充", now=102)
    await engine.learn("g1", "umo:g1", "什么可以", now=110)
    await engine.learn("g1", "umo:g1", "对应二", now=111)
    await engine.learn("g1", "umo:g1", "填充", now=112)

    assert await engine.choose_reply("g1", "可以什么", now=200) == "对应一"
    assert await engine.choose_reply("g1", "什么可以", now=200) == "对应二"


@pytest.mark.asyncio
async def test_same_keyword_answers_are_not_replayed_for_keyword_collisions(storage, monkeypatch):
    import repeater.content as content_module

    keyword_map = {
        "上下文": "可以",
        "可以": "可以",
        "填充": "填充",
        "可以什么": "可以",
        "什么可以": "可以",
    }
    monkeypatch.setattr(content_module, "extract_keywords", keyword_map.__getitem__)
    engine = engine_for(storage)

    # Build a frequent relation whose context and answer have the same keyword,
    # which is exactly the candidate Pallas excludes with answer_key == keywords.
    await engine.learn("g1", "umo:g1", "上下文", now=100)
    await engine.learn("g1", "umo:g1", "可以", now=101)
    await engine.learn("g1", "umo:g1", "上下文", now=102)
    await engine.learn("g1", "umo:g1", "可以", now=103)
    await engine.learn("g1", "umo:g1", "上下文", now=104)
    await engine.learn("g1", "umo:g1", "可以", now=105)

    assert await engine.choose_reply("g1", "可以", now=200) is None
    assert await engine.choose_reply("g1", "可以什么", now=200) is None
    assert await engine.choose_reply("g1", "什么可以", now=200) is None


@pytest.mark.asyncio
async def test_repeat_triggers_once_on_third_identical_message(storage):
    engine = engine_for(storage, repeat_threshold=3)
    await engine.learn("g1", "umo:g1", "铺垫", now=90)
    await engine.record_sent("g1", "机器人说过话", now=91)
    await engine.learn("g1", "umo:g1", "复读这句", now=100)
    await engine.learn("g1", "umo:g1", "复读这句", now=101)
    assert await engine.choose_reply("g1", "复读这句", now=102) == "复读这句"
    await engine.record_sent("g1", "复读这句", now=102)
    assert await engine.choose_reply("g1", "复读这句", now=108) is None


@pytest.mark.asyncio
async def test_repeat_respects_shared_cooldown_and_suppresses_only_immediate_echo(storage):
    engine = engine_for(storage, repeat_threshold=3, reply_cooldown_seconds=5)
    await engine.learn("g1", "umo:g1", "复读这句", now=100)
    await engine.learn("g1", "umo:g1", "复读这句", now=101)
    assert await engine.choose_reply("g1", "复读这句", now=200) == "复读这句"

    await engine.record_sent("g1", "复读这句", now=200)
    assert await engine.choose_reply("g1", "复读这句", now=206) is None

    await engine.record_sent("g1", "机器人说过话", now=206)
    assert await engine.choose_reply("g1", "复读这句", now=212) == "复读这句"


@pytest.mark.asyncio
async def test_event_claim_and_send_reservation_are_single_use(storage):
    assert await storage.claim_event("event-1", "g1", now=100)
    assert not await storage.claim_event("event-1", "g1", now=101)
    assert await storage.claim_event("event-2", "g1", now=101)

    kwargs = {
        "cooldown_seconds": 5,
        "burst_window_seconds": 180,
        "burst_limit": 3,
    }
    reservation = await storage.reserve_send("g1", "待发送", now=200, **kwargs)
    assert reservation is not None
    assert not await storage.reply_allowed("g1", now=201, **kwargs)
    assert await storage.complete_send(reservation, now=202) == "待发送"
    assert await storage.recent_sent("g1", 1) == [RepeaterMessage.from_text("待发送").key]

    cancelled = await storage.reserve_send("g1", "取消发送", now=208, **kwargs)
    assert cancelled is not None
    await storage.cancel_send(cancelled)
    assert await storage.reply_allowed("g1", now=220, **kwargs)


@pytest.mark.asyncio
async def test_repeat_uses_human_messages_only(storage):
    engine = engine_for(storage, repeat_threshold=3)
    await storage.record_message(
        "g1", "umo:g1", "相同消息", now=100, author_id="bot-2", is_bot=True
    )
    await engine.learn("g1", "umo:g1", "相同消息", now=101, author_id="100")
    await engine.learn("g1", "umo:g1", "相同消息", now=102, author_id="100")

    assert await engine.choose_reply("g1", "相同消息", now=200) == "相同消息"


@pytest.mark.asyncio
async def test_keyword_ban_hides_answer_class_without_deleting_corpus(storage, monkeypatch):
    import repeater.content as content_module

    keyword_map = {"触发": "prompt-key", "答案": "answer-key"}
    monkeypatch.setattr(content_module, "extract_keywords", keyword_map.__getitem__)
    engine = engine_for(storage)
    await engine.learn("g1", "umo:g1", "触发", now=100)
    await engine.learn("g1", "umo:g1", "答案", now=101)
    assert await storage.find_candidates("prompt-key", "g1", 1)

    assert await storage.ban_keyword("g1", "answer-key", now=200)
    assert await storage.find_candidates("prompt-key", "g1", 1) == []
    assert (await storage.stats("g1", "umo:g1")).message_count == 2


@pytest.mark.asyncio
async def test_proactive_filters_newlines_from_recent_pool(storage):
    engine = engine_for(
        storage,
        speak_base_delay_seconds=0,
        speak_activity_factor=0,
        proactive_recent_messages=50,
    )
    await engine.learn("g1", "umo:g1", "开场", now=100)
    await engine.record_sent("g1", "机器人说过话", now=100)
    for index, text in enumerate(
        [
            "普通内容",
            "带有\n换行",
            "另一条内容",
            "第三条内容",
            "第四条内容",
            "第五条内容",
            "第六条内容",
            "第七条内容",
            "第八条内容",
        ],
        start=1,
    ):
        await engine.learn("g1", "umo:g1", text, now=100 + index)

    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None
    assert "\n" not in proactive.message.plain_text


@pytest.mark.asyncio
async def test_proactive_speaking_waits_for_activity_and_does_not_repeat_without_new_chat(storage):
    engine = engine_for(
        storage,
        speak_base_delay_seconds=0,
        speak_activity_factor=0,
    )
    await engine.learn("g1", "umo:g1", "第0句话", now=100)
    await engine.record_sent("g1", "机器人说过话", now=100)
    for index in range(1, 10):
        await engine.learn("g1", "umo:g1", f"第{index}句话", now=100 + index)
    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None
    assert proactive.group_key == "g1"
    assert proactive.umo == "umo:g1"

    await engine.record_sent("g1", proactive.message, now=200)
    assert await engine.choose_proactive(now=300) is None


@pytest.mark.asyncio
async def test_proactive_always_returns_one_message_and_ignores_legacy_chain_config(storage):
    config = RepeaterConfig.from_mapping({
        "answer_threshold": 1,
        "answer_threshold_weights": [1],
        "speak_base_delay_seconds": 0,
        "speak_activity_factor": 0,
        "speak_continuous_probability": 1,
        "speak_continuous_max": 10,
    })
    engine = RepeaterEngine(storage, config, rng=ContinuousRng())
    await engine.learn("g1", "umo:g1", "第0句话", now=100)
    await engine.record_sent("g1", "机器人说过话", now=100)
    for index in range(1, 10):
        await engine.learn("g1", "umo:g1", f"第{index}句话", now=100 + index)

    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None
    assert proactive.message.plain_text.startswith("第")
    assert not hasattr(config, "speak_continuous_probability")
    assert not hasattr(proactive, "texts")


@pytest.mark.asyncio
async def test_proactive_uses_only_current_runtime_activity(storage):
    first = engine_for(storage, speak_base_delay_seconds=0, speak_activity_factor=0)
    await first.learn("g1", "umo:g1", "第0句话", now=100)
    await first.record_sent("g1", "机器人说过话", now=100)
    for index in range(1, 10):
        await first.learn("g1", "umo:g1", f"第{index}句话", now=100 + index)
    assert await first.choose_proactive(now=200) is not None

    restarted = engine_for(storage, speak_base_delay_seconds=0, speak_activity_factor=0)
    assert await restarted.choose_proactive(now=300) is None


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
@pytest.mark.parametrize("reply_type", ["context", "repeat", "image", "face"])
async def test_disabled_group_blocks_replies_and_reenables_with_corpus(storage, reply_type):
    engine = engine_for(storage)
    if reply_type == "context":
        prompt = RepeaterMessage.from_text("今天天气")
        answer = RepeaterMessage.from_text("记得带伞")
        for index in range(3):
            await engine.learn("g1", "umo:g1", prompt, now=100 + index * 2)
            await engine.learn("g1", "umo:g1", answer, now=101 + index * 2)
    else:
        segment = {
            "repeat": MessageSegment("plain", "复读这句"),
            "image": MessageSegment("image", "repeat.gif"),
            "face": MessageSegment("face", 66),
        }[reply_type]
        prompt = answer = RepeaterMessage.create((segment,))
        await engine.learn("g1", "umo:g1", prompt, now=100)
        await engine.learn("g1", "umo:g1", prompt, now=101)

    assert await engine.choose_reply("g1", prompt, now=200) == answer
    before = await storage.stats("g1", "umo:g1")
    await storage.set_enabled("g1", "umo:g1", False)

    assert await engine.choose_reply("g1", prompt, now=210) is None
    disabled = await storage.stats("g1", "umo:g1")
    assert not disabled.enabled
    assert disabled.message_count == before.message_count
    assert disabled.relation_count == before.relation_count

    await storage.set_enabled("g1", "umo:g1", True)
    assert await engine.choose_reply("g1", prompt, now=220) == answer


@pytest.mark.asyncio
async def test_disabled_group_blocks_reply_selected_before_delay(storage):
    engine = engine_for(storage)
    await engine.learn("g1", "umo:g1", "复读这句", now=100)
    await engine.learn("g1", "umo:g1", "复读这句", now=101)
    reply = await engine.choose_reply("g1", "复读这句", now=200)
    assert reply is not None

    # The off command runs during the plugin's random delay, before reservation.
    await storage.set_enabled("g1", "umo:g1", False)
    assert await engine.reserve_sent("g1", reply, now=205) is None
    assert await storage.recent_sent("g1", 10) == []
    assert (await storage.stats("g1", "umo:g1")).last_spoke is None

    await storage.set_enabled("g1", "umo:g1", True)
    reservation = await engine.reserve_sent("g1", reply, now=206)
    assert reservation is not None
    await engine.cancel_reserved(reservation)


@pytest.mark.asyncio
async def test_proactive_skips_disabled_group_and_continues_other_groups(storage):
    engine = engine_for(storage, speak_base_delay_seconds=0, speak_activity_factor=0)
    for group_key in ("g1", "g2"):
        for index in range(10):
            await engine.learn(group_key, f"umo:{group_key}", f"第{index}句话", now=100 + index)
        await engine.record_sent(group_key, "机器人说过话", now=100)
    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None and proactive.group_key == "g1"

    await storage.set_enabled("g1", "umo:g1", False)
    proactive = await engine.choose_proactive(now=201)
    assert proactive is not None and proactive.group_key == "g2"

    await storage.set_enabled("g2", "umo:g2", False)
    assert await engine.choose_proactive(now=202) is None


@pytest.mark.asyncio
async def test_disabled_group_blocks_selected_proactive_reservation(storage):
    engine = engine_for(storage, speak_base_delay_seconds=0, speak_activity_factor=0)
    for index in range(10):
        await engine.learn("g1", "umo:g1", f"第{index}句话", now=100 + index)
    await engine.record_sent("g1", "机器人说过话", now=100)
    proactive = await engine.choose_proactive(now=200)
    assert proactive is not None
    before = await storage.recent_sent("g1", 10)

    await storage.set_enabled("g1", "umo:g1", False)
    assert await engine.reserve_sent(proactive.group_key, proactive.message, now=201) is None
    assert await storage.recent_sent("g1", 10) == before
    assert (await storage.stats("g1", "umo:g1")).last_spoke == 100


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled_default", [True, False])
async def test_send_gate_respects_new_group_default_and_explicit_setting(storage, enabled_default):
    storage.enabled_default = enabled_default
    engine = engine_for(storage)
    kwargs = {"cooldown_seconds": 0, "burst_window_seconds": 180, "burst_limit": 3}
    assert await storage.reply_allowed("g1", now=100, **kwargs) is enabled_default
    reservation = await engine.reserve_sent("g1", "待发送", now=100)
    assert (reservation is not None) is enabled_default
    if reservation is not None:
        await engine.cancel_reserved(reservation)

    await storage.set_enabled("g1", "umo:g1", not enabled_default)
    assert await storage.reply_allowed("g1", now=101, **kwargs) is not enabled_default
    reservation = await engine.reserve_sent("g1", "待发送", now=101)
    assert (reservation is not None) is not enabled_default
    if reservation is not None:
        await engine.cancel_reserved(reservation)


@pytest.mark.asyncio
async def test_disabled_group_send_gate_survives_storage_reopen(storage):
    await storage.set_enabled("g1", "umo:g1", False)
    await storage.close()
    await storage.open()

    engine = engine_for(storage)
    assert await engine.reserve_sent("g1", "待发送", now=200) is None
    assert not await storage.is_enabled("g1", "umo:g1")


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
async def test_recent_answer_keyword_suppresses_alternate_wording(storage, monkeypatch):
    import repeater.content as content_module

    monkeypatch.setattr(
        content_module,
        "extract_keywords",
        lambda text: "prompt-key" if text == "触发消息" else "answer-key",
    )
    engine = engine_for(storage, duplicate_window=10, reply_cooldown_seconds=5)
    for index, answer in enumerate(("答案一", "答案二", "答案二")):
        await engine.learn("g1", "umo:g1", "触发消息", now=100 + index * 3)
        await engine.learn("g1", "umo:g1", answer, now=101 + index * 3)

    reply = await engine.choose_reply("g1", "触发消息", now=120)
    assert reply is not None
    await engine.record_sent("g1", reply, now=120)
    assert await engine.choose_reply("g1", "触发消息", now=126) is None


@pytest.mark.asyncio
async def test_recent_topic_weight_prefers_coherent_answer(storage, monkeypatch):
    import repeater.content as content_module

    keyword_map = {
        "触发消息": "prompt-key",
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
    await engine.learn("g1", "umo:g1", "触发消息", now=100)
    await engine.learn("g1", "umo:g1", "主题答案", now=101)
    for index in range(3):
        await engine.learn("g1", "umo:g1", "触发消息", now=110 + index * 2)
        await engine.learn("g1", "umo:g1", "普通答案", now=111 + index * 2)
    await engine.learn("g1", "umo:g1", "主题词", now=120)
    await engine.learn("g1", "umo:g1", "填充", now=121)

    assert await engine.choose_reply("g1", "触发消息") == "主题答案"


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
async def test_reply_allowed_matches_pallas_cooldown_boundary(storage):
    kwargs = {
        "cooldown_seconds": 5,
        "burst_window_seconds": 180,
        "burst_limit": 3,
    }
    assert await storage.reply_allowed("g1", now=100, **kwargs)
    await storage.record_sent("g1", "第一句", now=100)
    assert not await storage.reply_allowed("g1", now=105, **kwargs)
    assert await storage.reply_allowed("g1", now=106, **kwargs)
    assert await storage.reply_allowed(
        "g1", now=100, cooldown_seconds=0, burst_window_seconds=180, burst_limit=3
    )
    await storage.record_sent("g1", "第二句", now=106)
    await storage.record_sent("g1", "第三句", now=112)
    assert not await storage.reply_allowed("g1", now=118, **kwargs)
    assert await storage.reply_allowed("g1", now=281, **kwargs)
