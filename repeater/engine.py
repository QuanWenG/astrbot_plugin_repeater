from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .config import RepeaterConfig
from .content import RepeaterMessage, ensure_message
from .storage import ReplyCandidate, RepeaterStorage, SpeakGroup


@dataclass(frozen=True, slots=True)
class ProactiveMessage:
    group_key: str
    umo: str
    texts: tuple[RepeaterMessage, ...]


class RepeaterEngine:
    def __init__(
        self,
        storage: RepeaterStorage,
        config: RepeaterConfig,
        *,
        rng: random.Random | None = None,
    ):
        self.storage = storage
        self.config = config
        self.rng = rng or random.Random()

    async def choose_reply(
        self,
        group_key: str,
        message: RepeaterMessage | str,
        *,
        reserved_sends: int = 0,
    ) -> RepeaterMessage | None:
        content = ensure_message(message)
        recent_messages = await self.storage.recent_messages(
            group_key,
            max(
                self.config.repeat_threshold - 1,
                self.config.duplicate_window,
                self.config.topics_size,
            ),
        )
        recent_sent = await self.storage.recent_sent(group_key, self.config.duplicate_window)
        tail = self.config.repeat_threshold - 1
        if (
            tail
            and len(recent_messages) >= tail
            and all(item.key == content.key for item in recent_messages[:tail])
        ):
            if recent_sent and recent_sent[0] == content.key:
                return None
            if await self.storage.reply_allowed(
                group_key,
                now=int(time.time()),
                cooldown_seconds=self.config.reply_cooldown_seconds,
                burst_window_seconds=self.config.reply_burst_window_seconds,
                burst_limit=self.config.reply_burst_limit,
                bypass_cooldown=True,
                reserved_sends=reserved_sends,
            ):
                return content
            return None

        # 与 Pallas 一致：纯图片/表情不做普通上下文检索，只允许上面的
        # 连续复读逻辑触发，避免看到任意表情就高频匹配另一个无关表情。
        if not content.plain_text:
            return None

        if not await self.storage.reply_allowed(
            group_key,
            now=int(time.time()),
            cooldown_seconds=self.config.reply_cooldown_seconds,
            burst_window_seconds=self.config.reply_burst_window_seconds,
            burst_limit=self.config.reply_burst_limit,
            reserved_sends=reserved_sends,
        ):
            return None

        candidates = await self.storage.find_candidates(
            content.keywords, group_key, self.config.cross_group_threshold
        )
        threshold = self.rng.choices(
            self.config.threshold_choices,
            weights=self.config.answer_threshold_weights,
            k=1,
        )[0]
        if len(content.keywords.split()) >= 2:
            threshold = max(1, threshold - 1)
        recent_keys = {item.key for item in recent_messages[: self.config.duplicate_window]}
        topic_tokens = self._topic_tokens(
            await self.storage.recent_topic_messages(group_key, self.config.topics_size),
            self.config.topics_size,
        )
        available = [
            item
            for item in candidates
            if item.count >= threshold
            and (not content.has_media or item.has_media)
            and self._has_available_variant(item, content, recent_sent, recent_keys)
        ]
        if not available:
            return None
        chosen = self.rng.choices(
            available,
            weights=[
                min(item.count, 10)
                + self._topic_hits(item.keywords, topic_tokens) * self.config.topics_importance
                for item in available
            ],
            k=1,
        )[0]
        variants = [
            variant
            for variant in chosen.variants
            if variant.content_key not in recent_sent
            and variant.content_key != content.key
            and (chosen.count >= 3 or variant.content_key not in recent_keys)
        ]
        if not variants:
            return None
        return self.rng.choices(
            variants, weights=[max(1, variant.count) for variant in variants], k=1
        )[0].message

    @staticmethod
    def _topic_tokens(messages: list[RepeaterMessage], limit: int) -> list[str]:
        tokens: list[str] = []
        for message in messages[:limit]:
            if message.plain_text:
                tokens.extend(message.keywords.split())
        return tokens[:limit]

    @staticmethod
    def _topic_hits(keywords: str, topic_tokens: list[str]) -> int:
        return sum(topic_tokens.count(token) for token in keywords.split() if token)

    @staticmethod
    def _has_available_variant(
        candidate: ReplyCandidate,
        content: RepeaterMessage,
        recent_sent: list[str],
        recent_keys: set[str],
    ) -> bool:
        for variant in candidate.variants:
            if variant.content_key in recent_sent or variant.content_key == content.key:
                continue
            if candidate.count < 3 and variant.content_key in recent_keys:
                continue
            return True
        return False

    async def learn(
        self,
        group_key: str,
        umo: str,
        message: RepeaterMessage | str,
        *,
        now: int | None = None,
    ) -> None:
        content = ensure_message(message)
        await self.storage.record_message(
            group_key,
            umo,
            content,
            content.keywords,
            now=now,
            max_messages=self.config.max_messages_per_group,
        )

    async def record_sent(
        self,
        group_key: str,
        message: RepeaterMessage | str,
        *,
        now: int | None = None,
    ) -> None:
        await self.storage.record_sent(
            group_key,
            ensure_message(message),
            now=now,
            keep=max(100, self.config.duplicate_window),
        )

    def _group_is_ready(self, group: SpeakGroup, now: int) -> bool:
        if group.last_spoke is not None and group.last_spoke >= group.last_time:
            return False
        duration = max(0, group.last_time - group.first_time)
        average_interval = duration / group.message_count
        delay = (
            self.config.speak_base_delay_seconds
            + average_interval * self.config.speak_activity_factor
        )
        return now - group.last_time >= delay

    async def choose_proactive(self, *, now: int | None = None) -> ProactiveMessage | None:
        now = int(time.time()) if now is None else now
        groups = [
            item for item in await self.storage.speak_groups() if self._group_is_ready(item, now)
        ]
        if not groups:
            return None
        groups.sort(
            key=lambda item: item.message_count / max(1, item.last_time - item.first_time),
            reverse=True,
        )
        for group in groups:
            if not await self.storage.reply_allowed(
                group.group_key,
                now=now,
                cooldown_seconds=self.config.reply_cooldown_seconds,
                burst_window_seconds=self.config.reply_burst_window_seconds,
                burst_limit=self.config.reply_burst_limit,
                bypass_cooldown=True,
            ):
                continue
            recent = await self.storage.recent_sent(
                group.group_key, self.config.duplicate_window
            )
            pool = await self.storage.group_messages(group.group_key, recent)
            if not pool:
                continue
            topics = self._topic_tokens(
                await self.storage.recent_topic_messages(
                    group.group_key, self.config.topics_size
                ),
                self.config.topics_size,
            )
            topical = [
                message
                for message in pool
                if self._topic_hits(message.keywords, topics) > 0
            ]
            choices = topical or pool
            first = self.rng.choices(
                choices,
                weights=[
                    max(1, self._topic_hits(message.keywords, topics))
                    for message in choices
                ],
                k=1,
            )[0]
            messages = [first]
            while (
                len(messages) < self.config.speak_continuous_max
                and self.rng.random() < self.config.speak_continuous_probability
            ):
                follow = await self.choose_reply(
                    group.group_key,
                    messages[-1],
                    reserved_sends=len(messages),
                )
                if not follow or follow.key in {item.key for item in messages}:
                    break
                messages.append(follow)
            return ProactiveMessage(group.group_key, group.umo, tuple(messages))
        return None
