from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass

from .config import RepeaterConfig
from .content import RepeaterMessage, ensure_message
from .storage import ReplyCandidate, RepeaterStorage
from .text import should_skip_context_lookup


@dataclass(frozen=True, slots=True)
class ProactiveMessage:
    group_key: str
    umo: str
    message: RepeaterMessage


@dataclass(slots=True)
class _RuntimeActivity:
    umo: str
    message_count: int
    first_time: int
    last_time: int
    last_spoke: int | None = None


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
        self._runtime_activity: dict[str, _RuntimeActivity] = {}
        self._runtime_last_sent: dict[str, str] = {}
        self._runtime_reply_keywords: dict[str, deque[str]] = {}
        self._runtime_proactive_recent: dict[str, deque[str]] = {}

    async def choose_reply(
        self,
        group_key: str,
        message: RepeaterMessage | str,
        *,
        now: int | None = None,
    ) -> RepeaterMessage | None:
        now = int(time.time()) if now is None else now
        if not await self.storage.reply_allowed(
            group_key,
            now=now,
            cooldown_seconds=self.config.reply_cooldown_seconds,
            burst_window_seconds=self.config.reply_burst_window_seconds,
            burst_limit=self.config.reply_burst_limit,
        ):
            return None

        content = ensure_message(message)
        recent_records = await self.storage.recent_message_records(
            group_key,
            max(
                self.config.repeat_threshold - 1,
                self.config.duplicate_window,
                self.config.topics_size,
            ),
        )
        recent_messages = [
            record.message
            for record in recent_records
            if not record.is_bot and not self.config.is_ignored_user(record.author_id)
        ]
        recent_sent = await self.storage.recent_sent(group_key, self.config.duplicate_window)
        tail = self.config.repeat_threshold - 1
        if (
            tail
            and len(recent_messages) >= tail
            and all(item.key == content.key for item in recent_messages[:tail])
        ):
            # Pallas suppresses only an immediately repeated bot echo. A first
            # repeat is still valid even when the bot has not spoken in this run.
            if self._runtime_last_sent.get(group_key) == content.key:
                return None
            return content

        # 与 Pallas 一致：纯图片/表情不做普通上下文检索，只允许上面的
        # 连续复读逻辑触发，避免看到任意表情就高频匹配另一个无关表情。
        if not content.plain_text:
            return None
        if should_skip_context_lookup(content.plain_text, content.keywords):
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
        recent_reply_keywords = set(self._runtime_reply_keywords.get(group_key, ()))
        # Pallas excludes an answer from the same keyword bucket as the query;
        # otherwise a generic word can become a self-repeating response.
        topic_tokens = self._topic_tokens(
            await self.storage.recent_topic_messages(group_key, self.config.topics_size),
            self.config.topics_size,
        )
        available = [
            item
            for item in candidates
            if item.count >= threshold
            and item.keywords not in recent_reply_keywords
            and item.keywords != content.keywords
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
        author_id: str | int | None = None,
        is_bot: bool = False,
        event_key: str | None = None,
    ) -> bool:
        if is_bot or self.config.is_ignored_user(author_id):
            return False
        content = ensure_message(message)
        now = int(time.time()) if now is None else now
        await self.storage.record_message(
            group_key,
            umo,
            content,
            content.keywords,
            now=now,
            max_messages=self.config.max_messages_per_group,
            author_id=author_id,
            is_bot=is_bot,
            event_key=event_key,
        )
        activity = self._runtime_activity.get(group_key)
        if activity is None:
            self._runtime_activity[group_key] = _RuntimeActivity(
                umo=umo,
                message_count=1,
                first_time=now,
                last_time=now,
            )
            return True
        activity.umo = umo
        activity.message_count += 1
        activity.first_time = min(activity.first_time, now)
        activity.last_time = max(activity.last_time, now)
        return True

    async def reserve_sent(
        self,
        group_key: str,
        message: RepeaterMessage | str,
        *,
        now: int | None = None,
    ) -> str | None:
        now = int(time.time()) if now is None else now
        return await self.storage.reserve_send(
            group_key,
            message,
            now=now,
            cooldown_seconds=self.config.reply_cooldown_seconds,
            burst_window_seconds=self.config.reply_burst_window_seconds,
            burst_limit=self.config.reply_burst_limit,
        )

    async def complete_reserved(
        self, group_key: str, reservation_id: str, *, now: int | None = None
    ) -> bool:
        now = int(time.time()) if now is None else now
        message = await self.storage.complete_send(
            reservation_id,
            now=now,
            keep=max(100, self.config.duplicate_window),
        )
        if message is None:
            return False
        self._note_sent(group_key, message, now)
        return True

    async def cancel_reserved(self, reservation_id: str) -> None:
        await self.storage.cancel_send(reservation_id)

    async def record_sent(
        self,
        group_key: str,
        message: RepeaterMessage | str,
        *,
        now: int | None = None,
    ) -> None:
        content = ensure_message(message)
        now = int(time.time()) if now is None else now
        await self.storage.record_sent(
            group_key,
            content,
            now=now,
            keep=max(100, self.config.duplicate_window),
        )
        self._note_sent(group_key, content, now)

    def _note_sent(self, group_key: str, content: RepeaterMessage, now: int) -> None:
        self._runtime_last_sent[group_key] = content.key
        history = self._runtime_reply_keywords.get(group_key)
        if history is None:
            history = deque(maxlen=self.config.duplicate_window)
            self._runtime_reply_keywords[group_key] = history
        history.append(content.keywords)
        activity = self._runtime_activity.get(group_key)
        if activity is not None:
            activity.last_spoke = now

    def _group_is_ready(self, group: _RuntimeActivity, now: int) -> bool:
        if group.message_count < 10 or group.last_spoke is None:
            return False
        if group.last_spoke > group.last_time:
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
            (group_key, activity)
            for group_key, activity in self._runtime_activity.items()
            if self._group_is_ready(activity, now)
        ]
        groups.sort(
            key=lambda item: item[1].message_count
            / max(1, item[1].last_time - item[1].first_time),
            reverse=True,
        )
        for group_key, group in groups:
            if not await self.storage.reply_allowed(
                group_key,
                now=now,
                cooldown_seconds=self.config.reply_cooldown_seconds,
                burst_window_seconds=self.config.reply_burst_window_seconds,
                burst_limit=self.config.reply_burst_limit,
            ):
                continue
            recent = set(await self.storage.recent_sent(group_key, self.config.duplicate_window))
            proactive_history = self._runtime_proactive_recent.get(group_key, ())
            recent.update(proactive_history)
            records = await self.storage.recent_group_records(
                group_key, self.config.proactive_recent_messages
            )
            pool = []
            for record in records:
                if record.is_bot or self.config.is_ignored_user(record.author_id):
                    continue
                message = record.message
                if message.key in recent:
                    continue
                plain_text = message.plain_text
                if plain_text and "\n" in plain_text:
                    continue
                pool.append(message)
            if not pool:
                continue
            topics = self._topic_tokens(
                await self.storage.recent_topic_messages(group_key, self.config.topics_size),
                self.config.topics_size,
            )
            topical = [
                message for message in pool if self._topic_hits(message.keywords, topics) > 0
            ]
            choices = topical or pool
            message = self.rng.choices(
                choices,
                weights=[
                    max(1, self._topic_hits(candidate.keywords, topics))
                    for candidate in choices
                ],
                k=1,
            )[0]
            history = self._runtime_proactive_recent.get(group_key)
            if history is None:
                history = deque(maxlen=self.config.duplicate_window)
                self._runtime_proactive_recent[group_key] = history
            history.append(message.key)
            return ProactiveMessage(group_key, group.umo, message)
        return None
