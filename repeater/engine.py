from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .config import RepeaterConfig
from .content import RepeaterMessage, ensure_message
from .storage import RepeaterStorage, SpeakGroup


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
        self, group_key: str, message: RepeaterMessage | str
    ) -> RepeaterMessage | None:
        content = ensure_message(message)
        recent_messages = await self.storage.recent_messages(
            group_key, max(self.config.repeat_threshold - 1, self.config.duplicate_window)
        )
        recent_sent = await self.storage.recent_sent(group_key, self.config.duplicate_window)
        tail = self.config.repeat_threshold - 1
        if (
            tail
            and len(recent_messages) >= tail
            and all(item.key == content.key for item in recent_messages[:tail])
        ):
            return content if not recent_sent or recent_sent[0] != content.key else None

        # 与 Pallas 一致：纯图片/表情不做普通上下文检索，只允许上面的
        # 连续复读逻辑触发，避免看到任意表情就高频匹配另一个无关表情。
        if not content.plain_text:
            return None

        candidates = await self.storage.find_candidates(
            content.keywords, group_key, self.config.cross_group_threshold
        )
        recent_keys = {item.key for item in recent_messages[: self.config.duplicate_window]}
        threshold = self.rng.choices(
            self.config.threshold_choices,
            weights=self.config.answer_threshold_weights,
            k=1,
        )[0]
        available = [
            item
            for item in candidates
            if item.count >= threshold
            and item.message.key not in recent_sent
            and item.message.key != content.key
            and (not content.has_media or item.message.has_media)
            and (item.count >= 3 or item.message.key not in recent_keys)
        ]
        if not available:
            return None
        return self.rng.choices(
            available, weights=[min(item.count, 10) for item in available], k=1
        )[0].message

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
        now = now or int(time.time())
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
            recent = await self.storage.recent_sent(
                group.group_key, self.config.duplicate_window
            )
            first = await self.storage.random_group_message(group.group_key, recent)
            if not first:
                continue
            messages = [first]
            while (
                len(messages) < self.config.speak_continuous_max
                and self.rng.random() < self.config.speak_continuous_probability
            ):
                follow = await self.choose_reply(group.group_key, messages[-1])
                if not follow or follow.key in {item.key for item in messages}:
                    break
                messages.append(follow)
            return ProactiveMessage(group.group_key, group.umo, tuple(messages))
        return None
