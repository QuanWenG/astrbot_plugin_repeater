from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .config import RepeaterConfig
from .storage import RepeaterStorage, SpeakGroup
from .text import extract_keywords


@dataclass(frozen=True, slots=True)
class ProactiveMessage:
    group_key: str
    umo: str
    texts: tuple[str, ...]


class RepeaterEngine:
    def __init__(self, storage: RepeaterStorage, config: RepeaterConfig, *, rng: random.Random | None = None):
        self.storage = storage
        self.config = config
        self.rng = rng or random.Random()

    async def choose_reply(self, group_key: str, text: str) -> str | None:
        recent_messages = await self.storage.recent_messages(
            group_key, max(self.config.repeat_threshold - 1, self.config.duplicate_window)
        )
        recent_sent = await self.storage.recent_sent(group_key, self.config.duplicate_window)
        tail = self.config.repeat_threshold - 1
        if tail and len(recent_messages) >= tail and all(item == text for item in recent_messages[:tail]):
            return text if not recent_sent or recent_sent[0] != text else None

        candidates = await self.storage.find_candidates(
            extract_keywords(text), group_key, self.config.cross_group_threshold
        )
        excluded = set(recent_messages[: self.config.duplicate_window])
        excluded.update(recent_sent)
        excluded.add(text)
        threshold = self.rng.choices(
            self.config.threshold_choices, weights=self.config.answer_threshold_weights, k=1
        )[0]
        available = [
            item for item in candidates
            if item.count >= threshold
            and item.text not in recent_sent
            and item.text != text
            and (item.count >= 3 or item.text not in recent_messages)
        ]
        if not available:
            return None
        return self.rng.choices(available, weights=[min(item.count, 10) for item in available], k=1)[0].text

    async def learn(self, group_key: str, umo: str, text: str, *, now: int | None = None) -> None:
        await self.storage.record_message(
            group_key, umo, text, extract_keywords(text), now=now,
            max_messages=self.config.max_messages_per_group,
        )

    async def record_sent(self, group_key: str, text: str, *, now: int | None = None) -> None:
        await self.storage.record_sent(group_key, text, now=now, keep=max(100, self.config.duplicate_window))

    def _group_is_ready(self, group: SpeakGroup, now: int) -> bool:
        if group.last_spoke is not None and group.last_spoke >= group.last_time:
            return False
        duration = max(0, group.last_time - group.first_time)
        average_interval = duration / group.message_count
        delay = self.config.speak_base_delay_seconds + average_interval * self.config.speak_activity_factor
        return now - group.last_time >= delay

    async def choose_proactive(self, *, now: int | None = None) -> ProactiveMessage | None:
        now = now or int(time.time())
        groups = [item for item in await self.storage.speak_groups() if self._group_is_ready(item, now)]
        if not groups:
            return None
        groups.sort(
            key=lambda item: item.message_count / max(1, item.last_time - item.first_time),
            reverse=True,
        )
        for group in groups:
            recent = await self.storage.recent_sent(group.group_key, self.config.duplicate_window)
            first = await self.storage.random_group_message(group.group_key, recent)
            if not first:
                continue
            texts = [first]
            while (
                len(texts) < self.config.speak_continuous_max
                and self.rng.random() < self.config.speak_continuous_probability
            ):
                follow = await self.choose_reply(group.group_key, texts[-1])
                if not follow or follow in texts:
                    break
                texts.append(follow)
            return ProactiveMessage(group.group_key, group.umo, tuple(texts))
        return None

