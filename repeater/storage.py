from __future__ import annotations

import asyncio
import contextlib
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import aiosqlite

from .content import RepeaterMessage, ensure_message


@dataclass(frozen=True, slots=True)
class ReplyVariant:
    message: RepeaterMessage
    content_key: str
    count: int


@dataclass(frozen=True, slots=True)
class ReplyCandidate:
    message: RepeaterMessage
    keywords: str
    signature: str
    variants: tuple[ReplyVariant, ...]
    count: int
    group_count: int
    local: bool
    has_media: bool


@dataclass(frozen=True, slots=True)
class StoredMessage:
    message: RepeaterMessage
    author_id: str | None
    is_bot: bool
    event_key: str | None
    created_at: int


@dataclass(frozen=True, slots=True)
class GroupStats:
    enabled: bool
    message_count: int
    relation_count: int
    last_spoke: int | None


@dataclass(frozen=True, slots=True)
class SpeakGroup:
    group_key: str
    umo: str
    message_count: int
    first_time: int
    last_time: int
    last_spoke: int | None


SCHEMA_V4 = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS group_settings (
    group_key TEXT PRIMARY KEY,
    umo TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_seen INTEGER NOT NULL,
    last_spoke INTEGER,
    learning_barrier INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_key TEXT NOT NULL,
    content_key TEXT NOT NULL,
    payload TEXT NOT NULL,
    keywords TEXT NOT NULL,
    has_media INTEGER NOT NULL DEFAULT 0,
    author_id TEXT,
    is_bot INTEGER NOT NULL DEFAULT 0,
    event_key TEXT,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_group_time
    ON messages(group_key, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_messages_content
    ON messages(group_key, content_key);
CREATE INDEX IF NOT EXISTS idx_messages_group_author
    ON messages(group_key, author_id, is_bot, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS context_answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    context_key TEXT NOT NULL,
    answer_signature TEXT NOT NULL,
    answer_key TEXT NOT NULL,
    answer_payload TEXT NOT NULL,
    answer_keywords TEXT NOT NULL,
    answer_has_media INTEGER NOT NULL DEFAULT 0,
    group_key TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    last_seen INTEGER NOT NULL,
    UNIQUE(context_key, answer_signature, group_key)
);
CREATE INDEX IF NOT EXISTS idx_context_lookup ON context_answers(context_key);
CREATE INDEX IF NOT EXISTS idx_context_group ON context_answers(group_key);
CREATE TABLE IF NOT EXISTS context_answer_variants (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    context_answer_id INTEGER NOT NULL,
    content_key TEXT NOT NULL,
    payload TEXT NOT NULL,
    has_media INTEGER NOT NULL DEFAULT 0,
    count INTEGER NOT NULL DEFAULT 1,
    last_seen INTEGER NOT NULL,
    UNIQUE(context_answer_id, content_key),
    FOREIGN KEY(context_answer_id) REFERENCES context_answers(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_answer_variants_parent
    ON context_answer_variants(context_answer_id);
CREATE INDEX IF NOT EXISTS idx_answer_variants_content
    ON context_answer_variants(content_key);
CREATE TABLE IF NOT EXISTS sent_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_key TEXT NOT NULL,
    content_key TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sent_group_time
    ON sent_history(group_key, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS banned_contents (
    group_key TEXT NOT NULL,
    content_key TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY(group_key, content_key)
);
CREATE TABLE IF NOT EXISTS banned_keywords (
    group_key TEXT NOT NULL,
    keyword TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY(group_key, keyword)
);
CREATE TABLE IF NOT EXISTS processed_events (
    event_key TEXT PRIMARY KEY,
    group_key TEXT NOT NULL,
    seen_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_processed_events_seen
    ON processed_events(seen_at);
CREATE TABLE IF NOT EXISTS send_reservations (
    reservation_id TEXT PRIMARY KEY,
    group_key TEXT NOT NULL,
    content_key TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_send_reservations_group
    ON send_reservations(group_key, expires_at);
PRAGMA user_version=4;
"""


class RepeaterStorage:
    def __init__(self, path: str | Path, *, enabled_default: bool = True):
        self.path = Path(path)
        self.enabled_default = enabled_default
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("repeater storage is not open")
        return self._db

    async def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA foreign_keys=ON")
        await self._db.execute("PRAGMA busy_timeout=5000")
        await self._ensure_schema()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def _ensure_schema(self) -> None:
        row = await (
            await self.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='messages'"
            )
        ).fetchone()
        if row is None:
            try:
                await self.db.executescript(SCHEMA_V4)
                await self.db.execute("PRAGMA user_version=4")
                await self.db.commit()
            except Exception:
                with contextlib.suppress(Exception):
                    await self.db.execute("ROLLBACK")
                raise
            return
        columns = await (await self.db.execute("PRAGMA table_info(messages)")).fetchall()
        if any(column["name"] == "text" for column in columns):
            await self._migrate_legacy_schema()
            return
        context_columns = {
            column["name"]
            for column in await (await self.db.execute("PRAGMA table_info(context_answers)")).fetchall()
        }
        if "answer_signature" not in context_columns:
            await self._migrate_v2_schema()
            return
        try:
            message_column_names = {
                column["name"]
                for column in await (await self.db.execute("PRAGMA table_info(messages)")).fetchall()
            }
            for name, definition in (
                ("author_id", "TEXT"),
                ("is_bot", "INTEGER NOT NULL DEFAULT 0"),
                ("event_key", "TEXT"),
            ):
                if name not in message_column_names:
                    await self.db.execute(f"ALTER TABLE messages ADD COLUMN {name} {definition}")
            await self.db.executescript(SCHEMA_V4)
            variant_columns = {
                column["name"]
                for column in await (
                    await self.db.execute("PRAGMA table_info(context_answer_variants)")
                ).fetchall()
            }
            if "has_media" not in variant_columns:
                await self.db.execute(
                    "ALTER TABLE context_answer_variants ADD COLUMN has_media INTEGER NOT NULL DEFAULT 0"
                )
            await self.db.execute("PRAGMA user_version=4")
            await self.db.commit()
        except Exception:
            with contextlib.suppress(Exception):
                await self.db.execute("ROLLBACK")
            raise

    async def _migrate_legacy_schema(self) -> None:
        try:
            await self.db.execute("BEGIN IMMEDIATE")
            for index in (
                "idx_messages_group_time",
                "idx_context_lookup",
                "idx_context_group",
                "idx_sent_group_time",
            ):
                await self.db.execute(f"DROP INDEX IF EXISTS {index}")
            for table in (
                "group_settings",
                "messages",
                "context_answers",
                "sent_history",
                "banned_phrases",
            ):
                await self.db.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")
            await self._create_schema_in_transaction()

            await self.db.execute(
                """INSERT INTO group_settings(group_key, umo, enabled, last_seen, last_spoke)
                   SELECT group_key, umo, enabled, last_seen, last_spoke
                   FROM group_settings_legacy"""
            )

            rows = await (
                await self.db.execute(
                    "SELECT group_key, text, keywords, created_at FROM messages_legacy ORDER BY id"
                )
            ).fetchall()
            for row in rows:
                message = RepeaterMessage.from_text(row["text"])
                await self.db.execute(
                    """INSERT INTO messages(
                           group_key, content_key, payload, keywords, has_media, created_at
                       ) VALUES (?, ?, ?, ?, 0, ?)""",
                    (
                        row["group_key"],
                        message.key,
                        message.to_json(),
                        row["keywords"],
                        row["created_at"],
                    ),
                )

            rows = await (
                await self.db.execute(
                    """SELECT context_key, answer_text, answer_keywords, group_key, count, last_seen
                       FROM context_answers_legacy ORDER BY id"""
                )
            ).fetchall()
            for row in rows:
                answer = RepeaterMessage.from_text(row["answer_text"])
                await self._upsert_relation(
                    row["context_key"],
                    row["group_key"],
                    answer,
                    row["answer_keywords"],
                    int(row["count"]),
                    int(row["last_seen"]),
                )

            rows = await (
                await self.db.execute(
                    "SELECT group_key, text, created_at FROM sent_history_legacy ORDER BY id"
                )
            ).fetchall()
            for row in rows:
                message = RepeaterMessage.from_text(row["text"])
                await self.db.execute(
                    """INSERT INTO sent_history(group_key, content_key, payload, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (row["group_key"], message.key, message.to_json(), row["created_at"]),
                )

            rows = await (
                await self.db.execute(
                    "SELECT group_key, text, created_at FROM banned_phrases_legacy"
                )
            ).fetchall()
            for row in rows:
                message = RepeaterMessage.from_text(row["text"])
                await self.db.execute(
                    """INSERT OR REPLACE INTO banned_contents(group_key, content_key, created_at)
                       VALUES (?, ?, ?)""",
                    (row["group_key"], message.key, row["created_at"]),
                )
            for table in (
                "group_settings",
                "messages",
                "context_answers",
                "sent_history",
                "banned_phrases",
            ):
                await self.db.execute(f"DROP TABLE {table}_legacy")
            await self.db.execute("PRAGMA user_version=4")
            await self.db.commit()
        except Exception:
            with contextlib.suppress(Exception):
                await self.db.execute("ROLLBACK")
            raise

    async def _create_schema_in_transaction(self) -> None:
        for statement in SCHEMA_V4.split(";"):
            sql = statement.strip()
            if sql and sql.upper() != "BEGIN IMMEDIATE":
                await self.db.execute(sql)

    async def _upsert_relation(
        self,
        context_key: str,
        group_key: str,
        answer: RepeaterMessage,
        answer_keywords: str,
        count: int,
        last_seen: int,
    ) -> None:
        await self._upsert_relation_data(
            context_key=context_key,
            group_key=group_key,
            answer_key=answer.key,
            answer_payload=answer.to_json(),
            answer_keywords=answer_keywords,
            answer_has_media=answer.has_media,
            count=count,
            last_seen=last_seen,
        )

    async def _upsert_relation_data(
        self,
        *,
        context_key: str,
        group_key: str,
        answer_key: str,
        answer_payload: str,
        answer_keywords: str,
        answer_has_media: bool,
        count: int,
        last_seen: int,
    ) -> None:
        signature = answer_key if answer_has_media else answer_keywords
        await self.db.execute(
            """INSERT INTO context_answers(
                   context_key, answer_signature, answer_key, answer_payload,
                   answer_keywords, answer_has_media, group_key, count, last_seen
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(context_key, answer_signature, group_key)
               DO UPDATE SET answer_key=excluded.answer_key,
                             answer_payload=excluded.answer_payload,
                             answer_keywords=excluded.answer_keywords,
                             answer_has_media=excluded.answer_has_media,
                             count=context_answers.count+excluded.count,
                             last_seen=MAX(context_answers.last_seen, excluded.last_seen)""",
            (
                context_key,
                signature,
                answer_key,
                answer_payload,
                answer_keywords,
                int(answer_has_media),
                group_key,
                count,
                last_seen,
            ),
        )
        row = await (
            await self.db.execute(
                """SELECT id FROM context_answers
                   WHERE context_key=? AND answer_signature=? AND group_key=?""",
                (context_key, signature, group_key),
            )
        ).fetchone()
        await self.db.execute(
            """INSERT INTO context_answer_variants(
                   context_answer_id, content_key, payload, has_media, count, last_seen
               ) VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(context_answer_id, content_key)
               DO UPDATE SET payload=excluded.payload,
                             has_media=excluded.has_media,
                             count=context_answer_variants.count+excluded.count,
                             last_seen=MAX(context_answer_variants.last_seen, excluded.last_seen)""",
            (
                row["id"],
                answer_key,
                answer_payload,
                int(answer_has_media),
                count,
                last_seen,
            ),
        )

    async def _migrate_v2_schema(self) -> None:
        """Upgrade V2 relation rows into aggregate answers and variants atomically."""
        try:
            await self.db.execute("BEGIN IMMEDIATE")
            settings_columns = {
                column["name"]
                for column in await (await self.db.execute("PRAGMA table_info(group_settings)")).fetchall()
            }
            if "learning_barrier" not in settings_columns:
                await self.db.execute(
                    "ALTER TABLE group_settings ADD COLUMN learning_barrier INTEGER NOT NULL DEFAULT 0"
                )
            message_columns = {
                column["name"]
                for column in await (await self.db.execute("PRAGMA table_info(messages)")).fetchall()
            }
            for name, definition in (
                ("author_id", "TEXT"),
                ("is_bot", "INTEGER NOT NULL DEFAULT 0"),
                ("event_key", "TEXT"),
            ):
                if name not in message_columns:
                    await self.db.execute(f"ALTER TABLE messages ADD COLUMN {name} {definition}")
            await self.db.execute("DROP INDEX IF EXISTS idx_context_lookup")
            await self.db.execute("DROP INDEX IF EXISTS idx_context_group")
            await self.db.execute("ALTER TABLE context_answers RENAME TO context_answers_v2")
            await self._create_schema_in_transaction()
            rows = await (
                await self.db.execute(
                    """SELECT context_key, answer_key, answer_payload, answer_keywords,
                              answer_has_media, group_key, count, last_seen
                       FROM context_answers_v2 ORDER BY id"""
                )
            ).fetchall()
            for row in rows:
                await self._upsert_relation_data(
                    context_key=row["context_key"],
                    group_key=row["group_key"],
                    answer_key=row["answer_key"],
                    answer_payload=row["answer_payload"],
                    answer_keywords=row["answer_keywords"],
                    answer_has_media=bool(row["answer_has_media"]),
                    count=int(row["count"]),
                    last_seen=int(row["last_seen"]),
                )
            await self.db.execute("DROP TABLE context_answers_v2")
            await self.db.execute("PRAGMA user_version=4")
            await self.db.commit()
        except Exception:
            with contextlib.suppress(Exception):
                await self.db.execute("ROLLBACK")
            raise

    async def ensure_group(self, group_key: str, umo: str, now: int | None = None) -> None:
        now = int(time.time()) if now is None else now
        await self.db.execute(
            """INSERT INTO group_settings(group_key, umo, enabled, last_seen)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(group_key) DO UPDATE SET umo=excluded.umo, last_seen=excluded.last_seen""",
            (group_key, umo, int(self.enabled_default), now),
        )

    async def is_enabled(self, group_key: str, umo: str = "", now: int | None = None) -> bool:
        async with self._lock:
            await self.ensure_group(group_key, umo or group_key, now)
            row = await (
                await self.db.execute(
                    "SELECT enabled FROM group_settings WHERE group_key=?", (group_key,)
                )
            ).fetchone()
            await self.db.commit()
        return bool(row["enabled"])

    async def set_enabled(self, group_key: str, umo: str, enabled: bool) -> None:
        async with self._lock:
            await self.ensure_group(group_key, umo)
            await self.db.execute(
                "UPDATE group_settings SET enabled=?, learning_barrier=1 WHERE group_key=?",
                (int(enabled), group_key),
            )
            await self.db.commit()

    async def break_context(self, group_key: str, umo: str = "", now: int | None = None) -> None:
        async with self._lock:
            await self.ensure_group(group_key, umo or group_key, now)
            await self.db.execute(
                "UPDATE group_settings SET learning_barrier=1 WHERE group_key=?",
                (group_key,),
            )
            await self.db.commit()

    async def claim_event(
        self,
        event_key: str,
        group_key: str,
        *,
        now: int,
        retention_seconds: int = 86_400,
    ) -> bool:
        if not event_key:
            return True
        async with self._lock:
            await self.db.execute(
                "DELETE FROM processed_events WHERE seen_at<?",
                (now - max(60, retention_seconds),),
            )
            cursor = await self.db.execute(
                "INSERT OR IGNORE INTO processed_events(event_key, group_key, seen_at) VALUES (?, ?, ?)",
                (event_key, group_key, now),
            )
            await self.db.commit()
        return cursor.rowcount == 1

    async def _purge_expired_reservations(self, now: int) -> None:
        await self.db.execute(
            "DELETE FROM send_reservations WHERE expires_at<=?",
            (now,),
        )

    async def _reply_allowed_unlocked(
        self,
        group_key: str,
        *,
        now: int,
        cooldown_seconds: int,
        burst_window_seconds: int,
        burst_limit: int,
    ) -> bool:
        # Both reply selection and the final send reservation must honor /off.
        # Callers hold _lock, so the check and reservation cannot race set_enabled.
        settings = await (
            await self.db.execute(
                "SELECT enabled FROM group_settings WHERE group_key=?", (group_key,)
            )
        ).fetchone()
        enabled = self.enabled_default if settings is None else bool(settings["enabled"])
        if not enabled:
            return False
        pending = await (
            await self.db.execute(
                "SELECT 1 FROM send_reservations WHERE group_key=? LIMIT 1",
                (group_key,),
            )
        ).fetchone()
        if pending is not None:
            return False
        rows = await (
            await self.db.execute(
                """SELECT created_at FROM sent_history
                   WHERE group_key=? ORDER BY created_at DESC, id DESC LIMIT ?""",
                (group_key, max(2, burst_limit + 1)),
            )
        ).fetchall()
        if rows and cooldown_seconds > 0:
            # Pallas uses `last_reply + cooldown < now`, so the exact boundary
            # is still inside the cooldown window.
            if int(rows[0]["created_at"]) + cooldown_seconds >= now:
                return False
        if burst_limit > 0:
            recent = sum(
                1
                for row in rows
                if now - int(row["created_at"]) < burst_window_seconds
            )
            if recent >= burst_limit:
                return False
        return True

    async def reply_allowed(
        self,
        group_key: str,
        *,
        now: int,
        cooldown_seconds: int,
        burst_window_seconds: int,
        burst_limit: int,
    ) -> bool:
        async with self._lock:
            await self._purge_expired_reservations(now)
            allowed = await self._reply_allowed_unlocked(
                group_key,
                now=now,
                cooldown_seconds=cooldown_seconds,
                burst_window_seconds=burst_window_seconds,
                burst_limit=burst_limit,
            )
            await self.db.commit()
            return allowed

    async def reserve_send(
        self,
        group_key: str,
        message: RepeaterMessage | str,
        *,
        now: int,
        cooldown_seconds: int,
        burst_window_seconds: int,
        burst_limit: int,
        ttl_seconds: int = 120,
    ) -> str | None:
        content = ensure_message(message)
        reservation_id = uuid.uuid4().hex
        async with self._lock:
            await self._purge_expired_reservations(now)
            if not await self._reply_allowed_unlocked(
                group_key,
                now=now,
                cooldown_seconds=cooldown_seconds,
                burst_window_seconds=burst_window_seconds,
                burst_limit=burst_limit,
            ):
                await self.db.commit()
                return None
            await self.db.execute(
                """INSERT INTO send_reservations(
                       reservation_id, group_key, content_key, payload, created_at, expires_at
                   ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    reservation_id,
                    group_key,
                    content.key,
                    content.to_json(),
                    now,
                    now + max(5, ttl_seconds),
                ),
            )
            await self.db.commit()
        return reservation_id

    async def complete_send(
        self,
        reservation_id: str,
        *,
        now: int,
        keep: int = 100,
    ) -> RepeaterMessage | None:
        async with self._lock:
            row = await (
                await self.db.execute(
                    """SELECT group_key, content_key, payload, expires_at
                       FROM send_reservations WHERE reservation_id=?""",
                    (reservation_id,),
                )
            ).fetchone()
            if row is None or int(row["expires_at"]) <= now:
                await self.db.execute(
                    "DELETE FROM send_reservations WHERE reservation_id=?",
                    (reservation_id,),
                )
                await self.db.commit()
                return None
            message = RepeaterMessage.from_json(row["payload"])
            await self.db.execute(
                "DELETE FROM send_reservations WHERE reservation_id=?",
                (reservation_id,),
            )
            await self.db.execute(
                """INSERT INTO sent_history(group_key, content_key, payload, created_at)
                   VALUES (?, ?, ?, ?)""",
                (row["group_key"], row["content_key"], row["payload"], now),
            )
            await self.db.execute(
                "UPDATE group_settings SET last_spoke=? WHERE group_key=?",
                (now, row["group_key"]),
            )
            await self.db.execute(
                """DELETE FROM sent_history WHERE group_key=? AND id NOT IN (
                       SELECT id FROM sent_history WHERE group_key=? ORDER BY id DESC LIMIT ?
                   )""",
                (row["group_key"], row["group_key"], max(1, keep)),
            )
            await self.db.commit()
        return message

    async def cancel_send(self, reservation_id: str) -> None:
        async with self._lock:
            await self.db.execute(
                "DELETE FROM send_reservations WHERE reservation_id=?",
                (reservation_id,),
            )
            await self.db.commit()

    async def recent_message_records(self, group_key: str, limit: int) -> list[StoredMessage]:
        rows = await (
            await self.db.execute(
                """SELECT payload, author_id, is_bot, event_key, created_at
                   FROM messages WHERE group_key=? ORDER BY id DESC LIMIT ?""",
                (group_key, limit),
            )
        ).fetchall()
        return _stored_messages(rows)

    async def recent_messages(self, group_key: str, limit: int) -> list[RepeaterMessage]:
        return [record.message for record in await self.recent_message_records(group_key, limit)]

    async def recent_group_records(self, group_key: str, limit: int) -> list[StoredMessage]:
        rows = await (
            await self.db.execute(
                """SELECT m.payload, m.author_id, m.is_bot, m.event_key, m.created_at
                   FROM messages AS m
                   WHERE m.group_key=?
                     AND NOT EXISTS (
                         SELECT 1 FROM banned_contents bc
                         WHERE bc.group_key=m.group_key AND bc.content_key=m.content_key
                     )
                     AND NOT EXISTS (
                         SELECT 1 FROM banned_keywords bk
                         WHERE bk.group_key=m.group_key AND bk.keyword=m.keywords
                     )
                   ORDER BY m.id DESC LIMIT ?""",
                (group_key, limit),
            )
        ).fetchall()
        return _stored_messages(rows)

    async def recent_topic_messages(self, group_key: str, limit: int) -> list[RepeaterMessage]:
        rows = await (
            await self.db.execute(
                """SELECT payload, created_at, id FROM messages WHERE group_key=?
                   UNION ALL
                   SELECT payload, created_at, id FROM sent_history WHERE group_key=?
                   ORDER BY created_at DESC, id DESC LIMIT ?""",
                (group_key, group_key, limit),
            )
        ).fetchall()
        return _valid_messages(row["payload"] for row in rows)

    async def recent_sent(self, group_key: str, limit: int) -> list[str]:
        rows = await (
            await self.db.execute(
                "SELECT content_key FROM sent_history WHERE group_key=? ORDER BY id DESC LIMIT ?",
                (group_key, limit),
            )
        ).fetchall()
        return [row["content_key"] for row in rows]

    async def find_candidates(
        self, context_key: str, group_key: str, cross_group_threshold: int
    ) -> list[ReplyCandidate]:
        parent_rows = await (
            await self.db.execute(
                """SELECT id, context_key, answer_signature, answer_key,
                          answer_payload, answer_keywords, answer_has_media,
                          group_key, count
                   FROM context_answers WHERE context_key=?""",
                (context_key,),
            )
        ).fetchall()
        banned_rows = await (
            await self.db.execute(
                "SELECT content_key FROM banned_contents WHERE group_key=?",
                (group_key,),
            )
        ).fetchall()
        banned = {row["content_key"] for row in banned_rows}
        banned_keyword_rows = await (
            await self.db.execute(
                "SELECT keyword FROM banned_keywords WHERE group_key=?",
                (group_key,),
            )
        ).fetchall()
        banned_keywords = {row["keyword"] for row in banned_keyword_rows}
        grouped: dict[tuple[str, bool], dict] = {}
        for parent in parent_rows:
            signature = str(parent["answer_signature"])
            answer_keywords = str(parent["answer_keywords"])
            if answer_keywords in banned_keywords:
                continue
            has_media = bool(parent["answer_has_media"])
            # Media answers are intentionally local.  Ignore remote rows before
            # aggregating counts so another group's image cannot increase the
            # local threshold or selection weight.
            if has_media and parent["group_key"] != group_key:
                continue
            key = (signature, has_media)
            entry = grouped.setdefault(
                key,
                {
                    "keywords": parent["answer_keywords"],
                    "count": 0,
                    "groups": set(),
                    "local": False,
                    "parents": [],
                },
            )
            entry["count"] += int(parent["count"])
            entry["groups"].add(parent["group_key"])
            entry["local"] = entry["local"] or parent["group_key"] == group_key
            entry["parents"].append(parent)

        candidates: list[ReplyCandidate] = []
        for (signature, has_media), entry in grouped.items():
            local = bool(entry["local"])
            group_count = len(entry["groups"])
            if not local and (has_media or group_count < cross_group_threshold):
                continue
            variant_rows = []
            for parent in entry["parents"]:
                variant_rows.extend(
                    await (
                        await self.db.execute(
                            """SELECT content_key, payload, count
                               FROM context_answer_variants
                               WHERE context_answer_id=?""",
                            (parent["id"],),
                        )
                    ).fetchall()
                )
            variant_map: dict[str, ReplyVariant] = {}
            for row in variant_rows:
                if row["content_key"] in banned:
                    continue
                try:
                    message = RepeaterMessage.from_json(row["payload"])
                except (TypeError, ValueError):
                    continue
                existing = variant_map.get(row["content_key"])
                if existing is None:
                    variant_map[row["content_key"]] = ReplyVariant(
                        message, row["content_key"], int(row["count"])
                    )
                else:
                    variant_map[row["content_key"]] = ReplyVariant(
                        existing.message,
                        existing.content_key,
                        existing.count + int(row["count"]),
                    )
            variants = list(variant_map.values())
            if not variants:
                continue
            candidates.append(
                ReplyCandidate(
                    message=variants[0].message,
                    keywords=str(entry["keywords"]),
                    signature=signature,
                    variants=tuple(variants),
                    count=int(entry["count"]),
                    group_count=group_count,
                    local=local,
                    has_media=has_media,
                )
            )
        return candidates

    async def record_message(
        self,
        group_key: str,
        umo: str,
        message: RepeaterMessage | str,
        keywords: str | None = None,
        *,
        now: int | None = None,
        max_messages: int = 10_000,
        author_id: str | int | None = None,
        is_bot: bool = False,
        event_key: str | None = None,
    ) -> None:
        content = ensure_message(message)
        keywords = keywords or content.keywords
        now = int(time.time()) if now is None else now
        async with self._lock:
            await self.ensure_group(group_key, umo, now)
            settings = await (
                await self.db.execute(
                    "SELECT learning_barrier FROM group_settings WHERE group_key=?",
                    (group_key,),
                )
            ).fetchone()
            previous = await (
                await self.db.execute(
                    """SELECT content_key, keywords
                       FROM messages
                       WHERE group_key=? AND is_bot=0
                       ORDER BY id DESC LIMIT 1""",
                    (group_key,),
                )
            ).fetchone()
            if not settings["learning_barrier"] and previous is not None and previous["content_key"] != content.key:
                await self._upsert_relation(
                    previous["keywords"], group_key, content, keywords, 1, now
                )
            if settings["learning_barrier"]:
                await self.db.execute(
                    "UPDATE group_settings SET learning_barrier=0 WHERE group_key=?",
                    (group_key,),
                )
            await self.db.execute(
                """INSERT INTO messages(
                       group_key, content_key, payload, keywords, has_media,
                       author_id, is_bot, event_key, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    group_key,
                    content.key,
                    content.to_json(),
                    keywords,
                    int(content.has_media),
                    None if author_id is None else str(author_id),
                    int(is_bot),
                    event_key,
                    now,
                ),
            )
            await self.db.execute(
                """DELETE FROM messages WHERE group_key=? AND id NOT IN (
                       SELECT id FROM messages WHERE group_key=? ORDER BY id DESC LIMIT ?
                   )""",
                (group_key, group_key, max_messages),
            )
            await self.db.commit()

    async def record_sent(
        self,
        group_key: str,
        message: RepeaterMessage | str,
        *,
        now: int | None = None,
        keep: int = 100,
    ) -> None:
        content = ensure_message(message)
        now = int(time.time()) if now is None else now
        async with self._lock:
            await self.db.execute(
                """INSERT INTO sent_history(group_key, content_key, payload, created_at)
                   VALUES (?, ?, ?, ?)""",
                (group_key, content.key, content.to_json(), now),
            )
            await self.db.execute(
                "UPDATE group_settings SET last_spoke=? WHERE group_key=?", (now, group_key)
            )
            await self.db.execute(
                """DELETE FROM sent_history WHERE group_key=? AND id NOT IN (
                       SELECT id FROM sent_history WHERE group_key=? ORDER BY id DESC LIMIT ?
                   )""",
                (group_key, group_key, keep),
            )
            await self.db.commit()

    async def speak_groups(self) -> list[SpeakGroup]:
        rows = await (
            await self.db.execute(
                """SELECT gs.group_key, gs.umo, COUNT(m.id) AS message_count,
                          MIN(m.created_at) AS first_time, MAX(m.created_at) AS last_time,
                          gs.last_spoke
                   FROM group_settings gs JOIN messages m ON m.group_key=gs.group_key
                   WHERE gs.enabled=1
                   GROUP BY gs.group_key, gs.umo, gs.last_spoke
                   HAVING message_count>=10"""
            )
        ).fetchall()
        return [
            SpeakGroup(
                row["group_key"],
                row["umo"],
                row["message_count"],
                row["first_time"],
                row["last_time"],
                row["last_spoke"],
            )
            for row in rows
        ]

    async def group_messages(
        self, group_key: str, excluded: Iterable[str] = ()
    ) -> list[RepeaterMessage]:
        excluded_set = set(excluded)
        rows = await (
            await self.db.execute(
                """SELECT m.content_key, m.payload FROM messages m
                   WHERE m.group_key=?
                     AND NOT EXISTS (
                         SELECT 1 FROM banned_contents bc
                         WHERE bc.group_key=? AND bc.content_key=m.content_key
                     )
                     AND NOT EXISTS (
                         SELECT 1 FROM banned_keywords bk
                         WHERE bk.group_key=? AND bk.keyword=m.keywords
                     )
                   GROUP BY m.content_key, m.payload ORDER BY m.id DESC""",
                (group_key, group_key, group_key),
            )
        ).fetchall()
        messages: list[RepeaterMessage] = []
        for row in rows:
            if row["content_key"] in excluded_set:
                continue
            try:
                messages.append(RepeaterMessage.from_json(row["payload"]))
            except (TypeError, ValueError):
                continue
        return messages

    async def random_group_message(
        self, group_key: str, excluded: list[str]
    ) -> RepeaterMessage | None:
        messages = await self.group_messages(group_key, excluded)
        return random.choice(messages) if messages else None

    async def stats(self, group_key: str, umo: str) -> GroupStats:
        async with self._lock:
            await self.ensure_group(group_key, umo)
            row = await (
                await self.db.execute(
                    """SELECT gs.enabled, gs.last_spoke,
                              (SELECT COUNT(*) FROM messages
                               WHERE group_key=gs.group_key) AS message_count,
                              (SELECT COUNT(*) FROM context_answers
                               WHERE group_key=gs.group_key) AS relation_count
                       FROM group_settings gs WHERE gs.group_key=?""",
                    (group_key,),
                )
            ).fetchone()
            await self.db.commit()
        return GroupStats(
            bool(row["enabled"]), row["message_count"], row["relation_count"], row["last_spoke"]
        )

    async def forget_last(self, group_key: str) -> RepeaterMessage | None:
        async with self._lock:
            row = await (
                await self.db.execute(
                    """SELECT content_key, payload FROM sent_history
                       WHERE group_key=? ORDER BY id DESC LIMIT 1""",
                    (group_key,),
                )
            ).fetchone()
            if row is None:
                return None
            try:
                message = RepeaterMessage.from_json(row["payload"])
            except (TypeError, ValueError):
                message = None
            now = int(time.time())
            await self.db.execute(
                """INSERT OR REPLACE INTO banned_contents(group_key, content_key, created_at)
                   VALUES (?, ?, ?)""",
                (group_key, row["content_key"], now),
            )
            await self.db.execute(
                "DELETE FROM messages WHERE group_key=? AND content_key=?",
                (group_key, row["content_key"]),
            )
            await self.db.execute(
                """DELETE FROM context_answer_variants
                   WHERE content_key=? AND context_answer_id IN (
                       SELECT id FROM context_answers WHERE group_key=?
                   )""",
                (row["content_key"], group_key),
            )
            await self._refresh_answer_totals(group_key)
            await self.db.execute(
                """DELETE FROM context_answers
                   WHERE group_key=? AND id NOT IN (
                       SELECT DISTINCT context_answer_id FROM context_answer_variants
                   )""",
                (group_key,),
            )
            await self.db.execute(
                "DELETE FROM sent_history WHERE group_key=? AND content_key=?",
                (group_key, row["content_key"]),
            )
            await self.db.commit()
            return message

    async def ban_keyword(
        self, group_key: str, keyword: str, *, now: int | None = None
    ) -> bool:
        keyword = keyword.strip()
        if not keyword:
            return False
        now = int(time.time()) if now is None else now
        async with self._lock:
            await self.db.execute(
                """INSERT OR REPLACE INTO banned_keywords(group_key, keyword, created_at)
                   VALUES (?, ?, ?)""",
                (group_key, keyword, now),
            )
            await self.db.commit()
        return True

    async def forget_last_keyword(self, group_key: str) -> str | None:
        """Ban the answer keyword of the most recent sent message without deleting it."""
        async with self._lock:
            row = await (
                await self.db.execute(
                    """SELECT payload FROM sent_history
                       WHERE group_key=? ORDER BY id DESC LIMIT 1""",
                    (group_key,),
                )
            ).fetchone()
            if row is None:
                return None
            try:
                keyword = RepeaterMessage.from_json(row["payload"]).keywords
            except (TypeError, ValueError):
                return None
            if not keyword:
                return None
            await self.db.execute(
                """INSERT OR REPLACE INTO banned_keywords(group_key, keyword, created_at)
                   VALUES (?, ?, ?)""",
                (group_key, keyword, int(time.time())),
            )
            await self.db.commit()
            return keyword

    async def _refresh_answer_totals(self, group_key: str) -> None:
        await self.db.execute(
            """UPDATE context_answers AS ca
               SET count=(SELECT COALESCE(SUM(cav.count), 0)
                          FROM context_answer_variants cav
                          WHERE cav.context_answer_id=ca.id),
                   last_seen=(SELECT COALESCE(MAX(cav.last_seen), ca.last_seen)
                              FROM context_answer_variants cav
                              WHERE cav.context_answer_id=ca.id)
               WHERE ca.group_key=?
                 AND EXISTS (
                     SELECT 1 FROM context_answer_variants cav
                     WHERE cav.context_answer_id=ca.id
                 )""",
            (group_key,),
        )
        await self.db.execute(
            """UPDATE context_answers AS ca
               SET answer_key=(SELECT cav.content_key
                               FROM context_answer_variants cav
                               WHERE cav.context_answer_id=ca.id
                               ORDER BY cav.last_seen DESC, cav.id DESC LIMIT 1),
                   answer_payload=(SELECT cav.payload
                                   FROM context_answer_variants cav
                                   WHERE cav.context_answer_id=ca.id
                                   ORDER BY cav.last_seen DESC, cav.id DESC LIMIT 1),
                   answer_has_media=(SELECT cav.has_media
                                     FROM context_answer_variants cav
                                     WHERE cav.context_answer_id=ca.id
                                     ORDER BY cav.last_seen DESC, cav.id DESC LIMIT 1)
               WHERE ca.group_key=?
                 AND EXISTS (
                     SELECT 1 FROM context_answer_variants cav
                     WHERE cav.context_answer_id=ca.id
                 )""",
            (group_key,),
        )
        await self.db.execute(
            """DELETE FROM context_answers
               WHERE group_key=?
                 AND NOT EXISTS (
                     SELECT 1 FROM context_answer_variants cav
                     WHERE cav.context_answer_id=context_answers.id
                 )""",
            (group_key,),
        )

    async def clear_group(self, group_key: str) -> None:
        async with self._lock:
            await self.db.execute(
                """DELETE FROM context_answer_variants
                   WHERE context_answer_id IN (
                       SELECT id FROM context_answers WHERE group_key=?
                   )""",
                (group_key,),
            )
            for table in (
                "messages",
                "context_answers",
                "sent_history",
                "banned_contents",
                "banned_keywords",
                "send_reservations",
            ):
                await self.db.execute(f"DELETE FROM {table} WHERE group_key=?", (group_key,))
            await self.db.execute(
                "UPDATE group_settings SET last_spoke=NULL, learning_barrier=0 WHERE group_key=?",
                (group_key,),
            )
            await self.db.commit()

    async def remove_invalid_content(self, group_key: str, content_key: str) -> None:
        async with self._lock:
            await self.db.execute(
                "DELETE FROM messages WHERE group_key=? AND content_key=?",
                (group_key, content_key),
            )
            await self.db.execute(
                "DELETE FROM sent_history WHERE group_key=? AND content_key=?",
                (group_key, content_key),
            )
            await self.db.execute(
                """DELETE FROM context_answer_variants
                   WHERE content_key=? AND context_answer_id IN (
                       SELECT id FROM context_answers WHERE group_key=?
                   )""",
                (content_key, group_key),
            )
            await self._refresh_answer_totals(group_key)
            await self.db.execute(
                """DELETE FROM context_answers
                   WHERE group_key=? AND id NOT IN (
                       SELECT DISTINCT context_answer_id FROM context_answer_variants
                   )""",
                (group_key,),
            )
            await self.db.commit()

    async def cleanup(self, stale_days: int) -> int:
        cutoff = int(time.time()) - stale_days * 86400
        async with self._lock:
            cursor = await self.db.execute(
                "DELETE FROM context_answers WHERE count<=2 AND last_seen<?", (cutoff,)
            )
            await self.db.commit()
            return max(0, cursor.rowcount)

    async def referenced_media(self) -> set[str]:
        rows = await (
            await self.db.execute(
                """SELECT payload FROM messages
                   UNION SELECT answer_payload AS payload FROM context_answers
                   UNION SELECT payload FROM context_answer_variants
                   UNION SELECT payload FROM sent_history"""
            )
        ).fetchall()
        referenced: set[str] = set()
        for message in _valid_messages(row["payload"] for row in rows):
            referenced.update(message.media_files)
        return referenced


def _stored_messages(rows) -> list[StoredMessage]:
    messages: list[StoredMessage] = []
    for row in rows:
        try:
            message = RepeaterMessage.from_json(row["payload"])
        except (TypeError, ValueError):
            continue
        messages.append(
            StoredMessage(
                message=message,
                author_id=row["author_id"],
                is_bot=bool(row["is_bot"]),
                event_key=row["event_key"],
                created_at=int(row["created_at"]),
            )
        )
    return messages


def _valid_messages(payloads) -> list[RepeaterMessage]:
    messages: list[RepeaterMessage] = []
    for payload in payloads:
        try:
            messages.append(RepeaterMessage.from_json(payload))
        except (TypeError, ValueError):
            continue
    return messages
