from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass
from pathlib import Path

import aiosqlite

from .content import RepeaterMessage, ensure_message


@dataclass(frozen=True, slots=True)
class ReplyCandidate:
    message: RepeaterMessage
    keywords: str
    count: int
    group_count: int
    local: bool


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


SCHEMA_V2 = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS group_settings (
    group_key TEXT PRIMARY KEY,
    umo TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_seen INTEGER NOT NULL,
    last_spoke INTEGER
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_key TEXT NOT NULL,
    content_key TEXT NOT NULL,
    payload TEXT NOT NULL,
    keywords TEXT NOT NULL,
    has_media INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_group_time
    ON messages(group_key, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_messages_content
    ON messages(group_key, content_key);
CREATE TABLE IF NOT EXISTS context_answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    context_key TEXT NOT NULL,
    answer_key TEXT NOT NULL,
    answer_payload TEXT NOT NULL,
    answer_keywords TEXT NOT NULL,
    answer_has_media INTEGER NOT NULL DEFAULT 0,
    group_key TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    last_seen INTEGER NOT NULL,
    UNIQUE(context_key, answer_key, group_key)
);
CREATE INDEX IF NOT EXISTS idx_context_lookup ON context_answers(context_key);
CREATE INDEX IF NOT EXISTS idx_context_group ON context_answers(group_key);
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
            await self.db.executescript(SCHEMA_V2)
            await self.db.execute("PRAGMA user_version=2")
            await self.db.commit()
            return
        columns = await (await self.db.execute("PRAGMA table_info(messages)")).fetchall()
        if any(column["name"] == "text" for column in columns):
            await self._migrate_legacy_schema()
        else:
            await self.db.executescript(SCHEMA_V2)
            await self.db.execute("PRAGMA user_version=2")
            await self.db.commit()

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
            for table in ("messages", "context_answers", "sent_history", "banned_phrases"):
                await self.db.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")
            await self._create_schema_in_transaction()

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
                await self.db.execute(
                    """INSERT INTO context_answers(
                           context_key, answer_key, answer_payload, answer_keywords,
                           answer_has_media, group_key, count, last_seen
                       ) VALUES (?, ?, ?, ?, 0, ?, ?, ?)""",
                    (
                        row["context_key"],
                        answer.key,
                        answer.to_json(),
                        row["answer_keywords"],
                        row["group_key"],
                        row["count"],
                        row["last_seen"],
                    ),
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
            for table in ("messages", "context_answers", "sent_history", "banned_phrases"):
                await self.db.execute(f"DROP TABLE {table}_legacy")
            await self.db.execute("PRAGMA user_version=2")
            await self.db.commit()
        except Exception:
            with contextlib.suppress(Exception):
                await self.db.execute("ROLLBACK")
            raise

    async def _create_schema_in_transaction(self) -> None:
        for statement in SCHEMA_V2.split(";"):
            sql = statement.strip()
            if sql and sql.upper() != "BEGIN IMMEDIATE":
                await self.db.execute(sql)

    async def ensure_group(self, group_key: str, umo: str, now: int | None = None) -> None:
        now = now or int(time.time())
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
                "UPDATE group_settings SET enabled=? WHERE group_key=?",
                (int(enabled), group_key),
            )
            await self.db.commit()

    async def recent_messages(self, group_key: str, limit: int) -> list[RepeaterMessage]:
        rows = await (
            await self.db.execute(
                "SELECT payload FROM messages WHERE group_key=? ORDER BY id DESC LIMIT ?",
                (group_key, limit),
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
        rows = await (
            await self.db.execute(
                """SELECT ca.answer_key, ca.answer_payload, ca.answer_keywords,
                          MAX(ca.answer_has_media) AS has_media,
                          SUM(ca.count) AS total_count,
                          COUNT(DISTINCT ca.group_key) AS group_count,
                          MAX(CASE WHEN ca.group_key=? THEN 1 ELSE 0 END) AS is_local
                   FROM context_answers ca
                   WHERE ca.context_key=?
                     AND NOT EXISTS (
                         SELECT 1 FROM banned_contents bc
                         WHERE bc.group_key=? AND bc.content_key=ca.answer_key
                     )
                   GROUP BY ca.answer_key, ca.answer_payload, ca.answer_keywords
                   HAVING is_local=1 OR (has_media=0 AND group_count>=?)""",
                (group_key, context_key, group_key, cross_group_threshold),
            )
        ).fetchall()
        candidates: list[ReplyCandidate] = []
        for row in rows:
            try:
                message = RepeaterMessage.from_json(row["answer_payload"])
            except (TypeError, ValueError):
                continue
            candidates.append(
                ReplyCandidate(
                    message=message,
                    keywords=row["answer_keywords"],
                    count=int(row["total_count"]),
                    group_count=int(row["group_count"]),
                    local=bool(row["is_local"]),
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
    ) -> None:
        content = ensure_message(message)
        keywords = keywords or content.keywords
        now = now or int(time.time())
        async with self._lock:
            await self.ensure_group(group_key, umo, now)
            previous = await (
                await self.db.execute(
                    """SELECT content_key, keywords
                       FROM messages WHERE group_key=? ORDER BY id DESC LIMIT 1""",
                    (group_key,),
                )
            ).fetchone()
            if previous is not None and previous["content_key"] != content.key:
                await self.db.execute(
                    """INSERT INTO context_answers(
                           context_key, answer_key, answer_payload, answer_keywords,
                           answer_has_media, group_key, count, last_seen
                       ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                       ON CONFLICT(context_key, answer_key, group_key)
                       DO UPDATE SET count=count+1,
                                     answer_payload=excluded.answer_payload,
                                     answer_keywords=excluded.answer_keywords,
                                     answer_has_media=excluded.answer_has_media,
                                     last_seen=excluded.last_seen""",
                    (
                        previous["keywords"],
                        content.key,
                        content.to_json(),
                        keywords,
                        int(content.has_media),
                        group_key,
                        now,
                    ),
                )
            await self.db.execute(
                """INSERT INTO messages(
                       group_key, content_key, payload, keywords, has_media, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    group_key,
                    content.key,
                    content.to_json(),
                    keywords,
                    int(content.has_media),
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
        now = now or int(time.time())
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

    async def random_group_message(
        self, group_key: str, excluded: list[str]
    ) -> RepeaterMessage | None:
        placeholders = ",".join("?" for _ in excluded)
        exclusion_sql = f"AND m.content_key NOT IN ({placeholders})" if excluded else ""
        rows = await (
            await self.db.execute(
                f"""SELECT m.content_key, m.payload FROM messages m
                    WHERE m.group_key=? {exclusion_sql}
                      AND NOT EXISTS (
                          SELECT 1 FROM banned_contents bc
                          WHERE bc.group_key=? AND bc.content_key=m.content_key
                      )
                    GROUP BY m.content_key, m.payload ORDER BY RANDOM()""",
                (group_key, *excluded, group_key),
            )
        ).fetchall()
        for row in rows:
            try:
                return RepeaterMessage.from_json(row["payload"])
            except (TypeError, ValueError):
                continue
        return None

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
                "DELETE FROM context_answers WHERE group_key=? AND answer_key=?",
                (group_key, row["content_key"]),
            )
            await self.db.execute(
                "DELETE FROM sent_history WHERE group_key=? AND content_key=?",
                (group_key, row["content_key"]),
            )
            await self.db.commit()
            return message

    async def clear_group(self, group_key: str) -> None:
        async with self._lock:
            for table in ("messages", "context_answers", "sent_history", "banned_contents"):
                await self.db.execute(f"DELETE FROM {table} WHERE group_key=?", (group_key,))
            await self.db.execute(
                "UPDATE group_settings SET last_spoke=NULL WHERE group_key=?", (group_key,)
            )
            await self.db.commit()

    async def remove_invalid_content(self, group_key: str, content_key: str) -> None:
        async with self._lock:
            await self.db.execute(
                "DELETE FROM messages WHERE group_key=? AND content_key=?",
                (group_key, content_key),
            )
            await self.db.execute(
                "DELETE FROM context_answers WHERE group_key=? AND answer_key=?",
                (group_key, content_key),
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
                   UNION SELECT payload FROM sent_history"""
            )
        ).fetchall()
        referenced: set[str] = set()
        for message in _valid_messages(row["payload"] for row in rows):
            referenced.update(message.media_files)
        return referenced


def _valid_messages(payloads) -> list[RepeaterMessage]:
    messages: list[RepeaterMessage] = []
    for payload in payloads:
        try:
            messages.append(RepeaterMessage.from_json(payload))
        except (TypeError, ValueError):
            continue
    return messages
