from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

import aiosqlite


@dataclass(frozen=True, slots=True)
class ReplyCandidate:
    text: str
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


SCHEMA = """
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
    text TEXT NOT NULL,
    keywords TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_group_time ON messages(group_key, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS context_answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    context_key TEXT NOT NULL,
    answer_text TEXT NOT NULL,
    answer_keywords TEXT NOT NULL,
    group_key TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    last_seen INTEGER NOT NULL,
    UNIQUE(context_key, answer_text, group_key)
);
CREATE INDEX IF NOT EXISTS idx_context_lookup ON context_answers(context_key);
CREATE INDEX IF NOT EXISTS idx_context_group ON context_answers(group_key);
CREATE TABLE IF NOT EXISTS sent_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_key TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sent_group_time ON sent_history(group_key, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS banned_phrases (
    group_key TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY(group_key, text)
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
        await self._db.executescript(SCHEMA)
        await self._db.commit()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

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
            row = await (await self.db.execute(
                "SELECT enabled FROM group_settings WHERE group_key=?", (group_key,)
            )).fetchone()
            await self.db.commit()
        return bool(row["enabled"])

    async def set_enabled(self, group_key: str, umo: str, enabled: bool) -> None:
        async with self._lock:
            await self.ensure_group(group_key, umo)
            await self.db.execute("UPDATE group_settings SET enabled=? WHERE group_key=?", (int(enabled), group_key))
            await self.db.commit()

    async def recent_messages(self, group_key: str, limit: int) -> list[str]:
        rows = await (await self.db.execute(
            "SELECT text FROM messages WHERE group_key=? ORDER BY id DESC LIMIT ?", (group_key, limit)
        )).fetchall()
        return [row["text"] for row in rows]

    async def recent_sent(self, group_key: str, limit: int) -> list[str]:
        rows = await (await self.db.execute(
            "SELECT text FROM sent_history WHERE group_key=? ORDER BY id DESC LIMIT ?", (group_key, limit)
        )).fetchall()
        return [row["text"] for row in rows]

    async def find_candidates(self, context_key: str, group_key: str, cross_group_threshold: int) -> list[ReplyCandidate]:
        rows = await (await self.db.execute(
            """SELECT ca.answer_text, ca.answer_keywords, SUM(ca.count) AS total_count,
                      COUNT(DISTINCT ca.group_key) AS group_count,
                      MAX(CASE WHEN ca.group_key=? THEN 1 ELSE 0 END) AS is_local
               FROM context_answers ca
               WHERE ca.context_key=?
                 AND NOT EXISTS (
                     SELECT 1 FROM banned_phrases bp
                     WHERE bp.group_key=? AND bp.text=ca.answer_text
                 )
               GROUP BY ca.answer_text, ca.answer_keywords
               HAVING is_local=1 OR group_count>=?""",
            (group_key, context_key, group_key, cross_group_threshold),
        )).fetchall()
        return [ReplyCandidate(
            text=row["answer_text"], keywords=row["answer_keywords"], count=int(row["total_count"]),
            group_count=int(row["group_count"]), local=bool(row["is_local"])
        ) for row in rows]

    async def record_message(
        self, group_key: str, umo: str, text: str, keywords: str, *,
        now: int | None = None, max_messages: int = 10_000,
    ) -> None:
        now = now or int(time.time())
        async with self._lock:
            await self.ensure_group(group_key, umo, now)
            previous = await (await self.db.execute(
                "SELECT text, keywords FROM messages WHERE group_key=? ORDER BY id DESC LIMIT 1", (group_key,)
            )).fetchone()
            if previous is not None and previous["text"] != text:
                await self.db.execute(
                    """INSERT INTO context_answers(
                           context_key, answer_text, answer_keywords, group_key, count, last_seen
                       ) VALUES (?, ?, ?, ?, 1, ?)
                       ON CONFLICT(context_key, answer_text, group_key)
                       DO UPDATE SET count=count+1, answer_keywords=excluded.answer_keywords, last_seen=excluded.last_seen""",
                    (previous["keywords"], text, keywords, group_key, now),
                )
            await self.db.execute(
                "INSERT INTO messages(group_key, text, keywords, created_at) VALUES (?, ?, ?, ?)",
                (group_key, text, keywords, now),
            )
            await self.db.execute(
                """DELETE FROM messages WHERE group_key=? AND id NOT IN (
                       SELECT id FROM messages WHERE group_key=? ORDER BY id DESC LIMIT ?
                   )""", (group_key, group_key, max_messages)
            )
            await self.db.commit()

    async def record_sent(self, group_key: str, text: str, *, now: int | None = None, keep: int = 100) -> None:
        now = now or int(time.time())
        async with self._lock:
            await self.db.execute(
                "INSERT INTO sent_history(group_key, text, created_at) VALUES (?, ?, ?)", (group_key, text, now)
            )
            await self.db.execute("UPDATE group_settings SET last_spoke=? WHERE group_key=?", (now, group_key))
            await self.db.execute(
                """DELETE FROM sent_history WHERE group_key=? AND id NOT IN (
                       SELECT id FROM sent_history WHERE group_key=? ORDER BY id DESC LIMIT ?
                   )""", (group_key, group_key, keep)
            )
            await self.db.commit()

    async def speak_groups(self) -> list[SpeakGroup]:
        rows = await (await self.db.execute(
            """SELECT gs.group_key, gs.umo, COUNT(m.id) AS message_count,
                      MIN(m.created_at) AS first_time, MAX(m.created_at) AS last_time, gs.last_spoke
               FROM group_settings gs JOIN messages m ON m.group_key=gs.group_key
               WHERE gs.enabled=1
               GROUP BY gs.group_key, gs.umo, gs.last_spoke
               HAVING message_count>=10"""
        )).fetchall()
        return [SpeakGroup(row["group_key"], row["umo"], row["message_count"], row["first_time"], row["last_time"], row["last_spoke"]) for row in rows]

    async def random_group_message(self, group_key: str, excluded: list[str]) -> str | None:
        placeholders = ",".join("?" for _ in excluded)
        exclusion_sql = f"AND m.text NOT IN ({placeholders})" if excluded else ""
        row = await (await self.db.execute(
            f"""SELECT m.text FROM messages m
                WHERE m.group_key=? {exclusion_sql}
                  AND NOT EXISTS (
                      SELECT 1 FROM banned_phrases bp WHERE bp.group_key=? AND bp.text=m.text
                  )
                GROUP BY m.text ORDER BY RANDOM() LIMIT 1""",
            (group_key, *excluded, group_key),
        )).fetchone()
        return row["text"] if row else None

    async def stats(self, group_key: str, umo: str) -> GroupStats:
        async with self._lock:
            await self.ensure_group(group_key, umo)
            row = await (await self.db.execute(
                """SELECT gs.enabled, gs.last_spoke,
                          (SELECT COUNT(*) FROM messages WHERE group_key=gs.group_key) AS message_count,
                          (SELECT COUNT(*) FROM context_answers WHERE group_key=gs.group_key) AS relation_count
                   FROM group_settings gs WHERE gs.group_key=?""", (group_key,)
            )).fetchone()
            await self.db.commit()
        return GroupStats(bool(row["enabled"]), row["message_count"], row["relation_count"], row["last_spoke"])

    async def forget_last(self, group_key: str) -> str | None:
        async with self._lock:
            row = await (await self.db.execute(
                "SELECT text FROM sent_history WHERE group_key=? ORDER BY id DESC LIMIT 1", (group_key,)
            )).fetchone()
            if row is None:
                return None
            text = row["text"]
            now = int(time.time())
            await self.db.execute(
                "INSERT OR REPLACE INTO banned_phrases(group_key, text, created_at) VALUES (?, ?, ?)",
                (group_key, text, now),
            )
            await self.db.execute("DELETE FROM messages WHERE group_key=? AND text=?", (group_key, text))
            await self.db.execute("DELETE FROM context_answers WHERE group_key=? AND answer_text=?", (group_key, text))
            await self.db.commit()
            return text

    async def clear_group(self, group_key: str) -> None:
        async with self._lock:
            for table in ("messages", "context_answers", "sent_history", "banned_phrases"):
                await self.db.execute(f"DELETE FROM {table} WHERE group_key=?", (group_key,))
            await self.db.execute("UPDATE group_settings SET last_spoke=NULL WHERE group_key=?", (group_key,))
            await self.db.commit()

    async def cleanup(self, stale_days: int) -> int:
        cutoff = int(time.time()) - stale_days * 86400
        async with self._lock:
            cursor = await self.db.execute(
                "DELETE FROM context_answers WHERE count<=2 AND last_seen<?", (cutoff,)
            )
            await self.db.commit()
            return max(0, cursor.rowcount)

