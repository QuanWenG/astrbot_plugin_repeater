from __future__ import annotations

import sqlite3

import pytest

from repeater.storage import RepeaterStorage


def create_legacy_database(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE group_settings (
            group_key TEXT PRIMARY KEY, umo TEXT NOT NULL, enabled INTEGER NOT NULL,
            last_seen INTEGER NOT NULL, last_spoke INTEGER
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, group_key TEXT NOT NULL,
            text TEXT NOT NULL, keywords TEXT NOT NULL, created_at INTEGER NOT NULL
        );
        CREATE INDEX idx_messages_group_time
            ON messages(group_key, created_at DESC, id DESC);
        CREATE TABLE context_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT, context_key TEXT NOT NULL,
            answer_text TEXT NOT NULL, answer_keywords TEXT NOT NULL,
            group_key TEXT NOT NULL, count INTEGER NOT NULL, last_seen INTEGER NOT NULL,
            UNIQUE(context_key, answer_text, group_key)
        );
        CREATE INDEX idx_context_lookup ON context_answers(context_key);
        CREATE INDEX idx_context_group ON context_answers(group_key);
        CREATE TABLE sent_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, group_key TEXT NOT NULL,
            text TEXT NOT NULL, created_at INTEGER NOT NULL
        );
        CREATE INDEX idx_sent_group_time
            ON sent_history(group_key, created_at DESC, id DESC);
        CREATE TABLE banned_phrases (
            group_key TEXT NOT NULL, text TEXT NOT NULL, created_at INTEGER NOT NULL,
            PRIMARY KEY(group_key, text)
        );
        INSERT INTO group_settings VALUES ('g1', 'umo:g1', 1, 100, 102);
        INSERT INTO messages(group_key, text, keywords, created_at)
            VALUES ('g1', '你好', '你好', 100), ('g1', '你好呀', '你好', 101);
        INSERT INTO context_answers(
            context_key, answer_text, answer_keywords, group_key, count, last_seen
        ) VALUES ('你好', '你好呀', '你好', 'g1', 3, 101);
        INSERT INTO sent_history(group_key, text, created_at)
            VALUES ('g1', '你好呀', 102);
        INSERT INTO banned_phrases VALUES ('g1', '不要复读', 103);
        """
    )
    connection.commit()
    connection.close()


@pytest.mark.asyncio
async def test_legacy_database_migrates_without_losing_behavior(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    create_legacy_database(path)
    storage = RepeaterStorage(path)
    await storage.open()
    try:
        assert await storage.recent_messages("g1", 10) == ["你好呀", "你好"]
        candidates = await storage.find_candidates("你好", "g1", 2)
        assert len(candidates) == 1
        assert candidates[0].message == "你好呀"
        assert candidates[0].count == 3
        assert await storage.forget_last("g1") == "你好呀"
        assert (await storage.stats("g1", "umo:g1")).message_count == 1
    finally:
        await storage.close()

    connection = sqlite3.connect(path)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(messages)").fetchall()
        }
        assert {"content_key", "payload", "has_media"} <= columns
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name LIKE '%_legacy'"
        ).fetchone()
    finally:
        connection.close()
