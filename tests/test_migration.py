from __future__ import annotations

import sqlite3

import pytest

from repeater.content import RepeaterMessage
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
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(messages)").fetchall()
        }
        assert {"content_key", "payload", "has_media"} <= columns
        context_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(context_answers)").fetchall()
        }
        assert "answer_signature" in context_columns
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='context_answer_variants'"
        ).fetchone()
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name LIKE '%_legacy'"
        ).fetchone()
    finally:
        connection.close()


def create_v2_database(path):
    first = RepeaterMessage.from_text("答案一")
    second = RepeaterMessage.from_text("答案二")
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE group_settings (
            group_key TEXT PRIMARY KEY, umo TEXT NOT NULL, enabled INTEGER NOT NULL,
            last_seen INTEGER NOT NULL, last_spoke INTEGER
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, group_key TEXT NOT NULL,
            content_key TEXT NOT NULL, payload TEXT NOT NULL, keywords TEXT NOT NULL,
            has_media INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL
        );
        CREATE TABLE context_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT, context_key TEXT NOT NULL,
            answer_key TEXT NOT NULL, answer_payload TEXT NOT NULL,
            answer_keywords TEXT NOT NULL, answer_has_media INTEGER NOT NULL DEFAULT 0,
            group_key TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 1,
            last_seen INTEGER NOT NULL, UNIQUE(context_key, answer_key, group_key)
        );
        CREATE TABLE sent_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, group_key TEXT NOT NULL,
            content_key TEXT NOT NULL, payload TEXT NOT NULL, created_at INTEGER NOT NULL
        );
        CREATE TABLE banned_contents (
            group_key TEXT NOT NULL, content_key TEXT NOT NULL, created_at INTEGER NOT NULL,
            PRIMARY KEY(group_key, content_key)
        );
        PRAGMA user_version=2;
        """
    )
    connection.execute("INSERT INTO group_settings VALUES ('g1', 'umo:g1', 1, 100, NULL)")
    for index, message in enumerate((first, second), start=1):
        connection.execute(
            """INSERT INTO context_answers(
                   context_key, answer_key, answer_payload, answer_keywords,
                   answer_has_media, group_key, count, last_seen
               ) VALUES (?, ?, ?, ?, 0, 'g1', 1, ?)""",
            ("触发", message.key, message.to_json(), "答案", 100 + index),
        )
    connection.commit()
    connection.close()


def create_v3_database(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE group_settings (
            group_key TEXT PRIMARY KEY, umo TEXT NOT NULL, enabled INTEGER NOT NULL,
            last_seen INTEGER NOT NULL, last_spoke INTEGER,
            learning_barrier INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, group_key TEXT NOT NULL,
            content_key TEXT NOT NULL, payload TEXT NOT NULL, keywords TEXT NOT NULL,
            has_media INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL
        );
        CREATE TABLE context_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT, context_key TEXT NOT NULL,
            answer_signature TEXT NOT NULL, answer_key TEXT NOT NULL,
            answer_payload TEXT NOT NULL, answer_keywords TEXT NOT NULL,
            answer_has_media INTEGER NOT NULL DEFAULT 0, group_key TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 1, last_seen INTEGER NOT NULL,
            UNIQUE(context_key, answer_signature, group_key)
        );
        CREATE TABLE context_answer_variants (
            id INTEGER PRIMARY KEY AUTOINCREMENT, context_answer_id INTEGER NOT NULL,
            content_key TEXT NOT NULL, payload TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 1, last_seen INTEGER NOT NULL
        );
        CREATE TABLE sent_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, group_key TEXT NOT NULL,
            content_key TEXT NOT NULL, payload TEXT NOT NULL, created_at INTEGER NOT NULL
        );
        CREATE TABLE banned_contents (
            group_key TEXT NOT NULL, content_key TEXT NOT NULL, created_at INTEGER NOT NULL,
            PRIMARY KEY(group_key, content_key)
        );
        PRAGMA user_version=3;
        """
    )
    connection.execute(
        "INSERT INTO group_settings(group_key, umo, enabled, last_seen) VALUES ('g1', 'umo:g1', 1, 100)"
    )
    message = RepeaterMessage.from_text("旧版消息")
    connection.execute(
        """INSERT INTO messages(group_key, content_key, payload, keywords, created_at)
           VALUES ('g1', ?, ?, '旧版', 100)""",
        (message.key, message.to_json()),
    )
    connection.commit()
    connection.close()


@pytest.mark.asyncio
async def test_v3_database_adds_runtime_metadata_tables(tmp_path):
    path = tmp_path / "v3.sqlite3"
    create_v3_database(path)
    storage = RepeaterStorage(path)
    await storage.open()
    await storage.close()

    connection = sqlite3.connect(path)
    try:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(messages)").fetchall()
        }
        assert {"author_id", "is_bot", "event_key"} <= columns
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4
        for table in ("processed_events", "send_reservations", "banned_keywords"):
            assert connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
        variant_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(context_answer_variants)").fetchall()
        }
        assert "has_media" in variant_columns
    finally:
        connection.close()


@pytest.mark.asyncio
async def test_v2_database_migrates_and_aggregates_answer_variants(tmp_path):
    path = tmp_path / "v2.sqlite3"
    create_v2_database(path)
    storage = RepeaterStorage(path)
    await storage.open()
    try:
        candidates = await storage.find_candidates("触发", "g1", 2)
        assert len(candidates) == 1
        assert candidates[0].count == 2
        assert {variant.message.plain_text for variant in candidates[0].variants} == {"答案一", "答案二"}
    finally:
        await storage.close()
    connection = sqlite3.connect(path)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='context_answer_variants'"
        ).fetchone()
    finally:
        connection.close()
