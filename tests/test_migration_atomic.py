from __future__ import annotations

import sqlite3

import pytest

from repeater.storage import RepeaterStorage


@pytest.mark.asyncio
async def test_failed_legacy_migration_rolls_back_table_renames(tmp_path):
    path = tmp_path / "broken-legacy.sqlite3"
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
        CREATE TABLE context_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT, context_key TEXT NOT NULL,
            answer_text TEXT NOT NULL, group_key TEXT NOT NULL,
            count INTEGER NOT NULL, last_seen INTEGER NOT NULL
        );
        CREATE TABLE sent_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, group_key TEXT NOT NULL,
            text TEXT NOT NULL, created_at INTEGER NOT NULL
        );
        CREATE TABLE banned_phrases (
            group_key TEXT NOT NULL, text TEXT NOT NULL, created_at INTEGER NOT NULL,
            PRIMARY KEY(group_key, text)
        );
        INSERT INTO messages(group_key, text, keywords, created_at)
            VALUES ('g1', '仍需保留', '保留', 100);
        """
    )
    connection.commit()
    connection.close()

    storage = RepeaterStorage(path)
    with pytest.raises(sqlite3.OperationalError):
        await storage.open()
    await storage.close()

    connection = sqlite3.connect(path)
    try:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(messages)").fetchall()
        }
        assert "text" in columns
        assert "content_key" not in columns
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name LIKE '%_legacy'"
        ).fetchone()
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        connection.close()
