from __future__ import annotations

import asyncio

import pytest

from repeater.content import MessageSegment, RepeaterMessage
from repeater.media import MediaError, MediaStore, MessageContentParser
from repeater.storage import RepeaterStorage

PNG = b"\x89PNG\r\n\x1a\n" + b"edge-case"


class Image:
    def __init__(self, file: str):
        self.file = file
        self.url = ""
        self.path = ""


class Face:
    pass


@pytest.mark.asyncio
async def test_malformed_face_is_rejected_without_raising(tmp_path):
    store = MediaStore(tmp_path / "media", max_image_bytes=1024, timeout_seconds=1)
    await store.initialize()
    parser = MessageContentParser(
        store,
        multimodal_enabled=True,
        max_media_segments=4,
        min_text_length=2,
        max_text_length=120,
    )
    assert await parser.parse([Face()], is_wake=False) is None


@pytest.mark.asyncio
async def test_http_download_timeout(tmp_path):
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        await reader.readuntil(b"\r\n\r\n")
        await asyncio.sleep(0.2)
        writer.close()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    store = MediaStore(tmp_path / "media", max_image_bytes=1024, timeout_seconds=0.05)
    await store.initialize()
    async with server:
        with pytest.raises(MediaError, match="下载图片失败"):
            await store.cache_component(Image(f"http://127.0.0.1:{port}/slow"))


@pytest.mark.asyncio
async def test_forget_releases_sent_history_media_reference(tmp_path):
    storage = RepeaterStorage(tmp_path / "repeater.sqlite3")
    await storage.open()
    message = RepeaterMessage.create((MessageSegment("image", "forgotten.png"),))
    try:
        await storage.record_message("g1", "umo:g1", message)
        await storage.record_sent("g1", message)
        assert await storage.referenced_media() == {"forgotten.png"}

        assert await storage.forget_last("g1") == message
        assert await storage.referenced_media() == set()
    finally:
        await storage.close()
