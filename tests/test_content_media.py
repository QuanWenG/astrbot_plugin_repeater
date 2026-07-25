from __future__ import annotations

import asyncio
import base64

import pytest

from repeater.content import MessageSegment, RepeaterMessage
from repeater.media import MediaError, MediaStore, MessageContentParser

PNG = b"\x89PNG\r\n\x1a\n" + b"test-image"
GIF = b"GIF89a" + b"animated-image"


class Plain:
    def __init__(self, text: str):
        self.text = text


class Image:
    def __init__(self, *, file: str = "", url: str = "", path: str = ""):
        self.file = file
        self.url = url
        self.path = path


class Face:
    def __init__(self, face_id: int):
        self.id = face_id


class Reply:
    pass


def parser_for(store: MediaStore, **overrides) -> MessageContentParser:
    values = {
        "multimodal_enabled": True,
        "max_media_segments": 4,
        "min_text_length": 2,
        "max_text_length": 120,
        **overrides,
    }
    return MessageContentParser(store, **values)


@pytest.mark.asyncio
async def test_parser_preserves_mixed_chain_and_deduplicates_images(tmp_path):
    store = MediaStore(tmp_path / "media", max_image_bytes=1024, timeout_seconds=1)
    await store.initialize()
    parser = parser_for(store)
    encoded = "base64://" + base64.b64encode(PNG).decode()

    first = await parser.parse(
        [Plain("  看 "), Image(file=encoded), Face(21), Plain(" 这个 ")],
        is_wake=False,
    )
    second = await parser.parse([Image(file=encoded)], is_wake=False)

    assert first is not None and second is not None
    assert [item.kind for item in first.segments] == ["plain", "image", "face", "plain"]
    assert first.segments[1].value == second.segments[0].value
    assert len(list((tmp_path / "media").iterdir())) == 1
    assert RepeaterMessage.from_json(first.to_json()) == first


@pytest.mark.asyncio
async def test_parser_removes_adapter_expression_placeholder(tmp_path):
    store = MediaStore(tmp_path / "media", max_image_bytes=1024, timeout_seconds=1)
    await store.initialize()
    parser = parser_for(store)
    encoded = "base64://" + base64.b64encode(GIF).decode()

    expression = await parser.parse(
        [Plain("[表情]"), Image(file=encoded)], is_wake=False
    )
    captioned = await parser.parse(
        [Plain("看看这个"), Image(file=encoded)], is_wake=False
    )

    assert expression is not None
    assert [item.kind for item in expression.segments] == ["image"]
    assert expression.plain_text == ""
    assert captioned is not None
    assert [item.kind for item in captioned.segments] == ["plain", "image"]


def test_delivery_segments_remove_placeholder_from_legacy_payload():
    legacy = RepeaterMessage.create(
        (
            MessageSegment("plain", "[表情]"),
            MessageSegment("face", 21),
        )
    )

    assert [item.kind for item in legacy.delivery_segments] == ["face"]
    assert legacy.plain_text == ""


@pytest.mark.asyncio
async def test_parser_rejects_unsafe_unsupported_and_excess_media(tmp_path):
    store = MediaStore(tmp_path / "media", max_image_bytes=1024, timeout_seconds=1)
    await store.initialize()
    parser = parser_for(store)
    image = Image(file="base64://" + base64.b64encode(PNG).decode())

    assert await parser.parse([Plain("/help"), image], is_wake=False) is None
    assert await parser.parse([Plain("看 https://example.com"), image], is_wake=False) is None
    assert await parser.parse([Reply()], is_wake=False) is None
    assert await parser.parse([image], is_wake=True) is None
    assert await parser.parse([image] * 5, is_wake=False) is None
    assert await parser.parse([Plain("一")], is_wake=False) is None
    assert await parser.parse([Plain("一"), image], is_wake=False) is not None


@pytest.mark.asyncio
async def test_media_store_preserves_gif_and_prunes_only_unreferenced(tmp_path):
    store = MediaStore(tmp_path / "media", max_image_bytes=1024, timeout_seconds=1)
    await store.initialize()
    gif = await store.cache_component(
        Image(file="base64://" + base64.b64encode(GIF).decode())
    )
    png = await store.cache_component(
        Image(file="base64://" + base64.b64encode(PNG).decode())
    )

    assert gif.endswith(".gif")
    assert store.resolve(gif).read_bytes() == GIF
    assert await store.prune({gif}) == 1
    assert store.resolve(gif).exists()
    with pytest.raises(MediaError):
        store.resolve(png)


@pytest.mark.asyncio
async def test_media_store_enforces_size_and_format(tmp_path):
    store = MediaStore(tmp_path / "media", max_image_bytes=len(PNG) - 1, timeout_seconds=1)
    await store.initialize()
    encoded = "base64://" + base64.b64encode(PNG).decode()

    with pytest.raises(MediaError, match="大小限制"):
        await store.cache_component(Image(file=encoded))
    with pytest.raises(MediaError, match="base64"):
        await store.cache_component(Image(file="base64://%%%"))

    invalid = MediaStore(tmp_path / "invalid", max_image_bytes=1024, timeout_seconds=1)
    await invalid.initialize()
    with pytest.raises(MediaError, match="图片格式"):
        await invalid.cache_component(
            Image(file="base64://" + base64.b64encode(b"not-an-image").decode())
        )


async def _serve_once(payload: bytes, content_type: str, delay: float = 0) -> tuple[asyncio.AbstractServer, str]:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        await reader.readuntil(b"\r\n\r\n")
        if delay:
            await asyncio.sleep(delay)
        writer.write(
            (
                "HTTP/1.1 200 OK\r\n"
                f"Content-Type: {content_type}\r\n"
                f"Content-Length: {len(payload)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            + payload
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"http://127.0.0.1:{port}/image"


@pytest.mark.asyncio
async def test_http_download_and_wrong_mime(tmp_path):
    store = MediaStore(tmp_path / "media", max_image_bytes=1024, timeout_seconds=1)
    await store.initialize()
    server, url = await _serve_once(PNG, "image/png")
    async with server:
        filename = await store.cache_component(Image(url=url))
    assert filename.endswith(".png")

    server, url = await _serve_once(PNG, "text/plain")
    async with server:
        with pytest.raises(MediaError, match="不是图片"):
            await store.cache_component(Image(url=url))
