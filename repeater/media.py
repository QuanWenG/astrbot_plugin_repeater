from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlparse

import aiohttp

from .content import MEDIA_PLACEHOLDERS, MessageSegment, RepeaterMessage
from .text import CONTROL_RE, URL_RE, normalize_text

DATA_URI_RE = re.compile(r"^data:([^;,]+)?(?:;charset=[^;,]+)?;base64,(.*)$", re.I | re.S)


class MediaError(ValueError):
    pass


class MediaStore:
    def __init__(self, root: str | Path, *, max_image_bytes: int, timeout_seconds: int):
        self.root = Path(root)
        self.max_image_bytes = max_image_bytes
        self.timeout_seconds = timeout_seconds

    async def initialize(self) -> None:
        await asyncio.to_thread(self.root.mkdir, parents=True, exist_ok=True)

    async def cache_component(self, component: Any) -> str:
        source = (
            getattr(component, "url", None)
            or getattr(component, "file", None)
            or getattr(component, "path", None)
        )
        if not isinstance(source, str) or not source:
            raise MediaError("图片没有可用的数据源")
        data, content_type = await self._read_source(source)
        suffix = _detect_image_suffix(data, content_type)
        digest = hashlib.sha256(data).hexdigest()
        filename = f"{digest}{suffix}"
        destination = self.root / filename
        if not destination.exists():
            await asyncio.to_thread(self._atomic_write, destination, data)
        return filename

    async def _read_source(self, source: str) -> tuple[bytes, str]:
        if source.startswith(("http://", "https://")):
            return await self._download(source)
        if source.startswith("base64://"):
            return self._decode_base64(source[9:]), ""
        match = DATA_URI_RE.match(source)
        if match:
            return self._decode_base64(match.group(2)), match.group(1) or ""
        path = _source_path(source)
        try:
            size = await asyncio.to_thread(path.stat)
        except (OSError, ValueError) as exc:
            raise MediaError("无法读取本地图片") from exc
        if size.st_size > self.max_image_bytes:
            raise MediaError("图片超过大小限制")
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError as exc:
            raise MediaError("无法读取本地图片") from exc
        return data, ""

    async def _download(self, url: str) -> tuple[bytes, str]:
        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, allow_redirects=True) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
                    if content_type and not content_type.startswith("image/"):
                        raise MediaError("远程资源不是图片")
                    declared = response.content_length
                    if declared is not None and declared > self.max_image_bytes:
                        raise MediaError("图片超过大小限制")
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.content.iter_chunked(64 * 1024):
                        size += len(chunk)
                        if size > self.max_image_bytes:
                            raise MediaError("图片超过大小限制")
                        chunks.append(chunk)
                    return b"".join(chunks), content_type
        except MediaError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise MediaError("下载图片失败") from exc

    def _decode_base64(self, encoded: str) -> bytes:
        estimated = len(encoded) * 3 // 4
        if estimated > self.max_image_bytes:
            raise MediaError("图片超过大小限制")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise MediaError("图片 base64 无效") from exc
        if len(data) > self.max_image_bytes:
            raise MediaError("图片超过大小限制")
        return data

    def _atomic_write(self, destination: Path, data: bytes) -> None:
        temporary = self.root / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def resolve(self, filename: str) -> Path:
        if Path(filename).name != filename:
            raise MediaError("无效的媒体缓存路径")
        path = self.root / filename
        if not path.is_file():
            raise MediaError("媒体缓存文件不存在")
        return path

    async def prune(self, referenced: set[str]) -> int:
        def remove_unreferenced() -> int:
            removed = 0
            if not self.root.exists():
                return removed
            for path in self.root.iterdir():
                if not path.is_file() or path.name.startswith("."):
                    continue
                if path.name not in referenced:
                    try:
                        path.unlink()
                        removed += 1
                    except OSError:
                        pass
            return removed

        return await asyncio.to_thread(remove_unreferenced)


class MessageContentParser:
    def __init__(
        self,
        media_store: MediaStore,
        *,
        multimodal_enabled: bool,
        max_media_segments: int,
        min_text_length: int,
        max_text_length: int,
    ):
        self.media_store = media_store
        self.multimodal_enabled = multimodal_enabled
        self.max_media_segments = max_media_segments
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length

    async def parse(self, components: Iterable[Any], *, is_wake: bool) -> RepeaterMessage | None:
        if is_wake:
            return None
        values = list(components)
        if not values:
            return None
        kinds = [item.__class__.__name__ for item in values]
        allowed = {"Plain"} | ({"Image", "Face"} if self.multimodal_enabled else set())
        if any(kind not in allowed for kind in kinds):
            return None
        media_count = sum(kind in {"Image", "Face"} for kind in kinds)
        if media_count > self.max_media_segments:
            return None

        raw_text = "".join(
            str(getattr(item, "text", "")) for item in values if item.__class__.__name__ == "Plain"
        )
        if "\n" in raw_text or "\r" in raw_text or CONTROL_RE.search(raw_text):
            return None
        normalized_text = normalize_text(raw_text)
        minimum = 0 if media_count else self.min_text_length
        if not minimum <= len(normalized_text) <= self.max_text_length:
            return None
        if (
            normalized_text.startswith("/")
            or "@" in normalized_text
            or "＠" in normalized_text
            or URL_RE.search(normalized_text)
        ):
            return None

        segments: list[MessageSegment] = []
        try:
            for item in values:
                kind = item.__class__.__name__
                if kind == "Plain":
                    text = normalize_text(str(getattr(item, "text", "")))
                    if text and not (media_count and text in MEDIA_PLACEHOLDERS):
                        segments.append(MessageSegment("plain", text))
                elif kind == "Image":
                    segments.append(
                        MessageSegment("image", await self.media_store.cache_component(item))
                    )
                else:
                    face_id = int(getattr(item, "id"))
                    segments.append(MessageSegment("face", face_id))
        except (AttributeError, MediaError, TypeError, ValueError, OSError):
            return None
        return RepeaterMessage.create(segments) if segments else None


def _source_path(source: str) -> Path:
    if source.startswith("file:"):
        parsed = urlparse(source)
        path = unquote(parsed.path)
        if parsed.netloc:
            path = f"//{parsed.netloc}{path}"
        if re.match(r"^/[A-Za-z]:/", path):
            path = path[1:]
        return Path(path)
    return Path(source)


def _detect_image_suffix(data: bytes, content_type: str = "") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"BM"):
        return ".bmp"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    raise MediaError(f"不支持的图片格式：{content_type or 'unknown'}")
