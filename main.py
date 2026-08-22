from __future__ import annotations

import asyncio
import contextlib
import hashlib
import random
import time
from dataclasses import dataclass

import astrbot.api.message_components as Comp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.star import Context, Star, StarTools, register

from .repeater import (
    MediaStore,
    MessageContentParser,
    RepeaterConfig,
    RepeaterEngine,
    RepeaterMessage,
    RepeaterStorage,
)
from .repeater.media import MediaError

PLUGIN_NAME = "astrbot_plugin_repeater"


@dataclass(frozen=True, slots=True)
class _LearnRequest:
    group_key: str
    umo: str
    message: RepeaterMessage
    author_id: str
    is_bot: bool
    event_key: str
    now: int


@register(
    PLUGIN_NAME,
    "QuanWenG",
    "学习群聊上下文，复读文字、图片与表情，并在群沉默后主动发言",
    "1.1.1",
)
class RepeaterPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.plugin_config = RepeaterConfig.from_mapping(config)
        self.storage: RepeaterStorage | None = None
        self.engine: RepeaterEngine | None = None
        self.media_store: MediaStore | None = None
        self.content_parser: MessageContentParser | None = None
        self._worker: asyncio.Task | None = None
        self._learn_worker: asyncio.Task | None = None
        self._learn_queue: asyncio.Queue[_LearnRequest] | None = None
        self._reply_lock = asyncio.Lock()
        self._last_cleanup = 0

    async def initialize(self) -> None:
        data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        self.storage = RepeaterStorage(
            data_dir / "repeater.sqlite3",
            enabled_default=self.plugin_config.enabled_default,
        )
        await self.storage.open()
        self.media_store = MediaStore(
            data_dir / "media",
            max_image_bytes=self.plugin_config.max_image_size_mb * 1024 * 1024,
            timeout_seconds=self.plugin_config.media_download_timeout_seconds,
        )
        await self.media_store.initialize()
        self.content_parser = MessageContentParser(
            self.media_store,
            multimodal_enabled=self.plugin_config.multimodal_enabled,
            max_media_segments=self.plugin_config.max_media_segments,
            min_text_length=self.plugin_config.min_text_length,
            max_text_length=self.plugin_config.max_text_length,
        )
        self.engine = RepeaterEngine(self.storage, self.plugin_config)
        self._learn_queue = asyncio.Queue(maxsize=self.plugin_config.learn_queue_max_size)
        self._learn_worker = asyncio.create_task(
            self._learn_loop(), name="astrbot-repeater-learner"
        )
        self._worker = asyncio.create_task(
            self._background_loop(), name="astrbot-repeater-speaker"
        )
        logger.info("[repeater] 已加载，语料库：%s", data_dir / "repeater.sqlite3")

    def _ready(
        self,
    ) -> tuple[RepeaterStorage, RepeaterEngine, MediaStore, MessageContentParser]:
        if (
            self.storage is None
            or self.engine is None
            or self.media_store is None
            or self.content_parser is None
        ):
            raise RuntimeError("复读机尚未初始化")
        return self.storage, self.engine, self.media_store, self.content_parser

    @staticmethod
    def _group_key(event: AstrMessageEvent) -> str:
        return f"{event.get_platform_id()}:{event.get_group_id()}"

    @staticmethod
    def _is_group(event: AstrMessageEvent) -> bool:
        return bool(event.get_group_id())

    @staticmethod
    def _author_id(event: AstrMessageEvent) -> str:
        return str(event.get_sender_id())

    @staticmethod
    def _author_is_bot(event: AstrMessageEvent) -> bool:
        return bool(
            getattr(event, "is_bot", False)
            or getattr(event, "sender_is_bot", False)
            or getattr(event, "is_sender_bot", False)
        )

    def _event_key(self, event: AstrMessageEvent) -> str:
        message_id = getattr(event, "message_id", None)
        getter = getattr(event, "get_message_id", None)
        if message_id is None and callable(getter):
            with contextlib.suppress(Exception):
                message_id = getter()
        platform = str(event.get_platform_id())
        group_id = str(event.get_group_id())
        if message_id not in (None, ""):
            return f"{platform}:{group_id}:id:{message_id}"
        raw = getattr(event, "raw_message", None)
        if raw in (None, ""):
            with contextlib.suppress(Exception):
                raw = repr(event.get_messages())
        event_time = getattr(event, "time", getattr(event, "timestamp", 0))
        seed = "|".join(
            (platform, group_id, self._author_id(event), str(event_time or 0), str(raw or ""))
        )
        return "fallback:" + hashlib.sha256(seed.encode("utf-8", "replace")).hexdigest()

    async def _learn_loop(self) -> None:
        while True:
            if self._learn_queue is None:
                await asyncio.sleep(0)
                continue
            request = await self._learn_queue.get()
            try:
                if self.engine is not None:
                    await self.engine.learn(
                        request.group_key,
                        request.umo,
                        request.message,
                        now=request.now,
                        author_id=request.author_id,
                        is_bot=request.is_bot,
                        event_key=request.event_key,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[repeater] 后台学习失败")
            finally:
                self._learn_queue.task_done()

    async def _enqueue_learning(
        self,
        storage: RepeaterStorage,
        request: _LearnRequest,
    ) -> bool:
        if self._learn_queue is None:
            return False
        try:
            self._learn_queue.put_nowait(request)
        except asyncio.QueueFull:
            await storage.break_context(request.group_key, request.umo, request.now)
            logger.warning("[repeater] 学习队列已满，已切断群 %s 的上下文", request.group_key)
            return False
        return True

    def _to_components(self, message: RepeaterMessage) -> list:
        if self.media_store is None:
            raise RuntimeError("媒体缓存尚未初始化")
        chain = []
        for segment in message.delivery_segments:
            if segment.kind == "plain":
                chain.append(Comp.Plain(str(segment.value)))
            elif segment.kind == "image":
                path = self.media_store.resolve(str(segment.value))
                chain.append(Comp.Image.fromFileSystem(str(path)))
            elif segment.kind == "face":
                chain.append(Comp.Face(id=int(segment.value)))
        return chain

    async def _prune_media(self) -> None:
        if self.storage is None or self.media_store is None:
            return
        removed = await self.media_store.prune(await self.storage.referenced_media())
        if removed:
            logger.info("[repeater] 清理了 %s 个无引用媒体文件", removed)

    async def _discard_invalid(self, group_key: str, message: RepeaterMessage) -> None:
        if self.storage is not None:
            await self.storage.remove_invalid_content(group_key, message.key)
        await self._prune_media()

    async def _background_loop(self) -> None:
        while True:
            try:
                if not self.plugin_config.enabled:
                    await asyncio.sleep(self.plugin_config.speak_check_interval_seconds)
                    continue
                await asyncio.sleep(self.plugin_config.speak_check_interval_seconds)
                storage, engine, _, _ = self._ready()
                now = int(time.time())
                if now - self._last_cleanup >= 86400:
                    removed = await storage.cleanup(self.plugin_config.stale_relation_days)
                    self._last_cleanup = now
                    if removed:
                        logger.info("[repeater] 清理了 %s 条过期低频关系", removed)
                    await self._prune_media()
                reservation_id = None
                proactive = None
                chain = None
                async with self._reply_lock:
                    proactive = await engine.choose_proactive(now=now)
                    if proactive is None:
                        continue
                    try:
                        chain = MessageChain(chain=self._to_components(proactive.message))
                    except (MediaError, OSError, ValueError):
                        await self._discard_invalid(
                            proactive.group_key, proactive.message
                        )
                        continue
                    reservation_id = await engine.reserve_sent(
                        proactive.group_key,
                        proactive.message,
                        now=int(time.time()),
                    )
                    if reservation_id is None:
                        continue
                try:
                    sent = await self.context.send_message(proactive.umo, chain)
                except BaseException:
                    if reservation_id is not None:
                        await engine.cancel_reserved(reservation_id)
                    raise
                if reservation_id is not None:
                    if sent:
                        await engine.complete_reserved(
                            proactive.group_key,
                            reservation_id,
                            now=int(time.time()),
                        )
                    else:
                        await engine.cancel_reserved(reservation_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[repeater] 主动发言任务执行失败")

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def on_group_message(self, event: AstrMessageEvent):
        author_id = self._author_id(event)
        if (
            not self.plugin_config.enabled
            or not self._is_group(event)
            or author_id == str(event.get_self_id())
            or self.plugin_config.is_ignored_user(author_id)
            or self._author_is_bot(event)
        ):
            return
        storage, engine, _, parser = self._ready()
        group_key = self._group_key(event)
        if not await storage.is_enabled(group_key, event.unified_msg_origin):
            return
        event_key = self._event_key(event)
        if not await storage.claim_event(event_key, group_key, now=int(time.time())):
            return
        message = await parser.parse(
            event.get_messages(), is_wake=event.is_at_or_wake_command
        )
        if message is None:
            await storage.break_context(group_key, event.unified_msg_origin)
            return

        # 先按已有语料找回复，再把当前消息放入同一 FIFO 学习队列。
        # 发送资格在延迟结束后 reservation，避免未发送内容污染历史。
        async with self._reply_lock:
            reply = await engine.choose_reply(group_key, message)
            await self._enqueue_learning(
                storage,
                _LearnRequest(
                    group_key=group_key,
                    umo=event.unified_msg_origin,
                    message=message,
                    author_id=author_id,
                    is_bot=False,
                    event_key=event_key,
                    now=int(time.time()),
                ),
            )
            if reply is None:
                return
            try:
                chain = self._to_components(reply)
            except (MediaError, OSError, ValueError):
                await self._discard_invalid(group_key, reply)
                return

        delay = random.randint(
            self.plugin_config.reply_delay_min_seconds,
            self.plugin_config.reply_delay_max_seconds,
        )
        if delay:
            await asyncio.sleep(delay)
        async with self._reply_lock:
            reservation_id = await engine.reserve_sent(
                group_key,
                reply,
                now=int(time.time()),
            )
        if reservation_id is None:
            return
        try:
            yield event.chain_result(chain)
        except BaseException:
            await engine.cancel_reserved(reservation_id)
            raise
        else:
            await engine.complete_reserved(
                group_key,
                reservation_id,
                now=int(time.time()),
            )

    @filter.command_group("repeater")
    def repeater(self):
        """复读机管理命令。"""

    @repeater.command("status")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_status(self, event: AstrMessageEvent):
        """查看本群复读机状态。"""
        storage, _, _, _ = self._ready()
        stats = await storage.stats(self._group_key(event), event.unified_msg_origin)
        last_spoke = (
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stats.last_spoke))
            if stats.last_spoke
            else "从未"
        )
        yield event.plain_result(
            f"复读机：{'开启' if stats.enabled else '关闭'}\n"
            f"已收录消息：{stats.message_count}\n"
            f"已学习关系：{stats.relation_count}\n"
            f"最近发言：{last_spoke}"
        )

    @repeater.command("on")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_on(self, event: AstrMessageEvent):
        """开启本群复读机。"""
        storage, _, _, _ = self._ready()
        await storage.set_enabled(self._group_key(event), event.unified_msg_origin, True)
        yield event.plain_result("已开启本群复读机。")

    @repeater.command("off")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_off(self, event: AstrMessageEvent):
        """关闭本群复读机并保留语料。"""
        storage, _, _, _ = self._ready()
        await storage.set_enabled(self._group_key(event), event.unified_msg_origin, False)
        yield event.plain_result("已关闭本群复读机，已有语料已保留。")

    @repeater.command("forget")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_forget(self, event: AstrMessageEvent):
        """忘记并禁用 Bot 在本群最近发送的语料。"""
        storage, _, _, _ = self._ready()
        forgotten = await storage.forget_last(self._group_key(event))
        if forgotten is None:
            yield event.plain_result("本群还没有可忘记的复读机发言。")
        else:
            await self._prune_media()
            yield event.plain_result("已删除并禁止该内容再次在本群发送。")

    @repeater.command("forget_keyword")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_forget_keyword(self, event: AstrMessageEvent):
        """禁止最近发言所属的整类答案，但保留已有语料。"""
        storage, _, _, _ = self._ready()
        keyword = await storage.forget_last_keyword(self._group_key(event))
        if keyword is None:
            yield event.plain_result("本群还没有可封禁关键词的复读机发言。")
        else:
            yield event.plain_result(f"已在本群禁止关键词：{keyword}")

    @repeater.command("clear")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_clear(self, event: AstrMessageEvent, confirmation: str = ""):
        """清空本群语料；参数必须为 confirm。"""
        if confirmation.lower() != "confirm":
            yield event.plain_result(
                "这是不可恢复操作，请发送 /repeater clear confirm 确认。"
            )
            return
        storage, _, _, _ = self._ready()
        await storage.clear_group(self._group_key(event))
        await self._prune_media()
        yield event.plain_result("已清空本群全部复读机语料和禁用记录。")

    async def terminate(self) -> None:
        if self._learn_queue is not None and self._learn_worker is not None:
            await self._learn_queue.join()
            self._learn_worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._learn_worker
            self._learn_worker = None
            self._learn_queue = None
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        if self.storage is not None:
            await self.storage.close()
            self.storage = None
        self.engine = None
        self.media_store = None
        self.content_parser = None
