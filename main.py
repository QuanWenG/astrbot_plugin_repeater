from __future__ import annotations

import asyncio
import contextlib
import time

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
                proactive = await engine.choose_proactive(now=now)
                if proactive is None:
                    continue
                for message in proactive.texts:
                    # A normal reply may have been recorded after the proactive
                    # batch was selected. Recheck the shared burst window before
                    # each actual send so the batch cannot overshoot its limit.
                    if not await storage.reply_allowed(
                        proactive.group_key,
                        now=int(time.time()),
                        cooldown_seconds=self.plugin_config.reply_cooldown_seconds,
                        burst_window_seconds=self.plugin_config.reply_burst_window_seconds,
                        burst_limit=self.plugin_config.reply_burst_limit,
                        bypass_cooldown=True,
                    ):
                        break
                    try:
                        chain = MessageChain(chain=self._to_components(message))
                    except (MediaError, OSError, ValueError):
                        await self._discard_invalid(proactive.group_key, message)
                        continue
                    sent = await self.context.send_message(proactive.umo, chain)
                    if sent:
                        await engine.record_sent(
                            proactive.group_key, message, now=int(time.time())
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[repeater] 主动发言任务执行失败")

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def on_group_message(self, event: AstrMessageEvent):
        if (
            not self.plugin_config.enabled
            or not self._is_group(event)
            or event.get_sender_id() == event.get_self_id()
        ):
            return
        storage, engine, _, parser = self._ready()
        group_key = self._group_key(event)
        if not await storage.is_enabled(group_key, event.unified_msg_origin):
            return
        message = await parser.parse(
            event.get_messages(), is_wake=event.is_at_or_wake_command
        )
        if message is None:
            await storage.break_context(group_key, event.unified_msg_origin)
            return

        # 与 Pallas 一致：先按已有语料找回复，再学习当前消息。
        reply = await engine.choose_reply(group_key, message)
        await engine.learn(group_key, event.unified_msg_origin, message)
        if reply is not None:
            try:
                chain = self._to_components(reply)
            except (MediaError, OSError, ValueError):
                await self._discard_invalid(group_key, reply)
                return
            await engine.record_sent(group_key, reply)
            yield event.chain_result(chain)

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
