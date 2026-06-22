from __future__ import annotations

import asyncio
import contextlib
import time

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.star import Context, Star, StarTools, register

from .repeater import RepeaterConfig, RepeaterEngine, RepeaterStorage
from .repeater.text import safe_text

PLUGIN_NAME = "astrbot_plugin_repeater"


@register(
    PLUGIN_NAME,
    "QuanWenG",
    "学习群聊、智能接话、跟复读并在群沉默后主动发言",
    "1.0.0",
)
class RepeaterPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.plugin_config = RepeaterConfig.from_mapping(config)
        self.storage: RepeaterStorage | None = None
        self.engine: RepeaterEngine | None = None
        self._worker: asyncio.Task | None = None
        self._last_cleanup = 0

    async def initialize(self) -> None:
        data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        self.storage = RepeaterStorage(
            data_dir / "repeater.sqlite3",
            enabled_default=self.plugin_config.enabled_default,
        )
        await self.storage.open()
        self.engine = RepeaterEngine(self.storage, self.plugin_config)
        self._worker = asyncio.create_task(self._background_loop(), name="astrbot-repeater-speaker")
        logger.info("[repeater] 已加载，语料库：{}", data_dir / "repeater.sqlite3")

    def _ready(self) -> tuple[RepeaterStorage, RepeaterEngine]:
        if self.storage is None or self.engine is None:
            raise RuntimeError("复读机尚未初始化")
        return self.storage, self.engine

    @staticmethod
    def _group_key(event: AstrMessageEvent) -> str:
        return f"{event.get_platform_id()}:{event.get_group_id()}"

    @staticmethod
    def _is_group(event: AstrMessageEvent) -> bool:
        return bool(event.get_group_id())

    async def _background_loop(self) -> None:
        while True:
            try:
                if not self.plugin_config.enabled:
                    await asyncio.sleep(self.plugin_config.speak_check_interval_seconds)
                    continue
                await asyncio.sleep(self.plugin_config.speak_check_interval_seconds)
                storage, engine = self._ready()
                now = int(time.time())
                if now - self._last_cleanup >= 86400:
                    removed = await storage.cleanup(self.plugin_config.stale_relation_days)
                    self._last_cleanup = now
                    if removed:
                        logger.info("[repeater] 清理了 {} 条过期低频关系", removed)
                proactive = await engine.choose_proactive(now=now)
                if proactive is None:
                    continue
                for text in proactive.texts:
                    await self.context.send_message(proactive.umo, MessageChain().message(text))
                    await engine.record_sent(proactive.group_key, text, now=int(time.time()))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[repeater] 主动发言任务执行失败")

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def on_group_message(self, event: AstrMessageEvent):
        if not self.plugin_config.enabled or not self._is_group(event) or event.get_sender_id() == event.get_self_id():
            return
        storage, engine = self._ready()
        text = safe_text(
            event.message_str,
            event.get_messages(),
            is_wake=event.is_at_or_wake_command,
            min_length=self.plugin_config.min_text_length,
            max_length=self.plugin_config.max_text_length,
        )
        if text is None:
            return
        group_key = self._group_key(event)
        if not await storage.is_enabled(group_key, event.unified_msg_origin):
            return

        # 与 Pallas 一致：先按已有语料找回复，再学习当前消息。
        reply = await engine.choose_reply(group_key, text)
        await engine.learn(group_key, event.unified_msg_origin, text)
        if reply is not None:
            await engine.record_sent(group_key, reply)
            yield event.plain_result(reply)

    @filter.command_group("repeater")
    def repeater(self):
        """复读机管理命令。"""

    @repeater.command("status")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_status(self, event: AstrMessageEvent):
        """查看本群复读机状态。"""
        storage, _ = self._ready()
        stats = await storage.stats(self._group_key(event), event.unified_msg_origin)
        last_spoke = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stats.last_spoke)) if stats.last_spoke else "从未"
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
        storage, _ = self._ready()
        await storage.set_enabled(self._group_key(event), event.unified_msg_origin, True)
        yield event.plain_result("已开启本群复读机。")

    @repeater.command("off")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_off(self, event: AstrMessageEvent):
        """关闭本群复读机并保留语料。"""
        storage, _ = self._ready()
        await storage.set_enabled(self._group_key(event), event.unified_msg_origin, False)
        yield event.plain_result("已关闭本群复读机，已有语料已保留。")

    @repeater.command("forget")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_forget(self, event: AstrMessageEvent):
        """忘记并禁用 Bot 在本群最近发送的语料。"""
        storage, _ = self._ready()
        forgotten = await storage.forget_last(self._group_key(event))
        if forgotten is None:
            yield event.plain_result("本群还没有可忘记的复读机发言。")
        else:
            yield event.plain_result("已删除并禁止该内容再次在本群发送。")

    @repeater.command("clear")
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def repeater_clear(self, event: AstrMessageEvent, confirmation: str = ""):
        """清空本群语料；参数必须为 confirm。"""
        if confirmation.lower() != "confirm":
            yield event.plain_result("这是不可恢复操作，请发送 /repeater clear confirm 确认。")
            return
        storage, _ = self._ready()
        await storage.clear_group(self._group_key(event))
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
