"""AstrBot plugin (astrbot_companion_auto_illust): companion-only single-turn scene illustration."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.message.message_event_result import MessageChain

try:
    from astrbot.core.agent.message import TextPart
except Exception:  # pragma: no cover
    TextPart = None  # type: ignore[assignment,misc]

try:
    from . import auto_illust_core as _core_mod
    from . import companion_bridge as _bridge_mod

    importlib.reload(_core_mod)
    importlib.reload(_bridge_mod)
    from .auto_illust_core import (
        HISTORY_SENT_MARKER,
        PROTOCOL_MARKER,
        AutoIllustSettings,
        AutoIllustTracker,
        IllustRequest,
        append_sent_marker_to_history,
        build_system_instruction,
        compose_nai_request,
        extract_and_strip_illust,
        strip_illust_tags,
    )
    from .companion_bridge import (
        companion_turn_already_sent_image,
        is_companion_plugin_ready,
        is_image_tool_name,
        nai_supports_multi_char,
        read_companion_image_prefs,
        request_has_companion_image_tool,
        resolve_nai_extension_api,
    )
except ImportError:  # pragma: no cover
    from auto_illust_core import (  # type: ignore[no-redef]
        HISTORY_SENT_MARKER,
        PROTOCOL_MARKER,
        AutoIllustSettings,
        AutoIllustTracker,
        IllustRequest,
        append_sent_marker_to_history,
        build_system_instruction,
        compose_nai_request,
        extract_and_strip_illust,
        strip_illust_tags,
    )
    from companion_bridge import (  # type: ignore[no-redef]
        companion_turn_already_sent_image,
        is_companion_plugin_ready,
        is_image_tool_name,
        nai_supports_multi_char,
        read_companion_image_prefs,
        request_has_companion_image_tool,
        resolve_nai_extension_api,
    )

_EXTRA_ILLUST_REQ = "_auto_illust_request"
_EXTRA_COMPANION_PREFS = "_auto_illust_companion_prefs"
_EXTRA_IMAGE_TOOL_USED = "_auto_illust_image_tool_used"
_EXTRA_TURN_RECORDED = "_auto_illust_turn_recorded"


def _is_group_event(event: AstrMessageEvent) -> bool:
    try:
        return bool(event.get_group_id())
    except Exception:
        return False


def _is_internal_event(event: AstrMessageEvent) -> bool:
    try:
        from astrbot_plugin_private_companion.astrbot_host.dsh.provenance import is_internal  # type: ignore[import-not-found]

        return bool(is_internal(event))
    except Exception:
        return False


def _chain_text(chain: Any) -> str:
    parts: list[str] = []
    try:
        for comp in chain or ():
            text = getattr(comp, "text", None)
            if isinstance(text, str):
                parts.append(text)
    except TypeError:
        return ""
    return "".join(parts)


def _strip_chain_tags(chain: Any) -> bool:
    changed = False
    try:
        for comp in chain or ():
            text = getattr(comp, "text", None)
            if not isinstance(text, str) or not text:
                continue
            cleaned = strip_illust_tags(text)
            if cleaned != text:
                comp.text = cleaned
                changed = True
    except Exception:
        return False
    return changed


class AutoIllustPlugin(Star):
    """陪伴单轮场景自动配图插件（1 次主模型调用，直连 NAI 生图）。"""

    def __init__(self, context: Context, config: AstrBotConfig | None = None):
        super().__init__(context, config)
        self.config = config if config is not None else {}
        self.settings = AutoIllustSettings.from_config(self.config)
        self.tracker = AutoIllustTracker()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    async def initialize(self) -> None:
        self._reload_settings()
        _, nai_status = resolve_nai_extension_api(self.context)
        companion_ready = is_companion_plugin_ready(self.context)
        logger.info(
            "[AutoIllust] 插件已加载 enabled=%s private=%s group=%s delivery=%s companion_ready=%s nai_ready=%s",
            self.settings.enabled,
            self.settings.private_enabled,
            self.settings.group_enabled,
            self.settings.delivery_mode,
            companion_ready,
            bool(nai_status),
        )

    async def terminate(self) -> None:
        tasks = list(self._bg_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks.clear()

    def _reload_settings(self) -> None:
        self.settings = AutoIllustSettings.from_config(self.config)

    @staticmethod
    def _sync_runner_assistant_message(umo: str, new_text: str) -> None:
        """Keep active runner memory clean so stripped tags never enter chat history."""
        try:
            from astrbot.core.pipeline.process_stage.follow_up import _ACTIVE_AGENT_RUNNERS

            runner = _ACTIVE_AGENT_RUNNERS.get(umo)
            messages = getattr(getattr(runner, "run_context", None), "messages", None)
            if not isinstance(messages, list) or not messages:
                return
            last_msg = messages[-1]
            if getattr(last_msg, "role", None) != "assistant":
                return
            if TextPart is not None:
                last_msg.content = [TextPart(text=new_text)]
            else:
                last_msg.content = new_text
        except Exception:
            pass

    @filter.on_llm_request(priority=-200000)
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        try:
            self._reload_settings()
            if _is_internal_event(event):
                return
            umo = event.unified_msg_origin
            is_group = _is_group_event(event)

            if not event.get_extra(_EXTRA_TURN_RECORDED, False):
                self.tracker.record_turn(umo)
                event.set_extra(_EXTRA_TURN_RECORDED, True)

            allowed, reason = self.tracker.is_enabled_for_session(
                self.settings, umo, is_group=is_group
            )
            if not allowed:
                if self.settings.debug:
                    logger.info("[AutoIllust] 跳过注入 session=%s reason=%s", umo, reason)
                return

            if not request_has_companion_image_tool(req):
                if self.settings.debug:
                    logger.info("[AutoIllust] 本轮未挂载 companion_v2_image_generate 工具，跳过注入 session=%s", umo)
                return

            companion_prefs = read_companion_image_prefs(self.context, event)
            if companion_prefs is None:
                if self.settings.debug:
                    logger.info("[AutoIllust] 未读取到陪伴插件图片配置，跳过注入 session=%s", umo)
                return

            ext_api, nai_status = resolve_nai_extension_api(self.context)
            if ext_api is None:
                if self.settings.debug:
                    logger.info("[AutoIllust] 未检测到激活的 NAI 生图插件，跳过注入")
                return

            sys_prompt = str(getattr(req, "system_prompt", "") or "")
            if PROTOCOL_MARKER in sys_prompt:
                return

            event.set_extra(_EXTRA_COMPANION_PREFS, companion_prefs)

            instruction = build_system_instruction(
                self.settings,
                multi_char_supported=nai_supports_multi_char(nai_status),
            )
            req.system_prompt = f"{sys_prompt}\n\n{instruction}" if sys_prompt else instruction
            if self.settings.debug:
                logger.info(
                    "[AutoIllust] 已注入精简协议 session=%s model=%s multi_char=%s fixed_mode=%s",
                    umo,
                    nai_status.get("default_model", ""),
                    nai_supports_multi_char(nai_status),
                    companion_prefs.get("fixed_prompt_mode", "prepend"),
                )
        except Exception:
            logger.exception("[AutoIllust] on_llm_request 注入异常")

    @filter.on_llm_response(priority=500)
    async def on_llm_response(self, event: AstrMessageEvent, response: LLMResponse) -> None:
        try:
            if _is_internal_event(event):
                return
            if response is None or getattr(response, "is_chunk", False):
                return
            if getattr(response, "role", "assistant") != "assistant":
                return

            tool_names = getattr(response, "tools_call_name", None) or ()
            if any(is_image_tool_name(name) for name in tool_names):
                event.set_extra(_EXTRA_IMAGE_TOOL_USED, True)

            orig_completion = getattr(response, "completion_text", "") or ""
            chain = getattr(getattr(response, "result_chain", None), "chain", None)
            raw_text = orig_completion or _chain_text(chain)
            if not raw_text:
                return

            cleaned, illust, found = extract_and_strip_illust(raw_text)
            if not found:
                return

            if orig_completion:
                response.completion_text = cleaned
            if chain:
                _strip_chain_tags(chain)
            self._sync_runner_assistant_message(event.unified_msg_origin, cleaned)

            if illust is not None and event.get_extra(_EXTRA_ILLUST_REQ, None) is None:
                event.set_extra(_EXTRA_ILLUST_REQ, illust)
                self.tracker.stats["tags_parsed"] += 1
                if self.settings.debug:
                    logger.info(
                        "[AutoIllust] 提取标签 mode=%s ratio=%s chars=%d prompt='%s'",
                        illust.mode,
                        illust.ratio or "default",
                        len(illust.characters),
                        illust.prompt[:80],
                    )
        except Exception:
            logger.exception("[AutoIllust] on_llm_response 处理异常")

    @filter.on_decorating_result(priority=50)
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        try:
            if _is_internal_event(event):
                return

            result = event.get_result()
            chain = getattr(result, "chain", None) if result is not None else None
            if chain:
                _strip_chain_tags(chain)

            illust = event.get_extra(_EXTRA_ILLUST_REQ, None)
            if not isinstance(illust, IllustRequest):
                return
            event.set_extra(_EXTRA_ILLUST_REQ, None)

            if event.get_extra("_pojia_failed_turn", False):
                self.tracker.stats["skip_failed_turn"] += 1
                return

            text_preview = _chain_text(chain).strip()
            if text_preview == "ERROR" or text_preview.startswith("LLM 响应错误:"):
                self.tracker.stats["skip_error_reply"] += 1
                return

            if event.get_extra(_EXTRA_IMAGE_TOOL_USED, False) or companion_turn_already_sent_image(event):
                self.tracker.stats["skip_tool_used"] += 1
                if self.settings.debug:
                    logger.info("[AutoIllust] 本轮已调用生图工具，跳过标签生图")
                return

            self._reload_settings()
            umo = event.unified_msg_origin
            is_group = _is_group_event(event)
            allowed, gate_reason = self.tracker.evaluate_gate(
                self.settings, umo, is_group=is_group
            )
            if not allowed:
                self.tracker.stats[f"skip_{gate_reason}"] += 1
                if self.settings.debug:
                    logger.info("[AutoIllust] 门控跳过 session=%s reason=%s", umo, gate_reason)
                return

            ext_api, nai_status = resolve_nai_extension_api(self.context)
            if ext_api is None:
                self.tracker.stats["skip_nai_missing"] += 1
                return

            companion_prefs = event.get_extra(_EXTRA_COMPANION_PREFS, None)
            if companion_prefs is None:
                companion_prefs = read_companion_image_prefs(self.context, event)
            if not isinstance(companion_prefs, dict):
                self.tracker.stats["skip_companion_missing"] += 1
                if self.settings.debug:
                    logger.info("[AutoIllust] 未读取到陪伴插件图片配置，跳过标签生图 session=%s", umo)
                return

            nai_req = compose_nai_request(
                illust,
                self.settings,
                companion_prefs=companion_prefs,
                multi_char_supported=nai_supports_multi_char(nai_status),
                session_key=umo,
            )
            reservation = self.tracker.reserve(umo)

            if self.settings.delivery_mode == "attach_inline" and isinstance(chain, list):
                image_path = await self._generate_image(ext_api, nai_req)
                if image_path:
                    chain.append(Image.fromFileSystem(image_path))
                    self.tracker.stats["sent_inline"] += 1
                    await self._record_sent_marker_in_history(umo, text_preview)
                else:
                    self.tracker.release(umo, reservation)
                    self.tracker.stats["failed_silent"] += 1
                return

            task = asyncio.create_task(
                self._async_followup_send(event, umo, ext_api, nai_req, reservation, text_preview)
            )
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
        except Exception:
            logger.exception("[AutoIllust] on_decorating_result 处理异常")

    @staticmethod
    def _session_lock(umo: str) -> Any:
        try:
            from astrbot.core.utils.session_lock import session_lock_manager

            return session_lock_manager.acquire_lock(umo)
        except Exception:
            return contextlib.nullcontext()

    async def _record_sent_marker_in_history(self, umo: str, reply_text: str) -> bool:
        """Persist ``[已生成配图并发送]`` on the matching assistant turn in ConversationManager."""
        conv_mgr = getattr(self.context, "conversation_manager", None)
        if conv_mgr is None:
            return False

        for attempt in range(2):
            need_retry = False
            try:
                async with self._session_lock(umo):
                    cid = await conv_mgr.get_curr_conversation_id(umo)
                    if not cid:
                        return False
                    conv = await conv_mgr.get_conversation(umo, cid, create_if_not_exists=False)
                    if conv is None or not getattr(conv, "history", None):
                        if attempt == 0:
                            need_retry = True
                        else:
                            return False
                    else:
                        raw_history = conv.history
                        history = json.loads(raw_history) if isinstance(raw_history, str) else list(raw_history)
                        if not isinstance(history, list):
                            return False

                        if append_sent_marker_to_history(history, reply_text=reply_text):
                            await conv_mgr.update_conversation(umo, cid, history=history)
                            return True
                        if attempt == 0 and reply_text:
                            need_retry = True
                        else:
                            return False
            except Exception as exc:
                logger.warning("[AutoIllust] 写入配图历史标记失败：%s", exc)
                return False

            if need_retry:
                await asyncio.sleep(0.3)
        return False

    async def _generate_image(self, ext_api: Any, nai_req: dict[str, Any]) -> str:
        try:
            res = await ext_api.generate_for_companion(self, nai_req)
        except Exception as exc:
            logger.warning("[AutoIllust] NAI 生图异常：%s", exc)
            return ""

        if not isinstance(res, dict):
            return ""
        image_path = str(res.get("image_path") or "").strip()
        if not image_path or not Path(image_path).is_file():
            if self.settings.debug:
                logger.info(
                    "[AutoIllust] NAI 未返回有效图片 reason=%s note=%s",
                    res.get("reason", ""),
                    res.get("note", ""),
                )
            return ""
        return image_path

    async def _async_followup_send(
        self,
        event: AstrMessageEvent,
        umo: str,
        ext_api: Any,
        nai_req: dict[str, Any],
        reservation: dict[str, Any],
        reply_text: str = "",
    ) -> None:
        try:
            await asyncio.sleep(0.6)
            image_path = await self._generate_image(ext_api, nai_req)
            if not image_path:
                self.tracker.release(umo, reservation)
                self.tracker.stats["failed_silent"] += 1
                return

            chain = MessageChain(chain=[Image.fromFileSystem(image_path)])
            sent = False
            send_fn = getattr(self.context, "send_message", None)
            if callable(send_fn):
                try:
                    sent = bool(await send_fn(umo, chain))
                except Exception as exc:
                    if self.settings.debug:
                        logger.warning("[AutoIllust] context.send_message 失败，尝试 event.send：%s", exc)
            if not sent and callable(getattr(event, "send", None)):
                await event.send(chain)
                sent = True

            if sent:
                self.tracker.stats["sent_followup"] += 1
                await self._record_sent_marker_in_history(umo, reply_text)
                if self.settings.debug:
                    logger.info("[AutoIllust] 异步补图发送成功 session=%s path=%s", umo, image_path)
            else:
                self.tracker.release(umo, reservation)
                self.tracker.stats["failed_silent"] += 1
        except asyncio.CancelledError:
            self.tracker.release(umo, reservation)
            raise
        except Exception as exc:
            self.tracker.release(umo, reservation)
            self.tracker.stats["failed_silent"] += 1
            logger.warning("[AutoIllust] 异步补图异常（已静默忽略）：%s", exc)

    @filter.command("自动配图", alias={"autoillust", "ai配图"})
    async def cmd_auto_illust(self, event: AstrMessageEvent, action: str = "状态") -> None:
        """查看或控制当前会话的陪伴单轮场景自动配图开关与冷却。"""
        self._reload_settings()
        if self.settings.admin_only_commands and not event.is_admin():
            yield event.plain_result("该指令仅管理员可用。")
            return

        umo = event.unified_msg_origin
        is_group = _is_group_event(event)
        op = (action or "状态").strip().casefold()

        if op in {"开启", "on", "enable", "1"}:
            self.tracker.set_session_override(umo, True)
            yield event.plain_result("已为当前会话开启单轮场景自动配图。")
            return
        if op in {"关闭", "off", "disable", "0"}:
            self.tracker.set_session_override(umo, False)
            yield event.plain_result("已为当前会话关闭单轮场景自动配图。")
            return
        if op in {"默认", "auto", "reset_override"}:
            self.tracker.set_session_override(umo, None)
            yield event.plain_result("已恢复当前会话跟随全局开关设置。")
            return
        if op in {"重置冷却", "重置", "reset"}:
            self.tracker.reset_cooldown(umo)
            yield event.plain_result("已清空当前会话的自动配图冷却计数。")
            return

        snap = self.tracker.status_snapshot(self.settings, umo, is_group=is_group)
        ext_api, nai_status = resolve_nai_extension_api(self.context)
        companion_ready = is_companion_plugin_ready(self.context)
        daily_cap = "不限" if self.settings.daily_limit <= 0 else str(self.settings.daily_limit)
        override_text = (
            "跟随全局" if snap["override"] is None else ("会话强制开启" if snap["override"] else "会话强制关闭")
        )
        lines = [
            "陪伴单轮场景自动配图状态：",
            f"- 当前会话生效：{'开启' if snap['enabled'] else '关闭'}（{override_text} / {snap['scope_reason']}）",
            f"- 发送模式：{self.settings.delivery_mode} | 概率：{self.settings.probability:.0%}",
            f"- 今日已用：{snap['daily_count']} / {daily_cap}",
            f"- 冷却剩余：{snap['remaining_cooldown_turns']} 轮 / {snap['remaining_cooldown_seconds']} 秒",
            f"- 陪伴插件：{'已就绪' if companion_ready else '未就绪'}",
            f"- NAI 直连：{'已就绪 (' + str(nai_status.get('default_model') or 'default') + ')' if ext_api else '未就绪'}",
            f"- 累计统计：解析={snap['stats'].get('tags_parsed', 0)} "
            f"异步发送={snap['stats'].get('sent_followup', 0)} "
            f"同条发送={snap['stats'].get('sent_inline', 0)} "
            f"静默跳过/失败={snap['stats'].get('failed_silent', 0)}",
            "用法：/自动配图 [状态|开启|关闭|默认|重置冷却]",
        ]
        yield event.plain_result("\n".join(lines))
