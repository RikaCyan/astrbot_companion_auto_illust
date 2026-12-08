"""Core pure-Python logic for astrbot_plugin_auto_illust."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
import math
import random
import re
from typing import Any, Callable, Mapping

PROTOCOL_MARKER = "<!-- auto_illust_protocol -->"
HISTORY_SENT_MARKER = "[已生成配图并发送]"

VALID_RATIOS = frozenset({"2:3", "3:2", "1:1", "3:4", "4:3", "9:16", "16:9"})
VALID_MODES = frozenset({"character", "scene_only"})
MAX_MULTI_CHARS = 6

_NAI5_MODEL_RE = re.compile(r"^nai(?:-diffusion)?-?5\b", re.IGNORECASE)
_ILLUST_BLOCK_RE = re.compile(
    r"<auto_illust(?P<attrs>[^>]*)>(?P<body>[\s\S]*?)</auto_illust>",
    re.IGNORECASE,
)
_DANGLING_OPEN_TAG_RE = re.compile(r"<auto_illust\b[\s\S]*$", re.IGNORECASE)
_CHAR_BLOCK_RE = re.compile(
    r"<char(?P<attrs>[^>]*)>(?P<body>[\s\S]*?)</char>",
    re.IGNORECASE,
)
_ATTR_RE = re.compile(
    r"""([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))"""
)


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return default


def _as_int(value: Any, default: int, *, minimum: int = -1, maximum: int = 86400) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _as_float(value: Any, default: float, *, minimum: float = 0.0, maximum: float = 1.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(minimum, min(maximum, parsed))


def _as_str(value: Any, default: str = "") -> str:
    return value.strip() if isinstance(value, str) else default


def _parse_attrs(raw: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(raw or ""):
        key = match.group(1).strip().casefold()
        val = match.group(2)
        if val is None:
            val = match.group(3)
        if val is None:
            val = match.group(4) or ""
        attrs[key] = val.strip()
    return attrs


def _parse_coord(raw: Any, default: float = 0.5) -> float:
    if isinstance(raw, bool) or raw is None:
        return default
    text = str(raw).strip()
    if not text:
        return default
    try:
        val = float(text)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return round(max(0.0, min(1.0, val)), 4)


def merge_csv_tags(*parts: str) -> str:
    """Merge comma-separated prompt tags preserving first-seen order without duplicates."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in parts:
        if not isinstance(raw, str) or not raw.strip():
            continue
        for chunk in raw.replace("\n", ",").split(","):
            token = " ".join(chunk.split()).strip()
            if not token:
                continue
            key = token.casefold()
            if key not in seen:
                seen.add(key)
                ordered.append(token)
    return ", ".join(ordered)


def is_nai5_model(model_name: Any) -> bool:
    """Return True when the active NAI model identifier denotes NovelAI Diffusion V5."""
    return bool(isinstance(model_name, str) and _NAI5_MODEL_RE.match(model_name.strip()))


@dataclass(frozen=True)
class AutoIllustSettings:
    """Normalized configuration for astrbot_plugin_auto_illust."""

    enabled: bool = True
    private_enabled: bool = True
    group_enabled: bool = False
    delivery_mode: str = "async_followup"
    probability: float = 1.0
    cooldown_turns: int = 3
    cooldown_seconds: int = 180
    daily_limit: int = 8
    sync_companion_settings: bool = True
    fixed_prompt_mode: str = "prepend"
    apply_fixed_prompt_only_for_character: bool = True
    character_fixed_prompt: str = ""
    negative_mode: str = "merge"
    negative_prompt: str = ""
    default_ratio: str = ""
    enable_multi_char: bool = True
    custom_scene_guidance: str = ""
    admin_only_commands: bool = False
    debug: bool = False

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> AutoIllustSettings:
        cfg = config if isinstance(config, Mapping) else {}
        delivery_mode = _as_str(cfg.get("delivery_mode"), "async_followup").casefold()
        if delivery_mode not in {"async_followup", "attach_inline"}:
            delivery_mode = "async_followup"

        fixed_prompt_mode = _as_str(cfg.get("fixed_prompt_mode"), "prepend").casefold()
        if fixed_prompt_mode not in {"prepend", "guide"}:
            fixed_prompt_mode = "prepend"

        negative_mode = _as_str(cfg.get("negative_mode"), "merge").casefold()
        if negative_mode not in {"merge", "replace"}:
            negative_mode = "merge"

        default_ratio = _as_str(cfg.get("default_ratio"), "")
        if default_ratio not in VALID_RATIOS:
            default_ratio = ""

        return cls(
            enabled=_as_bool(cfg.get("enabled"), True),
            private_enabled=_as_bool(cfg.get("private_enabled"), True),
            group_enabled=_as_bool(cfg.get("group_enabled"), False),
            delivery_mode=delivery_mode,
            probability=_as_float(cfg.get("probability"), 1.0, minimum=0.0, maximum=1.0),
            cooldown_turns=_as_int(cfg.get("cooldown_turns"), 3, minimum=0, maximum=500),
            cooldown_seconds=_as_int(cfg.get("cooldown_seconds"), 180, minimum=0, maximum=86400),
            daily_limit=_as_int(cfg.get("daily_limit"), 8, minimum=-1, maximum=1000),
            sync_companion_settings=_as_bool(cfg.get("sync_companion_settings"), True),
            fixed_prompt_mode=fixed_prompt_mode,
            apply_fixed_prompt_only_for_character=_as_bool(
                cfg.get("apply_fixed_prompt_only_for_character"), True
            ),
            character_fixed_prompt=_as_str(cfg.get("character_fixed_prompt"), ""),
            negative_mode=negative_mode,
            negative_prompt=_as_str(cfg.get("negative_prompt"), ""),
            default_ratio=default_ratio,
            enable_multi_char=_as_bool(cfg.get("enable_multi_char"), True),
            custom_scene_guidance=_as_str(cfg.get("custom_scene_guidance"), ""),
            admin_only_commands=_as_bool(cfg.get("admin_only_commands"), False),
            debug=_as_bool(cfg.get("debug"), False),
        )


@dataclass(frozen=True)
class IllustRequest:
    """Parsed inline illustration tag from an assistant reply."""

    prompt: str
    mode: str = "character"
    ratio: str = ""
    negative: str = ""
    characters: tuple[dict[str, Any], ...] = ()


def _parse_single_illust_block(raw_attrs: str, body: str) -> IllustRequest | None:
    attrs = _parse_attrs(raw_attrs)
    mode = attrs.get("subject_mode", "character").strip().casefold()
    if mode not in VALID_MODES:
        mode = "character"

    ratio = attrs.get("aspect_ratio", "").strip()
    if ratio not in VALID_RATIOS:
        ratio = ""

    negative = attrs.get("negative_prompt", "").strip()

    raw_chars: list[tuple[str, str | None, str | None]] = []
    for char_match in _CHAR_BLOCK_RE.finditer(body or ""):
        char_prompt = " ".join(char_match.group("body").split()).strip(" ,")
        if not char_prompt:
            continue
        char_attrs = _parse_attrs(char_match.group("attrs"))
        raw_chars.append((char_prompt, char_attrs.get("x"), char_attrs.get("y")))
        if len(raw_chars) >= MAX_MULTI_CHARS:
            break

    characters: list[dict[str, Any]] = []
    total = len(raw_chars)
    for idx, (char_prompt, raw_x, raw_y) in enumerate(raw_chars):
        default_x = 0.5 if total == 1 else round((idx + 1) / (total + 1), 4)
        characters.append(
            {
                "prompt": char_prompt,
                "x": _parse_coord(raw_x, default=default_x),
                "y": _parse_coord(raw_y, default=0.5),
            }
        )

    global_raw = _CHAR_BLOCK_RE.sub("", body or "")
    global_prompt = merge_csv_tags(global_raw)
    if not global_prompt and not characters:
        return None
    if not global_prompt and characters:
        global_prompt = f"{len(characters)}people, anime style" if len(characters) > 1 else "solo"

    return IllustRequest(
        prompt=global_prompt,
        mode=mode,
        ratio=ratio,
        negative=negative,
        characters=tuple(characters),
    )


def strip_illust_tags(text: str) -> str:
    """Remove all <auto_illust> blocks and dangling incomplete open tags from text."""
    if not isinstance(text, str) or not text:
        return text
    cleaned = _ILLUST_BLOCK_RE.sub("", text)
    cleaned = _DANGLING_OPEN_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_and_strip_illust(text: str) -> tuple[str, IllustRequest | None, bool]:
    """Extract the first valid <auto_illust> payload and strip all protocol tags.

    Returns:
        ``(cleaned_text, illust_request, found_any_tag)``
    """
    if not isinstance(text, str) or not text:
        return text or "", None, False

    found_any = bool(_ILLUST_BLOCK_RE.search(text) or _DANGLING_OPEN_TAG_RE.search(text))
    if not found_any:
        return text, None, False

    parsed: IllustRequest | None = None
    for match in _ILLUST_BLOCK_RE.finditer(text):
        candidate = _parse_single_illust_block(match.group("attrs"), match.group("body"))
        if candidate is not None:
            parsed = candidate
            break

    return strip_illust_tags(text), parsed, True


def resolve_effective_prefs(
    settings: AutoIllustSettings,
    companion_prefs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Resolve effective fixed-prompt and negative-prompt policy with optional companion linkage."""
    use_companion = settings.sync_companion_settings and isinstance(companion_prefs, Mapping)
    if use_companion:
        fixed_mode = str(companion_prefs.get("fixed_prompt_mode") or settings.fixed_prompt_mode).strip().casefold()
        if fixed_mode not in {"prepend", "guide"}:
            fixed_mode = settings.fixed_prompt_mode

        only_for_char = _as_bool(
            companion_prefs.get("apply_fixed_prompt_only_for_character"),
            settings.apply_fixed_prompt_only_for_character,
        )
        fixed_prompt = _as_str(companion_prefs.get("text2img_fixed_prompt")) or settings.character_fixed_prompt

        raw_neg_mode = str(companion_prefs.get("negative_mode") or "safe_default").strip().casefold()
        if raw_neg_mode == "replace":
            neg_mode = "replace"
            base_neg = _as_str(companion_prefs.get("negative_prompt"))
        elif raw_neg_mode == "merge":
            neg_mode = "merge"
            base_neg = merge_csv_tags(
                _as_str(companion_prefs.get("text2img_negative_prompt")),
                _as_str(companion_prefs.get("negative_prompt")),
            )
        else:
            # safe_default: preserve NAI's own default negative and merge companion's text2img default if customized
            neg_mode = "merge"
            base_neg = _as_str(companion_prefs.get("text2img_negative_prompt"))
        source = "companion"
    else:
        fixed_mode = settings.fixed_prompt_mode
        only_for_char = settings.apply_fixed_prompt_only_for_character
        fixed_prompt = settings.character_fixed_prompt
        neg_mode = settings.negative_mode
        base_neg = settings.negative_prompt
        source = "standalone"

    return {
        "source": source,
        "fixed_prompt_mode": fixed_mode,
        "apply_fixed_prompt_only_for_character": only_for_char,
        "fixed_prompt": fixed_prompt,
        "negative_mode": neg_mode,
        "base_negative": base_neg,
    }


def build_system_instruction(
    settings: AutoIllustSettings,
    *,
    companion_prefs: Mapping[str, Any] | None = None,
    is_nai5: bool = False,
    multi_char_supported: bool = False,
    companion_tool_present: bool = False,
) -> str:
    """Build a deterministic, cache-safe static protocol block for the main LLM."""
    lines = [
        PROTOCOL_MARKER,
        "【单轮场景自动配图协议（仅在自然聊天适合插图时使用）】",
        "- 在普通聊天中，如果本轮你的回复本身**极具画面感**（例如具体的日常动作、美食/饮品、窗外光影风景、穿搭细节或有氛围的互动瞬间），"
        "且**本轮你没有调用任何生图/改图工具**，可以在回复文本的**最末尾**另起一行附带一个隐藏标签：",
        '  <auto_illust subject_mode="character" aspect_ratio="2:3">英文逗号分隔的画面标签</auto_illust>',
        "- 注意克制：普通闲聊、问答、干聊、严肃讨论或连续几轮对话不要附带；不确定是否需要时宁可不写。",
        "- **严禁在可见正文里提及该标签或提前承诺“我发张图给你看/拍给你看”**——系统会在发送前自动剥离标签并后台决定是否补发图片，即使跳过或生图失败正文也必须自然完整。",
    ]

    if companion_tool_present:
        lines.append(
            "- 属性（`subject_mode` / `aspect_ratio` / `negative_prompt`，均可选）及正文提示词写法、NAI V5 原生权重语法、角色外貌参考与负面排除策略，完全沿用本轮已挂载的 `companion_v2_image_generate` 工具声明，无需重复。"
        )
        if settings.enable_multi_char and multi_char_supported:
            lines.append(
                "- 多人同框可在 `<auto_illust>` 内使用最多 6 个 `<char x=\"0.3\" y=\"0.5\">单角色标签</char>`（分区与站位规则同工具的 `characters`）。"
            )
    else:
        eff = resolve_effective_prefs(settings, companion_prefs)
        lines.extend(
            [
                "- `subject_mode` 取值：`character`（默认，角色本人出镜）或 `scene_only`（纯风景、静物、美食、无人物画面）。",
                "- `aspect_ratio` 可选：`2:3` / `3:2` / `1:1` / `3:4` / `4:3` / `9:16` / `16:9`，不写则跟随默认尺寸；如需补充本图特有排除项可加 `negative_prompt=\"...\"`。",
            ]
        )

        if is_nai5:
            lines.append(
                "- 后端为 NovelAI Diffusion V5：标签须使用英文逗号分隔；权重请用 NAI 原生语法 `1.3::tag::` / `-2::tag::`（不要使用 `(tag:1.3)` 旧括号语法），不要额外写画质堆砌串或画风词。"
            )
        else:
            lines.append(
                "- 标签须使用英文逗号分隔的 NovelAI/Danbooru 标签（描绘构图、姿势、穿搭、环境与光影），不要输出中文长句或多余画质堆砌词。"
            )

        if eff["fixed_prompt_mode"] == "guide" and eff["fixed_prompt"]:
            lines.append(
                f"- 角色固定外貌参考（当前为工具引导模式：仅当角色正面/半身清晰出镜时按镜头酌情选用，背影/局部特写/纯景勿硬套）：{eff['fixed_prompt']}"
            )

        if settings.enable_multi_char and multi_char_supported:
            lines.append(
                "- 多人同框时可在 `<auto_illust>` 内使用最多 6 个 `<char x=\"0.3\" y=\"0.5\">单角色外貌动作标签</char>` 分槽描述各角色与横纵站位（0.0~1.0），`<auto_illust>` 其余部分只写人数、构图、环境和光影。"
            )

    if settings.custom_scene_guidance:
        lines.append(f"- 额外偏好：{settings.custom_scene_guidance}")

    return "\n".join(lines)


def compose_nai_request(
    illust: IllustRequest,
    settings: AutoIllustSettings,
    *,
    companion_prefs: Mapping[str, Any] | None = None,
    multi_char_supported: bool = False,
    session_key: str = "",
) -> dict[str, Any]:
    """Build a request dict compatible with NAIImageCompanionExtensionAPI.generate_for_companion."""
    eff = resolve_effective_prefs(settings, companion_prefs)

    use_multi_char = bool(
        settings.enable_multi_char
        and multi_char_supported
        and illust.characters
    )

    should_prepend_fixed = bool(
        eff["fixed_prompt"]
        and eff["fixed_prompt_mode"] != "guide"
        and not use_multi_char
        and (not eff["apply_fixed_prompt_only_for_character"] or illust.mode != "scene_only")
    )

    if should_prepend_fixed:
        final_prompt = merge_csv_tags(eff["fixed_prompt"], illust.prompt)
    else:
        final_prompt = illust.prompt

    final_negative = merge_csv_tags(eff["base_negative"], illust.negative)
    ratio = illust.ratio or settings.default_ratio

    req: dict[str, Any] = {
        "prompt_text": final_prompt,
        "prompt_format": "nai",
        "subject_mode": illust.mode,
        "negative": final_negative,
        "negative_mode": eff["negative_mode"],
        "workflow_kind": "text2img",
        "source": "auto_illust",
        "preserve_source_style": False,
    }
    if ratio:
        req["ratio"] = ratio
    if session_key:
        req["session_key"] = session_key
    if use_multi_char:
        req["characters"] = [
            {"prompt": c["prompt"], "x": c["x"], "y": c["y"]}
            for c in illust.characters[:MAX_MULTI_CHARS]
        ]
    # Avoid double character template injection when companion fixed prompt is active or scene_only.
    if eff["source"] == "companion" or bool(settings.character_fixed_prompt) or illust.mode == "scene_only":
        req["character_source"] = "companion"

    return req


@dataclass
class _SessionTrackerState:
    override: bool | None = None
    turn_index: int = 0
    last_illust_turn: int | None = None
    last_illust_ts: float | None = None
    daily_date: str = ""
    daily_count: int = 0


class AutoIllustTracker:
    """In-memory per-session gate, cooldown, daily quota, and runtime stats tracker."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        today_fn: Callable[[], str] | None = None,
        rng: Callable[[], float] | None = None,
    ) -> None:
        self._clock = clock
        self._today_fn = today_fn or (lambda: date.today().isoformat())
        self._rng = rng or random.random
        self._sessions: dict[str, _SessionTrackerState] = {}
        self.stats: Counter[str] = Counter()

    def _now(self) -> float:
        if self._clock is not None:
            return float(self._clock())
        import time

        return time.monotonic()

    def _state(self, umo: str) -> _SessionTrackerState:
        state = self._sessions.get(umo)
        if state is None:
            state = _SessionTrackerState()
            self._sessions[umo] = state
        today = self._today_fn()
        if state.daily_date != today:
            state.daily_date = today
            state.daily_count = 0
        return state

    def record_turn(self, umo: str) -> int:
        state = self._state(umo)
        state.turn_index += 1
        return state.turn_index

    def set_session_override(self, umo: str, enabled: bool | None) -> None:
        self._state(umo).override = enabled

    def reset_cooldown(self, umo: str) -> None:
        state = self._state(umo)
        state.last_illust_turn = None
        state.last_illust_ts = None

    def is_enabled_for_session(
        self,
        settings: AutoIllustSettings,
        umo: str,
        *,
        is_group: bool,
    ) -> tuple[bool, str]:
        if not settings.enabled:
            return False, "global_disabled"
        state = self._state(umo)
        if state.override is False:
            return False, "session_disabled"
        if state.override is True:
            return True, "session_enabled"
        if is_group and not settings.group_enabled:
            return False, "group_disabled"
        if not is_group and not settings.private_enabled:
            return False, "private_disabled"
        return True, "allowed"

    def evaluate_gate(
        self,
        settings: AutoIllustSettings,
        umo: str,
        *,
        is_group: bool,
    ) -> tuple[bool, str]:
        allowed, reason = self.is_enabled_for_session(settings, umo, is_group=is_group)
        if not allowed:
            return False, reason

        state = self._state(umo)
        if settings.daily_limit > 0 and state.daily_count >= settings.daily_limit:
            return False, "daily_limit_reached"

        if settings.cooldown_turns > 0 and state.last_illust_turn is not None:
            if (state.turn_index - state.last_illust_turn) < settings.cooldown_turns:
                return False, "cooldown_turns"

        if settings.cooldown_seconds > 0 and state.last_illust_ts is not None:
            if (self._now() - state.last_illust_ts) < settings.cooldown_seconds:
                return False, "cooldown_seconds"

        if settings.probability < 1.0:
            if settings.probability <= 0.0 or self._rng() >= settings.probability:
                return False, "probability_skip"

        return True, "ok"

    def reserve(self, umo: str) -> dict[str, Any]:
        """Reserve one daily slot & cooldown snapshot prior to calling NAI."""
        state = self._state(umo)
        snapshot = {
            "prev_turn": state.last_illust_turn,
            "prev_ts": state.last_illust_ts,
            "daily_date": state.daily_date,
        }
        state.last_illust_turn = state.turn_index
        state.last_illust_ts = self._now()
        state.daily_count += 1
        return snapshot

    def release(self, umo: str, snapshot: Mapping[str, Any] | None) -> None:
        """Roll back a reservation when NAI generation fails or produces no image."""
        if not isinstance(snapshot, Mapping):
            return
        state = self._state(umo)
        if state.daily_date == snapshot.get("daily_date") and state.daily_count > 0:
            state.daily_count -= 1
        state.last_illust_turn = snapshot.get("prev_turn")
        state.last_illust_ts = snapshot.get("prev_ts")

    def status_snapshot(self, settings: AutoIllustSettings, umo: str, *, is_group: bool) -> dict[str, Any]:
        state = self._state(umo)
        enabled, scope_reason = self.is_enabled_for_session(settings, umo, is_group=is_group)
        remaining_turns = 0
        if settings.cooldown_turns > 0 and state.last_illust_turn is not None:
            remaining_turns = max(0, settings.cooldown_turns - (state.turn_index - state.last_illust_turn))
        remaining_seconds = 0
        if settings.cooldown_seconds > 0 and state.last_illust_ts is not None:
            remaining_seconds = max(0, int(math.ceil(settings.cooldown_seconds - (self._now() - state.last_illust_ts))))
        return {
            "enabled": enabled,
            "scope_reason": scope_reason,
            "override": state.override,
            "turn_index": state.turn_index,
            "daily_count": state.daily_count,
            "daily_limit": settings.daily_limit,
            "remaining_cooldown_turns": remaining_turns,
            "remaining_cooldown_seconds": remaining_seconds,
            "stats": dict(self.stats),
        }


def _extract_msg_text(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _append_marker_to_msg(msg: dict[str, Any], marker: str) -> bool:
    content = msg.get("content")
    if isinstance(content, str):
        if marker in content:
            return False
        stripped = content.rstrip()
        msg["content"] = f"{stripped}\n{marker}" if stripped else marker
        return True
    if isinstance(content, list):
        if marker in _extract_msg_text(msg):
            return False
        for item in reversed(content):
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                stripped = item["text"].rstrip()
                item["text"] = f"{stripped}\n{marker}" if stripped else marker
                return True
        content.append({"type": "text", "text": marker})
        return True
    return False


def append_sent_marker_to_history(
    history: list[dict[str, Any]],
    *,
    reply_text: str = "",
    marker: str = HISTORY_SENT_MARKER,
    max_scan: int = 8,
) -> bool:
    """Append ``[已生成配图并发送]`` to the matching recent assistant history entry."""
    if not isinstance(history, list) or not history:
        return False

    needle = reply_text.strip()
    start = max(0, len(history) - max(1, max_scan))
    latest_assistant: dict[str, Any] | None = None

    for idx in range(len(history) - 1, start - 1, -1):
        msg = history[idx]
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        if latest_assistant is None:
            latest_assistant = msg
        if needle:
            msg_text = _extract_msg_text(msg).strip()
            if msg_text and (needle in msg_text or msg_text in needle):
                return _append_marker_to_msg(msg, marker)

    if latest_assistant is None:
        return False
    if needle and marker in _extract_msg_text(latest_assistant):
        return False
    return _append_marker_to_msg(latest_assistant, marker)
