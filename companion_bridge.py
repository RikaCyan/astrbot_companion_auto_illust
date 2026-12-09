"""Bridges to astrbot_plugin_nai_image and astrbot_plugin_private_companion."""

from __future__ import annotations

from typing import Any

_COMPANION_REPLY_CONTEXT_EXTRA = "_companion_v2_core_reply_context"

_IMAGE_TOOL_NAMES = frozenset(
    {
        "companion_v2_image_generate",
        "companion_v2_image_edit",
        "companion_v2_image_mask_edit",
        "image.generate",
        "image.edit",
        "image.mask_edit",
        "nai_generate_image",
        "generate_image",
        "edit_image",
    }
)


def is_image_tool_name(name: Any) -> bool:
    """Return True when a tool call name corresponds to an image generation/editing tool."""
    if not isinstance(name, str):
        return False
    cleaned = name.strip().casefold()
    if not cleaned:
        return False
    if cleaned in _IMAGE_TOOL_NAMES:
        return True
    return any(
        token in cleaned
        for token in ("image_generate", "image_edit", "image_mask_edit", "nai_generate")
    )


def request_has_companion_image_tool(req: Any) -> bool:
    """Return True when companion_v2_image_generate is mounted on req.func_tool."""
    func_tool = getattr(req, "func_tool", None)
    tools = getattr(func_tool, "tools", None) or ()
    for tool in tools:
        if getattr(tool, "name", "") and str(getattr(tool, "name", "")).strip() == "companion_v2_image_generate":
            return True
    return False


def _find_registered_star(context: Any, name: str) -> Any:
    """Locate an activated Star metadata entry by plugin name."""
    if context is None:
        return None
    star_meta = None
    getter = getattr(context, "get_registered_star", None)
    if callable(getter):
        try:
            star_meta = getter(name)
        except Exception:
            star_meta = None
    if star_meta is None:
        all_getter = getattr(context, "get_all_stars", None)
        if callable(all_getter):
            try:
                for item in all_getter() or ():
                    if getattr(item, "name", None) == name:
                        star_meta = item
                        break
            except Exception:
                star_meta = None
    if star_meta is None or getattr(star_meta, "activated", True) is False:
        return None
    return star_meta


def resolve_nai_extension_api(context: Any) -> tuple[Any, dict[str, Any]]:
    """Locate NAIImageCompanionExtensionAPI and its current status snapshot."""
    star_meta = _find_registered_star(context, "astrbot_plugin_nai_image")
    star_cls = getattr(star_meta, "star_cls", None) if star_meta is not None else None
    ext_api = getattr(star_cls, "extension_api", None) if star_cls is not None else None
    if ext_api is None or not callable(getattr(ext_api, "generate_for_companion", None)):
        return None, {}

    status: dict[str, Any] = {}
    status_fn = getattr(ext_api, "status", None)
    if callable(status_fn):
        try:
            raw = status_fn()
            if isinstance(raw, dict):
                status = raw
        except Exception:
            status = {}
    if status.get("enabled") is False or status.get("credential_configured") is False:
        return None, status
    return ext_api, status


def nai_supports_multi_char(status: dict[str, Any] | None) -> bool:
    """Dual-key compatibility for NAI multi-character capability flags."""
    if not isinstance(status, dict):
        return False
    return bool(
        status.get("supports_multi_char") is True
        or status.get("characters_supported") is True
    )


def is_companion_plugin_ready(context: Any) -> bool:
    """Return True when astrbot_plugin_private_companion is active with initialized runtime."""
    comp_star = _find_registered_star(context, "astrbot_plugin_private_companion")
    if comp_star is None:
        return False
    star_cls = getattr(comp_star, "star_cls", None)
    staging = getattr(star_cls, "staging", None)
    return getattr(staging, "runtime", None) is not None


def read_companion_image_prefs(context: Any, event: Any) -> dict[str, Any] | None:
    """Read-only lookup of private_companion's effective image output settings for this turn."""
    if context is None or event is None:
        return None
    try:
        state = event.get_extra(_COMPANION_REPLY_CONTEXT_EXTRA)
    except Exception:
        return None
    if not isinstance(state, dict):
        return None

    prepared = state.get("prepared")
    task_context = prepared.get("context") if isinstance(prepared, dict) else None
    if task_context is None:
        return None

    comp_star = _find_registered_star(context, "astrbot_plugin_private_companion")
    if comp_star is None:
        return None

    star_cls = getattr(comp_star, "star_cls", None)
    staging = getattr(star_cls, "staging", None)
    runtime = getattr(staging, "runtime", None)
    if runtime is None:
        return None

    try:
        from companion_v2.conversation.media.output_settings import effective_settings  # type: ignore[import-not-found]

        prefs = effective_settings(runtime, task_context)
        return dict(prefs) if isinstance(prefs, dict) else None
    except Exception:
        return None


def companion_turn_already_sent_image(event: Any) -> bool:
    """Best-effort check whether private_companion already dispatched an image tool this turn."""
    if event is None:
        return False
    try:
        state = event.get_extra(_COMPANION_REPLY_CONTEXT_EXTRA)
    except Exception:
        return False
    if not isinstance(state, dict):
        return False
    for key in ("_image_auto_sent_artifacts", "_delivered_image_artifacts"):
        if state.get(key):
            return True
    return False
