"""Unit tests for astrbot_companion_auto_illust core logic and hooks."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PLUGIN_DIR = Path(__file__).resolve().parent.parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

ASTRBOT_APP_DIR = Path("/usr/lib/astrbot-desktop/backend/app")
if ASTRBOT_APP_DIR.is_dir() and str(ASTRBOT_APP_DIR) not in sys.path:
    sys.path.append(str(ASTRBOT_APP_DIR))

from auto_illust_core import (  # noqa: E402
    HISTORY_SENT_MARKER,
    PROTOCOL_MARKER,
    AutoIllustSettings,
    AutoIllustTracker,
    IllustRequest,
    append_sent_marker_to_history,
    build_system_instruction,
    compose_nai_request,
    extract_and_strip_illust,
    resolve_companion_image_policy,
)
from companion_bridge import (  # noqa: E402
    is_companion_plugin_ready,
    is_image_tool_name,
    nai_supports_multi_char,
    request_has_companion_image_tool,
    resolve_nai_extension_api,
)

_MAIN_SPEC = importlib.util.spec_from_file_location("auto_illust_plugin_main", PLUGIN_DIR / "main.py")
assert _MAIN_SPEC is not None and _MAIN_SPEC.loader is not None
plugin_main = importlib.util.module_from_spec(_MAIN_SPEC)
_MAIN_SPEC.loader.exec_module(plugin_main)


class TestTagParsing(unittest.TestCase):
    def test_single_character_and_attrs(self) -> None:
        raw = (
            "窗外下起了小雨，我端着热可可坐在飘窗边。\n"
            '<auto_illust subject_mode="character" aspect_ratio="2:3" negative_prompt="umbrella, crowd">'
            "1girl, sitting by window, warm mug, rainy night, soft lighting"
            "</auto_illust>"
        )
        cleaned, req, found = extract_and_strip_illust(raw)
        self.assertTrue(found)
        self.assertEqual(cleaned, "窗外下起了小雨，我端着热可可坐在飘窗边。")
        self.assertIsNotNone(req)
        assert req is not None
        self.assertEqual(req.mode, "character")
        self.assertEqual(req.ratio, "2:3")
        self.assertEqual(req.negative, "umbrella, crowd")
        self.assertEqual(
            req.prompt,
            "1girl, sitting by window, warm mug, rainy night, soft lighting",
        )
        self.assertEqual(req.characters, ())

    def test_legacy_short_aliases_ignored(self) -> None:
        raw = (
            "夕阳把海面染成了橘色。\n"
            '<auto_illust mode="scene_only" ratio="16:9" neg="text, watermark">'
            "sunset ocean, golden light, waves"
            "</auto_illust>"
        )
        cleaned, req, found = extract_and_strip_illust(raw)
        self.assertTrue(found)
        self.assertEqual(cleaned, "夕阳把海面染成了橘色。")
        assert req is not None
        self.assertEqual(req.mode, "character")
        self.assertEqual(req.ratio, "")
        self.assertEqual(req.negative, "")
        self.assertEqual(req.prompt, "sunset ocean, golden light, waves")

    def test_scene_only_and_dangling_tail_cleanup(self) -> None:
        raw = (
            "桌上刚煮好的咖喱饭正冒着热气。\n\n"
            '<auto_illust subject_mode="scene_only" aspect_ratio="16:9">japanese curry rice, steam, wooden table, warm indoor light</auto_illust>\n'
            '<auto_illust subject_mode="character">truncated_part'
        )
        cleaned, req, found = extract_and_strip_illust(raw)
        self.assertTrue(found)
        self.assertEqual(cleaned, "桌上刚煮好的咖喱饭正冒着热气。")
        assert req is not None
        self.assertEqual(req.mode, "scene_only")
        self.assertEqual(req.ratio, "16:9")

    def test_unclosed_tag_only_still_stripped(self) -> None:
        raw = '夜风很舒服呢。\n<auto_illust subject_mode="character">1girl, night breeze'
        cleaned, req, found = extract_and_strip_illust(raw)
        self.assertTrue(found)
        self.assertEqual(cleaned, "夜风很舒服呢。")
        self.assertIsNone(req)

    def test_unclosed_tag_preserves_pc_meta(self) -> None:
        raw = (
            "夜风很舒服呢。\n"
            '<auto_illust subject_mode="character">1girl, night breeze\n'
            '<pc_meta>{"mood":"calm"}</pc_meta>'
        )
        cleaned, req, found = extract_and_strip_illust(raw)
        self.assertTrue(found)
        self.assertIsNone(req)
        self.assertIn('<pc_meta>{"mood":"calm"}</pc_meta>', cleaned)
        self.assertNotIn("<auto_illust", cleaned)

    def test_multi_char_sanitization_and_cap(self) -> None:
        raw = (
            "一起逛夜市啦！\n"
            "<auto_illust aspect_ratio='3:2'>"
            "2people, night market, lantern light, bokeh\n"
            '<char x="true" y="nan">1girl, smiling, holding takoyaki</char>\n'
            '<char x="-0.5" y="1.8">1boy, casual jacket, looking at her</char>\n'
            '<char x="inf" y="0.4">char3</char>\n'
            '<char x="0.2" y="0.5">char4</char>\n'
            '<char x="0.4" y="0.5">char5</char>\n'
            '<char x="0.6" y="0.5">char6</char>\n'
            '<char x="0.8" y="0.5">char7_should_be_dropped</char>\n'
            "</auto_illust>"
        )
        cleaned, req, found = extract_and_strip_illust(raw)
        self.assertTrue(found)
        self.assertEqual(cleaned, "一起逛夜市啦！")
        assert req is not None
        self.assertEqual(req.ratio, "3:2")
        self.assertEqual(req.prompt, "2people, night market, lantern light, bokeh")
        self.assertEqual(len(req.characters), 6)
        self.assertAlmostEqual(req.characters[0]["x"], round(1 / 7, 4))
        self.assertEqual(req.characters[0]["y"], 0.5)
        self.assertEqual(req.characters[1]["x"], 0.0)
        self.assertEqual(req.characters[1]["y"], 1.0)
        self.assertAlmostEqual(req.characters[2]["x"], round(3 / 7, 4))
        self.assertEqual(req.characters[2]["y"], 0.4)


class TestPromptAndRequestComposition(unittest.TestCase):
    def test_slim_instruction_determinism_and_variants(self) -> None:
        settings = AutoIllustSettings.from_config(
            {
                "enable_multi_char": True,
                "custom_scene_guidance": "偏爱柔和日常光线",
            }
        )
        a = build_system_instruction(settings, multi_char_supported=True)
        b = build_system_instruction(settings, multi_char_supported=True)
        self.assertEqual(a, b)
        self.assertIn(PROTOCOL_MARKER, a)
        self.assertIn("[触发判断与正文纪律]", a)
        self.assertIn("[标签语法]", a)
        self.assertIn("具体、鲜明、可直接定格入画的视觉瞬间", a)
        self.assertIn("严禁在正文中提及该标签", a)
        self.assertIn("companion_v2_image_generate", a)
        self.assertIn("edit_preserve", a)
        self.assertIn("subject_mode", a)
        self.assertIn("aspect_ratio", a)
        self.assertIn("negative_prompt", a)
        self.assertIn("<char x=", a)
        self.assertIn("偏爱柔和日常光线", a)
        self.assertNotIn("NovelAI Diffusion V5", a)
        self.assertNotIn("1.3::tag::", a)
        self.assertNotIn("角色外貌参考：", a)

        no_multi = build_system_instruction(settings, multi_char_supported=False)
        self.assertNotIn("<char x=", no_multi)

        disabled_multi = AutoIllustSettings.from_config({"enable_multi_char": False})
        self.assertNotIn("<char x=", build_system_instruction(disabled_multi, multi_char_supported=True))

    def test_resolve_companion_image_policy_and_negative_modes(self) -> None:
        safe_pol = resolve_companion_image_policy(
            {
                "fixed_prompt_mode": "prepend",
                "apply_fixed_prompt_only_for_character": True,
                "text2img_fixed_prompt": "twintails, hazel eyes",
                "selfie_fixed_prompt": "",
                "negative_mode": "safe_default",
                "text2img_negative_prompt": "lowres, text, watermark",
                "negative_prompt": "ignored_when_safe_default",
            },
            is_selfie=True,
        )
        self.assertEqual(safe_pol["fixed_prompt_mode"], "prepend")
        self.assertEqual(safe_pol["fixed_prompt"], "twintails, hazel eyes")
        self.assertEqual(safe_pol["negative_mode"], "merge")
        self.assertEqual(safe_pol["base_negative"], "")

        merge_pol = resolve_companion_image_policy(
            {
                "fixed_prompt_mode": "guide",
                "negative_mode": "merge",
                "negative_prompt": "extra fingers",
                "text2img_negative_prompt": "lowres",
            }
        )
        self.assertEqual(merge_pol["fixed_prompt_mode"], "guide")
        self.assertEqual(merge_pol["negative_mode"], "merge")
        self.assertEqual(merge_pol["base_negative"], "extra fingers")

        replace_pol = resolve_companion_image_policy(
            {
                "negative_mode": "replace",
                "negative_prompt": "custom_only_neg",
            }
        )
        self.assertEqual(replace_pol["negative_mode"], "replace")
        self.assertEqual(replace_pol["base_negative"], "custom_only_neg")

    def test_compose_prepend_vs_scene_only_and_guide(self) -> None:
        settings = AutoIllustSettings.from_config({"default_ratio": "2:3"})
        prepend_prefs = {
            "fixed_prompt_mode": "prepend",
            "apply_fixed_prompt_only_for_character": True,
            "text2img_fixed_prompt": "twintails, black hair ribbon",
            "selfie_fixed_prompt": "selfie_face, close-up",
            "negative_mode": "safe_default",
            "text2img_negative_prompt": "lowres, text, watermark",
            "negative_prompt": "ignored_in_safe_default",
        }
        char_req = compose_nai_request(
            IllustRequest(prompt="drinking tea, cozy room", mode="character", negative="extra fingers"),
            settings,
            companion_prefs=prepend_prefs,
            session_key="s1",
        )
        self.assertEqual(
            char_req["prompt_text"],
            "twintails, black hair ribbon, drinking tea, cozy room",
        )
        self.assertEqual(char_req["negative_mode"], "merge")
        self.assertEqual(char_req["negative"], "extra fingers")
        self.assertEqual(char_req["ratio"], "2:3")
        self.assertEqual(char_req["character_source"], "companion")
        self.assertNotIn("prompt_format", char_req)
        self.assertTrue(char_req["allow_fallback_references"])

        scene_req = compose_nai_request(
            IllustRequest(prompt="hot tea on wooden desk", mode="scene_only", ratio="16:9"),
            settings,
            companion_prefs=prepend_prefs,
        )
        self.assertEqual(scene_req["prompt_text"], "hot tea on wooden desk")
        self.assertEqual(scene_req["ratio"], "16:9")
        self.assertFalse(scene_req["allow_fallback_references"])
        self.assertEqual(scene_req["character_source"], "companion")

        scene_prepend_all = compose_nai_request(
            IllustRequest(prompt="hot tea on wooden desk", mode="scene_only"),
            settings,
            companion_prefs={**prepend_prefs, "apply_fixed_prompt_only_for_character": False},
        )
        self.assertEqual(
            scene_prepend_all["prompt_text"],
            "twintails, black hair ribbon, hot tea on wooden desk",
        )

        guide_prefs = {
            "fixed_prompt_mode": "guide",
            "apply_fixed_prompt_only_for_character": True,
            "text2img_fixed_prompt": "companion_fixed_tag",
            "selfie_fixed_prompt": "selfie_fixed_tag",
            "negative_mode": "replace",
            "negative_prompt": "custom_only_neg",
        }
        guided_req = compose_nai_request(
            IllustRequest(prompt="back view, night street", mode="character", negative="blurry"),
            settings,
            companion_prefs=guide_prefs,
        )
        self.assertEqual(guided_req["prompt_text"], "back view, night street")
        self.assertEqual(guided_req["negative_mode"], "replace")
        self.assertEqual(guided_req["negative"], "custom_only_neg, blurry")

        guided_selfie_req = compose_nai_request(
            IllustRequest(prompt="1girl, selfie, smiling", mode="character"),
            settings,
            companion_prefs=guide_prefs,
        )
        self.assertEqual(guided_selfie_req["prompt_text"], "1girl, selfie, smiling")

    def test_compose_multi_char_skips_fixed_prepend(self) -> None:
        settings = AutoIllustSettings.from_config({})
        illust = IllustRequest(
            prompt="2people, cafe",
            characters=({"prompt": "1girl, coffee", "x": 0.3, "y": 0.5},),
        )
        req = compose_nai_request(
            illust,
            settings,
            companion_prefs={
                "fixed_prompt_mode": "prepend",
                "text2img_fixed_prompt": "twintails",
            },
            multi_char_supported=True,
        )
        self.assertEqual(req["prompt_text"], "2people, cafe")
        self.assertEqual(len(req["characters"]), 1)
        self.assertFalse(req["allow_fallback_references"])
        self.assertEqual(req["character_source"], "companion")

    def test_compose_selfie_prefs_and_merge_negative(self) -> None:
        settings = AutoIllustSettings.from_config({})
        prefs = {
            "fixed_prompt_mode": "prepend",
            "apply_fixed_prompt_only_for_character": True,
            "text2img_fixed_prompt": "t2i_hair",
            "selfie_fixed_prompt": "selfie_face, close-up",
            "negative_mode": "merge",
            "text2img_negative_prompt": "t2i_neg",
            "selfie_negative_prompt": "selfie_neg",
            "negative_prompt": "global_neg",
        }
        selfie_req = compose_nai_request(
            IllustRequest(prompt="1girl, selfie, smiling", mode="character", negative="bad hands"),
            settings,
            companion_prefs=prefs,
        )
        self.assertEqual(selfie_req["prompt_text"], "selfie_face, close-up, 1girl, selfie, smiling")
        self.assertEqual(selfie_req["negative_mode"], "merge")
        self.assertEqual(selfie_req["negative"], "global_neg, bad hands")
        self.assertTrue(selfie_req["allow_fallback_references"])
        self.assertEqual(selfie_req["character_source"], "companion")


class TestTrackerAndBridge(unittest.TestCase):
    def test_cooldown_quota_override_and_release(self) -> None:
        now = [100.0]
        today = ["2026-12-08"]
        rng_val = [0.2]
        tracker = AutoIllustTracker(
            clock=lambda: now[0],
            today_fn=lambda: today[0],
            rng=lambda: rng_val[0],
        )
        settings = AutoIllustSettings.from_config(
            {
                "enabled": True,
                "private_enabled": True,
                "group_enabled": False,
                "cooldown_turns": 2,
                "cooldown_seconds": 60,
                "daily_limit": 2,
                "probability": 0.5,
            }
        )
        umo = "private:u1"
        self.assertFalse(tracker.is_enabled_for_session(settings, "group:g1", is_group=True)[0])
        tracker.set_session_override("group:g1", True)
        self.assertTrue(tracker.is_enabled_for_session(settings, "group:g1", is_group=True)[0])

        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertTrue(ok, reason)
        snap = tracker.reserve(umo)

        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "cooldown_turns")

        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "cooldown_turns")

        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "cooldown_seconds")

        tracker.release(umo, snap)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertTrue(ok, reason)

        rng_val[0] = 0.8
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "probability_skip")

        rng_val[0] = 0.1
        tracker.reserve(umo)
        now[0] += 100
        for _ in range(3):
            tracker.record_turn(umo)
        tracker.reserve(umo)
        now[0] += 100
        for _ in range(3):
            tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "daily_limit_reached")
        today[0] = "2026-12-09"
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertTrue(ok, reason)

    def test_cooldown_turns_one_blocks_next_turn_and_allows_following(self) -> None:
        tracker = AutoIllustTracker()
        settings = AutoIllustSettings.from_config({"cooldown_turns": 1, "cooldown_seconds": 0})
        umo = "private:u2"
        tracker.record_turn(umo)
        self.assertTrue(tracker.evaluate_gate(settings, umo, is_group=False)[0])
        tracker.reserve(umo)
        snap = tracker.status_snapshot(settings, umo, is_group=False)
        self.assertEqual(snap["remaining_cooldown_turns"], 1)

        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "cooldown_turns")

        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertTrue(ok, reason)

    def test_bridge_helpers(self) -> None:
        self.assertTrue(nai_supports_multi_char({"supports_multi_char": True}))
        self.assertTrue(nai_supports_multi_char({"characters_supported": True}))
        self.assertFalse(nai_supports_multi_char({"supports_multi_char": False}))
        self.assertTrue(is_image_tool_name("companion_v2_image_generate"))
        self.assertTrue(is_image_tool_name("NAI_Generate_Image"))
        self.assertFalse(is_image_tool_name("memory_recall"))
        req_with = SimpleNamespace(
            func_tool=SimpleNamespace(
                tools=[SimpleNamespace(name="companion_v2_image_generate")]
            )
        )
        req_without = SimpleNamespace(
            func_tool=SimpleNamespace(tools=[SimpleNamespace(name="memory_recall")])
        )
        self.assertTrue(request_has_companion_image_tool(req_with))
        self.assertFalse(request_has_companion_image_tool(req_without))
        self.assertFalse(request_has_companion_image_tool(SimpleNamespace()))

    def test_is_companion_plugin_ready(self) -> None:
        ready_meta = SimpleNamespace(
            activated=True,
            star_cls=SimpleNamespace(staging=SimpleNamespace(runtime=object())),
        )
        ctx_ready = SimpleNamespace(
            get_registered_star=lambda name: ready_meta if name == "astrbot_plugin_private_companion" else None
        )
        self.assertTrue(is_companion_plugin_ready(ctx_ready))

        inactive_meta = SimpleNamespace(
            activated=False,
            star_cls=SimpleNamespace(staging=SimpleNamespace(runtime=object())),
        )
        ctx_inactive = SimpleNamespace(get_registered_star=lambda name: inactive_meta)
        self.assertFalse(is_companion_plugin_ready(ctx_inactive))

        no_runtime_meta = SimpleNamespace(
            activated=True,
            star_cls=SimpleNamespace(staging=SimpleNamespace(runtime=None)),
        )
        ctx_no_rt = SimpleNamespace(get_registered_star=lambda name: no_runtime_meta)
        self.assertFalse(is_companion_plugin_ready(ctx_no_rt))

    def test_resolve_nai_extension_api_checks_enabled_and_credential(self) -> None:
        def make_ctx(status_payload: dict) -> SimpleNamespace:
            ext_api = SimpleNamespace(
                generate_for_companion=lambda *a, **kw: None,
                status=lambda: status_payload,
            )
            star_meta = SimpleNamespace(activated=True, star_cls=SimpleNamespace(extension_api=ext_api))
            return SimpleNamespace(get_registered_star=lambda name: star_meta if name == "astrbot_plugin_nai_image" else None)

        api, st = resolve_nai_extension_api(make_ctx({"enabled": False, "credential_configured": True}))
        self.assertIsNone(api)
        self.assertEqual(st.get("enabled"), False)

        api, st = resolve_nai_extension_api(make_ctx({"enabled": True, "credential_configured": False}))
        self.assertIsNone(api)
        self.assertEqual(st.get("credential_configured"), False)

        api, st = resolve_nai_extension_api(make_ctx({"enabled": True, "credential_configured": True, "default_model": "nai-diffusion-5-full"}))
        self.assertIsNotNone(api)
        self.assertEqual(st.get("default_model"), "nai-diffusion-5-full")

    def test_on_llm_request_requires_companion_tool_and_prefs(self) -> None:
        class FakeEvent:
            def __init__(self, umo: str = "private:u1") -> None:
                self.unified_msg_origin = umo
                self._extras: dict = {}

            def get_group_id(self) -> str:
                return ""

            def get_extra(self, key: str, default=None):
                return self._extras.get(key, default)

            def set_extra(self, key: str, val) -> None:
                self._extras[key] = val

        plugin = plugin_main.AutoIllustPlugin(context=SimpleNamespace(), config={"enabled": True})
        nai_api = SimpleNamespace()
        nai_status = {"default_model": "nai-diffusion-5-full", "supports_multi_char": True}
        req_with_tool = SimpleNamespace(
            system_prompt="base",
            func_tool=SimpleNamespace(tools=[SimpleNamespace(name="companion_v2_image_generate")]),
        )
        req_no_tool = SimpleNamespace(
            system_prompt="base",
            func_tool=SimpleNamespace(tools=[SimpleNamespace(name="memory_recall")]),
        )

        with (
            patch.object(plugin_main, "resolve_nai_extension_api", return_value=(nai_api, nai_status)),
            patch.object(plugin_main, "read_companion_image_prefs", return_value={"fixed_prompt_mode": "guide"}),
        ):
            ev_no_tool = FakeEvent()
            asyncio.run(plugin.on_llm_request(ev_no_tool, req_no_tool))  # type: ignore[arg-type]
            self.assertEqual(req_no_tool.system_prompt, "base")

            ev_ok = FakeEvent()
            asyncio.run(plugin.on_llm_request(ev_ok, req_with_tool))  # type: ignore[arg-type]
            self.assertIn(PROTOCOL_MARKER, req_with_tool.system_prompt)
            self.assertEqual(ev_ok.get_extra(plugin_main._EXTRA_COMPANION_PREFS), {"fixed_prompt_mode": "guide"})

        req_no_prefs = SimpleNamespace(
            system_prompt="base",
            func_tool=SimpleNamespace(tools=[SimpleNamespace(name="companion_v2_image_generate")]),
        )
        with (
            patch.object(plugin_main, "resolve_nai_extension_api", return_value=(nai_api, nai_status)),
            patch.object(plugin_main, "read_companion_image_prefs", return_value=None),
        ):
            asyncio.run(plugin.on_llm_request(FakeEvent(), req_no_prefs))  # type: ignore[arg-type]
            self.assertEqual(req_no_prefs.system_prompt, "base")

    def test_append_sent_marker_to_history(self) -> None:
        history = [
            {"role": "user", "content": "窗外风景好美"},
            {"role": "assistant", "content": '晚霞把整个阳台都染红了呢。\n<pc_meta>{"mood":"warm"}</pc_meta>'},
            {"role": "user", "content": "你在干嘛"},
            {"role": "assistant", "content": "我在发呆呀。"},
        ]
        changed = append_sent_marker_to_history(
            history, reply_text="晚霞把整个阳台都染红了呢。"
        )
        self.assertTrue(changed)
        self.assertIn(HISTORY_SENT_MARKER, history[1]["content"])
        self.assertNotIn(HISTORY_SENT_MARKER, history[3]["content"])
        self.assertFalse(
            append_sent_marker_to_history(
                history, reply_text="晚霞把整个阳台都染红了呢。"
            )
        )
        self.assertFalse(
            append_sent_marker_to_history(
                history, reply_text="完全不存在的另一段回复内容"
            )
        )
        self.assertNotIn(HISTORY_SENT_MARKER, history[3]["content"])

        mm_history = [
            {"role": "user", "content": "看看咖啡"},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "刚拉好花的拿铁~"}],
            },
        ]
        self.assertTrue(append_sent_marker_to_history(mm_history, reply_text="刚拉好花的拿铁~"))
        self.assertEqual(
            mm_history[1]["content"][0]["text"],
            f"刚拉好花的拿铁~\n{HISTORY_SENT_MARKER}",
        )
        self.assertFalse(append_sent_marker_to_history([], reply_text="x"))
        self.assertFalse(
            append_sent_marker_to_history([{"role": "user", "content": "hi"}], reply_text="")
        )


if __name__ == "__main__":
    unittest.main()
