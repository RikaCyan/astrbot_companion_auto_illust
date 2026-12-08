"""Unit tests for astrbot_plugin_auto_illust core logic."""

from __future__ import annotations

import sys
from types import SimpleNamespace
import unittest
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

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
    is_nai5_model,
)
from companion_bridge import (  # noqa: E402
    is_image_tool_name,
    nai_supports_multi_char,
    request_has_companion_image_tool,
)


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
        # Only canonical subject_mode / aspect_ratio / negative_prompt are accepted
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
        # bool/NaN/Inf fall back to default_x / 0.5, out-of-range clamped to [0, 1]
        self.assertAlmostEqual(req.characters[0]["x"], round(1 / 7, 4))
        self.assertEqual(req.characters[0]["y"], 0.5)
        self.assertEqual(req.characters[1]["x"], 0.0)
        self.assertEqual(req.characters[1]["y"], 1.0)
        self.assertAlmostEqual(req.characters[2]["x"], round(3 / 7, 4))
        self.assertEqual(req.characters[2]["y"], 0.4)


class TestPromptAndRequestComposition(unittest.TestCase):
    def test_static_instruction_determinism_and_variants(self) -> None:
        settings = AutoIllustSettings.from_config(
            {
                "fixed_prompt_mode": "guide",
                "character_fixed_prompt": "twintails, hazel eyes",
                "custom_scene_guidance": "偏爱柔和日常光线",
            }
        )
        a = build_system_instruction(
            settings, is_nai5=True, multi_char_supported=True
        )
        b = build_system_instruction(
            settings, is_nai5=True, multi_char_supported=True
        )
        self.assertEqual(a, b)
        self.assertIn(PROTOCOL_MARKER, a)
        self.assertIn("NovelAI Diffusion V5", a)
        self.assertIn("1.3::tag::", a)
        self.assertIn("twintails, hazel eyes", a)
        self.assertIn("<char x=", a)
        self.assertIn("偏爱柔和日常光线", a)

    def test_slim_instruction_deduplicates_when_companion_tool_present(self) -> None:
        settings = AutoIllustSettings.from_config(
            {
                "fixed_prompt_mode": "guide",
                "character_fixed_prompt": "twintails, hazel eyes",
                "custom_scene_guidance": "偏爱柔和日常光线",
            }
        )
        full = build_system_instruction(
            settings,
            is_nai5=True,
            multi_char_supported=True,
            companion_tool_present=False,
        )
        slim_a = build_system_instruction(
            settings,
            is_nai5=True,
            multi_char_supported=True,
            companion_tool_present=True,
        )
        slim_b = build_system_instruction(
            settings,
            is_nai5=True,
            multi_char_supported=True,
            companion_tool_present=True,
        )
        self.assertEqual(slim_a, slim_b)
        self.assertIn(PROTOCOL_MARKER, slim_a)
        # Shared complete judgment & restraint rules are preserved in slim mode
        self.assertIn("极具画面感", slim_a)
        self.assertIn("注意克制", slim_a)
        self.assertIn("严禁在可见正文里提及该标签", slim_a)
        # Syntax rules defer to companion_v2_image_generate instead of duplicating
        self.assertIn("companion_v2_image_generate", slim_a)
        self.assertIn("subject_mode", slim_a)
        self.assertIn("aspect_ratio", slim_a)
        self.assertIn("negative_prompt", slim_a)
        self.assertIn("<char x=", slim_a)
        self.assertIn("偏爱柔和日常光线", slim_a)
        self.assertNotIn("1.3::tag::", slim_a)
        self.assertNotIn("twintails, hazel eyes", slim_a)
        self.assertLess(len(slim_a), len(full))

    def test_is_nai5_model(self) -> None:
        self.assertTrue(is_nai5_model("nai-diffusion-5-full"))
        self.assertTrue(is_nai5_model("nai-diffusion-5-curated"))
        self.assertFalse(is_nai5_model("nai-diffusion-4-5-full"))

    def test_compose_prepend_vs_scene_only_and_guide(self) -> None:
        settings = AutoIllustSettings.from_config(
            {
                "character_fixed_prompt": "twintails, black hair ribbon",
                "negative_prompt": "extra fingers",
                "negative_mode": "merge",
                "apply_fixed_prompt_only_for_character": True,
                "default_ratio": "2:3",
            }
        )
        char_req = compose_nai_request(
            IllustRequest(prompt="drinking tea, cozy room", mode="character", negative="lowres"),
            settings,
            session_key="s1",
        )
        self.assertTrue(char_req["prompt_text"].startswith("twintails, black hair ribbon, drinking tea"))
        self.assertEqual(char_req["negative_mode"], "merge")
        self.assertEqual(char_req["negative"], "extra fingers, lowres")
        self.assertEqual(char_req["ratio"], "2:3")
        self.assertEqual(char_req["character_source"], "companion")

        scene_req = compose_nai_request(
            IllustRequest(prompt="hot tea on wooden desk", mode="scene_only", ratio="16:9"),
            settings,
        )
        self.assertEqual(scene_req["prompt_text"], "hot tea on wooden desk")
        self.assertEqual(scene_req["ratio"], "16:9")

        guide_prefs = {
            "fixed_prompt_mode": "guide",
            "apply_fixed_prompt_only_for_character": True,
            "text2img_fixed_prompt": "companion_fixed_tag",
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

    def test_compose_multi_char_skips_fixed_prepend(self) -> None:
        settings = AutoIllustSettings.from_config({"character_fixed_prompt": "twintails"})
        illust = IllustRequest(
            prompt="2people, cafe",
            characters=({"prompt": "1girl, coffee", "x": 0.3, "y": 0.5},),
        )
        req = compose_nai_request(illust, settings, multi_char_supported=True)
        self.assertEqual(req["prompt_text"], "2people, cafe")
        self.assertEqual(len(req["characters"]), 1)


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

        # Next turn blocked by turn cooldown
        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "cooldown_turns")

        # Turn passes, time still blocked
        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "cooldown_seconds")

        # Release reservation restores quota & cooldown
        tracker.release(umo, snap)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertTrue(ok, reason)

        # Probability gate
        rng_val[0] = 0.8
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "probability_skip")

        # Daily limit reset on next day
        rng_val[0] = 0.1
        tracker.reserve(umo)
        now[0] += 100
        tracker.record_turn(umo)
        tracker.record_turn(umo)
        tracker.reserve(umo)
        now[0] += 100
        tracker.record_turn(umo)
        tracker.record_turn(umo)
        ok, reason = tracker.evaluate_gate(settings, umo, is_group=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "daily_limit_reached")
        today[0] = "2026-12-09"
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

    def test_append_sent_marker_to_history(self) -> None:
        history = [
            {"role": "user", "content": "窗外风景好美"},
            {"role": "assistant", "content": "晚霞把整个阳台都染红了呢。"},
            {"role": "user", "content": "你在干嘛"},
        ]
        changed = append_sent_marker_to_history(
            history, reply_text="晚霞把整个阳台都染红了呢。"
        )
        self.assertTrue(changed)
        self.assertEqual(
            history[1]["content"],
            f"晚霞把整个阳台都染红了呢。\n{HISTORY_SENT_MARKER}",
        )
        # Idempotent
        self.assertFalse(
            append_sent_marker_to_history(
                history, reply_text="晚霞把整个阳台都染红了呢。"
            )
        )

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
