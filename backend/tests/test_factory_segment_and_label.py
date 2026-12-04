"""Offline unit tests for scripts/factory_segment_and_label.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw
from rollmetrics.evals.scoreboard_bench.masking import (
    assert_frame_leakage_free,
    mask_frame_scoreboard,
)
from rollmetrics.evals.scoreboard_bench.schema import ScoreboardLeakageError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "factory_segment_and_label.py"


def _load_factory_module() -> Any:
    spec = importlib.util.spec_from_file_location("factory_segment_and_label", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


FACTORY = _load_factory_module()


def test_clock_parsing_and_ibjjf_legality() -> None:
    assert FACTORY.parse_clock_seconds("5:00") == 300
    assert FACTORY.parse_clock_seconds("10:00") == 600
    assert FACTORY.parse_clock_seconds("0:00") == 0
    assert FACTORY.parse_clock_seconds(":45") == 45
    assert FACTORY.parse_clock_seconds("4.32") == 272
    assert FACTORY.parse_clock_seconds("99:99") is None
    assert FACTORY.parse_clock_seconds("not_a_clock") is None
    assert FACTORY.format_clock(305) == "5:05"

    assert FACTORY.is_ibjjf_legal_points(0) is True
    assert FACTORY.is_ibjjf_legal_points(2) is True
    assert FACTORY.is_ibjjf_legal_points(7) is True
    assert FACTORY.is_ibjjf_legal_points(1) is False
    assert FACTORY.is_ibjjf_legal_points(-2) is False

    assert FACTORY.is_ibjjf_legal_score(4, 2, 1) is True
    assert FACTORY.is_ibjjf_legal_score(1, 0, 0) is False
    assert FACTORY.is_ibjjf_legal_score(2, -1, 0) is False
    assert FACTORY.is_ibjjf_legal_score(2, 0, 5) is False


def test_load_hud_templates_and_zero_pixel_masking(tmp_path: Path) -> None:
    tpl_path = tmp_path / "hud_templates.json"
    tpl_path.write_text(
        json.dumps(
            {
                "templates": {
                    "ibjjf_hud": {
                        "hud_box": [0.01, 0.78, 0.36, 0.98],
                        "clock_box": [0.25, 0.79, 0.35, 0.86],
                        "layout": "stacked",
                    },
                    "smoothcomp_pbjjf": {
                        "hud_box": [0.02, 0.82, 0.98, 0.98],
                        "layout": "horizontal",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    templates = FACTORY.load_hud_templates(tpl_path)
    assert set(templates.keys()) == {"ibjjf_hud", "smoothcomp_pbjjf"}
    assert templates["ibjjf_hud"]["layout"] == "stacked"
    assert templates["smoothcomp_pbjjf"]["layout"] == "horizontal"

    FACTORY.register_template_preset("ibjjf_hud", templates["ibjjf_hud"])

    # Synthetic 1280x720 frame with bright HUD pixels in the bottom-left region
    frame = Image.new("RGB", (1280, 720), (40, 80, 120))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((15, 565, 455, 705), fill=(255, 255, 255))
    draw.text((40, 590), "ATHLETE A 04 vs ATHLETE B 02 0:00", fill=(0, 0, 0))

    with pytest.raises(ScoreboardLeakageError):
        assert_frame_leakage_free(frame, preset_name="ibjjf_hud", allow_codec_luma_floor=0.0)

    masked = mask_frame_scoreboard(frame, preset_name="ibjjf_hud")
    audit = assert_frame_leakage_free(masked, preset_name="ibjjf_hud", allow_codec_luma_floor=0.0)
    assert audit["leakage_free"] is True
    assert audit["scoreboard_max_pixel"] == 0.0


def test_parse_hud_ocr_tokens_stacked_and_horizontal() -> None:
    stacked_tokens = [
        {"text": "4:12", "x": 0.78, "y": 0.45, "w": 0.14, "h": 0.18, "conf": 0.98},
        {"text": "4", "x": 0.62, "y": 0.65, "w": 0.08, "h": 0.25, "conf": 0.99},
        {"text": "2", "x": 0.50, "y": 0.72, "w": 0.05, "h": 0.12, "conf": 0.95},
        {"text": "1", "x": 0.50, "y": 0.55, "w": 0.05, "h": 0.12, "conf": 0.95},
        {"text": "2", "x": 0.62, "y": 0.12, "w": 0.08, "h": 0.25, "conf": 0.99},
        {"text": "0", "x": 0.50, "y": 0.22, "w": 0.05, "h": 0.12, "conf": 0.95},
        {"text": "0", "x": 0.50, "y": 0.05, "w": 0.05, "h": 0.12, "conf": 0.95},
    ]
    r_stack = FACTORY.parse_hud_ocr_tokens(stacked_tokens, t_sec=50.0, template_cfg={"layout": "stacked"})
    assert r_stack.clock_sec == 252
    assert (r_stack.pts_a, r_stack.adv_a, r_stack.pen_a) == (4, 2, 1)
    assert (r_stack.pts_b, r_stack.adv_b, r_stack.pen_b) == (2, 0, 0)
    assert r_stack.is_winner_banner is False

    horiz_tokens = [
        {"text": "2:05", "x": 0.46, "y": 0.40, "w": 0.08, "h": 0.20, "conf": 0.98},
        {"text": "6", "x": 0.34, "y": 0.35, "w": 0.05, "h": 0.30, "conf": 0.99},
        {"text": "1", "x": 0.26, "y": 0.40, "w": 0.03, "h": 0.15, "conf": 0.95},
        {"text": "0", "x": 0.29, "y": 0.40, "w": 0.03, "h": 0.15, "conf": 0.95},
        {"text": "3", "x": 0.60, "y": 0.35, "w": 0.05, "h": 0.30, "conf": 0.99},
        {"text": "2", "x": 0.68, "y": 0.40, "w": 0.03, "h": 0.15, "conf": 0.95},
        {"text": "1", "x": 0.72, "y": 0.40, "w": 0.03, "h": 0.15, "conf": 0.95},
    ]
    r_horiz = FACTORY.parse_hud_ocr_tokens(horiz_tokens, t_sec=120.0, template_cfg={"layout": "horizontal"})
    assert r_horiz.clock_sec == 125
    assert (r_horiz.pts_a, r_horiz.adv_a, r_horiz.pen_a) == (6, 1, 0)
    assert (r_horiz.pts_b, r_horiz.adv_b, r_horiz.pen_b) == (3, 2, 1)

    banner_tok = [{"text": "WINNER BY SUBMISSION", "x": 0.3, "y": 0.5, "w": 0.4, "h": 0.2, "conf": 0.99}]
    r_banner = FACTORY.parse_hud_ocr_tokens(banner_tok, t_sec=200.0)
    assert r_banner.is_winner_banner is True


def test_segment_bouts_clock_reset_and_winner_banner() -> None:
    readings = []
    # Bout 1: t=10..310 (5:00 -> 0:00)
    for step in range(155):
        t = 10.0 + step * 2.0
        clk = max(0, 300 - step * 2)
        readings.append(
            FACTORY.HudFrameReading(
                t_sec=t,
                clock_str=FACTORY.format_clock(clk),
                clock_sec=clk,
                pts_a=0,
                pts_b=0,
                has_hud=True,
            )
        )
    # Interstitial gap t=320..340
    for step in range(10):
        readings.append(FACTORY.HudFrameReading(t_sec=322.0 + step * 2.0))

    # Bout 2: t=350..470 (6:00 -> 4:00 then Smoothcomp winner banner at t=472)
    for step in range(61):
        t = 350.0 + step * 2.0
        clk = max(0, 360 - step * 2)
        readings.append(
            FACTORY.HudFrameReading(
                t_sec=t,
                clock_str=FACTORY.format_clock(clk),
                clock_sec=clk,
                pts_a=2 if step >= 20 else 0,
                pts_b=0,
                has_hud=True,
            )
        )
    readings.append(FACTORY.HudFrameReading(t_sec=472.0, is_winner_banner=True, raw_text="WINNER BY SUBMISSION"))

    # Bout 3: short 20s false-start (should be filtered out because < 60s)
    for step in range(10):
        t = 500.0 + step * 2.0
        readings.append(
            FACTORY.HudFrameReading(
                t_sec=t,
                clock_str=FACTORY.format_clock(300 - step * 2),
                clock_sec=300 - step * 2,
                pts_a=0,
                pts_b=0,
                has_hud=True,
            )
        )

    segs = FACTORY.segment_bouts_from_readings(readings)
    assert len(segs) == 2
    assert segs[0].start_sec == 10.0
    assert segs[0].end_reason == "clock_zero"
    assert 295.0 <= segs[0].duration_sec <= 315.0

    assert segs[1].start_sec == 350.0
    assert segs[1].end_reason == "winner_banner"
    assert segs[1].banner_sec == 472.0
    assert 115.0 <= segs[1].duration_sec <= 130.0


def test_segment_bouts_merges_clock_pause_continuation() -> None:
    readings = []
    # First half: 5:00 -> 3:20 (t=0..100)
    for step in range(51):
        t = step * 2.0
        clk = 300 - step * 2
        readings.append(FACTORY.HudFrameReading(t_sec=t, clock_str=FACTORY.format_clock(clk), clock_sec=clk, has_hud=True))
    # 16s HUD occlusion / referee reset gap (t=102..118)
    for step in range(8):
        readings.append(FACTORY.HudFrameReading(t_sec=102.0 + step * 2.0))
    # Continuation downward: 3:18 -> 0:00 (t=120..324)
    for step in range(103):
        t = 120.0 + step * 2.0
        clk = max(0, 198 - step * 2)
        readings.append(FACTORY.HudFrameReading(t_sec=t, clock_str=FACTORY.format_clock(clk), clock_sec=clk, has_hud=True))

    segs = FACTORY.segment_bouts_from_readings(readings)
    assert len(segs) == 1
    assert segs[0].start_sec == 0.0
    assert segs[0].end_reason == "clock_zero"
    assert segs[0].duration_sec >= 300.0


def test_extract_score_timeline_filters_glitches_and_illegal_scores() -> None:
    readings = []
    # 0-0 for t=0..20
    for i in range(10):
        readings.append(FACTORY.HudFrameReading(t_sec=i * 2.0, clock_str="5:00", clock_sec=300, pts_a=0, pts_b=0))
    # Single-frame OCR glitch (illegal 1 pt) -> ignored
    readings.append(FACTORY.HudFrameReading(t_sec=20.0, clock_str="4:40", clock_sec=280, pts_a=1, pts_b=0))
    # Single-frame OCR glitch (9 pts) -> ignored because persistence < 2
    readings.append(FACTORY.HudFrameReading(t_sec=22.0, clock_str="4:38", clock_sec=278, pts_a=9, pts_b=0))
    # Real +2 takedown for A at t=24..30
    for i in range(4):
        readings.append(
            FACTORY.HudFrameReading(t_sec=24.0 + i * 2.0, clock_str="4:36", clock_sec=276 - i * 2, pts_a=2, pts_b=0)
        )
    # Real +3 guard pass for A + 1 adv for B at t=32..38
    for i in range(4):
        readings.append(
            FACTORY.HudFrameReading(
                t_sec=32.0 + i * 2.0,
                clock_str="4:28",
                clock_sec=268 - i * 2,
                pts_a=5,
                adv_b=1,
                pts_b=0,
            )
        )

    tl = FACTORY.extract_score_timeline(readings, start_sec=0.0, end_sec=40.0)
    assert tl.final_score_a == {"points": 5, "advantages": 0, "penalties": 0}
    assert tl.final_score_b == {"points": 0, "advantages": 1, "penalties": 0}
    assert tl.timeline_sum_matches_final is True
    assert len(tl.events) == 3
    assert tl.events[0]["athlete"] == "A" and tl.events[0]["pts_delta"] == 2
    assert tl.events[1]["athlete"] == "A" and tl.events[1]["pts_delta"] == 3
    assert tl.events[2]["athlete"] == "B" and tl.events[2]["adv_delta"] == 1


def test_extract_score_timeline_blocks_digit_drop_flicker() -> None:
    readings = [
        FACTORY.HudFrameReading(t_sec=0.0, clock_str="5:00", clock_sec=300, pts_a=0, pts_b=0),
        FACTORY.HudFrameReading(t_sec=2.0, clock_str="4:58", clock_sec=298, pts_a=0, pts_b=0),
        # Real +10 jump
        FACTORY.HudFrameReading(t_sec=10.0, clock_str="4:50", clock_sec=290, pts_a=10, pts_b=0),
        FACTORY.HudFrameReading(t_sec=12.0, clock_str="4:48", clock_sec=288, pts_a=10, pts_b=0),
        # Mid-bout OCR digit-drop flicker to 0 for 3 frames then back to 10
        FACTORY.HudFrameReading(t_sec=14.0, clock_str="4:46", clock_sec=286, pts_a=0, pts_b=0),
        FACTORY.HudFrameReading(t_sec=16.0, clock_str="4:44", clock_sec=284, pts_a=0, pts_b=0),
        FACTORY.HudFrameReading(t_sec=18.0, clock_str="4:42", clock_sec=282, pts_a=0, pts_b=0),
        FACTORY.HudFrameReading(t_sec=20.0, clock_str="4:40", clock_sec=280, pts_a=10, pts_b=0),
        FACTORY.HudFrameReading(t_sec=22.0, clock_str="4:38", clock_sec=278, pts_a=10, pts_b=0),
    ]
    tl = FACTORY.extract_score_timeline(readings, start_sec=0.0, end_sec=30.0)
    assert tl.final_score_a == {"points": 10, "advantages": 0, "penalties": 0}
    assert tl.timeline_sum_matches_final is True
    assert len(tl.events) == 1
    assert tl.events[0]["point_delta"] == 10
    assert all(ev["point_delta"] >= 0 for ev in tl.events)


def test_reconcile_bout_label_rejects_illegal_and_computes_agreement() -> None:
    tl = FACTORY.TimelineExtraction(
        events=[{"match_elapsed_sec": 30.0, "video_sec": 40.0, "match_clock_str": "4:30", "athlete": "A", "pts_delta": 2, "adv_delta": 0, "pen_delta": 0, "score_after": {}}],
        final_score_a={"points": 2, "advantages": 0, "penalties": 0},
        final_score_b={"points": 0, "advantages": 0, "penalties": 0},
        timeline_sum_a={"points": 2, "advantages": 0, "penalties": 0},
        timeline_sum_b={"points": 0, "advantages": 0, "penalties": 0},
        timeline_sum_matches_final=True,
        valid_score_frames=12,
        clock_at_end="0:00",
    )
    seg = FACTORY.BoutSegment(10.0, 316.0, 310.0, 300, 0, "clock_zero")

    # Illegal 1-point reading rejected
    bad_neon = {
        "scoreboard_visible": True,
        "final_points_a": 1,
        "final_adv_a": 0,
        "final_pen_a": 0,
        "final_points_b": 0,
        "final_adv_b": 0,
        "final_pen_b": 0,
    }
    assert FACTORY.reconcile_bout_label(tl, bad_neon, seg) is None

    # Valid matching reading accepted
    good_neon = {
        "scoreboard_visible": True,
        "athlete_a_name": "JOAO SILVA",
        "athlete_b_name": "PEDRO LIMA",
        "athlete_a_appearance": "Blue Gi",
        "athlete_b_appearance": "White Gi",
        "belt": "black",
        "uniform": "gi",
        "age_division": "adult",
        "division": "Adult Black Feather",
        "clock_at_end": "0:00",
        "final_points_a": 2,
        "final_adv_a": 0,
        "final_pen_a": 0,
        "final_points_b": 0,
        "final_adv_b": 0,
        "final_pen_b": 0,
        "winner": "A",
        "method": "points",
        "confidence": "high",
        "notes": "Clean HUD",
    }
    rec = FACTORY.reconcile_bout_label(tl, good_neon, seg)
    assert rec is not None
    assert rec["hud_ocr_agreed"] is True
    assert rec["timeline_sum_matches_final"] is True
    assert rec["winner"] == "A"
    assert rec["method"] == "points"


def test_build_hud_composite_card(tmp_path: Path) -> None:
    from rollmetrics.evals.scoreboard_bench.schema import NormalizedBox

    img = Image.new("RGB", (640, 360), (20, 30, 40))
    out_jpg = tmp_path / "hud_card.jpg"
    tight_bytes = FACTORY.build_hud_composite_card(
        match_id="fac_test_001",
        hud_family="ibjjf_hud",
        hud_box=NormalizedBox(x0=0.0, y0=0.75, x1=0.40, y1=1.0),
        open_img=img,
        end_img=img,
        banner_img=img,
        out_jpg=out_jpg,
    )
    assert out_jpg.is_file()
    assert len(tight_bytes) > 500
    with Image.open(out_jpg) as card:
        assert card.size == (1380, 500)
