"""Versioned HUD masks: v1 (padded hud box) stays reproducible, v2 (tight graphic boxes) covers every graphic."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw
from rollmetrics.evals.scoreboard_bench import hud_masks as HM
from rollmetrics.evals.scoreboard_bench.masking import (
    assert_frame_leakage_free,
    assert_regions_black,
    create_masked_video_clip,
    mask_frame_scoreboard,
    resolve_preset,
    resolve_preset_name,
)
from rollmetrics.evals.scoreboard_bench.schema import OVERLAY_PRESETS, NormalizedBox, ScoreboardLeakageError

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json"
if not TEMPLATES_PATH.is_file():
    pytest.skip("Private scoreboard_v2 manifests not present in public checkout", allow_module_level=True)
TEMPLATES: dict[str, Any] = json.loads(TEMPLATES_PATH.read_text())["templates"]


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _hud_frame(cfg: dict[str, Any], w: int = 1280, h: int = 720) -> Image.Image:
    """Arena-coloured frame with bright text-filled rectangles on every template graphic box."""
    img = Image.new("RGB", (w, h), (90, 120, 150))
    d = ImageDraw.Draw(img)
    for b in HM.graphic_regions(cfg).values():
        x0, y0, x1, y1 = b.to_pixel_rect(w, h)
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(250, 250, 250))
        d.text((x0 + 2, y0 + 2), "12 03:41", fill=(0, 0, 0))
    return img


@pytest.mark.parametrize("family", ["ibjjf_hud", "cbjj_hud"])
def test_v2_boxes_are_tight_cover_graphics_and_sit_inside_v1(family: str) -> None:
    cfg = TEMPLATES[family]
    v1 = HM.mask_boxes_for(cfg, "v1")
    v2 = HM.mask_boxes_for(cfg, "v2")
    assert len(v2) == 2
    # The committed boxes equal the derivation rule: card and clock/division strip, padded by 0.008.
    assert [b.model_dump(exclude_none=True) for b in v2] == [
        b.model_dump(exclude_none=True) for b in HM.derive_mask_boxes_v2(cfg)
    ]
    assert HM.uncovered_graphics(cfg, "v2") == []
    assert HM.uncovered_graphics(cfg, "v1") == []
    for b in v2:
        assert HM.box_covered(b, v1)
    area = lambda bs: sum((b.x1 - b.x0) * (b.y1 - b.y0) for b in bs)
    assert area(v2) < 0.6 * area(v1[:1])


@pytest.mark.parametrize("family", ["smoothcomp_pbjjf", "smoothcomp_sauevents"])
def test_templates_without_v2_boxes_keep_v1(family: str) -> None:
    cfg = TEMPLATES[family]
    assert HM.mask_boxes_for(cfg, "v2") == HM.mask_boxes_for(cfg, "v1")
    assert HM.leakage_crop_for(cfg, "v2") == HM.hud_box_of(cfg)


def test_mask_version_validation_and_preset_registry() -> None:
    with pytest.raises(ValueError):
        HM.validate_mask_version("v9")
    assert HM.validate_mask_version("") == "v1"
    registry: dict[str, Any] = {}
    HM.register_presets(TEMPLATES, "v2", registry=registry, suffix_version=True)
    assert "ibjjf_hud@v2" in registry and "ibjjf_hud" not in registry
    HM.register_presets(TEMPLATES, "v1", registry=registry)
    assert registry["ibjjf_hud"].mask_boxes == HM.mask_boxes_for(TEMPLATES["ibjjf_hud"], "v1")
    assert registry["ibjjf_hud@v2"].scoreboard_crop == HM.graphic_regions(TEMPLATES["ibjjf_hud"])["score_card_bbox"]


def test_build_overlay_preset_rejects_boxes_that_leave_graphics_visible() -> None:
    bad = dict(TEMPLATES["ibjjf_hud"])
    bad["mask_boxes_v2"] = [[0.0, 0.0, 0.2, 0.18], [0.322, 0.0, 0.68, 0.09]]
    assert "score_card_bbox" in HM.uncovered_graphics(bad, "v2")
    with pytest.raises(ValueError, match="uncovered"):
        HM.build_overlay_preset("bad", bad, "v2")


@pytest.mark.parametrize("family", ["ibjjf_hud", "cbjj_hud"])
@pytest.mark.parametrize("size", [(1920, 1080), (854, 480)])
def test_v2_frame_mask_is_zero_pixel_and_exposes_the_referee_gap(family: str, size: tuple[int, int]) -> None:
    HM.register_presets(TEMPLATES, "v2", suffix_version=True)
    HM.register_presets(TEMPLATES, "v1", registry={})
    cfg = TEMPLATES[family]
    w, h = size
    frame = _hud_frame(cfg, w, h)
    graphics = list(HM.graphic_regions(cfg).values())
    with pytest.raises(ScoreboardLeakageError):
        assert_regions_black(frame, graphics, inset_px=0, max_luma=0.0)

    masked = mask_frame_scoreboard(frame, preset_name=family, mask_version="v2")
    audit = assert_frame_leakage_free(masked, preset_name=family, allow_codec_luma_floor=0.0, mask_version="v2")
    assert audit["scoreboard_max_pixel"] == 0.0
    assert assert_regions_black(masked, graphics, inset_px=0, max_luma=0.0) == len(graphics)
    # Arena between the card and the clock strip (inside v1, outside v2) is untouched by v2.
    gap = (int(0.29 * w), int(0.15 * h))
    assert masked.getpixel(gap) == frame.getpixel(gap) != (0, 0, 0)
    v1_preset = HM.build_overlay_preset(family, cfg, "v1")
    v1_masked = frame.copy()
    d = ImageDraw.Draw(v1_masked)
    for b in v1_preset.mask_boxes:
        d.rectangle(b.to_pixel_rect(w, h), fill=(0, 0, 0))
    assert v1_masked.getpixel(gap) == (0, 0, 0)


def test_resolve_preset_name_versions() -> None:
    HM.register_presets(TEMPLATES, "v2", suffix_version=True)
    assert resolve_preset_name("cbjj_hud", None) == "cbjj_hud"
    assert resolve_preset_name("cbjj_hud", "v2") == "cbjj_hud@v2"
    assert resolve_preset_name("flograppling_lower_bar", "v1") == "flograppling_lower_bar"
    with pytest.raises(KeyError):
        resolve_preset_name("flograppling_lower_bar", "v2")
    assert resolve_preset("cbjj_hud", "v2").mask_boxes == HM.mask_boxes_for(TEMPLATES["cbjj_hud"], "v2")


def test_factory_loader_mask_version(tmp_path: Path) -> None:
    factory = _load_script("factory_segment_and_label")
    v1 = factory.load_hud_templates(TEMPLATES_PATH)
    v2 = factory.load_hud_templates(TEMPLATES_PATH, mask_version="v2")
    assert v1["ibjjf_hud"]["mask_version"] == "v1"
    assert v1["ibjjf_hud"]["mask_boxes"][0] == factory._pad_box(v1["ibjjf_hud"]["hud_box"], 0.015, 0.015)
    assert v2["ibjjf_hud"]["mask_version"] == "v2"
    assert v2["ibjjf_hud"]["mask_boxes"] == HM.mask_boxes_for(TEMPLATES["ibjjf_hud"], "v2")
    assert v2["smoothcomp_pbjjf"]["mask_version"] == "v1"
    assert v2["smoothcomp_pbjjf"]["mask_boxes"] == v1["smoothcomp_pbjjf"]["mask_boxes"]
    preset = factory.register_template_preset("cbjj_hud", v2["cbjj_hud"])
    assert OVERLAY_PRESETS["cbjj_hud@v2"] is preset
    assert preset.scoreboard_crop == HM.graphic_regions(TEMPLATES["cbjj_hud"])["score_card_bbox"]
    factory.register_template_preset("cbjj_hud", v1["cbjj_hud"])
    with pytest.raises(ValueError):
        factory.load_hud_templates(TEMPLATES_PATH, mask_version="v3")
    bad = json.loads(TEMPLATES_PATH.read_text())
    bad["templates"]["ibjjf_hud"]["mask_boxes_v2"] = [[0.0, 0.0, 0.1, 0.1]]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="uncovered"):
        factory.load_hud_templates(p, mask_version="v2")


def test_remask_script_helpers_and_heldout_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    remask = _load_script("remask_hd_v2")
    assert remask.masked_filename("v1") == "masked.mp4"
    assert remask.masked_filename("v2") == "masked_v2.mp4"
    assert remask.row_mask_version({"hud_template": "ibjjf_hud"}, TEMPLATES, "v2") == "v2"
    assert remask.row_mask_version({"hud_template": "smoothcomp_pbjjf"}, TEMPLATES, "v2") == "v1"
    assert remask.row_mask_version({"hud_template": "ibjjf_hud"}, TEMPLATES, "v1") == "v1"
    monkeypatch.setattr(sys, "argv", ["remask_hd_v2.py", "--split", "heldout"])
    with pytest.raises(SystemExit, match="final one-shot gate"):
        remask.main()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_create_masked_video_clip_v2_passes_rendered_gate(tmp_path: Path) -> None:
    HM.register_presets(TEMPLATES, "v2", suffix_version=True)
    cfg = TEMPLATES["ibjjf_hud"]
    png = tmp_path / "f.png"
    _hud_frame(cfg, 1280, 720).save(png)
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", str(png), "-t", "2", "-r", "10", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", str(src)], check=True, capture_output=True)
    out = create_masked_video_clip(src, 0.0, 2.0, tmp_path / "m.mp4", preset_name="ibjjf_hud",
                                   target_height=720, mask_version="v2")
    assert out["leakage_free"] and out["audit_frames_verified"] == 3
    remask = _load_script("remask_hd_v2")
    ver = remask.verify_rendered(tmp_path / "m.mp4", "ibjjf_hud@v2", list(HM.graphic_regions(cfg).values()), 4)
    assert ver["failures"] == [] and ver["frames_checked"] == 4 and ver["height"] == 720


def test_box_helpers() -> None:
    a = NormalizedBox(x0=0.1, y0=0.1, x1=0.2, y1=0.2)
    assert HM.pad_box(a, 0.2).x0 == 0.0 and HM.pad_box(a, 0.2).x1 == 0.4
    u = HM.union_box([a, NormalizedBox(x0=0.3, y0=0.0, x1=0.4, y1=0.15)])
    assert (u.x0, u.y0, u.x1, u.y1) == (0.1, 0.0, 0.4, 0.2)
    assert not HM.box_covered(u, [a])
    assert HM.hud_box_of({}).y0 == 0.78
    assert HM.derive_mask_boxes_v2({}) == []
