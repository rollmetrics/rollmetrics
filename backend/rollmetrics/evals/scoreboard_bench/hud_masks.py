"""Versioned HUD blackout masks for data-factory broadcast templates.

Mask versions (selected with `mask_version`, default "v1"):

* v1: the padded `hud_bbox` (pad 0.015) plus every box in `mask_boxes`. For the top-split
  IBJJF/CBJJ layouts this blacks out the whole band x 0-0.69, y 0-0.20, including empty arena
  between the athlete card and the clock strip where referees raise their hands.
* v2: tight solid-black boxes over only the real graphics, read from `mask_boxes_v2`: the athlete
  score card (both athlete rows, digits, names) and the clock + division strip, each padded by
  `V2_PAD` (0.008). Templates without `mask_boxes_v2` (Smoothcomp bottom bars) keep their v1 boxes.

Both versions use solid #000 fills (never blur). `graphic_regions` lists the template's real HUD
graphic boxes so callers can prove every score digit, name and timer stays covered.
"""

from __future__ import annotations

from typing import Any

from rollmetrics.evals.scoreboard_bench.schema import NormalizedBox, OverlayPreset

MASK_VERSIONS: tuple[str, ...] = ("v1", "v2")
DEFAULT_MASK_VERSION = "v1"
V1_HUD_PAD = 0.015
V2_PAD = 0.008
GRAPHIC_KEYS: tuple[str, ...] = (
    "score_card_bbox",
    "athlete_a_row_bbox",
    "athlete_b_row_bbox",
    "clock_bbox",
    "division_bbox",
)


def _box(raw: Any) -> NormalizedBox:
    if isinstance(raw, NormalizedBox):
        return raw
    if isinstance(raw, dict):
        return NormalizedBox(**raw)
    x0, y0, x1, y1 = (float(v) for v in raw[:4])
    return NormalizedBox(x0=x0, y0=y0, x1=x1, y1=y1)


def pad_box(box: NormalizedBox, pad: float) -> NormalizedBox:
    return NormalizedBox(
        x0=max(0.0, round(box.x0 - pad, 4)),
        y0=max(0.0, round(box.y0 - pad, 4)),
        x1=min(1.0, round(box.x1 + pad, 4)),
        y1=min(1.0, round(box.y1 + pad, 4)),
    )


def union_box(boxes: list[NormalizedBox]) -> NormalizedBox:
    return NormalizedBox(
        x0=min(b.x0 for b in boxes),
        y0=min(b.y0 for b in boxes),
        x1=max(b.x1 for b in boxes),
        y1=max(b.y1 for b in boxes),
    )


def validate_mask_version(mask_version: str) -> str:
    v = str(mask_version or DEFAULT_MASK_VERSION).strip().lower()
    if v not in MASK_VERSIONS:
        raise ValueError(f"Unknown mask_version '{mask_version}'. Available: {list(MASK_VERSIONS)}")
    return v


def hud_box_of(cfg: dict[str, Any]) -> NormalizedBox:
    raw = cfg.get("hud_box") or cfg.get("hud_bbox") or cfg.get("scoreboard_crop") or cfg.get("scoreboard_box")
    return _box(raw) if raw is not None else NormalizedBox(x0=0.0, y0=0.78, x1=1.0, y1=1.0)


def graphic_regions(cfg: dict[str, Any]) -> dict[str, NormalizedBox]:
    """Returns the template's real HUD graphic boxes (score card, athlete rows, clock, division)."""
    return {k: _box(cfg[k]) for k in GRAPHIC_KEYS if cfg.get(k) is not None}


def derive_mask_boxes_v2(cfg: dict[str, Any], pad: float = V2_PAD) -> list[NormalizedBox]:
    """Score card box (card + both athlete rows) and clock/division strip box, each padded by `pad`."""
    g = graphic_regions(cfg)
    card = [g[k] for k in ("score_card_bbox", "athlete_a_row_bbox", "athlete_b_row_bbox") if k in g]
    strip = [g[k] for k in ("clock_bbox", "division_bbox") if k in g]
    return [pad_box(union_box(group), pad) for group in (card, strip) if group]


def mask_boxes_for(cfg: dict[str, Any], mask_version: str = DEFAULT_MASK_VERSION) -> list[NormalizedBox]:
    """Blackout boxes for one template under the requested mask version."""
    version = validate_mask_version(mask_version)
    if version == "v2" and cfg.get("mask_boxes_v2"):
        return [_box(b) for b in cfg["mask_boxes_v2"]]
    boxes = [pad_box(hud_box_of(cfg), V1_HUD_PAD)]
    for b in cfg.get("mask_boxes") or cfg.get("extra_mask_boxes") or []:
        boxes.append(_box(b))
    return boxes


def leakage_crop_for(cfg: dict[str, Any], mask_version: str = DEFAULT_MASK_VERSION) -> NormalizedBox:
    """Region that must be 100% black after masking (the scoreboard crop used by the leakage gate).

    v1 keeps the full `hud_bbox`. v2 uses the score card (always a single fully masked rectangle);
    the clock/division strip is checked through the per-box gate in `assert_frame_leakage_free`.
    """
    version = validate_mask_version(mask_version)
    g = graphic_regions(cfg)
    if version == "v2" and cfg.get("mask_boxes_v2") and "score_card_bbox" in g:
        return g["score_card_bbox"]
    return hud_box_of(cfg)


def box_covered(box: NormalizedBox, masks: list[NormalizedBox], step: float = 0.001) -> bool:
    """True when every grid point of `box` lies inside at least one mask box."""
    nx = max(2, round((box.x1 - box.x0) / step) + 1)
    ny = max(2, round((box.y1 - box.y0) / step) + 1)
    for i in range(nx):
        x = box.x0 + (box.x1 - box.x0) * i / (nx - 1)
        for j in range(ny):
            y = box.y0 + (box.y1 - box.y0) * j / (ny - 1)
            if not any(m.x0 <= x <= m.x1 and m.y0 <= y <= m.y1 for m in masks):
                return False
    return True


def uncovered_graphics(cfg: dict[str, Any], mask_version: str = DEFAULT_MASK_VERSION) -> list[str]:
    """Names of graphic regions not fully inside the mask boxes (empty list means fully covered)."""
    masks = mask_boxes_for(cfg, mask_version)
    return [k for k, b in graphic_regions(cfg).items() if not box_covered(b, masks)]


def build_overlay_preset(
    name: str, cfg: dict[str, Any], mask_version: str = DEFAULT_MASK_VERSION
) -> OverlayPreset:
    version = validate_mask_version(mask_version)
    missing = uncovered_graphics(cfg, version)
    if missing:
        raise ValueError(f"Template '{name}' mask {version} leaves HUD graphics uncovered: {missing}")
    return OverlayPreset(
        name=name,
        scoreboard_crop=leakage_crop_for(cfg, version),
        mask_boxes=mask_boxes_for(cfg, version),
        description=f"Data factory HUD template '{name}' (mask {version})",
    )


def versioned_preset_name(name: str, mask_version: str) -> str:
    return f"{name}@{validate_mask_version(mask_version)}"


def register_presets(
    templates: dict[str, dict[str, Any]],
    mask_version: str = DEFAULT_MASK_VERSION,
    registry: dict[str, OverlayPreset] | None = None,
    *,
    suffix_version: bool = False,
) -> dict[str, OverlayPreset]:
    """Registers every template in `registry` (default OVERLAY_PRESETS).

    Each template is always registered as `<family>@<version>`; unless `suffix_version` is set it is
    also registered under the bare family name (the process default used by existing callers).
    """
    if registry is None:
        from rollmetrics.evals.scoreboard_bench.schema import OVERLAY_PRESETS as registry
    out: dict[str, OverlayPreset] = {}
    for name, cfg in templates.items():
        preset = build_overlay_preset(name, cfg, mask_version)
        registry[versioned_preset_name(name, mask_version)] = preset
        if not suffix_version:
            registry[name] = preset
        out[name] = preset
    return out
