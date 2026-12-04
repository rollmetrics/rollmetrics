"""Visual Athlete Identity Discovery, Portrait Cropping, and Composite Reference Card Builder."""

from __future__ import annotations

import base64
import contextlib
import io
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import httpx
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field

from rollmetrics.config import Settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.storage import _get_gcs_bearer_token
from rollmetrics.video.motion_pause_scorer import find_media_binary, probe_video_duration

logger = logging.getLogger(__name__)

_SAFE_ASSET_RE = re.compile(r"^[A-Za-z0-9._-]{2,160}$")

IDENTITY_DISCOVERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "best_frame_index": {"type": "integer"},
        "detected_uniform": {"type": "string", "enum": ["gi", "nogi"]},
        "detected_belt": {
            "type": "string",
            "enum": ["white", "blue", "purple", "brown", "black", "unknown"],
        },
        "is_official_match": {"type": "boolean"},
        "num_pairs_visible": {"type": "integer"},
        "person_1": {
            "type": "object",
            "properties": {
                "bbox_ymin": {"type": "number"},
                "bbox_xmin": {"type": "number"},
                "bbox_ymax": {"type": "number"},
                "bbox_xmax": {"type": "number"},
                "uniform_color": {"type": "string"},
                "belt_color": {"type": "string"},
                "green_yellow_band": {"type": "boolean"},
                "distinctive_markers": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "bbox_ymin",
                "bbox_xmin",
                "bbox_ymax",
                "bbox_xmax",
                "uniform_color",
                "distinctive_markers",
            ],
        },
        "person_2": {
            "type": "object",
            "properties": {
                "bbox_ymin": {"type": "number"},
                "bbox_xmin": {"type": "number"},
                "bbox_ymax": {"type": "number"},
                "bbox_xmax": {"type": "number"},
                "uniform_color": {"type": "string"},
                "belt_color": {"type": "string"},
                "green_yellow_band": {"type": "boolean"},
                "distinctive_markers": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "bbox_ymin",
                "bbox_xmin",
                "bbox_ymax",
                "bbox_xmax",
                "uniform_color",
                "distinctive_markers",
            ],
        },
    },
    "required": [
        "best_frame_index",
        "detected_uniform",
        "detected_belt",
        "is_official_match",
        "num_pairs_visible",
        "person_1",
        "person_2",
    ],
}


class AthleteVisualPassport(BaseModel):
    label: Literal["person_1", "person_2", "A", "B"] = "person_1"
    bbox_norm: tuple[float, float, float, float] = (150.0, 100.0, 880.0, 480.0)
    uniform_color: str = ""
    belt_color: str = "white"
    green_yellow_band: bool = False
    distinctive_markers: list[str] = Field(default_factory=list)
    crop_asset_key: str = ""

    def summary_text(self) -> str:
        parts: list[str] = []
        if self.uniform_color.strip():
            parts.append(self.uniform_color.strip())
        if self.belt_color.strip() and self.belt_color.strip().lower() != "unknown":
            parts.append(f"{self.belt_color.strip()} belt")
        if self.green_yellow_band:
            parts.append("green/yellow band")
        for m in self.distinctive_markers[:4]:
            clean = m.strip()
            if clean and clean.lower() not in " ".join(parts).lower():
                parts.append(clean)
        return ", ".join(parts) if parts else "athlete"


class IdentityDiscoveryResult(BaseModel):
    keyframe_sec: float = 3.0
    video_duration_sec: float = 300.0
    candidate_timestamps: list[float] = Field(default_factory=list)
    keyframe_asset_key: str = ""
    raw_keyframe_asset_key: str = ""
    detected_uniform: Literal["gi", "nogi"] = "gi"
    detected_belt: str = "white"
    is_official_match: bool = True
    num_pairs_visible: int = 1
    multi_pair_detected: bool = False
    person_1: AthleteVisualPassport
    person_2: AthleteVisualPassport


def _safe_asset_key(asset_key: str) -> str:
    clean = (asset_key or "").strip()
    if not _SAFE_ASSET_RE.match(clean) or ".." in clean:
        raise ValueError(f"Invalid identity asset key: {asset_key!r}")
    return clean


def _asset_local_path(settings: Settings, asset_key: str) -> Path:
    safe = _safe_asset_key(asset_key)
    return settings.runtime_dir / "identity_assets" / f"{safe}.jpg"


def save_identity_asset(settings: Settings, asset_key: str, data: bytes) -> str:
    """Persist a JPEG identity asset locally and sync to GCS in cloud mode."""
    safe = _safe_asset_key(asset_key)
    path = _asset_local_path(settings, safe)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.jpg")
    tmp.write_bytes(data)
    tmp.replace(path)

    if settings.environment == "cloud" and settings.gcs_bucket.strip():
        token = _get_gcs_bearer_token()
        if token:
            obj_name = f"identity_assets/{safe}.jpg"
            url = (
                f"https://storage.googleapis.com/upload/storage/v1/b/"
                f"{quote(settings.gcs_bucket.strip(), safe='')}/o"
                f"?uploadType=media&name={quote(obj_name, safe='')}"
            )
            with contextlib.suppress(httpx.HTTPError):
                httpx.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "image/jpeg",
                    },
                    content=data,
                    timeout=15.0,
                )
    return safe


def load_identity_asset(settings: Settings, asset_key: str) -> bytes | None:
    """Load a JPEG identity asset from local disk, hydrating from GCS on cloud cold start."""
    safe = _safe_asset_key(asset_key)
    path = _asset_local_path(settings, safe)
    if path.is_file():
        with contextlib.suppress(OSError):
            raw = path.read_bytes()
            if raw:
                return raw

    if settings.environment == "cloud" and settings.gcs_bucket.strip():
        token = _get_gcs_bearer_token()
        if token:
            obj_name = f"identity_assets/{safe}.jpg"
            url = (
                f"https://storage.googleapis.com/storage/v1/b/"
                f"{quote(settings.gcs_bucket.strip(), safe='')}/o/"
                f"{quote(obj_name, safe='')}?alt=media"
            )
            with contextlib.suppress(httpx.HTTPError):
                resp = httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=15.0)
                if resp.status_code == 200 and resp.content:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(resp.content)
                    return resp.content
    return None


def delete_identity_asset(settings: Settings, asset_key: str) -> bool:
    """Delete a JPEG identity asset locally and from GCS in cloud mode."""
    safe = _safe_asset_key(asset_key)
    path = _asset_local_path(settings, safe)
    removed = False
    if path.is_file():
        with contextlib.suppress(OSError):
            path.unlink()
            removed = True

    if settings.environment == "cloud" and settings.gcs_bucket.strip():
        token = _get_gcs_bearer_token()
        if token:
            obj_name = f"identity_assets/{safe}.jpg"
            url = (
                f"https://storage.googleapis.com/storage/v1/b/"
                f"{quote(settings.gcs_bucket.strip(), safe='')}/o/"
                f"{quote(obj_name, safe='')}"
            )
            with contextlib.suppress(httpx.HTTPError):
                resp = httpx.delete(url, headers={"Authorization": f"Bearer {token}"}, timeout=15.0)
                if resp.status_code in (200, 204, 404):
                    removed = True
    return removed


def compute_candidate_timestamps(total_dur: float, explicit_sec: float | None = None) -> list[float]:
    """Choose 6 well-spaced early candidate timestamps across the opening 18% of the video."""
    dur = max(2.0, float(total_dur or 60.0))
    if explicit_sec is not None:
        clamped = max(0.5, min(dur - 0.5, float(explicit_sec)))
        return [round(clamped, 2)]
    window_end = min(max(20.0, dur * 0.18), max(10.0, dur - 1.0))
    fracs = (0.04, 0.14, 0.28, 0.48, 0.70, 0.92)
    out: list[float] = []
    for f in fracs:
        t = round(max(0.5, min(dur - 0.5, window_end * f)), 2)
        if not out or abs(t - out[-1]) >= 0.8:
            out.append(t)
    return out or [round(min(2.0, dur * 0.5), 2)]


def extract_frame_jpeg(
    video_path: Path | str,
    timestamp_sec: float,
    *,
    http_headers: str = "",
) -> bytes | None:
    """Extract a single 720p-width JPEG frame at timestamp_sec via ffmpeg (local file or HTTPS range URL)."""
    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg:
        return None
    src_str = str(video_path)
    is_remote = src_str.startswith(("http://", "https://"))
    if not is_remote and not Path(src_str).is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="rm_id_frame_") as td:
        out_jpg = Path(td) / "frame.jpg"
        cmd = [ffmpeg, "-y"]
        if is_remote and http_headers:
            cmd.extend(["-headers", http_headers])
        cmd.extend(
            [
                "-ss",
                f"{max(0.1, timestamp_sec):.2f}",
                "-i",
                src_str,
                "-frames:v",
                "1",
                "-vf",
                "scale='min(960,iw)':-2",
                "-q:v",
                "4",
                str(out_jpg),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=20)
        if proc.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 200:
            return out_jpg.read_bytes()
    return None


def _clamp_bbox_norm(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    y1, x1, y2, x2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    # Normalize 0..1 inputs to 0..1000 scale if caller passed unit floats
    if max(abs(y1), abs(x1), abs(y2), abs(x2)) <= 1.5:
        y1, x1, y2, x2 = y1 * 1000.0, x1 * 1000.0, y2 * 1000.0, x2 * 1000.0
    y1 = max(0.0, min(950.0, y1))
    x1 = max(0.0, min(950.0, x1))
    y2 = max(y1 + 40.0, min(1000.0, y2))
    x2 = max(x1 + 40.0, min(1000.0, x2))
    return (round(y1, 1), round(x1, 1), round(y2, 1), round(x2, 1))


def crop_athlete_portrait(
    frame_jpeg: bytes,
    bbox_norm: tuple[float, float, float, float],
    *,
    out_size: tuple[int, int] = (256, 256),
    pad_frac: float = 0.14,
) -> bytes:
    """Crop a clean square athlete portrait around normalized (ymin, xmin, ymax, xmax) in 0..1000."""
    img = Image.open(io.BytesIO(frame_jpeg)).convert("RGB")
    w, h = img.size
    y1n, x1n, y2n, x2n = _clamp_bbox_norm(bbox_norm)
    x1 = int((x1n / 1000.0) * w)
    y1 = int((y1n / 1000.0) * h)
    x2 = int((x2n / 1000.0) * w)
    y2 = int((y2n / 1000.0) * h)

    bw = max(32, x2 - x1)
    bh = max(32, y2 - y1)
    side = int(max(bw, bh) * (1.0 + pad_frac))
    cx = (x1 + x2) // 2
    # Bias slightly upward so head/shoulders/upper gi stay framed cleanly
    cy = int(y1 + bh * 0.45)

    left = max(0, min(w - side, cx - side // 2))
    top = max(0, min(h - side, cy - side // 2))
    right = min(w, left + side)
    bottom = min(h, top + side)

    cropped = img.crop((left, top, right, bottom))
    fitted = ImageOps.fit(cropped, out_size, method=Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    fitted.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def bbox_around_tap_point(
    point_xy: tuple[float, float],
    *,
    box_frac_w: float = 0.28,
    box_frac_h: float = 0.56,
) -> tuple[float, float, float, float]:
    """Build a 0..1000 normalized bounding box centered around a normalized (x, y) tap in 0..1."""
    px = max(0.05, min(0.95, float(point_xy[0]))) * 1000.0
    py = max(0.05, min(0.95, float(point_xy[1]))) * 1000.0
    hw = (box_frac_w * 1000.0) / 2.0
    hh = (box_frac_h * 1000.0) / 2.0
    return _clamp_bbox_norm((py - hh, px - hw, py + hh, px + hw))


def _load_font(size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_annotated_keyframe(
    frame_jpeg: bytes,
    bbox_1: tuple[float, float, float, float],
    bbox_2: tuple[float, float, float, float],
) -> bytes:
    """Draw clean numbered markers (1 = white, 2 = blue) on the discovery keyframe."""
    img = Image.open(io.BytesIO(frame_jpeg)).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    font = _load_font(18)

    specs = [
        ("1", _clamp_bbox_norm(bbox_1), (248, 250, 252), (11, 14, 19)),
        ("2", _clamp_bbox_norm(bbox_2), (37, 99, 235), (248, 250, 252)),
    ]
    for label, (y1n, x1n, y2n, x2n), box_rgb, text_rgb in specs:
        x1 = int((x1n / 1000.0) * w)
        y1 = int((y1n / 1000.0) * h)
        x2 = int((x2n / 1000.0) * w)
        y2 = int((y2n / 1000.0) * h)
        draw.rectangle([x1, y1, x2, y2], outline=box_rgb, width=3)
        badge_x2 = min(w - 2, x1 + 28)
        badge_y2 = min(h - 2, y1 + 26)
        draw.rectangle([x1, y1, badge_x2, badge_y2], fill=box_rgb)
        draw.text((x1 + 8, y1 + 3), label, fill=text_rgb, font=font)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


def build_composite_identity_card(
    crop_a_jpeg: bytes,
    crop_b_jpeg: bytes,
    *,
    name_a: str = "Athlete A",
    name_b: str = "Athlete B",
    markers_a: str = "",
    markers_b: str = "",
) -> bytes:
    """Render a labeled 640x380 side-by-side reference card (ATHLETE A left, ATHLETE B right)."""
    card_w, card_h = 640, 380
    canvas = Image.new("RGB", (card_w, card_h), (11, 14, 19))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(16)
    sub_font = _load_font(13)

    import textwrap

    panels = [
        (
            16,
            crop_a_jpeg,
            f"ATHLETE A: {(name_a or 'Athlete A').strip()[:22]}",
            (markers_a or "").strip()[:80],
            (248, 250, 252),
            (11, 14, 19),
        ),
        (
            332,
            crop_b_jpeg,
            f"ATHLETE B: {(name_b or 'Athlete B').strip()[:22]}",
            (markers_b or "").strip()[:80],
            (37, 99, 235),
            (248, 250, 252),
        ),
    ]
    panel_w = 292
    for px, crop_bytes, header, caption, accent, header_text in panels:
        draw.rectangle([px, 12, px + panel_w, card_h - 12], fill=(19, 24, 33), outline=accent, width=3)
        draw.rectangle([px, 12, px + panel_w, 44], fill=accent)
        draw.text((px + 10, 19), header, fill=header_text, font=title_font)

        crop_img = ImageOps.fit(
            Image.open(io.BytesIO(crop_bytes)).convert("RGB"),
            (panel_w - 16, 260),
            method=Image.Resampling.LANCZOS,
        )
        canvas.paste(crop_img, (px + 8, 52))

        if caption:
            wrapped = textwrap.wrap(caption, width=40)[:2]
            draw.text((px + 10, 322), wrapped[0], fill=(226, 232, 240), font=sub_font)
            if len(wrapped) > 1:
                draw.text((px + 10, 340), wrapped[1], fill=(148, 163, 184), font=sub_font)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _parse_person_dict(raw: Any, fallback_bbox: tuple[float, float, float, float], label: Literal["person_1", "person_2"]) -> AthleteVisualPassport:
    if not isinstance(raw, dict):
        return AthleteVisualPassport(label=label, bbox_norm=fallback_bbox)
    bbox = _clamp_bbox_norm(
        (
            float(raw.get("bbox_ymin", fallback_bbox[0]) or fallback_bbox[0]),
            float(raw.get("bbox_xmin", fallback_bbox[1]) or fallback_bbox[1]),
            float(raw.get("bbox_ymax", fallback_bbox[2]) or fallback_bbox[2]),
            float(raw.get("bbox_xmax", fallback_bbox[3]) or fallback_bbox[3]),
        )
    )
    markers = [
        str(m).strip()
        for m in (raw.get("distinctive_markers") or [])
        if str(m).strip()
    ][:5]
    return AthleteVisualPassport(
        label=label,
        bbox_norm=bbox,
        uniform_color=str(raw.get("uniform_color") or "").strip()[:80],
        belt_color=str(raw.get("belt_color") or "white").strip().lower()[:20] or "white",
        green_yellow_band=bool(raw.get("green_yellow_band")),
        distinctive_markers=markers,
    )


def discover_match_identities(
    video_path: Path,
    settings: Settings,
    asset_prefix: str,
    *,
    explicit_sec: float | None = None,
    tap_points: tuple[tuple[float, float], tuple[float, float]] | None = None,
    client: Any = None,
    remote_video_url: str = "",
    remote_headers: str = "",
    known_duration_sec: float | None = None,
) -> IdentityDiscoveryResult:
    """Extract keyframe(s), detect the two foreground athletes, crop portraits, and persist assets."""
    use_remote = (not video_path.is_file()) and bool(remote_video_url)
    if known_duration_sec and known_duration_sec > 2.0:
        total_dur = float(known_duration_sec)
    else:
        total_dur = max(2.0, float(probe_video_duration(video_path) or 300.0))
    candidate_ts = compute_candidate_timestamps(total_dur, explicit_sec=explicit_sec)

    frame_src: Path | str = remote_video_url if use_remote else video_path
    frame_hdrs = remote_headers if use_remote else ""
    def _grab_one(ts: float) -> tuple[float, bytes | None]:
        jpg = extract_frame_jpeg(frame_src, ts, http_headers=frame_hdrs) if frame_hdrs else extract_frame_jpeg(frame_src, ts)
        return ts, jpg

    extracted: list[tuple[float, bytes]] = []
    if len(candidate_ts) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(3, len(candidate_ts))) as pool:
            results = list(pool.map(_grab_one, candidate_ts))
        extracted = [(ts, jpg) for ts, jpg in results if jpg]
    else:
        for ts in candidate_ts:
            _t, jpg = _grab_one(ts)
            if jpg:
                extracted.append((ts, jpg))

    if not extracted:
        # Synthetic dark fallback frame if ffmpeg cannot read a tiny test file
        blank = Image.new("RGB", (640, 360), (16, 20, 28))
        buf = io.BytesIO()
        blank.save(buf, format="JPEG", quality=80)
        extracted = [(candidate_ts[0], buf.getvalue())]

    default_bbox_1 = (160.0, 90.0, 880.0, 470.0)
    default_bbox_2 = (160.0, 530.0, 880.0, 910.0)

    chosen_idx = 0
    detected_uniform: Literal["gi", "nogi"] = "gi"
    detected_belt = "white"
    is_official = True
    num_pairs = 1
    p1 = AthleteVisualPassport(label="person_1", bbox_norm=default_bbox_1, uniform_color="White Gi")
    p2 = AthleteVisualPassport(label="person_2", bbox_norm=default_bbox_2, uniform_color="Blue Gi")

    active_client = client
    if active_client is None and settings.gemini_api_key.strip():
        with contextlib.suppress(Exception):
            from google import genai

            active_client = genai.Client(api_key=settings.gemini_api_key.strip())

    if tap_points is not None:
        # Direct tap-on-keyframe override from the user
        b1 = bbox_around_tap_point(tap_points[0])
        b2 = bbox_around_tap_point(tap_points[1])
        p1 = AthleteVisualPassport(label="person_1", bbox_norm=b1)
        p2 = AthleteVisualPassport(label="person_2", bbox_norm=b2)
        if active_client is not None:
            with contextlib.suppress(Exception):
                _ts0, jpg0 = extracted[0]
                c1 = crop_athlete_portrait(jpg0, b1)
                c2 = crop_athlete_portrait(jpg0, b2)
                card = build_composite_identity_card(c1, c2, name_a="Person 1", name_b="Person 2")
                resp = active_client.interactions.create(
                    model=settings.tracker_model or "gemini-4-hydrogen",
                    input=[
                        {"type": "image", "data": base64.b64encode(card).decode("ascii"), "mime_type": "image/jpeg"},
                        {
                            "type": "text",
                            "text": (
                                "Describe the two BJJ athletes shown in this labeled side-by-side image "
                                "(left = person_1, right = person_2). Identify uniform (gi or nogi), belt color, "
                                "garment colors, any green/yellow ankle or belt band, and 2-4 distinctive visual "
                                "markers (hair/beard, tape, patches, rashguard/shorts pattern, tattoos). "
                                "Return strict JSON matching the schema with best_frame_index=0 and num_pairs_visible=1."
                            ),
                        },
                    ],
                    generation_config={"thinking_level": "low"},
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": IDENTITY_DISCOVERY_SCHEMA,
                    },
                )
                parsed = parse_json_lenient(extract_interaction_text(resp))
                if isinstance(parsed, dict):
                    u_val = str(parsed.get("detected_uniform") or "gi").lower()
                    detected_uniform = "nogi" if u_val == "nogi" else "gi"
                    b_val = str(parsed.get("detected_belt") or "white").lower()
                    detected_belt = b_val if b_val in {"white", "blue", "purple", "brown", "black"} else "white"
                    is_official = bool(parsed.get("is_official_match", True))
                    p1_parsed = _parse_person_dict(parsed.get("person_1"), b1, "person_1")
                    p2_parsed = _parse_person_dict(parsed.get("person_2"), b2, "person_2")
                    p1 = p1_parsed.model_copy(update={"bbox_norm": b1})
                    p2 = p2_parsed.model_copy(update={"bbox_norm": b2})
    elif active_client is not None:
        with contextlib.suppress(Exception):
            items: list[dict[str, Any]] = []
            for idx, (_ts, jpg) in enumerate(extracted):
                items.append(
                    {
                        "type": "image",
                        "data": base64.b64encode(jpg).decode("ascii"),
                        "mime_type": "image/jpeg",
                    }
                )
            items.append(
                {
                    "type": "text",
                    "text": (
                        f"These {len(extracted)} frames (indexed 0 to {len(extracted) - 1}) come from the opening of a BJJ match or training roll.\n"
                        "1. Pick `best_frame_index` where the TWO MAIN FOREGROUND GRAPPLERS are most clearly visible and separated (ignore referees and distant background pairs).\n"
                        "2. Set `num_pairs_visible` to how many distinct grappling pairs are rolling in view (1 if only one pair, >=2 if multiple pairs on an open mat).\n"
                        "3. Return tight 0..1000 bounding boxes (`bbox_ymin`, `bbox_xmin`, `bbox_ymax`, `bbox_xmax`) for `person_1` (leftmost foreground grappler) and `person_2` (rightmost foreground grappler) on that best frame.\n"
                        "4. For each person, list `uniform_color`, `belt_color`, `green_yellow_band`, and 2-4 persistent `distinctive_markers` (hair/beard/bald, tattoos, wrist/finger tape, patches, shorts/spats color, build).\n"
                        "5. Set `detected_uniform` ('gi' or 'nogi'), `detected_belt`, and `is_official_match` (true if referee/tournament, false if casual gym sparring).\n"
                        "Return strict JSON matching the schema."
                    ),
                }
            )
            resp = active_client.interactions.create(
                model=settings.tracker_model or "gemini-4-hydrogen",
                input=items,
                generation_config={"thinking_level": "low"},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": IDENTITY_DISCOVERY_SCHEMA,
                },
            )
            parsed = parse_json_lenient(extract_interaction_text(resp))
            if isinstance(parsed, dict):
                raw_idx = int(parsed.get("best_frame_index", 0) or 0)
                chosen_idx = max(0, min(len(extracted) - 1, raw_idx))
                u_val = str(parsed.get("detected_uniform") or "gi").lower()
                detected_uniform = "nogi" if u_val == "nogi" else "gi"
                b_val = str(parsed.get("detected_belt") or "white").lower()
                detected_belt = b_val if b_val in {"white", "blue", "purple", "brown", "black"} else "white"
                is_official = bool(parsed.get("is_official_match", True))
                num_pairs = max(1, int(parsed.get("num_pairs_visible", 1) or 1))
                p1 = _parse_person_dict(parsed.get("person_1"), default_bbox_1, "person_1")
                p2 = _parse_person_dict(parsed.get("person_2"), default_bbox_2, "person_2")

    chosen_ts, raw_frame_jpeg = extracted[chosen_idx]
    annotated_jpeg = render_annotated_keyframe(raw_frame_jpeg, p1.bbox_norm, p2.bbox_norm)
    crop_1_jpeg = crop_athlete_portrait(raw_frame_jpeg, p1.bbox_norm)
    crop_2_jpeg = crop_athlete_portrait(raw_frame_jpeg, p2.bbox_norm)

    safe_prefix = _safe_asset_key(asset_prefix)
    raw_key = save_identity_asset(settings, f"{safe_prefix}_raw", raw_frame_jpeg)
    keyframe_key = save_identity_asset(settings, f"{safe_prefix}_keyframe", annotated_jpeg)
    crop1_key = save_identity_asset(settings, f"{safe_prefix}_p1", crop_1_jpeg)
    crop2_key = save_identity_asset(settings, f"{safe_prefix}_p2", crop_2_jpeg)

    p1 = p1.model_copy(update={"crop_asset_key": crop1_key})
    p2 = p2.model_copy(update={"crop_asset_key": crop2_key})

    return IdentityDiscoveryResult(
        keyframe_sec=chosen_ts,
        video_duration_sec=round(total_dur, 1),
        candidate_timestamps=compute_candidate_timestamps(total_dur),
        keyframe_asset_key=keyframe_key,
        raw_keyframe_asset_key=raw_key,
        detected_uniform=detected_uniform,
        detected_belt=detected_belt,
        is_official_match=is_official,
        num_pairs_visible=num_pairs,
        multi_pair_detected=num_pairs >= 2,
        person_1=p1,
        person_2=p2,
    )


def recalculate_match_after_swap(
    match: dict[str, Any],
    *,
    mode: Literal["whole_match", "from_timestamp", "confirm_only"] = "whole_match",
    from_timestamp_sec: float = 0.0,
    athlete_a_name: str | None = None,
    athlete_b_name: str | None = None,
    confirm_identity: bool = False,
) -> dict[str, Any]:
    """Deterministically swap Athlete A/B (whole match or from a timestamp onward) and recompute scores."""
    updated = dict(match)
    ath_a = dict(updated.get("athlete_a") or {"name": "Athlete A", "belt": "white", "gi": "white"})
    ath_b = dict(updated.get("athlete_b") or {"name": "Athlete B", "belt": "white", "gi": "blue"})

    if mode == "whole_match":
        ath_a, ath_b = ath_b, ath_a
        # Keep avatar URLs aligned with their swapped crop keys
        match_id = str(updated.get("id") or "")
        if match_id and ath_a.get("crop_asset_key"):
            ath_a["avatar_url"] = f"/api/matches/{match_id}/athlete-crop/a"
        if match_id and ath_b.get("crop_asset_key"):
            ath_b["avatar_url"] = f"/api/matches/{match_id}/athlete-crop/b"

    if athlete_a_name is not None and athlete_a_name.strip():
        ath_a["name"] = athlete_a_name.strip()[:120]
    if athlete_b_name is not None and athlete_b_name.strip():
        ath_b["name"] = athlete_b_name.strip()[:120]

    updated["athlete_a"] = ath_a
    updated["athlete_b"] = ath_b
    if confirm_identity:
        updated["identity_needs_confirm"] = False

    ruleset = str(updated.get("ruleset") or "ibjjf_v6").lower()
    is_adcc = ruleset == "adcc"
    is_sparring = ruleset == "sparring"

    raw_events = list(updated.get("events") or [])
    sorted_events = sorted(raw_events, key=lambda e: float(e.get("video_sec") or 0.0))
    pts_a = adv_a = pen_a = pts_b = adv_b = pen_b = 0
    finish_winner: str | None = None
    recalculated: list[dict[str, Any]] = []

    for idx, raw_ev in enumerate(sorted_events):
        ev = dict(raw_ev)
        ev_sec = float(ev.get("video_sec") or 0.0)
        actor = "B" if str(ev.get("actor") or "A").upper() == "B" else "A"
        should_flip = mode == "whole_match" or (mode == "from_timestamp" and ev_sec >= float(from_timestamp_sec))
        if should_flip:
            actor = "B" if actor == "A" else "A"
            if ev.get("identity_confidence") == "low":
                ev["identity_confidence"] = "high"

        call = str(ev.get("call") or "").upper()
        pts_m = re.search(r"([+-]?\d+)\s*PTS", call)
        adv_m = re.search(r"([+-]?\d+)\s*ADV", call)
        pen_m = re.search(r"([+-]?\d+)\s*PEN", call)
        add_pts = 0 if is_sparring else (int(pts_m.group(1)) if pts_m else 0)
        add_adv = 0 if (is_adcc or is_sparring) else (int(adv_m.group(1)) if adv_m else 0)
        add_pen = 0 if is_sparring else (int(pen_m.group(1)) if pen_m else 0)
        if is_adcc and add_pen > 0:
            add_pts -= add_pen

        if actor == "A":
            pts_a += add_pts
            adv_a += add_adv
            pen_a += add_pen
        else:
            pts_b += add_pts
            adv_b += add_adv
            pen_b += add_pen

        if ev.get("is_finish"):
            finish_winner = actor

        ev["id"] = str(ev.get("id") or f"ev-{idx + 1}")
        ev["actor"] = actor
        ev["pts_a"] = pts_a
        ev["adv_a"] = adv_a
        ev["pen_a"] = pen_a
        ev["pts_b"] = pts_b
        ev["adv_b"] = adv_b
        ev["pen_b"] = pen_b
        recalculated.append(ev)

    updated["events"] = recalculated

    if finish_winner in ("A", "B"):
        updated["winner"] = finish_winner
    elif (pts_a, adv_a, -pen_a) > (pts_b, adv_b, -pen_b):
        updated["winner"] = "A"
    elif (pts_b, adv_b, -pen_b) > (pts_a, adv_a, -pen_a):
        updated["winner"] = "B"

    cs = updated.get("coach_summary")
    if isinstance(cs, dict):
        cs_new = dict(cs)
        if mode == "whole_match":
            old_a = cs_new.get("athlete_a")
            old_b = cs_new.get("athlete_b")
            if isinstance(old_a, dict) and isinstance(old_b, dict):
                cs_new["athlete_a"] = {**old_b, "name": ath_a["name"]}
                cs_new["athlete_b"] = {**old_a, "name": ath_b["name"]}
        else:
            if isinstance(cs_new.get("athlete_a"), dict):
                cs_new["athlete_a"] = {**cs_new["athlete_a"], "name": ath_a["name"]}
            if isinstance(cs_new.get("athlete_b"), dict):
                cs_new["athlete_b"] = {**cs_new["athlete_b"], "name": ath_b["name"]}
        updated["coach_summary"] = cs_new

    return updated
