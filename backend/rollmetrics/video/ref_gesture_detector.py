"""IBJJF Rulebook v6.1 Referee Body and Hand Gesture Recognition module.

Strictly scoped to `Ref-Visible` (tournament) mode (`allow_referee_signals=True`).
When `allow_referee_signals=False` (`No-Ref` / masked mode), all prompt builders return
empty strings, Stage-0 wristband grounding short-circuits without vision calls, video
scanning returns an empty list, and reconciliation returns pure biomechanical events
untouched.
"""

from __future__ import annotations

import base64
import importlib.util
import logging
import math
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text, extract_interaction_usage
from rollmetrics.rules.schema import AthleteId, EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.video.global_var_scorer import (
    IdentityAnchorCard,
    _detect_green_yellow_from_text,
    _extract_cropped_frame,
)
from rollmetrics.video.motion_pause_scorer import (
    POINT_SCORING_KINDS,
    _call_with_transient_retries,
    find_media_binary,
)

logger = logging.getLogger(__name__)


class RefGestureKind(str, Enum):
    """Official IBJJF Rulebook v6.1/v6.2 (+ 2027 updates) center referee gestures."""

    TWO_FINGERS_VERTICAL = "two_fingers_vertical"
    THREE_FINGERS_VERTICAL = "three_fingers_vertical"
    FOUR_FINGERS_VERTICAL = "four_fingers_vertical"
    POINT_DEDUCTION = "point_deduction"
    ARM_HORIZONTAL_ADVANTAGE = "arm_horizontal_advantage"
    PAROU_STOP = "parou_stop"
    PENALTY_FIST = "penalty_fist"
    DOUBLE_STALLING = "double_stalling"
    MATCH_END_X_ARMS = "match_end_x_arms"
    HAND_RAISE_WINNER = "hand_raise_winner"
    REF_OCCLUDED = "ref_occluded"
    NONE = "none"


REF_GESTURE_KIND_VALUES: list[str] = [kind.value for kind in RefGestureKind]

SignalingArm = Literal["wristband", "bare", "right", "left", "both", "none"]


class RefGestureSpec(BaseModel):
    """Rulebook metadata for a single IBJJF v6.1 referee gesture."""

    kind: RefGestureKind
    points: int = 0
    advantages: int = 0
    penalties: int = 0
    expected_fingers: int | None = None
    arm_orientation: Literal["vertical", "horizontal", "crossed", "raised_hold", "none"] = "none"
    compatible_event_kinds: tuple[EventKind, ...] = ()
    rule_article: str = ""
    description: str = ""


IBJJF_REF_GESTURE_DICTIONARY: dict[RefGestureKind, RefGestureSpec] = {
    RefGestureKind.TWO_FINGERS_VERTICAL: RefGestureSpec(
        kind=RefGestureKind.TWO_FINGERS_VERTICAL,
        points=2,
        expected_fingers=2,
        arm_orientation="vertical",
        compatible_event_kinds=(EventKind.TAKEDOWN, EventKind.SWEEP, EventKind.KNEE_ON_BELLY),
        rule_article="IBJJF v6.1 Art. 1.3 & 4.1",
        description="Two fingers raised vertically above shoulder (+2 pts: takedown, sweep, knee on belly).",
    ),
    RefGestureKind.THREE_FINGERS_VERTICAL: RefGestureSpec(
        kind=RefGestureKind.THREE_FINGERS_VERTICAL,
        points=3,
        expected_fingers=3,
        arm_orientation="vertical",
        compatible_event_kinds=(EventKind.GUARD_PASS,),
        rule_article="IBJJF v6.1 Art. 1.3 & 4.2",
        description="Three fingers raised vertically above shoulder (+3 pts: guard pass).",
    ),
    RefGestureKind.FOUR_FINGERS_VERTICAL: RefGestureSpec(
        kind=RefGestureKind.FOUR_FINGERS_VERTICAL,
        points=4,
        expected_fingers=4,
        arm_orientation="vertical",
        compatible_event_kinds=(EventKind.MOUNT, EventKind.BACK_CONTROL),
        rule_article="IBJJF v6.1 Art. 1.4.1 & 4.3-4.4 (p.11)",
        description="One arm bent ~90 deg at shoulder height with 4 fingers raised vertically (+4 pts: mount or back control).",
    ),
    RefGestureKind.POINT_DEDUCTION: RefGestureSpec(
        kind=RefGestureKind.POINT_DEDUCTION,
        points=0,
        arm_orientation="vertical",
        compatible_event_kinds=(),
        rule_article="IBJJF v6.1 Art. 1.4.1 (p.11)",
        description="One arm bent ~90 deg at shoulder height with flat open palm facing sideways to cancel/deduct points.",
    ),
    RefGestureKind.ARM_HORIZONTAL_ADVANTAGE: RefGestureSpec(
        kind=RefGestureKind.ARM_HORIZONTAL_ADVANTAGE,
        advantages=1,
        arm_orientation="horizontal",
        compatible_event_kinds=(EventKind.ADVANTAGE,),
        rule_article="IBJJF v6.1 Art. 1.4.1 & 5.1 (p.10)",
        description="Single arm extended straight horizontally parallel to mat, palm down (+1 advantage).",
    ),
    RefGestureKind.PAROU_STOP: RefGestureSpec(
        kind=RefGestureKind.PAROU_STOP,
        arm_orientation="horizontal",
        compatible_event_kinds=(),
        rule_article="IBJJF v6.1 Art. 1.4.1 (p.8)",
        description="Both arms extended straight horizontally at shoulder height (T-pose) to stop/pause the match (PAROU!).",
    ),
    RefGestureKind.PENALTY_FIST: RefGestureSpec(
        kind=RefGestureKind.PENALTY_FIST,
        penalties=1,
        arm_orientation="vertical",
        compatible_event_kinds=(EventKind.MINOR_FOUL,),
        rule_article="IBJJF v6.1 Art. 1.3 & 6.3",
        description="Closed fist or circular hand wave + point to penalized athlete (minor foul / stalling).",
    ),
    RefGestureKind.DOUBLE_STALLING: RefGestureSpec(
        kind=RefGestureKind.DOUBLE_STALLING,
        penalties=1,
        arm_orientation="vertical",
        compatible_event_kinds=(EventKind.DOUBLE_STALLING,),
        rule_article="IBJJF v6.1 Art. 6.3.2",
        description="Both arms/hands indicate simultaneous stalling penalty to both athletes.",
    ),
    RefGestureKind.MATCH_END_X_ARMS: RefGestureSpec(
        kind=RefGestureKind.MATCH_END_X_ARMS,
        arm_orientation="crossed",
        compatible_event_kinds=(EventKind.SUBMISSION, EventKind.SERIOUS_FOUL),
        rule_article="IBJJF v6.1 Art. 1.3 & 2.1",
        description="Arms crossed overhead in an X to stop the match permanently (submission or DQ).",
    ),
    RefGestureKind.HAND_RAISE_WINNER: RefGestureSpec(
        kind=RefGestureKind.HAND_RAISE_WINNER,
        arm_orientation="raised_hold",
        compatible_event_kinds=(),
        rule_article="IBJJF v6.1 Art. 1.3",
        description="Referee raises the winning athlete's wrist at match end.",
    ),
    RefGestureKind.REF_OCCLUDED: RefGestureSpec(
        kind=RefGestureKind.REF_OCCLUDED,
        arm_orientation="none",
        compatible_event_kinds=(),
        rule_article="Fallback",
        description="Foreground center referee is out of frame, blocked, or hands are unreadable.",
    ),
    RefGestureKind.NONE: RefGestureSpec(
        kind=RefGestureKind.NONE,
        arm_orientation="none",
        compatible_event_kinds=(),
        rule_article="None",
        description="Foreground center referee is visible and makes no scoring or stoppage gesture.",
    ),
}

POINT_GESTURE_KINDS: frozenset[RefGestureKind] = frozenset(
    {
        RefGestureKind.TWO_FINGERS_VERTICAL,
        RefGestureKind.THREE_FINGERS_VERTICAL,
        RefGestureKind.FOUR_FINGERS_VERTICAL,
    }
)


class RefGestureSignal(BaseModel):
    """Structured observation of a foreground center referee gesture."""

    kind: RefGestureKind = RefGestureKind.NONE
    timestamp_sec: float = Field(default=0.0, ge=0.0)
    signaling_arm: SignalingArm = "none"
    assigned_actor: AthleteId | None = None
    finger_count: int | None = Field(default=None, ge=0, le=5)
    referee_visible: bool = True
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    notes: str = ""

    @property
    def spec(self) -> RefGestureSpec:
        return IBJJF_REF_GESTURE_DICTIONARY[self.kind]

    @property
    def is_actionable(self) -> bool:
        return self.referee_visible and self.kind not in (
            RefGestureKind.NONE,
            RefGestureKind.REF_OCCLUDED,
        )

    @property
    def has_consistent_finger_count(self) -> bool:
        expected = self.spec.expected_fingers
        if expected is None or self.finger_count is None:
            return True
        return self.finger_count == expected


class RefWristbandAnchor(BaseModel):
    """Stage-0 lock mapping the center referee's Green/Yellow wristband arm to Athlete A or B."""

    wristband_arm: Literal["right", "left", "unknown"] = "right"
    wristband_color: str = "green_yellow"
    wristband_athlete: Literal["A", "B", "unknown"] = "unknown"
    bare_arm: Literal["left", "right", "unknown"] = "left"
    bare_arm_athlete: Literal["A", "B", "unknown"] = "unknown"
    referee_attire: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: Literal["metadata", "identity_card", "vision", "disabled", "fallback"] = "fallback"
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0

    @property
    def is_locked(self) -> bool:
        return (
            self.wristband_athlete in ("A", "B")
            and self.bare_arm_athlete in ("A", "B")
            and self.wristband_athlete != self.bare_arm_athlete
        )

    def resolve_actor_for_arm(self, arm: str) -> AthleteId | None:
        """Resolves which athlete corresponds to the referee's signaling arm."""
        if not self.is_locked:
            return None
        norm = (arm or "").strip().lower()
        if norm == "wristband":
            return AthleteId(self.wristband_athlete)
        if norm == "bare":
            return AthleteId(self.bare_arm_athlete)
        if norm in ("right", "left"):
            if norm == self.wristband_arm:
                return AthleteId(self.wristband_athlete)
            if norm == self.bare_arm:
                return AthleteId(self.bare_arm_athlete)
        return None


class HandFingerCountResult(BaseModel):
    """Output of deterministic 21-landmark hand finger counting."""

    finger_count: int = Field(default=0, ge=0, le=5)
    extended_fingers: tuple[str, ...] = ()
    gesture_kind: RefGestureKind = RefGestureKind.NONE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class RefArmPostureResult(BaseModel):
    """Output of deterministic MediaPipe pose arm-angle classification."""

    posture: Literal["vertical_raise", "horizontal_extend", "crossed_overhead_x", "neutral", "occluded"]
    signaling_arm: SignalingArm = "none"
    gesture_hint: RefGestureKind = RefGestureKind.NONE
    right_arm_angle_deg: float | None = None
    left_arm_angle_deg: float | None = None
    wrist_box_norm: tuple[float, float, float, float] | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class WristbandHsvResult(BaseModel):
    """Output of HSV Green/Yellow wristband detection around a raised referee wrist."""

    has_green_yellow_wristband: bool = False
    green_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    yellow_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    combined_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class GestureReconciliationResult(BaseModel):
    """Deterministic output of reconciling a referee gesture with a biomechanical event."""

    event: RawObservedEvent | None = None
    status: Literal[
        "referee_disabled",
        "biomechanics_fallback",
        "corroborated",
        "actor_corrected",
        "points_upgraded",
        "points_reconciled",
        "downgraded_to_advantage",
        "gesture_promoted",
        "terminal_confirmed",
        "winner_declared",
    ]
    used_referee_signal: bool = False
    declared_winner: AthleteId | None = None
    reason: str = ""


REF_WRISTBAND_GROUNDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "wristband_arm": {"type": "string", "enum": ["right", "left", "unknown"]},
        "wristband_athlete": {"type": "string", "enum": ["A", "B", "unknown"]},
        "referee_attire": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["wristband_arm", "wristband_athlete", "referee_attire", "confidence"],
}

REF_GESTURE_VAR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "referee_visible": {"type": "boolean"},
        "gesture_kind": {"type": "string", "enum": REF_GESTURE_KIND_VALUES},
        "signaling_arm": {
            "type": "string",
            "enum": ["wristband", "bare", "right", "left", "both", "none"],
        },
        "assigned_actor": {"type": "string", "enum": ["A", "B", "none"]},
        "finger_count": {"type": "integer"},
        "gesture_timestamp_sec": {"type": "number"},
        "confidence": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": [
        "referee_visible",
        "gesture_kind",
        "signaling_arm",
        "assigned_actor",
        "gesture_timestamp_sec",
        "confidence",
    ],
}


def _other_athlete(athlete: Literal["A", "B"]) -> Literal["A", "B"]:
    return "B" if athlete == "A" else "A"


def _opposite_arm(arm: Literal["right", "left", "unknown"]) -> Literal["left", "right", "unknown"]:
    if arm == "right":
        return "left"
    if arm == "left":
        return "right"
    return "unknown"


def _extract_xy(landmark: Any) -> tuple[float, float]:
    """Normalizes a landmark object, dict, or tuple into `(x, y)` floats."""
    if isinstance(landmark, dict):
        return float(landmark["x"]), float(landmark["y"])
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        return float(landmark.x), float(landmark.y)
    return float(landmark[0]), float(landmark[1])


def _dist2d(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def count_extended_fingers(
    hand_landmarks: Sequence[Any],
    *,
    tip_above_pip_margin: float = 0.015,
    wrist_dist_ratio: float = 1.10,
) -> HandFingerCountResult:
    """Deterministically counts extended fingers from a 21-point MediaPipe hand landmark list.

    Classifies IBJJF vertical hand signals:
    - 2 extended fingers -> `TWO_FINGERS_VERTICAL` (+2 pts)
    - 3 extended fingers -> `THREE_FINGERS_VERTICAL` (+3 pts)
    - 4 extended fingers -> `FOUR_FINGERS_VERTICAL` (+4 pts)
    - 0 extended fingers (closed fist) -> `PENALTY_FIST`
    - 1 or 5 extended fingers -> `NONE`
    """
    if len(hand_landmarks) < 21:
        return HandFingerCountResult(
            finger_count=0,
            extended_fingers=(),
            gesture_kind=RefGestureKind.REF_OCCLUDED,
            confidence=0.0,
        )

    pts = [_extract_xy(lm) for lm in hand_landmarks[:21]]
    wrist = pts[0]
    index_mcp = pts[5]
    pinky_mcp = pts[17]

    extended: list[str] = []

    # Thumb extension check: tip moves clearly away from both pinky MCP and index MCP.
    thumb_ip = pts[3]
    thumb_tip = pts[4]
    palm_scale = max(1e-4, _dist2d(wrist, index_mcp))
    if (
        _dist2d(thumb_tip, pinky_mcp) > _dist2d(thumb_ip, pinky_mcp) * 1.15
        and _dist2d(thumb_tip, index_mcp) > palm_scale * 0.55
    ):
        extended.append("thumb")

    # Orientation-invariant palm axis (wrist -> middle MCP) so tilted raised hands still resolve cleanly.
    mid_mcp = pts[9]
    ax = mid_mcp[0] - wrist[0]
    ay = mid_mcp[1] - wrist[1]
    alen = math.hypot(ax, ay)
    if alen > 1e-4 and ay <= alen * 0.35:
        ux, uy = ax / alen, ay / alen
    else:
        ux, uy = 0.0, -1.0

    finger_triplets: tuple[tuple[str, int, int], ...] = (
        ("index", 6, 8),
        ("middle", 10, 12),
        ("ring", 14, 16),
        ("pinky", 18, 20),
    )
    for name, pip_idx, tip_idx in finger_triplets:
        pip = pts[pip_idx]
        tip = pts[tip_idx]
        tip_along_palm = ((tip[0] - pip[0]) * ux + (tip[1] - pip[1]) * uy) > tip_above_pip_margin
        farther_from_wrist = _dist2d(wrist, tip) > (_dist2d(wrist, pip) * wrist_dist_ratio)
        if tip_along_palm and farther_from_wrist:
            extended.append(name)

    count = len(extended)
    kind_map: dict[int, RefGestureKind] = {
        0: RefGestureKind.PENALTY_FIST,
        2: RefGestureKind.TWO_FINGERS_VERTICAL,
        3: RefGestureKind.THREE_FINGERS_VERTICAL,
        4: RefGestureKind.FOUR_FINGERS_VERTICAL,
    }
    gesture_kind = kind_map.get(count, RefGestureKind.NONE)
    conf = 0.88 if gesture_kind != RefGestureKind.NONE else 0.50
    return HandFingerCountResult(
        finger_count=count,
        extended_fingers=tuple(extended),
        gesture_kind=gesture_kind,
        confidence=conf,
    )


def _wrist_crop_box(
    wrist: tuple[float, float],
    shoulder_width: float,
    radius_scale: float = 0.65,
) -> tuple[float, float, float, float]:
    radius = max(0.06, min(0.22, shoulder_width * radius_scale))
    x1 = max(0.0, wrist[0] - radius)
    y1 = max(0.0, wrist[1] - radius)
    x2 = min(1.0, wrist[0] + radius)
    y2 = min(1.0, wrist[1] + radius)
    return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))


def classify_ref_arm_posture(
    pose_landmarks: Sequence[Any],
    *,
    vertical_angle_deg: float = 48.0,
    horizontal_max_angle_deg: float = 25.0,
    layout: Literal["mediapipe33", "coco17"] = "mediapipe33",
) -> RefArmPostureResult:
    """Classifies center referee arm posture against IBJJF Rulebook v6.1/v6.2 photos (pp. 8-11).

    Supports both MediaPipe 33-point (`layout="mediapipe33"`) and COCO-17 / RTMW-133
    (`layout="coco17"`) pose skeletons.

    Detects:
    - `crossed_overhead_x`: both arms raised overhead and crossed (`MATCH_END_X_ARMS`, p.10)
    - `vertical_raise`: single or dual vertical forearm raise, including the official IBJJF
      90-degree bent-elbow scoring/penalty pose (elbow near shoulder, forearm vertical UP, pp.9-11)
    - `horizontal_extend`: single arm extended straight horizontally (`ARM_HORIZONTAL_ADVANTAGE`, p.10)
      or both arms extended horizontally in a T-pose (`PAROU_STOP`, p.8)
    - `neutral`: resting posture (including downward waist-level gi-adjust / 2027 calm-down gestures)
    - `occluded`: insufficient landmarks
    """
    if len(pose_landmarks) < 17:
        return RefArmPostureResult(
            posture="occluded",
            signaling_arm="none",
            gesture_hint=RefGestureKind.REF_OCCLUDED,
            confidence=0.0,
        )

    if layout == "coco17":
        ls = _extract_xy(pose_landmarks[5])
        rs = _extract_xy(pose_landmarks[6])
        le = _extract_xy(pose_landmarks[7])
        re = _extract_xy(pose_landmarks[8])
        lw = _extract_xy(pose_landmarks[9])
        rw = _extract_xy(pose_landmarks[10])
    else:
        ls = _extract_xy(pose_landmarks[11])
        rs = _extract_xy(pose_landmarks[12])
        le = _extract_xy(pose_landmarks[13])
        re = _extract_xy(pose_landmarks[14])
        lw = _extract_xy(pose_landmarks[15])
        rw = _extract_xy(pose_landmarks[16])

    shoulder_w = max(0.05, _dist2d(ls, rs))

    def _arm_metrics(
        shoulder: tuple[float, float],
        elbow: tuple[float, float],
        wrist: tuple[float, float],
    ) -> tuple[float, float, float, float, float]:
        dx = abs(wrist[0] - shoulder[0])
        dy = shoulder[1] - wrist[1]  # positive means wrist is above shoulder
        angle = math.degrees(math.atan2(dy, max(dx, 1e-6)))
        f_dx = abs(wrist[0] - elbow[0])
        f_dy = elbow[1] - wrist[1]  # positive means wrist is above elbow
        forearm_angle = math.degrees(math.atan2(f_dy, max(f_dx, 1e-6)))
        return angle, dx, dy, forearm_angle, f_dy

    left_angle, left_dx, left_dy, left_f_angle, left_f_dy = _arm_metrics(ls, le, lw)
    right_angle, right_dx, right_dy, right_f_angle, right_f_dy = _arm_metrics(rs, re, rw)

    # Check if elbows are distinct valid joints (not collapsed placeholder points)
    left_elbow_valid = _dist2d(le, ls) >= shoulder_w * 0.20 and _dist2d(le, lw) >= shoulder_w * 0.20
    right_elbow_valid = _dist2d(re, rs) >= shoulder_w * 0.20 and _dist2d(re, rw) >= shoulder_w * 0.20

    # 1. Crossed forearms X (DQ / Match End, Rulebook p.10 & IBJJF Video 16 Gesture 6):
    # Both wrists raised above shoulder height and brought inward/crossed in front of face/head
    # (never side-profile overlap or waist/chest-level gi-adjust).
    raw_sh_dx = abs(ls[0] - rs[0])
    left_high = left_dy >= shoulder_w * 0.10
    right_high = right_dy >= shoulder_w * 0.10
    left_up = left_angle >= 35.0 and left_dy >= shoulder_w * 0.25
    right_up = right_angle >= 35.0 and right_dy >= shoulder_w * 0.25
    crossed_order = (lw[0] - rw[0]) * (ls[0] - rs[0]) <= 0.0
    wrists_close = abs(lw[0] - rw[0]) <= shoulder_w * 0.45
    wrists_inward_x = abs(lw[0] - rw[0]) <= shoulder_w * 0.72
    # Note: when arms cross in front of face/chest toward the camera, upper arms foreshorten
    # so we only check that wrists are at/above elbows (not requiring un-foreshortened upper arms).
    both_forearms_up = left_f_dy >= shoulder_w * 0.10 and right_f_dy >= shoulder_w * 0.10
    if raw_sh_dx >= 0.035 and (
        (left_up and right_up and (crossed_order or wrists_close))
        or (left_high and right_high and both_forearms_up and (crossed_order or wrists_inward_x))
    ):
        return RefArmPostureResult(
            posture="crossed_overhead_x",
            signaling_arm="both",
            gesture_hint=RefGestureKind.MATCH_END_X_ARMS,
            right_arm_angle_deg=round(right_angle, 1),
            left_arm_angle_deg=round(left_angle, 1),
            wrist_box_norm=None,
            confidence=0.90,
        )

    # 2. IBJJF Scoring / Penalty vertical raise (Rulebook pp.9-11):
    # Matches either a straight overhead raise OR the official 90-degree bent-elbow pose
    # (elbow out near shoulder height, forearm pointing vertically UP, wrist near/above shoulder).
    left_bent_raise = (
        left_elbow_valid
        and left_f_angle >= 48.0
        and left_f_dy >= shoulder_w * 0.30
        and left_dy >= shoulder_w * 0.12
    )
    right_bent_raise = (
        right_elbow_valid
        and right_f_angle >= 48.0
        and right_f_dy >= shoulder_w * 0.30
        and right_dy >= shoulder_w * 0.12
    )
    left_vertical = (left_angle >= vertical_angle_deg and left_dy >= shoulder_w * 0.35) or left_bent_raise
    right_vertical = (right_angle >= vertical_angle_deg and right_dy >= shoulder_w * 0.35) or right_bent_raise
    if left_vertical or right_vertical:
        if right_vertical and not left_vertical:
            arm: SignalingArm = "right"
            box = _wrist_crop_box(rw, shoulder_w)
        elif left_vertical and not right_vertical:
            arm = "left"
            box = _wrist_crop_box(lw, shoulder_w)
        else:
            arm = "both"
            box = _wrist_crop_box(rw if right_dy >= left_dy else lw, shoulder_w)
        return RefArmPostureResult(
            posture="vertical_raise",
            signaling_arm=arm,
            gesture_hint=RefGestureKind.NONE,
            right_arm_angle_deg=round(right_angle, 1),
            left_arm_angle_deg=round(left_angle, 1),
            wrist_box_norm=box,
            confidence=0.86,
        )

    # 3. Horizontal extend: single arm = Advantage (p.10), BOTH arms = PAROU! Stop (p.8)
    left_horiz = (
        abs(left_angle) <= horizontal_max_angle_deg
        and left_dx >= shoulder_w * 0.60
        and (not left_elbow_valid or left_f_angle < 42.0)
    )
    right_horiz = (
        abs(right_angle) <= horizontal_max_angle_deg
        and right_dx >= shoulder_w * 0.60
        and (not right_elbow_valid or right_f_angle < 42.0)
    )
    if left_horiz or right_horiz:
        if right_horiz and not left_horiz:
            h_arm: SignalingArm = "right"
            h_box = _wrist_crop_box(rw, shoulder_w)
            h_hint = RefGestureKind.ARM_HORIZONTAL_ADVANTAGE
        elif left_horiz and not right_horiz:
            h_arm = "left"
            h_box = _wrist_crop_box(lw, shoulder_w)
            h_hint = RefGestureKind.ARM_HORIZONTAL_ADVANTAGE
        else:
            h_arm = "both"
            h_box = _wrist_crop_box(rw, shoulder_w)
            h_hint = RefGestureKind.PAROU_STOP
        return RefArmPostureResult(
            posture="horizontal_extend",
            signaling_arm=h_arm,
            gesture_hint=h_hint,
            right_arm_angle_deg=round(right_angle, 1),
            left_arm_angle_deg=round(left_angle, 1),
            wrist_box_norm=h_box,
            confidence=0.85,
        )

    return RefArmPostureResult(
        posture="neutral",
        signaling_arm="none",
        gesture_hint=RefGestureKind.NONE,
        right_arm_angle_deg=round(right_angle, 1),
        left_arm_angle_deg=round(left_angle, 1),
        wrist_box_norm=None,
        confidence=0.70,
    )


def detect_green_yellow_wristband_hsv(
    wrist_crop_rgb: np.ndarray | Image.Image,
    *,
    min_green_yellow_ratio: float = 0.08,
) -> WristbandHsvResult:
    """Detects an IBJJF Green/Yellow referee wristband in an RGB wrist crop using vectorized HSV."""
    arr = np.asarray(wrist_crop_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return WristbandHsvResult()

    rgb = arr[:, :, :3]
    if float(rgb.max()) > 1.0:
        rgb = rgb / 255.0

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    hue = np.zeros_like(cmax)
    nonzero = delta > 1e-6
    r_max = nonzero & (cmax == r)
    g_max = nonzero & (cmax == g) & ~r_max
    b_max = nonzero & ~r_max & ~g_max

    hue[r_max] = (60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0))
    hue[g_max] = (60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0))
    hue[b_max] = (60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0))

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    val = cmax

    vivid = (sat >= 0.35) & (val >= 0.25)
    yellow_mask = vivid & (hue >= 40.0) & (hue < 72.0)
    green_mask = vivid & (hue >= 72.0) & (hue <= 165.0)

    total_px = float(cmax.size)
    yellow_ratio = float(yellow_mask.sum()) / total_px
    green_ratio = float(green_mask.sum()) / total_px
    combined_ratio = min(1.0, yellow_ratio + green_ratio)
    # Require both green and yellow hues so solid yellow IBJJF mat borders never false-positive
    detected = (
        combined_ratio >= min_green_yellow_ratio
        and green_ratio >= 0.015
        and yellow_ratio >= 0.015
    )
    conf = min(0.98, combined_ratio / max(min_green_yellow_ratio, 1e-4) * 0.55) if detected else 0.0

    return WristbandHsvResult(
        has_green_yellow_wristband=detected,
        green_ratio=round(green_ratio, 4),
        yellow_ratio=round(yellow_ratio, 4),
        combined_ratio=round(combined_ratio, 4),
        confidence=round(conf, 3),
    )


def is_mediapipe_available() -> bool:
    """Returns True when the optional `mediapipe` package is importable."""
    return importlib.util.find_spec("mediapipe") is not None


def _select_standing_referee_pose(pose_list: Sequence[Sequence[Any]]) -> Sequence[Any] | None:
    """Picks the most upright standing person (foreground referee) among multi-person poses."""
    if not pose_list:
        return None
    best_pose: Sequence[Any] | None = None
    best_score = -1.0
    for lms in pose_list:
        if len(lms) <= 24:
            continue
        sh_y = 0.5 * (float(lms[11].y) + float(lms[12].y))
        hip_y = 0.5 * (float(lms[23].y) + float(lms[24].y))
        sh_x = 0.5 * (float(lms[11].x) + float(lms[12].x))
        hip_x = 0.5 * (float(lms[23].x) + float(lms[24].x))
        dy = hip_y - sh_y
        dx = abs(hip_x - sh_x)
        if dy <= 0.03:
            continue
        upright_ratio = dy / max(0.02, dx + 0.02)
        score = dy * min(4.0, upright_ratio) + max(0.0, 0.5 - sh_y) * 0.25
        if score > best_score:
            best_score = score
            best_pose = lms
    return best_pose or pose_list[0]


def _default_mediapipe_model_paths() -> tuple[Path | None, Path | None]:
    """Auto-discovers downloaded MediaPipe PoseLandmarker and HandLandmarker .task bundles."""
    repo_root = Path(__file__).resolve().parents[3]
    mp_dir = repo_root / "data" / "runtime" / "models" / "mediapipe"
    pose_p = mp_dir / "pose_landmarker_full.task"
    hand_p = mp_dir / "hand_landmarker.task"
    return (pose_p if pose_p.is_file() else None, hand_p if hand_p.is_file() else None)


def create_mediapipe_ref_detectors(
    *,
    pose_model_path: Path | None = None,
    hand_model_path: Path | None = None,
) -> tuple[
    Callable[[np.ndarray], Sequence[Any] | None] | None,
    Callable[[np.ndarray], Sequence[Any] | None] | None,
]:
    """Creates optional MediaPipe PoseLandmarker and HandLandmarker callables when installed.

    Gracefully returns `(None, None)` when `mediapipe` is absent or model files are missing.
    """
    if not is_mediapipe_available():
        return None, None

    import mediapipe as mp  # type: ignore[import-not-found]
    from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
    from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import-not-found]

    default_pose, default_hand = _default_mediapipe_model_paths()
    resolved_pose = pose_model_path if pose_model_path is not None else default_pose
    resolved_hand = hand_model_path if hand_model_path is not None else default_hand

    pose_fn: Callable[[np.ndarray], Sequence[Any] | None] | None = None
    hand_fn: Callable[[np.ndarray], Sequence[Any] | None] | None = None

    if resolved_pose is not None and resolved_pose.is_file():
        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_pose)),
            num_poses=4,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
        )
        pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)

        def _detect_pose(frame_rgb: np.ndarray) -> Sequence[Any] | None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
            res = pose_landmarker.detect(mp_img)
            return _select_standing_referee_pose(res.pose_landmarks) if res.pose_landmarks else None

        pose_fn = _detect_pose

    if resolved_hand is not None and resolved_hand.is_file():
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_hand)),
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
        )
        hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)

        def _detect_hand(crop_rgb: np.ndarray) -> Sequence[Any] | None:
            # Upscale tiny wide-mat hand crops so MediaPipe HandLandmarker gets crisp finger geometry
            arr = np.ascontiguousarray(crop_rgb)
            if arr.ndim == 3 and min(arr.shape[0], arr.shape[1]) < 224 and min(arr.shape[0], arr.shape[1]) > 0:
                im = Image.fromarray(arr).resize((256, 256), Image.Resampling.BICUBIC)
                arr = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
            res = hand_landmarker.detect(mp_img)
            return res.hand_landmarks[0] if res.hand_landmarks else None

        hand_fn = _detect_hand

    return pose_fn, hand_fn


def _crop_norm_box(frame_rgb: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    x1 = max(0, min(w - 1, int(box[0] * w)))
    y1 = max(0, min(h - 1, int(box[1] * h)))
    x2 = max(x1 + 1, min(w, int(box[2] * w)))
    y2 = max(y1 + 1, min(h, int(box[3] * h)))
    return frame_rgb[y1:y2, x1:x2]


def _sample_video_frames_rgb(
    video_path: Path,
    sample_fps: float,
    start_sec: float,
    end_sec: float | None,
) -> list[tuple[float, np.ndarray]]:
    """Extracts RGB frames at `sample_fps` via ffmpeg + Pillow."""
    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return []

    fps = max(0.2, float(sample_fps))
    with tempfile.TemporaryDirectory(prefix="rm_ref_scan_") as tmp:
        out_pattern = str(Path(tmp) / "frame_%05d.jpg")
        cmd = [ffmpeg, "-y", "-ss", f"{max(0.0, float(start_sec)):.2f}", "-i", str(video_path)]
        if end_sec is not None and end_sec > start_sec:
            cmd.extend(["-t", f"{float(end_sec) - float(start_sec):.2f}"])
        cmd.extend(["-vf", f"fps={fps:.3f}", "-q:v", "3", out_pattern])
        proc = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        if proc.returncode != 0:
            return []
        frames: list[tuple[float, np.ndarray]] = []
        for idx, fp in enumerate(sorted(Path(tmp).glob("frame_*.jpg"))):
            ts = round(max(0.0, float(start_sec)) + (idx / fps), 2)
            with Image.open(fp) as im:
                frames.append((ts, np.asarray(im.convert("RGB"), dtype=np.uint8)))
        return frames


def scan_video_for_ref_gestures(
    video_path: Path,
    *,
    wristband_anchor: RefWristbandAnchor | None = None,
    allow_referee_signals: bool = True,
    sample_fps: float = 1.0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    pose_detector: Callable[[np.ndarray], Sequence[Any] | None] | None = None,
    hand_detector: Callable[[np.ndarray], Sequence[Any] | None] | None = None,
    frame_sampler: Callable[[Path, float, float, float | None], list[tuple[float, np.ndarray]]] | None = None,
    pose_model_path: Path | None = None,
    hand_model_path: Path | None = None,
    dedup_window_sec: float = 3.0,
) -> list[RefGestureSignal]:
    """Scans a match video window for foreground IBJJF referee gestures using pose + hand + HSV.

    Strictly returns `[]` when `allow_referee_signals=False`.
    """
    if not allow_referee_signals:
        return []

    if pose_detector is None or hand_detector is None:
        mp_pose, mp_hand = create_mediapipe_ref_detectors(
            pose_model_path=pose_model_path,
            hand_model_path=hand_model_path,
        )
        pose_detector = pose_detector or mp_pose
        hand_detector = hand_detector or mp_hand

    if pose_detector is None:
        return []

    sampler = frame_sampler or _sample_video_frames_rgb
    sampled_frames = sampler(video_path, sample_fps, start_sec, end_sec)
    if not sampled_frames:
        return []

    raw_signals: list[RefGestureSignal] = []
    for ts, frame_rgb in sampled_frames:
        pose_lms = pose_detector(frame_rgb)
        if not pose_lms:
            continue
        posture = classify_ref_arm_posture(pose_lms)
        if posture.posture in ("neutral", "occluded"):
            continue

        if posture.posture == "crossed_overhead_x":
            raw_signals.append(
                RefGestureSignal(
                    kind=RefGestureKind.MATCH_END_X_ARMS,
                    timestamp_sec=ts,
                    signaling_arm="both",
                    assigned_actor=None,
                    referee_visible=True,
                    confidence=posture.confidence,
                    notes="MediaPipe pose detected overhead crossed arms stoppage.",
                )
            )
            continue

        signaling_arm: SignalingArm = posture.signaling_arm
        wb_note = ""
        if posture.wrist_box_norm is not None:
            wrist_crop = _crop_norm_box(frame_rgb, posture.wrist_box_norm)
            hsv_res = detect_green_yellow_wristband_hsv(wrist_crop)
            if hsv_res.has_green_yellow_wristband:
                signaling_arm = "wristband"
                wb_note = f"HSV wristband match ({hsv_res.combined_ratio:.2%})."
            elif wristband_anchor is not None and wristband_anchor.is_locked:
                signaling_arm = (
                    "wristband"
                    if posture.signaling_arm == wristband_anchor.wristband_arm
                    else "bare"
                )
        else:
            wrist_crop = frame_rgb

        assigned_actor = (
            wristband_anchor.resolve_actor_for_arm(signaling_arm)
            if wristband_anchor is not None and wristband_anchor.is_locked
            else None
        )

        if posture.posture == "horizontal_extend":
            raw_signals.append(
                RefGestureSignal(
                    kind=RefGestureKind.ARM_HORIZONTAL_ADVANTAGE,
                    timestamp_sec=ts,
                    signaling_arm=signaling_arm,
                    assigned_actor=assigned_actor,
                    referee_visible=True,
                    confidence=posture.confidence,
                    notes=wb_note or "Horizontal arm advantage posture detected.",
                )
            )
            continue

        # Vertical raise: run hand landmark finger counter on zoomed wrist/hand crop
        if hand_detector is None:
            continue
        hand_lms = hand_detector(wrist_crop)
        if not hand_lms:
            continue
        finger_res = count_extended_fingers(hand_lms)
        if finger_res.gesture_kind in (RefGestureKind.NONE, RefGestureKind.REF_OCCLUDED):
            continue
        raw_signals.append(
            RefGestureSignal(
                kind=finger_res.gesture_kind,
                timestamp_sec=ts,
                signaling_arm=signaling_arm,
                assigned_actor=assigned_actor,
                finger_count=finger_res.finger_count,
                referee_visible=True,
                confidence=round(min(posture.confidence, finger_res.confidence), 3),
                notes=wb_note or f"Counted {finger_res.finger_count} extended fingers.",
            )
        )

    # Deduplicate consecutive matching (kind, assigned_actor) signals within dedup_window_sec
    deduped: list[RefGestureSignal] = []
    for sig in sorted(raw_signals, key=lambda s: s.timestamp_sec):
        if (
            deduped
            and deduped[-1].kind == sig.kind
            and deduped[-1].assigned_actor == sig.assigned_actor
            and (sig.timestamp_sec - deduped[-1].timestamp_sec) <= dedup_window_sec
        ):
            if sig.confidence > deduped[-1].confidence:
                deduped[-1] = sig
        else:
            deduped.append(sig)
    return deduped


def ground_referee_wristband_mapping(
    division: MatchDivisionConfig,
    *,
    identity_anchor: IdentityAnchorCard | None = None,
    video_path: Path | None = None,
    total_dur: float = 0.0,
    model_id: str = "",
    client: Any = None,
    tmp_dir: Path | None = None,
    allow_referee_signals: bool = True,
) -> RefWristbandAnchor:
    """Stage-0 grounding that locks the center referee's Green/Yellow wristband to Athlete A or B.

    Never executes vision calls when `allow_referee_signals=False`.
    """
    if not allow_referee_signals:
        return RefWristbandAnchor(
            wristband_arm="unknown",
            wristband_athlete="unknown",
            bare_arm="unknown",
            bare_arm_athlete="unknown",
            confidence=0.0,
            source="disabled",
        )

    if identity_anchor is not None and identity_anchor.green_yellow_athlete in ("A", "B"):
        gy = identity_anchor.green_yellow_athlete
        return RefWristbandAnchor(
            wristband_arm="right",
            wristband_athlete=gy,  # type: ignore[arg-type]
            bare_arm="left",
            bare_arm_athlete=_other_athlete(gy),  # type: ignore[arg-type]
            confidence=0.95,
            source="identity_card",
        )

    meta_gy = _detect_green_yellow_from_text(
        division.athlete_a_appearance,
        division.athlete_b_appearance,
    )
    if meta_gy in ("A", "B"):
        return RefWristbandAnchor(
            wristband_arm="right",
            wristband_athlete=meta_gy,  # type: ignore[arg-type]
            bare_arm="left",
            bare_arm_athlete=_other_athlete(meta_gy),  # type: ignore[arg-type]
            confidence=0.92,
            source="metadata",
        )

    if client is None or video_path is None or tmp_dir is None or not model_id:
        return RefWristbandAnchor(
            wristband_arm="right",
            wristband_athlete="unknown",
            bare_arm="left",
            bare_arm_athlete="unknown",
            confidence=0.0,
            source="fallback",
        )

    dur = max(10.0, float(total_dur))
    f1 = _extract_cropped_frame(video_path, min(12.0, dur * 0.12), tmp_dir, "ref_wb_f1")
    f2 = _extract_cropped_frame(video_path, min(28.0, dur * 0.25), tmp_dir, "ref_wb_f2")
    if not f1:
        return RefWristbandAnchor(
            wristband_arm="right",
            wristband_athlete="unknown",
            bare_arm="left",
            bare_arm_athlete="unknown",
            confidence=0.0,
            source="fallback",
        )

    items: list[dict[str, Any]] = [
        {"type": "image", "data": base64.b64encode(f1).decode("ascii"), "mime_type": "image/jpeg"},
    ]
    if f2:
        items.append(
            {"type": "image", "data": base64.b64encode(f2).decode("ascii"), "mime_type": "image/jpeg"}
        )

    prompt = (
        "Inspect the foreground center IBJJF referee and the two competing athletes.\n"
        f"- Athlete A: {division.athlete_a_appearance}\n"
        f"- Athlete B: {division.athlete_b_appearance}\n"
        "Identify:\n"
        "1. `wristband_arm`: which arm of the center referee wears the Green/Yellow IBJJF wristband (`right`, `left`, or `unknown`).\n"
        "2. `wristband_athlete`: which athlete (`A`, `B`, or `unknown`) wears the matching Green/Yellow belt or ankle band.\n"
        "3. `referee_attire`: concise description of the foreground referee (e.g. black polo, gray slacks).\n"
        "Ignore distant referees on background mats. Return strict JSON."
    )
    items.append({"type": "text", "text": prompt})

    try:
        kwargs: dict[str, Any] = {
            "model": model_id,
            "input": items,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": REF_WRISTBAND_GROUNDING_SCHEMA,
            },
        }
        if "gemma" not in model_id.lower():
            kwargs["generation_config"] = {"thinking_level": "low"}
        resp = _call_with_transient_retries(lambda: client.interactions.create(**kwargs))
        parsed = parse_json_lenient(extract_interaction_text(resp))
        in_t, out_t, th_t = extract_interaction_usage(resp)

        raw_arm = str(parsed.get("wristband_arm") or "right").strip().lower()
        wb_arm: Literal["right", "left", "unknown"] = (
            raw_arm if raw_arm in ("right", "left", "unknown") else "right"  # type: ignore[assignment]
        )
        raw_ath = str(parsed.get("wristband_athlete") or "unknown").strip().upper()
        wb_ath: Literal["A", "B", "unknown"] = (
            raw_ath if raw_ath in ("A", "B") else "unknown"  # type: ignore[assignment]
        )
        bare_ath: Literal["A", "B", "unknown"] = (
            _other_athlete(wb_ath) if wb_ath in ("A", "B") else "unknown"
        )
        raw_conf = parsed.get("confidence")
        conf = max(0.0, min(1.0, float(raw_conf))) if isinstance(raw_conf, (int, float)) else 0.75
        return RefWristbandAnchor(
            wristband_arm=wb_arm,
            wristband_athlete=wb_ath,
            bare_arm=_opposite_arm(wb_arm),
            bare_arm_athlete=bare_ath,
            referee_attire=str(parsed.get("referee_attire") or "").strip(),
            confidence=conf if wb_ath in ("A", "B") else 0.0,
            source="vision",
            input_tokens=in_t,
            output_tokens=out_t,
            thought_tokens=th_t,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Referee wristband grounding fallback: %s", exc)
        return RefWristbandAnchor(
            wristband_arm="right",
            wristband_athlete="unknown",
            bare_arm="left",
            bare_arm_athlete="unknown",
            confidence=0.0,
            source="fallback",
        )


def format_ibjjf_ref_gesture_prompt_block(
    wristband_anchor: RefWristbandAnchor | None,
    *,
    allow_referee_signals: bool = True,
) -> str:
    """Returns a compact, token-efficient IBJJF v6.1 referee gesture guide for Stage-1 prompts.

    Returns an empty string when `allow_referee_signals=False`.
    """
    if not allow_referee_signals:
        return ""

    if wristband_anchor is not None and wristband_anchor.is_locked:
        attire_note = f" ({wristband_anchor.referee_attire})" if wristband_anchor.referee_attire else ""
        mapping_line = (
            f"- Wristband Lock{attire_note}: Referee {wristband_anchor.wristband_arm.upper()} arm "
            f"(Green/Yellow wristband) = Athlete {wristband_anchor.wristband_athlete}; "
            f"{wristband_anchor.bare_arm.upper()} arm (bare) = Athlete {wristband_anchor.bare_arm_athlete}."
        )
    else:
        mapping_line = (
            "- Wristband Lock: UNLOCKED. Verify actor from grappling causality; only use the "
            "foreground referee's arm color if the Green/Yellow athlete band is clearly visible."
        )

    return (
        "IBJJF V6.1 REFEREE GESTURE DICTIONARY (FOREGROUND CENTER REFEREE ONLY):\n"
        "- Ignore referees on background mats. If the center referee is occluded, score strictly from biomechanics.\n"
        f"{mapping_line}\n"
        "- `two_fingers_vertical` (2 fingers above shoulder) = +2 pts (`takedown`, `sweep`, `knee_on_belly`).\n"
        "- `three_fingers_vertical` (3 fingers above shoulder) = +3 pts (`guard_pass`).\n"
        "- `four_fingers_vertical` (4 fingers above shoulder) = +4 pts (`mount`, `back_control`).\n"
        "- `arm_horizontal_advantage` (arm extended parallel to mat) = +1 `advantage` (never points).\n"
        "- `penalty_fist` (closed fist / circular wave + point) = `minor_foul`; `double_stalling` = both penalized.\n"
        "- `match_end_x_arms` (crossed arms overhead) = permanent match stoppage (`submission` or DQ).\n"
        "- `hand_raise_winner` (referee raises winner's hand at end) = final match winner verification."
    )


def build_ref_gesture_var_prompt(
    *,
    start_sec: float,
    end_sec: float,
    candidate_actor: AthleteId | str,
    candidate_kind: EventKind | str,
    wristband_anchor: RefWristbandAnchor | None = None,
    candidate_timestamp_sec: float | None = None,
    division: MatchDivisionConfig | None = None,
    allow_referee_signals: bool = True,
) -> str:
    """Builds a Carbon 4 fps VAR tie-breaker prompt focused on IBJJF referee hand and arm gestures.

    Returns an empty string when `allow_referee_signals=False`.
    """
    if not allow_referee_signals:
        return ""

    actor_str = candidate_actor.value if isinstance(candidate_actor, AthleteId) else str(candidate_actor).upper()
    kind_str = candidate_kind.value if isinstance(candidate_kind, EventKind) else str(candidate_kind).lower()
    center_note = (
        f" around global t={float(candidate_timestamp_sec):.1f}s"
        if candidate_timestamp_sec is not None
        else ""
    )
    div_header = ""
    if division is not None:
        div_header = (
            f" ({division.age_division.value.upper()} {division.belt.value.upper()} "
            f"{division.uniform.value.upper()})"
        )

    gesture_block = format_ibjjf_ref_gesture_prompt_block(
        wristband_anchor,
        allow_referee_signals=True,
    )
    return (
        f"IBJJF 4 fps Referee Gesture VAR Audit{div_header}.\n"
        f"Window: [{start_sec:.1f}s, {end_sec:.1f}s]. "
        f"Candidate event: Athlete {actor_str} -> `{kind_str}`{center_note}.\n\n"
        f"{gesture_block}\n\n"
        "INSPECTION INSTRUCTIONS:\n"
        "1. Locate the foreground center referee inside this 4 fps clip. Set `referee_visible=false` and `gesture_kind='ref_occluded'` if the referee is out of frame or hands are blocked.\n"
        "2. Count the exact raised fingers (`finger_count`: 2, 3, or 4) ONLY when the arm is raised vertically above shoulder height. An arm extended horizontally at shoulder height is `arm_horizontal_advantage`, never points.\n"
        "3. Report `signaling_arm` (`wristband`, `bare`, `right`, `left`, `both`, or `none`) and `assigned_actor` (`A`, `B`, or `none`).\n"
        f"4. Set `gesture_timestamp_sec` to the global timestamp within [{start_sec:.1f}, {end_sec:.1f}] when the gesture peaks.\n"
        "Return strict JSON matching the schema."
    )


def parse_ref_gesture_signal(
    payload: dict[str, Any] | str,
    wristband_anchor: RefWristbandAnchor | None = None,
    *,
    allow_referee_signals: bool = True,
) -> RefGestureSignal:
    """Parses raw JSON or dict model output into a validated `RefGestureSignal`."""
    if not allow_referee_signals:
        return RefGestureSignal(
            kind=RefGestureKind.NONE,
            referee_visible=False,
            confidence=0.0,
            notes="referee_signals_disabled",
        )

    data = parse_json_lenient(payload) if isinstance(payload, str) else dict(payload)
    visible = bool(data.get("referee_visible", True))

    raw_kind = str(data.get("gesture_kind") or data.get("kind") or "none").strip().lower()
    try:
        kind = RefGestureKind(raw_kind)
    except ValueError:
        kind = RefGestureKind.NONE

    if not visible:
        kind = RefGestureKind.REF_OCCLUDED

    raw_arm = str(data.get("signaling_arm") or "none").strip().lower()
    arm: SignalingArm = (
        raw_arm
        if raw_arm in ("wristband", "bare", "right", "left", "both", "none")
        else "none"
    )  # type: ignore[assignment]

    assigned_actor: AthleteId | None = None
    if wristband_anchor is not None and wristband_anchor.is_locked:
        assigned_actor = wristband_anchor.resolve_actor_for_arm(arm)
    if assigned_actor is None:
        raw_actor = str(data.get("assigned_actor") or "").strip().upper()
        if raw_actor in ("A", "B"):
            assigned_actor = AthleteId(raw_actor)

    raw_fingers = data.get("finger_count")
    finger_count: int | None = None
    if isinstance(raw_fingers, int) and not isinstance(raw_fingers, bool) and 0 <= raw_fingers <= 5:
        finger_count = raw_fingers

    raw_ts = data.get("gesture_timestamp_sec", data.get("timestamp_sec", 0.0))
    ts = max(0.0, float(raw_ts)) if isinstance(raw_ts, (int, float)) else 0.0

    raw_conf = data.get("confidence", 0.0)
    conf = max(0.0, min(1.0, float(raw_conf))) if isinstance(raw_conf, (int, float)) else 0.0

    return RefGestureSignal(
        kind=kind,
        timestamp_sec=round(ts, 2),
        signaling_arm=arm,
        assigned_actor=assigned_actor,
        finger_count=finger_count,
        referee_visible=visible,
        confidence=round(conf, 3),
        notes=str(data.get("notes") or "").strip(),
    )


def _infer_point_kind_for_gesture(
    gesture_kind: RefGestureKind,
    biomech_event: RawObservedEvent | None,
    notes: str = "",
) -> EventKind:
    """Selects the specific IBJJF `EventKind` matching a 2, 3, or 4-finger referee signal."""
    if gesture_kind == RefGestureKind.THREE_FINGERS_VERTICAL:
        return EventKind.GUARD_PASS

    context_text = " ".join(
        part
        for part in (
            biomech_event.summary if biomech_event is not None else "",
            biomech_event.position_after if biomech_event is not None else "",
            notes,
        )
        if part
    ).lower()

    if gesture_kind == RefGestureKind.FOUR_FINGERS_VERTICAL:
        if any(tok in context_text for tok in ("back", "hook", "body triangle", "rear")):
            return EventKind.BACK_CONTROL
        return EventKind.MOUNT

    if any(tok in context_text for tok in ("knee on belly", "knee_on_belly", "kob")):
        return EventKind.KNEE_ON_BELLY
    if any(tok in context_text for tok in ("sweep", "guard", "reversal")):
        return EventKind.SWEEP
    return EventKind.TAKEDOWN


def _resolve_gesture_actor(
    gesture: RefGestureSignal,
    wristband_anchor: RefWristbandAnchor | None,
) -> tuple[AthleteId | None, bool]:
    """Returns `(actor, locked_by_wristband)` for a gesture signal."""
    if wristband_anchor is not None and wristband_anchor.is_locked:
        by_arm = wristband_anchor.resolve_actor_for_arm(gesture.signaling_arm)
        if by_arm is not None:
            return by_arm, True
    return gesture.assigned_actor, False


def reconcile_gesture_and_biomechanics(
    biomech_event: RawObservedEvent | None,
    gesture: RefGestureSignal | None,
    *,
    wristband_anchor: RefWristbandAnchor | None = None,
    allow_referee_signals: bool = True,
    min_gesture_confidence: float = 0.65,
    promote_confidence: float = 0.78,
    max_time_delta_sec: float = 12.0,
) -> GestureReconciliationResult:
    """Deterministically reconciles an IBJJF referee gesture with a biomechanical event.

    Invariants:
    - Never fires when `allow_referee_signals=False` (returns `biomech_event` unchanged).
    - Falls back cleanly to pure biomechanics when `gesture` is missing, `REF_OCCLUDED`,
      `NONE`, low-confidence, finger-inconsistent, or temporally misaligned.
    """
    if not allow_referee_signals:
        return GestureReconciliationResult(
            event=biomech_event,
            status="referee_disabled",
            used_referee_signal=False,
            reason="Referee signals disabled; using pure biomechanics.",
        )

    if gesture is None or not gesture.is_actionable:
        return GestureReconciliationResult(
            event=biomech_event,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason="Referee occluded or no gesture observed; using pure biomechanics.",
        )

    if gesture.confidence < min_gesture_confidence:
        return GestureReconciliationResult(
            event=biomech_event,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason=f"Referee gesture confidence {gesture.confidence:.2f} below threshold {min_gesture_confidence:.2f}.",
        )

    if not gesture.has_consistent_finger_count:
        return GestureReconciliationResult(
            event=biomech_event,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason=(
                f"Inconsistent finger_count={gesture.finger_count} for {gesture.kind.value}; "
                "falling back to biomechanics."
            ),
        )

    if (
        biomech_event is not None
        and gesture.timestamp_sec > 0.0
        and abs(float(gesture.timestamp_sec) - float(biomech_event.timestamp_sec)) > max_time_delta_sec
    ):
        return GestureReconciliationResult(
            event=biomech_event,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason="Referee gesture timestamp outside reconciliation window; using pure biomechanics.",
        )

    gesture_actor, locked_by_wb = _resolve_gesture_actor(gesture, wristband_anchor)

    if gesture.kind == RefGestureKind.HAND_RAISE_WINNER:
        return GestureReconciliationResult(
            event=biomech_event,
            status="winner_declared",
            used_referee_signal=gesture_actor is not None,
            declared_winner=gesture_actor,
            reason=f"Referee raised winner hand for Athlete {gesture_actor.value}."
            if gesture_actor is not None
            else "Referee raised winner hand but athlete mapping is unresolved.",
        )

    if gesture.kind == RefGestureKind.MATCH_END_X_ARMS:
        if biomech_event is not None and biomech_event.kind in (EventKind.SUBMISSION, EventKind.SERIOUS_FOUL):
            boosted = biomech_event.model_copy(
                update={"confidence": round(min(0.99, max(float(biomech_event.confidence), gesture.confidence)), 3)}
            )
            return GestureReconciliationResult(
                event=boosted,
                status="terminal_confirmed",
                used_referee_signal=True,
                reason="Referee crossed arms overhead confirming match stoppage.",
            )
        if biomech_event is None and gesture_actor is not None and gesture.confidence >= promote_confidence:
            promoted = RawObservedEvent(
                timestamp_sec=gesture.timestamp_sec,
                actor=gesture_actor,
                kind=EventKind.SUBMISSION,
                hold_duration_sec=0.0,
                in_bounds=True,
                confidence=gesture.confidence,
                summary=gesture.notes or "Promoted from referee crossed-arms stoppage.",
            )
            return GestureReconciliationResult(
                event=promoted,
                status="terminal_confirmed",
                used_referee_signal=True,
                reason="Promoted terminal stoppage from referee crossed-arms gesture.",
            )
        return GestureReconciliationResult(
            event=biomech_event,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason="Crossed-arms gesture did not match a terminal event or lacked promotion confidence.",
        )

    if gesture.kind == RefGestureKind.ARM_HORIZONTAL_ADVANTAGE:
        if biomech_event is None:
            if gesture_actor is not None and gesture.confidence >= promote_confidence:
                promoted = RawObservedEvent(
                    timestamp_sec=gesture.timestamp_sec,
                    actor=gesture_actor,
                    kind=EventKind.ADVANTAGE,
                    hold_duration_sec=2.0,
                    in_bounds=True,
                    confidence=gesture.confidence,
                    summary=gesture.notes or "Promoted from referee horizontal advantage gesture.",
                )
                return GestureReconciliationResult(
                    event=promoted,
                    status="gesture_promoted",
                    used_referee_signal=True,
                    reason="Promoted advantage from referee horizontal arm gesture.",
                )
            return GestureReconciliationResult(
                event=None,
                status="biomechanics_fallback",
                used_referee_signal=False,
                reason="Horizontal advantage gesture lacked resolved actor or promotion confidence.",
            )
        target_actor = gesture_actor if (locked_by_wb and gesture_actor is not None) else biomech_event.actor
        if biomech_event.kind in POINT_SCORING_KINDS:
            downgraded = biomech_event.model_copy(
                update={
                    "actor": target_actor,
                    "kind": EventKind.ADVANTAGE,
                    "hold_duration_sec": min(float(biomech_event.hold_duration_sec), 2.5),
                    "confidence": round(min(0.99, max(float(biomech_event.confidence), gesture.confidence)), 3),
                }
            )
            return GestureReconciliationResult(
                event=downgraded,
                status="downgraded_to_advantage",
                used_referee_signal=True,
                reason="Referee signaled horizontal advantage rather than vertical points.",
            )
        if biomech_event.kind == EventKind.ADVANTAGE:
            actor_changed = target_actor != biomech_event.actor
            updated = biomech_event.model_copy(
                update={
                    "actor": target_actor,
                    "confidence": round(min(0.99, max(float(biomech_event.confidence), gesture.confidence)), 3),
                }
            )
            return GestureReconciliationResult(
                event=updated,
                status="actor_corrected" if actor_changed else "corroborated",
                used_referee_signal=True,
                reason=(
                    f"Wristband mapping corrected advantage actor to Athlete {target_actor.value}."
                    if actor_changed
                    else "Referee horizontal arm corroborated advantage."
                ),
            )
        return GestureReconciliationResult(
            event=biomech_event,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason="Horizontal advantage gesture does not override non-scoring event.",
        )

    if gesture.kind in (RefGestureKind.PENALTY_FIST, RefGestureKind.DOUBLE_STALLING):
        target_kind = (
            EventKind.DOUBLE_STALLING
            if gesture.kind == RefGestureKind.DOUBLE_STALLING
            else EventKind.MINOR_FOUL
        )
        if biomech_event is None:
            resolved_actor = gesture_actor or (
                AthleteId.ATHLETE_A if target_kind == EventKind.DOUBLE_STALLING else None
            )
            if resolved_actor is not None and gesture.confidence >= promote_confidence:
                promoted = RawObservedEvent(
                    timestamp_sec=gesture.timestamp_sec,
                    actor=resolved_actor,
                    kind=target_kind,
                    hold_duration_sec=0.0,
                    in_bounds=True,
                    confidence=gesture.confidence,
                    summary=gesture.notes or f"Promoted from referee {gesture.kind.value} gesture.",
                )
                return GestureReconciliationResult(
                    event=promoted,
                    status="gesture_promoted",
                    used_referee_signal=True,
                    reason=f"Promoted {target_kind.value} from referee gesture.",
                )
            return GestureReconciliationResult(
                event=None,
                status="biomechanics_fallback",
                used_referee_signal=False,
                reason="Penalty gesture lacked resolved actor or promotion confidence.",
            )
        if biomech_event.kind in (EventKind.MINOR_FOUL, EventKind.DOUBLE_STALLING):
            target_actor = gesture_actor if (locked_by_wb and gesture_actor is not None) else biomech_event.actor
            actor_changed = target_actor != biomech_event.actor
            updated = biomech_event.model_copy(
                update={
                    "actor": target_actor,
                    "kind": target_kind,
                    "confidence": round(min(0.99, max(float(biomech_event.confidence), gesture.confidence)), 3),
                }
            )
            return GestureReconciliationResult(
                event=updated,
                status="actor_corrected" if actor_changed else "corroborated",
                used_referee_signal=True,
                reason=(
                    f"Wristband mapping corrected penalty actor to Athlete {target_actor.value}."
                    if actor_changed
                    else f"Referee {gesture.kind.value} corroborated penalty."
                ),
            )
        return GestureReconciliationResult(
            event=biomech_event,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason="Penalty gesture does not overwrite non-penalty biomechanical event.",
        )

    # Point-scoring vertical finger gestures: 2, 3, or 4 fingers
    compatible_kinds = gesture.spec.compatible_event_kinds
    if biomech_event is None:
        if gesture_actor is not None and gesture.confidence >= promote_confidence:
            inferred_kind = _infer_point_kind_for_gesture(gesture.kind, None, gesture.notes)
            promoted = RawObservedEvent(
                timestamp_sec=gesture.timestamp_sec,
                actor=gesture_actor,
                kind=inferred_kind,
                hold_duration_sec=3.0,
                in_bounds=True,
                confidence=gesture.confidence,
                summary=gesture.notes or f"Promoted from referee {gesture.kind.value} gesture.",
            )
            return GestureReconciliationResult(
                event=promoted,
                status="gesture_promoted",
                used_referee_signal=True,
                reason=f"Promoted {inferred_kind.value} (+{gesture.spec.points} pts) from referee gesture.",
            )
        return GestureReconciliationResult(
            event=None,
            status="biomechanics_fallback",
            used_referee_signal=False,
            reason="Point gesture lacked resolved actor or promotion confidence.",
        )

    target_actor = gesture_actor if (locked_by_wb and gesture_actor is not None) else biomech_event.actor
    actor_changed = target_actor != biomech_event.actor

    if biomech_event.kind in compatible_kinds:
        updated = biomech_event.model_copy(
            update={
                "actor": target_actor,
                "hold_duration_sec": max(float(biomech_event.hold_duration_sec), 3.0),
                "confidence": round(min(0.99, max(float(biomech_event.confidence), gesture.confidence)), 3),
            }
        )
        return GestureReconciliationResult(
            event=updated,
            status="actor_corrected" if actor_changed else "corroborated",
            used_referee_signal=True,
            reason=(
                f"Wristband mapping corrected +{gesture.spec.points} pt actor to Athlete {target_actor.value}."
                if actor_changed
                else f"Referee {gesture.kind.value} corroborated {biomech_event.kind.value}."
            ),
        )

    if biomech_event.kind == EventKind.ADVANTAGE and gesture.confidence >= promote_confidence:
        upgraded_kind = _infer_point_kind_for_gesture(gesture.kind, biomech_event, gesture.notes)
        upgraded = biomech_event.model_copy(
            update={
                "actor": target_actor,
                "kind": upgraded_kind,
                "hold_duration_sec": max(float(biomech_event.hold_duration_sec), 3.0),
                "confidence": round(min(0.99, max(float(biomech_event.confidence), gesture.confidence)), 3),
            }
        )
        return GestureReconciliationResult(
            event=upgraded,
            status="points_upgraded",
            used_referee_signal=True,
            reason=f"Upgraded biomechanical advantage to {upgraded_kind.value} via referee {gesture.kind.value}.",
        )

    if biomech_event.kind in POINT_SCORING_KINDS and gesture.confidence >= promote_confidence:
        reconciled_kind = _infer_point_kind_for_gesture(gesture.kind, biomech_event, gesture.notes)
        reconciled = biomech_event.model_copy(
            update={
                "actor": target_actor,
                "kind": reconciled_kind,
                "hold_duration_sec": max(float(biomech_event.hold_duration_sec), 3.0),
                "confidence": round(min(0.99, max(float(biomech_event.confidence), gesture.confidence)), 3),
            }
        )
        return GestureReconciliationResult(
            event=reconciled,
            status="points_reconciled",
            used_referee_signal=True,
            reason=(
                f"Reconciled {biomech_event.kind.value} to {reconciled_kind.value} "
                f"matching referee {gesture.kind.value}."
            ),
        )

    return GestureReconciliationResult(
        event=biomech_event,
        status="biomechanics_fallback",
        used_referee_signal=False,
        reason="Referee point gesture below promotion threshold or incompatible with biomechanical event.",
    )


def format_cv_state_timeline_for_gemini(
    frame_states: Sequence[Any] | None = None,
    state_transitions: Sequence[Any] | None = None,
    *,
    max_transitions: int = 20,
) -> str:
    """Formats Stage-1 zero-extra-cost match phase and athlete posture transitions for Gemini."""
    items = list(state_transitions or [])
    if not items and frame_states:
        prev_sig: tuple[Any, ...] | None = None
        for st in frame_states:
            if isinstance(st, dict):
                t_sec = float(st.get("t_sec", 0.0) or 0.0)
                phase = str(st.get("phase") or "unknown")
                posture = str(st.get("athlete_posture") or "unknown")
                iso = bool(st.get("isolated_ref", True))
                pts_r = int(st.get("cum_pts_right", 0) or 0)
                pts_l = int(st.get("cum_pts_left", 0) or 0)
            else:
                t_sec = float(getattr(st, "t_sec", 0.0) or 0.0)
                phase = str(getattr(st, "phase", "unknown") or "unknown")
                posture = str(getattr(st, "athlete_posture", "unknown") or "unknown")
                iso = bool(getattr(st, "isolated_ref", True))
                pts_r = int(getattr(st, "cum_pts_right", 0) or 0)
                pts_l = int(getattr(st, "cum_pts_left", 0) or 0)
            sig = (phase, posture, pts_r, pts_l)
            if sig != prev_sig:
                items.append(
                    {
                        "t_sec": t_sec,
                        "phase": phase,
                        "athlete_posture": posture,
                        "isolated_ref": iso,
                        "cum_pts_right": pts_r,
                        "cum_pts_left": pts_l,
                    }
                )
                prev_sig = sig
    if not items:
        return ""
    lines: list[str] = []
    for tr in items[: max(1, max_transitions)]:
        if isinstance(tr, dict):
            t_sec = float(tr.get("t_sec", 0.0) or 0.0)
            phase = str(tr.get("phase") or "unknown")
            posture = str(tr.get("athlete_posture") or "unknown")
            iso = bool(tr.get("isolated_ref", True))
            pr = int(tr.get("cum_pts_right", 0) or 0)
            pl = int(tr.get("cum_pts_left", 0) or 0)
            ar = int(tr.get("cum_adv_right", 0) or 0)
            al = int(tr.get("cum_adv_left", 0) or 0)
        else:
            t_sec = float(getattr(tr, "t_sec", 0.0) or 0.0)
            phase = str(getattr(tr, "phase", "unknown") or "unknown")
            posture = str(getattr(tr, "athlete_posture", "unknown") or "unknown")
            iso = bool(getattr(tr, "isolated_ref", True))
            pr = int(getattr(tr, "cum_pts_right", 0) or 0)
            pl = int(getattr(tr, "cum_pts_left", 0) or 0)
            ar = int(getattr(tr, "cum_adv_right", 0) or 0)
            al = int(getattr(tr, "cum_adv_left", 0) or 0)
        lines.append(
            f"- t={t_sec:.1f}s: phase={phase}, athletes={posture}, ref_isolated={iso}, cv_cum_pts=[{pr},{pl}], adv=[{ar},{al}]"
        )
    return "STAGE-1 MATCH & ATHLETE STATE TIMELINE ($0.00 YOLO11s-Pose):\n" + "\n".join(lines)


def detect_cv_vlm_disagreements(
    cv_events: Sequence[Any] | None,
    vlm_events: Sequence[Any] | None,
    *,
    match_window_sec: float = 10.0,
) -> list[dict[str, Any]]:
    """Returns machine-readable `cv_vlm_disagreement` flags with exact timestamps."""
    cv_kind_points: dict[str, int] = {
        RefGestureKind.TWO_FINGERS_VERTICAL.value: 2,
        RefGestureKind.THREE_FINGERS_VERTICAL.value: 3,
        RefGestureKind.FOUR_FINGERS_VERTICAL.value: 4,
    }
    vlm_kind_points: dict[str, int] = {
        "takedown": 2,
        "sweep": 2,
        "knee_on_belly": 2,
        "guard_pass": 3,
        "mount": 4,
        "back_control": 4,
    }
    actionable_cv = {
        *cv_kind_points.keys(),
        RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value,
        RefGestureKind.PENALTY_FIST.value,
        RefGestureKind.MATCH_END_X_ARMS.value,
    }

    norm_cv: list[dict[str, Any]] = []
    for ev in cv_events or []:
        if isinstance(ev, dict):
            kind = str(ev.get("kind") or "")
            t0 = float(ev.get("t_start", ev.get("timestamp_sec", 0.0)) or 0.0)
            t1 = float(ev.get("t_end", t0) or t0)
            arm = str(ev.get("arm") or ev.get("signaling_arm") or "none")
        else:
            kind = str(getattr(ev, "kind", "") or "")
            if hasattr(kind, "value"):
                kind = str(kind.value)
            t0 = float(getattr(ev, "t_start", getattr(ev, "timestamp_sec", 0.0)) or 0.0)
            t1 = float(getattr(ev, "t_end", t0) or t0)
            arm = str(getattr(ev, "arm", getattr(ev, "signaling_arm", "none")) or "none")
        if kind in actionable_cv:
            norm_cv.append({"kind": kind, "t_start": round(t0, 2), "t_end": round(t1, 2), "t_mid": round(0.5 * (t0 + t1), 2), "arm": arm})

    norm_vlm: list[dict[str, Any]] = []
    for ve in vlm_events or []:
        if isinstance(ve, dict):
            kind = str(ve.get("kind") or "")
            ts = float(ve.get("timestamp_sec", 0.0) or 0.0)
            actor = str(getattr(ve.get("actor"), "value", ve.get("actor")) or "")
        else:
            k_obj = getattr(ve, "kind", "")
            kind = str(getattr(k_obj, "value", k_obj) or "")
            ts = float(getattr(ve, "timestamp_sec", 0.0) or 0.0)
            a_obj = getattr(ve, "actor", "")
            actor = str(getattr(a_obj, "value", a_obj) or "")
        if kind:
            norm_vlm.append({"kind": kind, "timestamp_sec": round(ts, 2), "actor": actor})

    disagreements: list[dict[str, Any]] = []
    matched_vlm_idx: set[int] = set()
    for cev in norm_cv:
        best_idx: int | None = None
        best_dt = 1e9
        for vi, vev in enumerate(norm_vlm):
            dt = abs(float(vev["timestamp_sec"]) - float(cev["t_mid"]))
            if dt <= match_window_sec and dt < best_dt:
                best_dt = dt
                best_idx = vi
        if best_idx is None:
            disagreements.append(
                {
                    "code": "cv_vlm_disagreement",
                    "scope": "event",
                    "timestamp_sec": cev["t_mid"],
                    "t_start": cev["t_start"],
                    "t_end": cev["t_end"],
                    "cv_kind": cev["kind"],
                    "vlm_kind": None,
                    "detail": f"CV detected {cev['kind']} (arm={cev['arm']}) at {cev['t_mid']:.2f}s without matching VLM event within +/-{match_window_sec:.0f}s.",
                }
            )
            continue
        matched_vlm_idx.add(best_idx)
        vev = norm_vlm[best_idx]
        cv_pts = cv_kind_points.get(cev["kind"])
        vlm_pts = vlm_kind_points.get(vev["kind"])
        if (cv_pts is not None and vlm_pts is not None and cv_pts != vlm_pts) or (
            (cv_pts is not None) != (vlm_pts is not None)
        ):
            disagreements.append(
                {
                    "code": "cv_vlm_disagreement",
                    "scope": "event",
                    "timestamp_sec": cev["t_mid"],
                    "t_start": cev["t_start"],
                    "t_end": cev["t_end"],
                    "cv_kind": cev["kind"],
                    "vlm_kind": vev["kind"],
                    "detail": f"CV {cev['kind']} vs VLM {vev['kind']} (actor={vev['actor']}) at t={cev['t_mid']:.2f}s (VLM t={vev['timestamp_sec']:.2f}s).",
                }
            )

    for vi, vev in enumerate(norm_vlm):
        if vi in matched_vlm_idx:
            continue
        ts_v = float(vev["timestamp_sec"])
        disagreements.append(
            {
                "code": "cv_vlm_disagreement",
                "scope": "event",
                "timestamp_sec": ts_v,
                "t_start": ts_v,
                "t_end": ts_v,
                "cv_kind": None,
                "vlm_kind": vev["kind"],
                "detail": f"VLM detected {vev['kind']} (actor={vev['actor']}) at {ts_v:.2f}s without matching CV gesture anchor.",
            }
        )
    disagreements.sort(key=lambda d: float(d.get("timestamp_sec") or 0.0))
    return disagreements


def format_cv_gesture_anchors_for_gemini(
    cv_events: Sequence[Any] | None,
    *,
    wristband_anchor: RefWristbandAnchor | None = None,
    allow_referee_signals: bool = True,
    max_anchors: int = 24,
    frame_states: Sequence[Any] | None = None,
    state_transitions: Sequence[Any] | None = None,
    uncertainty_codes: Sequence[str] | None = None,
) -> str:
    """Formats $0.00 local CV gesture anchors, frame state transitions, and uncertainty flags for Gemini.

    Returns an empty string when `allow_referee_signals=False` and no frame state timeline exists.
    """
    sections: list[str] = []

    timeline_block = format_cv_state_timeline_for_gemini(frame_states, state_transitions)
    if timeline_block:
        sections.append(timeline_block)

    if allow_referee_signals and cv_events:
        actionable_kinds = {
            RefGestureKind.TWO_FINGERS_VERTICAL.value,
            RefGestureKind.THREE_FINGERS_VERTICAL.value,
            RefGestureKind.FOUR_FINGERS_VERTICAL.value,
            RefGestureKind.POINT_DEDUCTION.value,
            RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value,
            RefGestureKind.PENALTY_FIST.value,
            RefGestureKind.MATCH_END_X_ARMS.value,
            "vertical_arm_uncounted",
        }
        lines: list[str] = []
        for ev in cv_events:
            if isinstance(ev, dict):
                kind = str(ev.get("kind") or "")
                t0 = float(ev.get("t_start", ev.get("timestamp_sec", 0.0)) or 0.0)
                t1 = float(ev.get("t_end", t0) or t0)
                arm = str(ev.get("arm") or ev.get("signaling_arm") or "none")
                wb = bool(ev.get("wristband_detected", False))
                conf = float(ev.get("confidence", 0.8) or 0.8)
                ev_flags = list(ev.get("uncertainty_flags") or [])
            else:
                kind = str(getattr(ev, "kind", "") or "")
                if hasattr(kind, "value"):
                    kind = str(kind.value)
                t0 = float(getattr(ev, "t_start", getattr(ev, "timestamp_sec", 0.0)) or 0.0)
                t1 = float(getattr(ev, "t_end", t0) or t0)
                arm = str(getattr(ev, "arm", getattr(ev, "signaling_arm", "none")) or "none")
                wb = bool(getattr(ev, "wristband_detected", False))
                conf = float(getattr(ev, "confidence", 0.8) or 0.8)
                ev_flags = list(getattr(ev, "uncertainty_flags", []) or [])
            if kind not in actionable_kinds:
                continue
            actor_hint = ""
            if wristband_anchor is not None and wristband_anchor.is_locked:
                resolved = wristband_anchor.resolve_actor_for_arm(arm)
                if resolved is not None:
                    actor_hint = f" -> Athlete {resolved.value}"
            wb_tag = " [wristband]" if wb else ""
            flag_tag = f" [flags={','.join(str(f) for f in ev_flags)}]" if ev_flags else ""
            lines.append(
                f"- t={t0:.1f}s..{t1:.1f}s: {kind} (arm={arm}{wb_tag}{actor_hint}, conf={conf:.2f}{flag_tag})"
            )
            if len(lines) >= max(1, max_anchors):
                break
        if lines:
            sections.append(
                "LOCAL CV REFEREE GESTURE ANCHORS ($0.00 PRE-SCAN, VERIFY AGAINST GRAPPLING & 3.0s RULE):\n"
                + "\n".join(lines)
            )

    if uncertainty_codes:
        codes_str = ", ".join(sorted({str(c) for c in uncertainty_codes if str(c)}))
        if codes_str:
            sections.append(
                f"CV UNCERTAINTY ADVISORIES: {codes_str} (rely more heavily on grappling verification when flagged)."
            )

    return "\n\n".join(sections)
