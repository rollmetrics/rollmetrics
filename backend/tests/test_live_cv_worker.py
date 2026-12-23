"""Unit tests for scripts/live_cv_worker.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.live_cv_worker import (
    build_cv_step_payload,
    load_jsonl_steps,
    main,
)


def test_build_cv_step_payload_normalizes_fields() -> None:
    payload = build_cv_step_payload(
        -2.5,
        ref_signal="4_PTS",
        ref_conf=1.7,
        ref_arm="LEFT",
        observables={"top_athlete": "athlete_a", "bottom_turtled": 1},
    )
    assert payload["type"] == "cv_step"
    assert payload["timestamp_sec"] == 0.0
    assert payload["ref_signal"] == "4_PTS"
    assert payload["ref_conf"] == 1.0
    assert payload["ref_arm"] == "left"
    assert payload["observables"]["top_athlete"] == "athlete_a"
    assert payload["observables"]["bottom_turtled"] is True
    assert payload["observables"]["both_upright"] is False


def test_load_jsonl_steps_and_dry_run(tmp_path: Path, capsys) -> None:
    jsonl_path = tmp_path / "steps.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                "",
                json.dumps(
                    {
                        "timestamp_sec": 1.25,
                        "ref_signal": "2_PTS",
                        "ref_conf": 0.85,
                        "ref_arm": "right",
                        "observables": {"top_athlete": "athlete_b"},
                    }
                ),
                json.dumps("ignore-non-dict"),
            ]
        ),
        encoding="utf-8",
    )
    steps = load_jsonl_steps(jsonl_path)
    assert len(steps) == 1
    assert steps[0]["ref_signal"] == "2_PTS"

    rc = main(["--jsonl", str(jsonl_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    parsed = json.loads(out)
    assert parsed["type"] == "cv_step"
    assert parsed["timestamp_sec"] == 1.25
