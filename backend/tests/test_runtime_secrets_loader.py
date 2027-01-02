"""Unit and branch-coverage tests for JSON runtime secrets bundle loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rollmetrics.config import _load_runtime_secrets_file


def test_load_runtime_secrets_file_populates_missing_env_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "runtime.json"
    bundle.write_text(
        json.dumps(
            {
                "RM_TEST_NEW_SECRET": "loaded-from-bundle",
                "RM_TEST_EXISTING_SECRET": "should-not-overwrite",
                "RM_TEST_NON_STR_VAL": 123,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RUNTIME_SECRETS_FILE", str(bundle))
    monkeypatch.delenv("RM_TEST_NEW_SECRET", raising=False)
    monkeypatch.setenv("RM_TEST_EXISTING_SECRET", "kept-existing")
    monkeypatch.delenv("RM_TEST_NON_STR_VAL", raising=False)

    _load_runtime_secrets_file()

    import os

    assert os.environ["RM_TEST_NEW_SECRET"] == "loaded-from-bundle"
    assert os.environ["RM_TEST_EXISTING_SECRET"] == "kept-existing"
    assert "RM_TEST_NON_STR_VAL" not in os.environ


def test_load_runtime_secrets_file_handles_missing_invalid_and_non_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Empty path
    monkeypatch.setenv("RUNTIME_SECRETS_FILE", "")
    _load_runtime_secrets_file(default_path="")

    # 2. Non-existent file
    monkeypatch.setenv("RUNTIME_SECRETS_FILE", str(tmp_path / "does-not-exist.json"))
    _load_runtime_secrets_file()

    # 3. Malformed JSON
    bad = tmp_path / "bad.json"
    bad.write_text("{not-valid-json", encoding="utf-8")
    monkeypatch.setenv("RUNTIME_SECRETS_FILE", str(bad))
    _load_runtime_secrets_file()

    # 4. Valid JSON that is not a dict (e.g. list)
    arr = tmp_path / "list.json"
    arr.write_text('["a", "b"]', encoding="utf-8")
    monkeypatch.setenv("RUNTIME_SECRETS_FILE", str(arr))
    _load_runtime_secrets_file()
