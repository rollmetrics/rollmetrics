"""Unit tests for scripts/refresh_yt_cookies.sh."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "refresh_yt_cookies.sh"


def _make_fake_ytdlp(tmp_path: Path, *, include_login: bool) -> Path:
    fake = tmp_path / "fake-yt-dlp"
    rows = [
        "# Netscape HTTP Cookie File",
        ".youtube.com\tTRUE\t/\tTRUE\t1999999999\t__Secure-3PSID\tabc",
    ]
    if include_login:
        rows.append(".youtube.com\tTRUE\t/\tTRUE\t1999999999\tLOGIN_INFO\tlogged_in")
        rows.append(".youtube.com\tTRUE\t/\tTRUE\t1999999999\tSAPISID\tsapi_val")
    cookie_body = "\n".join(rows) + "\n"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'out=""\n'
        'from_browser=""\n'
        'while [[ $# -gt 0 ]]; do\n'
        '  case "$1" in\n'
        '    --cookies) out="$2"; shift 2 ;;\n'
        '    --cookies-from-browser) from_browser="$2"; shift 2 ;;\n'
        '    *) shift ;;\n'
        '  esac\n'
        'done\n'
        'if [[ -n "$from_browser" ]]; then\n'
        f'  cat <<\'EOF\' > "$out"\n{cookie_body}EOF\n'
        'fi\n'
        'echo "LJaD3OXjecM 1080 Sample Stream"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake


def test_refresh_yt_cookies_installs_readonly_atomic(tmp_path: Path) -> None:
    fake = _make_fake_ytdlp(tmp_path, include_login=True)
    out = tmp_path / "youtube_cookies_master.txt"
    env = dict(os.environ)
    env["YTDLP_BIN"] = str(fake)
    proc = subprocess.run(
        [str(SCRIPT_PATH), "--profile", "chrome:YtExport", "--out", str(out)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert out.exists()
    assert stat.S_IMODE(out.stat().st_mode) == 0o400
    assert "LOGIN_INFO" in out.read_text(encoding="utf-8")


def test_refresh_yt_cookies_rejects_signed_out_without_clobbering(tmp_path: Path) -> None:
    fake = _make_fake_ytdlp(tmp_path, include_login=False)
    out = tmp_path / "youtube_cookies_master.txt"
    out.write_text("existing-valid-jar\n", encoding="utf-8")
    out.chmod(0o400)
    env = dict(os.environ)
    env["YTDLP_BIN"] = str(fake)
    proc = subprocess.run(
        [str(SCRIPT_PATH), "--profile", "chrome:YtExport", "--out", str(out)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "signed out of YouTube" in (proc.stderr + proc.stdout)
    assert out.read_text(encoding="utf-8") == "existing-valid-jar\n"
    assert stat.S_IMODE(out.stat().st_mode) == 0o400


def test_refresh_yt_cookies_list_profiles(tmp_path: Path) -> None:
    ls = tmp_path / "Local State"
    ls.write_text(
        json.dumps(
            {
                "profile": {
                    "info_cache": {
                        "Default": {"name": "Kory", "user_name": "redacted@example.com"},
                        "YtExport": {"name": "Your Chrome", "user_name": "redacted@example.com"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CHROME_LOCAL_STATE"] = str(ls)
    proc = subprocess.run(
        [str(SCRIPT_PATH), "--list-profiles"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "chrome:YtExport" in proc.stdout
    assert "chrome:Default" in proc.stdout
