"""Validate public packaging and status-script behavior without touching launchd."""

import os
import plistlib
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_license_metadata_points_to_mitnc_text() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "LicenseRef-MITNC-1.1"
    assert project["license-files"] == ["LICENSE"]
    lines = (ROOT / "LICENSE").read_text().splitlines()
    assert lines[1] == f"SPDX-License-Identifier: {project['license']}"
    assert lines[4] == "Copyright (c) 2026 PaperFlow Contributors"


@pytest.mark.skipif(sys.platform != "darwin", reason="Uses macOS plutil")
@pytest.mark.parametrize("arguments", [["--port", "8813"], ["--port=8813"]])
def test_status_uses_port_from_installed_plist(tmp_path: Path, arguments: list[str]) -> None:
    home = tmp_path / "home"
    launchagents = home / "Library" / "LaunchAgents"
    launchagents.mkdir(parents=True)
    (launchagents / "com.paperreader.local.plist").write_bytes(plistlib.dumps({
        "ProgramArguments": ["python", "-m", "backend.server", *arguments],
    }))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command, body in {"launchctl": "exit 1", "curl": "printf '{}\\n'"}.items():
        stub = bin_dir / command
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o700)
    result = subprocess.run(
        ["bash", "scripts/status.sh"], cwd=ROOT, check=True, capture_output=True, text=True, timeout=5,
        env={**os.environ, "HOME": str(home), "PORT": "", "PATH": f"{bin_dir}:{os.environ['PATH']}"},
    )
    assert "REACHABLE (http://127.0.0.1:8813/api/health)" in result.stdout
