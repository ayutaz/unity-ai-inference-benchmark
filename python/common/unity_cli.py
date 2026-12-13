"""Helpers to drive the Unity Editor / Player from the command line and read their outputs."""

from __future__ import annotations

import os
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TestSummary:
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    result: str = ""
    failures: list[tuple[str, str]] = field(default_factory=list)
    skips: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0 and self.total > 0


def parse_test_results(path: str | Path) -> TestSummary:
    root = ET.parse(path).getroot()
    s = TestSummary(
        total=int(root.get("total", 0)), passed=int(root.get("passed", 0)), failed=int(root.get("failed", 0)),
        skipped=int(root.get("skipped", 0)), result=root.get("result", ""),
    )  # fmt: skip
    for tc in root.iter("test-case"):
        msg = tc.find(".//message")
        text = (msg.text or "").strip() if msg is not None else ""
        if tc.get("result") == "Failed":
            s.failures.append((tc.get("fullname"), text))
        elif tc.get("result") == "Skipped":
            s.skips.append((tc.get("fullname"), text))
    return s


@dataclass
class Renderer:
    name: str
    hardware: bool


def parse_renderer(log: str) -> Renderer:
    m = re.search(r"Renderer:\s*(.+?)\s*(\(ID=.*\))?\s*$", log, re.M)
    if not m:
        return Renderer("", False)
    name = m.group(1).strip()
    return Renderer(name, "Basic Render" not in name and "WARP" not in name)


def compile_errors(log: str) -> list[str]:
    seen, out = set(), []
    for line in log.splitlines():
        if "error CS" in line and line not in seen:
            seen.add(line)
            out.append(line.strip())
    return out


def project_editor_version(project: Path) -> str:
    text = (Path(project) / "ProjectSettings" / "ProjectVersion.txt").read_text(encoding="utf-8")
    return re.search(r"m_EditorVersion:\s*(\S+)", text).group(1)


def default_editor_path(version: str) -> Path:
    return Path(f"C:/Program Files/Unity/Hub/Editor/{version}/Editor/Unity.exe")


def editor_path(project: Path) -> Path:
    env = os.environ.get("UNITY_EDITOR")
    return Path(env) if env else default_editor_path(project_editor_version(project))


def run_editor(project: Path, args: list[str], log_file: Path, timeout: int | None = None) -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(editor_path(project)), "-batchmode", "-projectPath", str(project), "-logFile", str(log_file), *args]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, timeout=timeout, check=False).returncode
