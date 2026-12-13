"""Unity CLI wrapper.

uv run python scripts/unity.py test editmode|playmode
uv run python scripts/unity.py bench  [--filter pytorch/] [--backends CPU,GPUCompute] [--iters 100] [--trials 5] [--out results/raw/x.json]
uv run python scripts/unity.py build  [--scripting IL2CPP|Mono] [--filter ...]
uv run python scripts/unity.py player [--filter ...] [--out results/raw/unity_player_x.json]
uv run python scripts/unity.py eval   [--player] [--filter ...] [--backends CPU]   (real images, see common.realimages)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from common import paths, unity_cli

PROJECT = paths.UNITY_PROJECT
LOGS = paths.REPO / "logs"
PLAYER_EXE = paths.REPO / "builds" / "Player" / "UAIBench.exe"


def _report_log(log: Path) -> unity_cli.Renderer:
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    for e in unity_cli.compile_errors(text)[:20]:
        print("  ", e)
    r = unity_cli.parse_renderer(text)
    print(
        f"[unity] renderer: {r.name or '?'}"
        + ("" if r.hardware else "  <-- NOT a hardware GPU: GPU results will be skipped")
    )
    return r


def _bench_args(a) -> list[str]:
    out = ["-uaibWarmup", str(a.warmup), "-uaibIters", str(a.iters), "-uaibTrials", str(a.trials)]
    if a.filter:
        out += ["-uaibFilter", a.filter]
    if a.backends:
        out += ["-uaibBackends", a.backends]
    return out


def cmd_test(a) -> int:
    platform = {"editmode": "EditMode", "playmode": "PlayMode"}[a.platform]
    xml = paths.RESULTS / "tmp" / f"{a.platform}.xml"
    xml.unlink(missing_ok=True)
    log = LOGS / f"{a.platform}.log"
    args = ["-runTests", "-testPlatform", platform, "-testResults", str(xml)]
    if a.filter:
        args += ["-testFilter", a.filter]
    code = unity_cli.run_editor(PROJECT, args, log)
    _report_log(log)
    if not xml.exists():
        print(f"[unity] no test results ({xml}); exit={code}")
        return code or 1
    s = unity_cli.parse_test_results(xml)
    print(f"[unity] {platform}: total={s.total} passed={s.passed} failed={s.failed} skipped={s.skipped}")
    for name, msg in s.failures:
        print(f"  FAIL {name}: {msg[:300]}")
    for name, msg in s.skips:
        print(f"  SKIP {name}: {msg[:200]}")
    return 0 if s.ok else 1


def cmd_bench(a) -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = a.out or f"results/raw/unity_editor_{stamp}.json"
    log = LOGS / f"bench_editor_{stamp}.log"
    args = [
        "-executeMethod",
        "UAIB.Editor.BenchmarkCli.RunEditor",
        "-uaibOut",
        out,
        "-uaibImportTrials",
        str(a.import_trials),
    ]
    args += _bench_args(a)
    t0 = time.time()
    code = unity_cli.run_editor(PROJECT, args, log)
    _report_log(log)
    print(f"[unity] bench exit={code} in {time.time() - t0:.0f}s -> {out}")
    return code


def cmd_build(a) -> int:
    log = LOGS / "build_player.log"
    args = [
        "-executeMethod",
        "UAIB.Editor.BuildCli.BuildPlayer",
        "-uaibScripting",
        a.scripting,
        "-uaibBuildOut",
        str(PLAYER_EXE),
    ]
    if a.filter:
        args += ["-uaibFilter", a.filter]
    code = unity_cli.run_editor(PROJECT, args, log)
    _report_log(log)
    print(f"[unity] build exit={code} -> {PLAYER_EXE}")
    return code


def cmd_player(a) -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(a.out or paths.RESULTS / "raw" / f"unity_player_{stamp}.json").resolve()
    log = LOGS / f"player_{stamp}.log"
    cmd = [str(PLAYER_EXE), "-logFile", str(log), "-screen-fullscreen", "0", "-screen-width", "640", "-screen-height", "360",
           "-uaibOut", str(out), *_bench_args(a)]  # fmt: skip
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    code = subprocess.run(cmd, check=False).returncode
    _report_log(log)
    print(f"[unity] player exit={code} in {time.time() - t0:.0f}s -> {out} (exists={out.exists()})")
    return code if out.exists() else (code or 1)


def cmd_eval(a) -> int:
    label = "player" if a.player else "editor"
    out = Path(a.out or paths.RESULTS / "tmp" / f"eval_{label}.json").resolve()
    log = LOGS / f"eval_{label}.log"
    extra = ["-uaibOut", str(out), "-uaibBackends", a.backends] + (["-uaibFilter", a.filter] if a.filter else [])
    t0 = time.time()
    if a.player:
        cmd = [str(PLAYER_EXE), "-logFile", str(log), "-screen-fullscreen", "0", "-screen-width", "640",
               "-screen-height", "360", "-uaibEval", *extra]  # fmt: skip
        code = subprocess.run(cmd, check=False).returncode
    else:
        code = unity_cli.run_editor(PROJECT, ["-executeMethod", "UAIB.Editor.BenchmarkCli.RunEval", *extra], log)
    _report_log(log)
    print(f"[unity] eval exit={code} in {time.time() - t0:.0f}s -> {out} (exists={out.exists()})")
    return code if out.exists() else (code or 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test")
    t.add_argument("platform", choices=["editmode", "playmode"])
    t.add_argument("--filter")
    for name in ("bench", "player"):
        b = sub.add_parser(name)
        b.add_argument("--filter")
        b.add_argument("--backends")
        b.add_argument("--warmup", type=int, default=20)
        b.add_argument("--iters", type=int, default=100)
        b.add_argument("--trials", type=int, default=5)
        b.add_argument("--import-trials", type=int, default=5)
        b.add_argument("--out")
    ev = sub.add_parser("eval")
    ev.add_argument("--player", action="store_true")
    ev.add_argument("--filter")
    ev.add_argument("--backends", default="CPU")
    ev.add_argument("--out")
    bl = sub.add_parser("build")
    bl.add_argument("--scripting", default="IL2CPP")
    bl.add_argument("--filter")
    a = ap.parse_args(argv)
    return {"test": cmd_test, "bench": cmd_bench, "build": cmd_build, "player": cmd_player, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
