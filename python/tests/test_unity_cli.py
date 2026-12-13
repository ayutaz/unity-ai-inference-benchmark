from pathlib import Path

from common import unity_cli

XML = """<?xml version="1.0" encoding="utf-8"?>
<test-run id="2" testcasecount="3" result="Failed(Child)" total="3" passed="1" failed="1" inconclusive="0" skipped="1">
  <test-suite type="TestSuite" name="x">
    <test-case id="1" name="A" fullname="UAIB.Tests.X.A" result="Passed" duration="0.1" />
    <test-case id="2" name="B" fullname="UAIB.Tests.X.B" result="Failed" duration="0.2">
      <failure><message><![CDATA[Expected 1 but was 2]]></message></failure>
    </test-case>
    <test-case id="3" name="C" fullname="UAIB.Tests.X.C" result="Skipped" label="Ignored" duration="0">
      <reason><message><![CDATA[no hardware GPU]]></message></reason>
    </test-case>
  </test-suite>
</test-run>"""


def test_parse_test_results(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text(XML, encoding="utf-8")
    s = unity_cli.parse_test_results(p)
    assert (s.total, s.passed, s.failed, s.skipped) == (3, 1, 1, 1)
    assert s.failures == [("UAIB.Tests.X.B", "Expected 1 but was 2")]
    assert s.skips == [("UAIB.Tests.X.C", "no hardware GPU")]
    assert not s.ok


def test_renderer_detection():
    log = "Direct3D:\n    Version:  Direct3D 12.0\n    Renderer: NVIDIA GeForce RTX 4070 Ti SUPER (ID=0x2705)\n"
    r = unity_cli.parse_renderer(log)
    assert r.name.startswith("NVIDIA") and r.hardware
    warp = unity_cli.parse_renderer("Renderer: Microsoft Basic Render Driver (ID=0x8c)")
    assert not warp.hardware
    assert unity_cli.parse_renderer("nothing").name == ""


def test_compile_errors_are_extracted():
    log = "x\nAssets\\A.cs(1,2): error CS0117: 'GC' does not contain\nAssets\\A.cs(1,2): error CS0117: 'GC' does not contain\n"
    assert unity_cli.compile_errors(log) == ["Assets\\A.cs(1,2): error CS0117: 'GC' does not contain"]


def test_editor_path_from_project_version(tmp_path):
    (tmp_path / "ProjectSettings").mkdir()
    (tmp_path / "ProjectSettings" / "ProjectVersion.txt").write_text(
        "m_EditorVersion: 6000.7.0f1\nm_EditorVersionWithRevision: 6000.7.0f1 (ea2b73bb28cf)\n"
    )
    assert unity_cli.project_editor_version(tmp_path) == "6000.7.0f1"
    p = unity_cli.default_editor_path("6000.7.0f1")
    assert p == Path("C:/Program Files/Unity/Hub/Editor/6000.7.0f1/Editor/Unity.exe")
