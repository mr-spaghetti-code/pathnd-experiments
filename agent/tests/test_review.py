"""Regression tests for the adversarial review: CSRF / DNS-rebinding guards, error redaction, no clinical report."""
import asyncio, json, sys, urllib.error, urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent import core, copilot  # noqa: E402
from agent.tools import cohort as C  # noqa: E402
from agent.tests.test_app import FakeSession, base_url  # noqa: E402,F401  (module-scoped server fixture)


def run(t, a):
    return asyncio.run(t.handler(a))


def _req(url, body, headers):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    return urllib.request.urlopen(r, timeout=10)


def test_simple_request_content_type_trick_refused(base_url):  # noqa: F811
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(base_url + "/api/ask", {"session_id": "rev-sess-1", "text": "x"},
             {"Content-Type": "text/plain; x=application/json"})
    assert e.value.code == 415


def test_cross_origin_refused(base_url):  # noqa: F811
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(base_url + "/api/ask", {"session_id": "rev-sess-2", "text": "x"},
             {"Content-Type": "application/json", "Origin": "https://evil.example"})
    assert e.value.code == 403
    # the page's own origin still works
    r = _req(base_url + "/api/reset", {"session_id": "rev-sess-2"},
             {"Content-Type": "application/json", "Origin": base_url})
    assert json.load(r)["ok"]


def test_foreign_host_header_refused(base_url):  # noqa: F811
    r = urllib.request.Request(base_url + "/api/viewer-events", headers={"Host": "attacker.example"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(r, timeout=5)
    assert e.value.code == 400


def test_safe_error_redacts(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0123456789abcdef")
    m = copilot.safe_error(RuntimeError("bad key sk-ant-test-0123456789abcdef at /home/u/x/slide.svs, s3://b/k H20.33.037"))
    assert "sk-ant" not in m and "/home" not in m and "s3://" not in m and ".svs" not in m and "H20.33" not in m


def test_core_err_and_text_redact_uris():
    for blk in (core.err("open failed: s3://bucket/a/b.svs and /data/x/y.svs")["content"][0],
                core.text({"note": "gs://b/x"})):
        assert "s3://" not in blk["text"] and "gs://" not in blk["text"] and ".svs" not in blk["text"]


def test_cohort_errors_hide_library_messages(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("/home/someone/secret/path/S001348.jpg")
    monkeypatch.setattr(C, "_thumb", boom)
    r = run(C.compare_slides, {"bids": ["S001348", "S016b8b"]})
    t = r["content"][0]["text"]
    assert r.get("is_error") and "/home" not in t and "FileNotFoundError" in t


def test_clinical_report_not_exposed():
    assert "ad_vs_control" not in C.REPORTS
    r = run(C.read_report, {"name": "ad_vs_control"})
    assert r.get("is_error")


def test_artifact_check_reports_percent():
    from agent.tools import vision as V
    r = run(V.artifact_check, {"bid": "S001348"})
    t = r["content"][0]["text"]
    assert "folds " in t and "% of tissue (max 5.00%)" in t
