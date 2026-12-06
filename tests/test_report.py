"""Report agent: template, validator and LLM fallback with fake LLMs (never the network)."""
import numpy as np
import pytest

from src.agents.analysis import analyze_mask
from src.agents.graph import build_graph, run_one
from src.agents.report import (SECTIONS, build_report, report_payload, template_report, validate_report)
from tests.test_graph import FakeSeg, _contrasted


def _meas():
    m = np.zeros((100, 100), bool); m[10:30, 60:80] = True
    std = np.zeros((100, 100), np.float32); std[10:12, 60:80] = 0.2
    return analyze_mask(m, std)


class FakeLLM:
    def __init__(self, text): self.text, self.calls = text, 0
    def complete(self, system, user):
        self.calls += 1
        assert "ground" not in user.lower()          # only measurements, risk, status are sent
        return self.text


@pytest.mark.parametrize("status", ["accepted", "needs_human"])
def test_template_always_validates(status):
    p = report_payload(_meas(), 0.0734, status)
    t = template_report(p)
    assert validate_report(t, p) == (True, "ok") and all(s in t for s in SECTIONS)
    assert "0.073" in t and "4.0%" in t


def test_template_empty_mask():
    p = report_payload(analyze_mask(np.zeros((8, 8), bool)), 0.9, "needs_human")
    assert validate_report(template_report(p), p)[0]


@pytest.mark.parametrize("bad, why", [
    ("Finding: area 5.5% of image.\nConfidence: low.\nReview recommendation: check.", "number"),
    ("Finding: about 4 mm wide.\nConfidence: x.\nReview recommendation: y.", "forbidden"),
    ("Finding: likely an adenoma.\nConfidence: x.\nReview recommendation: y.", "forbidden"),
    ("Finding: region at 4.0% of the image.", "missing"),
])
def test_validator_rejects(bad, why):
    ok, reason = validate_report(bad, report_payload(_meas(), 0.2, "accepted"))
    assert not ok and why in reason


def test_llm_valid_text_is_used():
    text = ("Finding: one region covering 4.0% of the image (400 pixels).\n"
            "Confidence: the critic risk is 0.2.\nReview recommendation: routine spot-check.")
    r = build_report(_meas(), 0.2, "accepted", engine="llm", llm=FakeLLM(text))
    assert r["engine_used"] == "llm" and r["text"] == text


def test_llm_invented_number_falls_back_to_template():
    r = build_report(_meas(), 0.2, "accepted", engine="llm",
                     llm=FakeLLM("Finding: 7.3 cm.\nConfidence: 99%.\nReview recommendation: none."))
    assert r["engine_used"] == "template" and "rejected" in r["reason"]


def test_llm_unavailable_falls_back(monkeypatch):
    monkeypatch.delenv("MEDSEG_LLM_MODEL", raising=False)
    r = build_report(_meas(), 0.2, "accepted", engine="llm")
    assert r["engine_used"] == "template" and "unavailable" in r["reason"]


def test_graph_produces_validated_report():
    out = run_one(build_graph(FakeSeg()), _contrasted(), "r")
    assert out["report"]["validated"] and out["report"]["engine_used"] == "template"
    assert out["history"][-1].startswith("[report]")


def test_template_names_tiny_fragments():
    m = np.zeros((100, 100), bool); m[20:70, 20:70] = True; m[90, 90] = True; m[5:7, 90:92] = True
    p = report_payload(analyze_mask(m), 0.2, "needs_human")
    t = template_report(p)
    assert "1 main region and 2 tiny fragments" in t and validate_report(t, p) == (True, "ok")
    m2 = np.zeros((100, 100), bool); m2[20:70, 20:70] = True; m2[90, 90] = True
    assert "1 main region and 1 tiny fragment " in template_report(report_payload(analyze_mask(m2), 0.2, "accepted"))
    one = np.zeros((100, 100), bool); one[20:70, 20:70] = True
    assert "one connected region" in template_report(report_payload(analyze_mask(one), 0.2, "accepted"))
