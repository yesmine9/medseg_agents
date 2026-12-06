"""Smoke test of the demo without launching the Streamlit server (fake segmenter, no torch)."""
import ast
import json
from pathlib import Path

import numpy as np

from src.agents.graph import build_graph
from src.app_core import append_review, overlay, prepare_image, run_pipeline, uncertainty_map
from tests.test_graph import FakeSeg


class FakeSeg256(FakeSeg):
    def segment(self, img):
        p = np.zeros(img.shape[:2], np.float32); p[80:180, 80:180] = 0.95
        return p > 0.5, p

    def segment_mc(self, img, T):
        return None, None, np.zeros(img.shape[:2], np.float32)


def test_prepare_image_from_array_and_bytes(tmp_path):
    import cv2
    raw = (np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8)
    assert prepare_image(raw).shape == (256, 256, 3)
    ok, buf = cv2.imencode(".png", raw)
    img = prepare_image(buf.tobytes())
    assert img.shape == (256, 256, 3) and img.dtype == np.uint8


def test_pipeline_and_review_log(tmp_path):
    img = prepare_image((np.random.default_rng(1).random((256, 256, 3)) * 255).astype(np.uint8))
    res = run_pipeline(build_graph(FakeSeg256()), img, "demo")
    assert res["status"] == "accepted" and res["report"]["validated"]
    assert overlay(img, res["mask"]).shape == img.shape and uncertainty_map(res["std"]).shape == img.shape
    log = tmp_path / "reviews.jsonl"
    append_review(res, "reject", " wrong region ", "tester", tau=0.1, path=log)
    append_review(res, "accept", "", path=log)
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["verdict"] for r in recs] == ["reject", "accept"] and recs[0]["comment"] == "wrong region"


def test_app_file_parses_and_shows_disclaimer():
    src = Path("app/streamlit_app.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "not a medical device" in src
