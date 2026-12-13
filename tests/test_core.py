"""Fast unit tests (no GPU, no dataset).   Run:  python -m pytest -q tests   (or python tests/test_core.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxr.data import check_no_leakage  # noqa: E402
from cxr.metrics import choose_thresholds, expected_calibration_error, thresholded_metrics  # noqa: E402
from rag import interpret as I  # noqa: E402

LABELS = ["Effusion", "Mass"]


def test_leakage_check_catches_shared_patient():
    ok = {"train": pd.DataFrame({"patient_id": [1, 2]}), "test": pd.DataFrame({"patient_id": [3]})}
    check_no_leakage(ok)
    bad = {"train": pd.DataFrame({"patient_id": [1, 2]}), "test": pd.DataFrame({"patient_id": [2]})}
    try:
        check_no_leakage(bad)
        raise AssertionError("leakage not detected")
    except AssertionError as e:
        assert "leakage" in str(e).lower()


def test_thresholds_and_f1():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, (200, 2))
    p = np.clip(y * 0.6 + rng.rand(200, 2) * 0.5, 0, 1)
    th = choose_thresholds(y, p, LABELS)
    per, agg, _ = thresholded_metrics(y, p, LABELS, th)
    assert 0 < th["Effusion"] < 1 and agg["micro_f1"] > 0.8
    ece, _ = expected_calibration_error(y, p)
    assert 0 <= ece <= 1


def test_bands():
    f = I.select_findings({"Effusion": 0.7, "Mass": 0.2}, {"Effusion": 0.4, "Mass": 0.25}, LABELS)
    assert [(x["label"], x["band"]) for x in f] == [("Effusion", "higher"), ("Mass", "borderline")]


HITS = [{"sid": "S1", "text": "A pleural effusion is fluid in the pleural space.", "title": "Effusion",
         "section": "Definition", "label": "Effusion", "doc_id": "label_effusion", "chunk_id": "e#0",
         "source": "x", "score": 1.0}]
FIND = [{"label": "Effusion", "probability": 0.7, "threshold": 0.4, "band": "higher"}]


def test_validator_flags_problems():
    bad = {"summary": {"statement": "The patient has effusion.", "citations": ["S9"]},
           "findings": [], "limitations": [], "recommendation": {"statement": "Review.", "citations": []}}
    rep = I.validate(bad, HITS, FIND)
    assert not rep["passed"] and rep["banned_phrases"] and rep["unknown_citations"] == ["S9"]
    assert "recommendation" in rep["uncited"] and rep["missing_findings"] == ["Effusion"]


def test_repair_loop_with_mock_llm(monkeypatch=None):
    """First LLM answer is unsafe, second is fine -> result passes after one repair."""
    answers = iter([
        '{"summary":{"statement":"Patient has effusion","citations":["S1"]},"findings":[],'
        '"limitations":[],"recommendation":{"statement":"x","citations":["S1"]}}',
        '{"summary":{"statement":"Model raised effusion.","citations":["S1"]},"findings":[{"label":"Effusion",'
        '"probability":0.7,"band":"higher","statement":"The model output suggests features associated with '
        'effusion: fluid in the pleural space.","citations":["S1"]}],"limitations":[{"statement":"Pleural '
        'fluid may be small.","citations":["S1"]}],"recommendation":{"statement":"Radiologist review of the '
        'pleural space.","citations":["S1"]}}'])
    I.call_llm = lambda cfg, s, u: next(answers)
    I.retrieve_context = lambda r, f, k: [dict(h) for h in HITS]
    cfg = {"labels": LABELS, "rag": {"borderline_margin": 0.75, "top_k": 4,
                                     "llm": {"provider": "mock", "repair_attempts": 1}}}
    out = I.interpret(cfg, {"Effusion": 0.7, "Mass": 0.01}, {"Effusion": 0.4, "Mass": 0.5}, None, "img")
    assert out["attempts"] == 2 and out["validation"]["passed"]
    assert out["interpretation"]["disclaimer"] == I.DISCLAIMER


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
