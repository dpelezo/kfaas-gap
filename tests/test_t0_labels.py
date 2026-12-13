"""The T0 hand labels are frozen: written before any judge's verdicts, and never edited after."""

import hashlib
import json
import pathlib
import re

LABELS = pathlib.Path(__file__).resolve().parents[1] / "bench" / "scorer" / "t0_labels.json"
# Changing this needs the owner's decision, recorded in the PR that changes it.
FROZEN_SHA256 = "c009f4673af248e076ca74a36b1f5b589a0c391abafb413fb672e752256a54d2"


def test_the_labels_are_unchanged():
    assert hashlib.sha256(LABELS.read_bytes()).hexdigest() == FROZEN_SHA256


def test_the_summary_counts_match_the_labels():
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    labels = data["labels"]
    assert data["count"] == len(labels)
    assert data["correct"] == sum(v is True for v in labels.values())
    assert all(isinstance(v, bool) for v in labels.values())
    assert all(re.fullmatch(r"qst_\d{4}", k) for k in labels)
