"""Finishing a stopped detect run by merging a second run on what it left."""

import json

import pytest
from bench.system.merge_detect import main, merge, remaining

SETTINGS = {"deeper_search": {"kind": "keyword"}, "deep_k": 100, "quotes": {"min_words": 4}}


def _usage(model="m/x", calls=1, cost=0.1, unconfirmed=0):
    return {
        "model": model,
        "calls": calls,
        "prompt_tokens": 100 * calls,
        "completion_tokens": calls,
        "cost_usd": cost,
        "unconfirmed_tokens": unconfirmed,
    }


def _run(tmp_path, name, failed, diagnosed, errors=(), settings=SETTINGS, usage=None, quotes=True):
    d = tmp_path / name
    d.mkdir()
    labels = [{"id": q, "cause": "retrieval"} for q in diagnosed]
    details = [
        {
            "id": q,
            "cause": "retrieval",
            "evidence": ["doc"],
            "checks": [{"unverified": ["x"]}],
            "problems": [],
        }
        for q in diagnosed
    ]
    (d / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))
    (d / "details.jsonl").write_text("".join(json.dumps(r) + "\n" for r in details))
    summary = {
        "failed": failed,
        "labelled": len(diagnosed),
        "complete": len(diagnosed) == failed,
        "stopped_reason": None,
        "errors": [{"id": q, "error": "HTTP 402"} for q in errors],
        "settings": settings,
        "usage": usage or _usage(),
        **({"unverified_citations": len(diagnosed)} if quotes else {}),
    }
    (d / "summary.json").write_text(json.dumps(summary))
    return str(d)


@pytest.fixture
def failed(tmp_path):
    p = tmp_path / "failed.json"
    p.write_text(json.dumps(["q1", "q2", "q3", "q4"]))
    return str(p)


def test_what_the_first_run_left_is_listed(tmp_path, failed):
    first = _run(tmp_path, "first", 4, ["q1", "q3"], errors=["q2", "q4"])
    assert remaining(failed, first) == ["q2", "q4"]


def test_two_runs_merge_into_one_complete_output(tmp_path, failed):
    first = _run(tmp_path, "first", 4, ["q1", "q3"], errors=["q2", "q4"], usage=_usage(calls=3, cost=0.4))
    second = _run(tmp_path, "second", 2, ["q2", "q4"], usage=_usage(calls=1, cost=0.1))
    out = tmp_path / "out"
    summary = merge(failed, first, second, str(out))
    assert (summary["failed"], summary["labelled"], summary["complete"], summary["errors"]) == (
        4,
        4,
        True,
        [],
    )
    assert summary["usage"]["cost_usd"] == 0.5
    assert summary["usage"]["calls"] == 4
    assert [p["cost_usd"] for p in summary["usage"]["parts"]] == [0.4, 0.1]
    assert summary["unverified_citations"] == 4
    assert summary["by_cause"] == {"retrieval": 4}
    assert [json.loads(line)["id"] for line in (out / "labels.jsonl").read_text().splitlines()] == [
        "q1",
        "q3",
        "q2",
        "q4",
    ]
    assert json.loads((out / "summary.json").read_text()) == summary


def test_a_second_run_that_also_stops_leaves_the_merge_incomplete(tmp_path, failed):
    first = _run(tmp_path, "first", 4, ["q1", "q3"], errors=["q2", "q4"])
    second = _run(tmp_path, "second", 2, ["q2"], errors=["q4"])
    summary = merge(failed, first, second, str(tmp_path / "out"))
    assert (summary["labelled"], summary["complete"], summary["errors"]) == (
        3,
        False,
        [{"id": "q4", "error": "HTTP 402"}],
    )


@pytest.mark.parametrize(
    ("second_args", "error"),
    [
        ({"failed": 3, "diagnosed": ["q2", "q4"]}, "the first left 2"),
        ({"failed": 2, "diagnosed": ["q1", "q2"]}, "already diagnosed"),
        ({"failed": 2, "diagnosed": ["q2", "q4"], "settings": {**SETTINGS, "deep_k": 80}}, "settings differ"),
        ({"failed": 2, "diagnosed": ["q2", "q4"], "usage": _usage(model="m/other")}, "checker models differ"),
    ],
)
def test_a_mismatched_second_run_is_refused(tmp_path, failed, second_args, error):
    first = _run(tmp_path, "first", 4, ["q1", "q3"], errors=["q2", "q4"])
    second = _run(tmp_path, "second", **second_args)
    with pytest.raises(SystemExit, match=error):
        merge(failed, first, second, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_a_first_run_on_other_failures_is_refused(tmp_path, failed):
    with pytest.raises(SystemExit, match="not these 4"):
        remaining(failed, _run(tmp_path, "first", 5, ["q1"]))
    with pytest.raises(SystemExit, match="aren't in this list"):
        remaining(failed, _run(tmp_path, "other", 4, ["q9"]))


def test_files_that_disagree_are_refused(tmp_path, failed):
    first = _run(tmp_path, "first", 4, ["q1", "q3"])
    (tmp_path / "first" / "details.jsonl").write_text(
        json.dumps({"id": "q1", "checks": [], "problems": []}) + "\n"
    )
    with pytest.raises(SystemExit, match="don't list the same diagnoses"):
        remaining(failed, first)


def test_the_command_lists_then_merges(tmp_path, failed, capsys):
    first = _run(tmp_path, "first", 4, ["q1", "q3"], errors=["q2", "q4"])
    left = tmp_path / "left.json"
    main(["--remaining", failed, first, str(left)])
    assert json.loads(left.read_text()) == ["q2", "q4"]
    second = _run(tmp_path, "second", 2, ["q2", "q4"])
    main([failed, first, second, str(tmp_path / "out")])
    assert "merged: 4 of 4 failures diagnosed" in capsys.readouterr().out


# ---- after Qodo's review of #71 ----


def test_unconfirmed_tokens_are_summed(tmp_path, failed):
    first = _run(tmp_path, "first", 4, ["q1", "q3"], errors=["q2", "q4"], usage=_usage(unconfirmed=500))
    second = _run(tmp_path, "second", 2, ["q2", "q4"], usage=_usage(unconfirmed=300))
    assert merge(failed, first, second, str(tmp_path / "out"))["usage"]["unconfirmed_tokens"] == 800


def test_a_second_run_with_errors_outside_what_was_left_is_refused(tmp_path, failed):
    first = _run(tmp_path, "first", 4, ["q1", "q3"], errors=["q2", "q4"])
    second = _run(tmp_path, "second", 2, ["q2"], errors=["q9"])
    with pytest.raises(SystemExit, match="errors for failures the first didn't leave"):
        merge(failed, first, second, str(tmp_path / "out"))
