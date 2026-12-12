import json

import pytest
from bench.scorer.make_split import make_split

TYPES = {"basic": 10, "info_not_found": 4, "conflicting_info": 6}


def _answer_key(tmp_path):
    key, system = tmp_path / "key", tmp_path / "system"
    key.mkdir(parents=True)
    system.mkdir(parents=True)
    rows, n = [], 0
    for qtype, count in TYPES.items():
        for _ in range(count):
            n += 1
            rows.append(
                {
                    "question_id": f"qst_{n:04d}",
                    "question_type": qtype,
                    "question": f"question {n}?",
                    "gold_answer": "secret",
                    "expected_doc_ids": ["d"],
                }
            )
    (key / "questions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return key, system


def test_split_is_stratified_and_public_file_hides_the_key(tmp_path):
    key, system = _answer_key(tmp_path)
    mapping = make_split(str(key), str(system))
    for qtype, count in TYPES.items():
        tuning = sum(m["question_type"] == qtype and m["split"] == "tuning" for m in mapping.values())
        assert tuning == round(count * 0.3)
    public = [json.loads(line) for line in (system / "public_questions.jsonl").read_text().splitlines()]
    assert len(public) == sum(TYPES.values())
    assert all(set(p) == {"id", "question", "split"} for p in public)
    assert {p["id"] for p in public} == set(mapping)
    assert not any(p["id"].startswith("qst_") for p in public)


def test_split_is_made_only_once(tmp_path):
    key, system = _answer_key(tmp_path)
    make_split(str(key), str(system))
    with pytest.raises(SystemExit, match="made once"):
        make_split(str(key), str(system))


def test_a_failed_write_leaves_nothing_that_blocks_a_retry(tmp_path):
    key, system = _answer_key(tmp_path)
    missing = tmp_path / "no-such-dir"
    with pytest.raises(FileNotFoundError):
        make_split(str(key), str(missing))
    assert not (key / "split.json").exists()
    make_split(str(key), str(system))
    assert (key / "split.json").exists()


def test_public_order_is_not_reproducible(tmp_path):
    orders = []
    for run in range(2):
        key, system = _answer_key(tmp_path / str(run))
        make_split(str(key), str(system))
        rows = (system / "public_questions.jsonl").read_text().splitlines()
        orders.append([json.loads(r)["question"] for r in rows])
    assert orders[0] != orders[1]


def test_overlapping_folders_are_refused(tmp_path):
    key, _ = _answer_key(tmp_path)
    with pytest.raises(SystemExit, match="separate"):
        make_split(str(key), str(key))
    with pytest.raises(SystemExit, match="separate"):
        make_split(str(key), str(key / "public"))


def test_no_temp_files_are_left(tmp_path):
    key, system = _answer_key(tmp_path)
    make_split(str(key), str(system))
    leftovers = [p.name for p in [*key.iterdir(), *system.iterdir()] if p.name.endswith(".tmp")]
    assert leftovers == []


def test_a_running_split_blocks_a_second_one(tmp_path):
    key, system = _answer_key(tmp_path)
    (key / "split.lock").write_text("")
    with pytest.raises(SystemExit, match="another split is running"):
        make_split(str(key), str(system))
    assert not (key / "split.json").exists()


def test_publish_failure_before_the_marker_can_be_retried(tmp_path, monkeypatch):
    import os

    key, system = _answer_key(tmp_path)
    real_replace = os.replace

    def fail_on_marker(src, dst):
        if str(dst).endswith("split.json"):
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_marker)
    with pytest.raises(OSError, match="disk full"):
        make_split(str(key), str(system))
    monkeypatch.setattr(os, "replace", real_replace)
    assert not (key / "split.json").exists()
    assert not (key / "split.lock").exists()
    make_split(str(key), str(system))
    assert (key / "split.json").exists()
