import json

import pytest
from bench.scorer.make_split import make_split, opaque_id, read_key

TYPES = {"basic": 10, "info_not_found": 4, "conflicting_info": 6}
KEY = bytes(range(32))  # test key, obviously fake
OTHER_KEY = bytes(range(32, 64))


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


def _public(system):
    return [json.loads(line) for line in (system / "public_questions.jsonl").read_text().splitlines()]


def test_split_is_stratified_and_public_file_hides_the_key(tmp_path):
    key, system = _answer_key(tmp_path)
    mapping = make_split(str(key), str(system), KEY)
    for qtype, count in TYPES.items():
        tuning = sum(m["question_type"] == qtype and m["split"] == "tuning" for m in mapping.values())
        assert tuning == round(count * 0.3)
    public = _public(system)
    assert len(public) == sum(TYPES.values())
    assert all(set(p) == {"id", "question", "split"} for p in public)
    assert {p["id"] for p in public} == set(mapping)
    assert not any(p["id"].startswith("qst_") for p in public)
    assert [p["id"] for p in public] == sorted(p["id"] for p in public)


def test_the_same_key_rebuilds_byte_for_byte(tmp_path):
    key, system = _answer_key(tmp_path)
    make_split(str(key), str(system), KEY)
    first = ((key / "split.json").read_bytes(), (system / "public_questions.jsonl").read_bytes())
    (system / "public_questions.jsonl").unlink()  # for example, a fresh CI runner
    make_split(str(key), str(system), KEY)
    assert ((key / "split.json").read_bytes(), (system / "public_questions.jsonl").read_bytes()) == first


def test_a_different_key_cannot_remake_the_split(tmp_path):
    key, system = _answer_key(tmp_path)
    make_split(str(key), str(system), KEY)
    with pytest.raises(SystemExit, match="made once"):
        make_split(str(key), str(system), OTHER_KEY)


def test_different_keys_give_unrelated_ids_and_order(tmp_path):
    orders = []
    for n, k in enumerate((KEY, OTHER_KEY)):
        key, system = _answer_key(tmp_path / str(n))
        make_split(str(key), str(system), k)
        orders.append([p["question"] for p in _public(system)])
    assert orders[0] != orders[1]
    assert opaque_id(KEY, "qst_0001") != opaque_id(OTHER_KEY, "qst_0001")


def test_the_key_must_be_long_enough(monkeypatch):
    monkeypatch.setenv("SPLIT_KEY", "abc123")
    with pytest.raises(SystemExit, match="at least 64"):
        read_key()
    monkeypatch.setenv("SPLIT_KEY", "0f" * 32)
    assert read_key() == bytes([15] * 32)


def test_a_failed_write_leaves_nothing_that_blocks_a_retry(tmp_path):
    key, system = _answer_key(tmp_path)
    with pytest.raises(FileNotFoundError):
        make_split(str(key), str(tmp_path / "no-such-dir"), KEY)
    assert not (key / "split.json").exists()
    make_split(str(key), str(system), KEY)
    assert (key / "split.json").exists()


def test_overlapping_folders_are_refused(tmp_path):
    key, _ = _answer_key(tmp_path)
    with pytest.raises(SystemExit, match="separate"):
        make_split(str(key), str(key), KEY)
    with pytest.raises(SystemExit, match="separate"):
        make_split(str(key), str(key / "public"), KEY)


def test_no_temp_files_are_left(tmp_path):
    key, system = _answer_key(tmp_path)
    make_split(str(key), str(system), KEY)
    leftovers = [p.name for p in [*key.iterdir(), *system.iterdir()] if p.name.endswith((".tmp", ".lock"))]
    assert leftovers == []


def test_a_running_split_blocks_a_second_one(tmp_path):
    key, system = _answer_key(tmp_path)
    (key / "split.lock").write_text("")
    with pytest.raises(SystemExit, match="another split is running"):
        make_split(str(key), str(system), KEY)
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
        make_split(str(key), str(system), KEY)
    monkeypatch.setattr(os, "replace", real_replace)
    assert not (key / "split.json").exists()
    assert not (key / "split.lock").exists()
    make_split(str(key), str(system), KEY)
    assert (key / "split.json").exists()


def test_changed_question_wording_cannot_reuse_the_ids(tmp_path):
    key, system = _answer_key(tmp_path)
    make_split(str(key), str(system), KEY)
    text = (key / "questions.jsonl").read_text().replace("question 3?", "question three, reworded?")
    (key / "questions.jsonl").write_text(text)
    with pytest.raises(SystemExit, match="the key is right, so restore"):
        make_split(str(key), str(system), KEY)


def test_an_odd_length_key_is_refused(monkeypatch):
    monkeypatch.setenv("SPLIT_KEY", "0f" * 32 + "a")
    with pytest.raises(SystemExit, match="even number"):
        read_key()


def test_a_split_from_the_old_random_scheme_gets_clear_advice(tmp_path):
    key, system = _answer_key(tmp_path)
    (key / "split.json").write_text(json.dumps({"seed": 20261212, "questions": {}}))
    with pytest.raises(SystemExit, match="older id scheme"):
        make_split(str(key), str(system), KEY)


def test_a_repeated_question_id_is_an_answer_key_error(tmp_path):
    key, system = _answer_key(tmp_path)
    rows = (key / "questions.jsonl").read_text().splitlines()
    (key / "questions.jsonl").write_text("\n".join([*rows, rows[0]]) + "\n")
    with pytest.raises(SystemExit, match="repeats question ids"):
        make_split(str(key), str(system), KEY)
