"""bench/system/rank_units.py: rank units by meaning; print only hashes."""

import json

import numpy as np
import pytest
from bench.system.rank_units import main, rank, tuning_questions, unit_hash
from bench.system.units import Unit

from kfaas_gaps.vector_index import BGE_PREFIX


def _unit(uid, statement):
    return Unit(uid, "d1", "wiki/a.json", statement, statement)


UNITS = [
    _unit("u-limit", "The upload limit is 10MiB per file."),
    _unit("u-plants", "Water the snake plants every 4 to 6 weeks."),
    _unit("u-endpoint", "The suggestions endpoint is POST /optimize/v1/suggestions."),
]
# a fake embedder: a fixed vector per known text (no model, no network)
VECS = {
    UNITS[0].statement: [1, 0, 0],
    UNITS[1].statement: [0, 1, 0],
    UNITS[2].statement: [0, 0, 1],
    BGE_PREFIX + "How big can an upload be?": [0.9, 0.1, 0.0],
    BGE_PREFIX + "Which endpoint gives suggestions?": [0.1, 0.0, 0.8],
}


def fake_embed(texts):
    return np.asarray([VECS[t] for t in texts], dtype=np.float32)


QUESTIONS = [
    {"id": "q_1", "question": "How big can an upload be?", "split": "tuning"},
    {"id": "q_2", "question": "Which endpoint gives suggestions?", "split": "tuning"},
]


def test_units_are_ranked_by_meaning_and_named_only_by_hash():
    ranked = rank(QUESTIONS, UNITS, fake_embed, top=2)
    assert ranked["q_1"] == [unit_hash("u-limit"), unit_hash("u-plants")]
    assert ranked["q_2"] == [unit_hash("u-endpoint"), unit_hash("u-limit")]
    printed = json.dumps(ranked)
    for private in ("u-limit", "10MiB", "d1"):
        assert private not in printed


def test_questions_get_the_bge_prefix_and_units_do_not():
    seen = []

    def spy(texts):
        seen.extend(texts)
        return fake_embed(texts)

    rank(QUESTIONS, UNITS, spy, top=1)
    assert all(t.startswith(BGE_PREFIX) for t in seen[len(UNITS) :])
    assert not any(t.startswith(BGE_PREFIX) for t in seen[: len(UNITS)])


@pytest.mark.parametrize(
    ("units", "top", "embed", "error"),
    [
        (UNITS, 0, fake_embed, "top must be at least 1"),
        ([], 5, fake_embed, "no units"),
        (UNITS, 5, lambda texts: np.zeros((len(texts), 3), dtype=np.float32), "all zeros"),
        (UNITS, 5, lambda texts: fake_embed(texts)[:-1], "different number of vectors"),
    ],
)
def test_bad_inputs_are_refused(units, top, embed, error):
    with pytest.raises(ValueError, match=error):
        rank(QUESTIONS, units, embed, top=top)


def test_only_tuning_questions_are_read(tmp_path):
    p = tmp_path / "public.jsonl"
    rows = [*QUESTIONS, {"id": "q_3", "question": "Held out?", "split": "held_out"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [r["id"] for r in tuning_questions(str(p))] == ["q_1", "q_2"]
    p.write_text(json.dumps({"id": "q_3", "question": "x", "split": "held_out"}) + "\n")
    with pytest.raises(ValueError, match="no tuning questions"):
        tuning_questions(str(p))
    p.write_text(json.dumps({"id": "q_1", "question": "x", "split": "tuning", "answer": "leak"}) + "\n")
    with pytest.raises(ValueError, match="exactly id, question and split"):
        tuning_questions(str(p))


def test_the_command_line_writes_hashes_with_the_model_identity(tmp_path, monkeypatch):
    import kfaas_gaps.vectors as vectors

    public, serve, out = tmp_path / "public.jsonl", tmp_path / "serve.jsonl", tmp_path / "ranked.json"
    public.write_text("".join(json.dumps(r) + "\n" for r in QUESTIONS))
    serve.write_text("".join(json.dumps(u.__dict__) + "\n" for u in UNITS))
    monkeypatch.setattr(
        vectors,
        "fastembed_embedder",
        lambda: vectors.Embedder(fake_embed, lambda texts: [len(t) for t in texts], "f" * 64),
    )
    main([str(public), str(serve), str(out), "--top", "1"])
    data = json.loads(out.read_text())
    assert data == {
        "model_sha256": "f" * 64,
        "units": 3,
        "ranked": {"q_1": [unit_hash("u-limit")], "q_2": [unit_hash("u-endpoint")]},
    }
