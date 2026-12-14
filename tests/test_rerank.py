from kfaas_gaps.rerank import MAX_WINDOWS, rerank, windows


def test_windows_overlap_and_are_capped():
    text = " ".join(str(i) for i in range(2000))
    w = windows(text, window=200, overlap=40)
    assert len(w) == MAX_WINDOWS
    assert w[1].split()[0] == "160"
    assert windows("") == [""]
    assert len(windows("a b c", window=200)) == 1


def test_a_document_ranks_by_its_best_window():
    def score(question, passages):
        return [10.0 if "needle" in p else 1.0 for p in passages]

    long_doc = " ".join(["hay"] * 300 + ["needle"])  # the needle is in its second window
    ordered = rerank("q", [("short", ["hay hay"]), ("long", [long_doc])], score)
    assert [d for d, _ in ordered] == ["long", "short"]


def test_ties_keep_the_given_order_and_nothing_gives_nothing():
    assert [d for d, _ in rerank("q", [("a", ["x"]), ("b", ["y"])], lambda q, ps: [0.0] * len(ps))] == [
        "a",
        "b",
    ]
    assert rerank("q", [], lambda q, ps: []) == []


def test_every_file_of_a_document_is_read_even_after_a_long_first_one():
    def score(question, passages):
        return [10.0 if "needle" in p else 1.0 for p in passages]

    first = " ".join(["hay"] * 5000)  # fills its own 8 windows
    ordered = rerank("q", [("other", ["x"]), ("shared", [first, "needle here"])], score)
    assert ordered[0][0] == "shared"


def test_a_document_without_text_is_refused():
    import pytest

    with pytest.raises(ValueError, match="no text"):
        rerank("q", [("d", [])], lambda q, ps: [0.0] * len(ps))
