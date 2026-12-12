import pathlib
import subprocess

import pytest

from kfaas_gaps.duplicates import groups, normalise, signatures

SRC = pathlib.Path(__file__).resolve().parents[1] / "src/kfaas_gaps/native/minhash.c"


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "minhash"
    subprocess.run(["gcc", "-O2", "-o", str(out), str(SRC)], check=True)
    return str(out)


BASE = (
    "the enterprise tier rate limit for project nebula was raised after the march review "
    "and the change applies to every region starting next quarter with a phased rollout plan"
)


def test_near_duplicate_found_and_unrelated_not(binary):
    texts = [BASE, BASE.replace("march", "april"), "printer on floor two is jammed again " * 5, "too short"]
    sig = signatures(texts, binary)
    assert sig.shape == (4, 128)
    found, kept, _, _ = groups(sig, threshold=0.5)
    assert found == [[0, 1]]
    assert all(sig[3] == 0xFFFFFFFF)


def test_normalise():
    assert normalise("Rate-Limit: 5,000/min!") == "rate limit 5 000 min"


def test_chain_of_versions_forms_one_group(binary):
    v2 = BASE.replace("march", "april")
    v3 = v2.replace("next quarter", "this quarter")
    sig = signatures([BASE, "unrelated words entirely " * 4, v2, v3], binary)
    found, _, _, _ = groups(sig, threshold=0.5)
    assert found == [[0, 2, 3]]
