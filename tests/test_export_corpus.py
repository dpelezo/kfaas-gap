import json
import subprocess

import pytest
from tools.export_corpus import as_list, cut_unfinished_line, export, file_sha256, merge, seal, to_record


def _raw(**fields):
    return json.dumps(fields).encode()


def test_slack_messages_are_joined_and_date_kept():
    raw = _raw(
        dataset_doc_uuid="dsid_1",
        title_field_name="channel",
        channel="#eng",
        content_field_names="['messages']",
        messages=["first", "second"],
        last_message_ts="1700000000",
    )
    rec = to_record("generated_data/sources/slack/eng/t1.json", raw)
    assert rec == {
        "doc_id": "dsid_1",
        "source": "slack",
        "path": "slack/eng/t1.json",
        "title": "#eng",
        "text": "first\nsecond",
        "date": "1700000000",
    }


def test_missing_content_field_is_skipped():
    raw = _raw(
        dataset_doc_uuid="d",
        title_field_name="title",
        title="T",
        content_field_names=["body", "gone"],
        body="text",
    )
    assert to_record("generated_data/sources/jira/a.json", raw)["text"] == "text"


def test_unreadable_documents_raise():
    with pytest.raises(json.JSONDecodeError):
        to_record("generated_data/sources/jira/a.json", b"not json")
    with pytest.raises(ValueError, match="dataset_doc_uuid"):
        to_record("generated_data/sources/jira/a.json", _raw(title_field_name="t"))


def test_json_that_is_not_an_object_is_unreadable():
    with pytest.raises(ValueError, match="JSON object"):
        to_record("generated_data/sources/jira/a.json", b"[1, 2]")


def test_as_list():
    assert as_list("['a', 'b']") == ["a", "b"]
    assert as_list("plain text") == ["plain text"]
    assert as_list(None) == [None]


# --- export end to end, on a small temporary git repo -------------------------------------------

NAMES = ["jira/a.json", "jira/b.json", "slack/ç-über.json", "slack/d.json", "confluence/e.json"]


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _repo(tmp_path, names=NAMES):
    repo = tmp_path / "bench"
    _git(tmp_path, "init", "-q", str(repo))
    for i, name in enumerate(names):
        f = repo / "generated_data/sources" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(
            json.dumps(
                {
                    "dataset_doc_uuid": f"d{i}",
                    "title_field_name": "t",
                    "t": name,
                    "content_field_names": ["body"],
                    "body": f"text {i}",
                }
            )
        )
    (repo / "questions.jsonl").write_text("must never be exported\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "c")
    return repo


def _paths(path):
    return [json.loads(line)["path"] for line in path.read_text(encoding="utf-8").splitlines()]


def test_parts_run_one_after_another_cover_every_file_once(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out), 0, 2)
    export(str(repo), str(out), 1, 2)
    assert merge(str(repo), str(out), 2) == (len(NAMES), set())
    assert sorted(_paths(out)) == sorted(NAMES)


def test_non_ascii_file_name_is_exported(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    assert "slack/ç-über.json" in _paths(out)


def test_resume_cuts_a_half_written_line(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    lines = out.read_bytes().splitlines(keepends=True)
    out.write_bytes(b"".join(lines[:2]) + lines[2][:7])  # interrupted mid-record (inside a UTF-8 name)
    exported, bad = export(str(repo), str(out))
    assert (exported, bad) == (3, 0)
    assert sorted(_paths(out)) == sorted(NAMES)


def test_resume_from_another_commit_is_refused(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out), 0, 2)
    (repo / "generated_data/sources/jira/a.json").write_text('{"changed": true}')
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qam", "c2")
    with pytest.raises(SystemExit, match="start a new export"):
        export(str(repo), str(out), 1, 2)


def test_merge_refuses_an_unfinished_part(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out), 0, 2)
    export(str(repo), str(out), 1, 2)
    part = tmp_path / "corpus.jsonl.part1"
    part.write_bytes(part.read_bytes()[:-3])
    with pytest.raises(SystemExit, match="unfinished line"):
        merge(str(repo), str(out), 2)


def test_cut_unfinished_line(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_bytes(b'{"a": 1}\n{"b"')
    assert cut_unfinished_line(str(f)) == 4
    assert f.read_bytes() == b'{"a": 1}\n'
    f.write_bytes(b"no newline at all")
    assert cut_unfinished_line(str(f)) == 17
    assert f.read_bytes() == b""


def test_merge_refuses_a_part_that_stopped_between_records(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out), 0, 2)
    export(str(repo), str(out), 1, 2)
    part = tmp_path / "corpus.jsonl.part0"
    part.write_text(
        "".join(part.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="1 missing"):
        merge(str(repo), str(out), 2)


def test_unreadable_files_are_recorded_and_accounted_for(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    (repo / "generated_data/sources/jira/a.json").write_text("not json")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qam", "broken")
    export(str(repo), str(out), 0, 2)
    export(str(repo), str(out), 1, 2)
    assert merge(str(repo), str(out), 2) == (len(NAMES) - 1, {"jira/a.json"})


def test_resume_with_another_part_count_is_refused(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out), 0, 2)
    with pytest.raises(SystemExit, match="same number"):
        export(str(repo), str(out), 0, 3)


def test_a_file_both_exported_and_unreadable_is_refused(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out), 0, 2)
    export(str(repo), str(out), 1, 2)
    (tmp_path / "corpus.jsonl.part0.unreadable").write_text(_paths(tmp_path / "corpus.jsonl.part0")[0] + "\n")
    with pytest.raises(SystemExit, match="both exported and listed as unreadable"):
        merge(str(repo), str(out), 2)


def test_scalar_json_documents_are_logged_not_fatal(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    (repo / "generated_data/sources/jira/a.json").write_text("42")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qam", "scalar")
    assert export(str(repo), str(out)) == (len(NAMES) - 1, 1)


def test_seal_records_count_and_hash(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    manifest = seal(str(repo), str(out))
    assert manifest["documents"] == len(NAMES)
    assert manifest["corpus_sha256"] == file_sha256(str(out))
    assert json.loads((tmp_path / "corpus.jsonl.manifest.json").read_text())["corpus_sha256"] == file_sha256(
        str(out)
    )


def test_seal_refuses_an_incomplete_corpus(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    lines = out.read_text(encoding="utf-8").splitlines(keepends=True)
    out.write_text("".join(lines[:-1]) + lines[0], encoding="utf-8")  # same size in lines, one file twice
    with pytest.raises(SystemExit, match="more than once"):
        seal(str(repo), str(out))
    out.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 files missing and not logged"):
        seal(str(repo), str(out))


def test_a_corpus_without_its_manifest_needs_an_explicit_commit(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    commit = json.loads((tmp_path / "corpus.jsonl.manifest.json").read_text())["commit"]
    (tmp_path / "corpus.jsonl.manifest.json").unlink()
    with pytest.raises(SystemExit, match="name the commit"):
        seal(str(repo), str(out))
    manifest = seal(str(repo), str(out), commit=commit)
    assert manifest["sealed_without_export_manifest"] is True
    assert manifest["commit"] == commit


def test_a_named_commit_must_exist_and_match_the_export(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    with pytest.raises(SystemExit, match="is not a commit"):
        seal(str(repo), str(out), commit="0" * 40)
    _git(
        repo,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "later",
    )
    with pytest.raises(SystemExit, match="was exported from"):
        seal(str(repo), str(out), commit="HEAD")


def test_malformed_records_are_not_sealed(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    lines = out.read_text(encoding="utf-8").splitlines(keepends=True)
    bad = json.loads(lines[0])
    bad["doc_id"] = None
    out.write_text(json.dumps(bad) + "\n" + "".join(lines[1:]), encoding="utf-8")
    with pytest.raises(SystemExit, match="line 1: field 'doc_id'"):
        seal(str(repo), str(out))


def test_documents_without_an_id_are_unreadable():
    raw = _raw(dataset_doc_uuid=None, title_field_name="t", t="x", content_field_names=["t"])
    with pytest.raises(ValueError, match="dataset_doc_uuid"):
        to_record("generated_data/sources/jira/a.json", raw)


def test_a_named_branch_is_stored_as_its_commit(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    full = json.loads((tmp_path / "corpus.jsonl.manifest.json").read_text())["commit"]
    (tmp_path / "corpus.jsonl.manifest.json").unlink()
    assert seal(str(repo), str(out), commit="HEAD")["commit"] == full


def test_unpaired_surrogates_are_not_sealed(tmp_path):
    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    lines = out.read_text(encoding="utf-8").splitlines(keepends=True)
    out.write_text(
        lines[0].replace('"text": "', '"text": "\\ud800', 1) + "".join(lines[1:]), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="surrogate"):
        seal(str(repo), str(out))


def test_single_part_seal_counts_logged_unreadable_files(tmp_path):
    from tools.export_corpus import main

    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    (repo / "generated_data/sources/jira/a.json").write_text('{"dataset_doc_uuid": null}')
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qam", "no id")
    export(str(repo), str(out))
    main(["--seal", str(repo), str(out)])
    manifest = json.loads((tmp_path / "corpus.jsonl.manifest.json").read_text())
    assert (manifest["documents"], manifest["unreadable"]) == (len(NAMES) - 1, 1)


def test_a_stale_unreadable_log_is_not_accepted(tmp_path):
    from tools.export_corpus import main

    repo, out = _repo(tmp_path), tmp_path / "corpus.jsonl"
    export(str(repo), str(out))
    lines = out.read_text(encoding="utf-8").splitlines(keepends=True)
    out.write_text("".join(lines[:-1]), encoding="utf-8")  # the last file is missing...
    log = tmp_path / "corpus.jsonl.unreadable"
    log.write_text(json.loads(lines[0])["path"] + "\n")  # ...but the log names an exported one
    with pytest.raises(SystemExit, match="1 files missing and not logged as unreadable, 1 logged"):
        main(["--seal", str(repo), str(out)])
