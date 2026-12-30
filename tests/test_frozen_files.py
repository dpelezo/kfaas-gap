"""tools/frozen_files.py: the files the MCP server runs, and the check against a tag."""

import importlib.util
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("frozen_files", ROOT / "tools" / "frozen_files.py")
assert _spec
assert _spec.loader
frozen_files = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen_files)


def test_it_follows_the_imports_of_the_real_server(monkeypatch):
    monkeypatch.chdir(ROOT)
    files = frozen_files.frozen_files()
    for name in ("mcp_server.py", "assistant.py", "report.py", "llm.py", "docs_folder.py", "__init__.py"):
        assert f"src/kfaas_gaps/{name}" in files
    for name in ("part_vectors.py", "vector_index.py", "vectors.py"):  # `mcp --vectors` (the third condition)
        assert f"src/kfaas_gaps/{name}" in files


def _repo(tmp_path) -> pathlib.Path:
    pkg = tmp_path / "src" / "kfaas_gaps"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "mcp_server.py").write_text("from . import helper\n\ndef f():\n    from kfaas_gaps import late\n")
    (pkg / "helper.py").write_text("X = 1\n")
    (pkg / "late.py").write_text("Y = 1\n")
    (pkg / "unused.py").write_text("Z = 1\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run([*git, "add", "."], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "x"], cwd=tmp_path, check=True)
    subprocess.run(["git", "tag", "v0"], cwd=tmp_path, check=True)
    return tmp_path


def test_relative_and_lazy_imports_count(tmp_path, monkeypatch):
    monkeypatch.chdir(_repo(tmp_path))
    names = [p.rsplit("/", 1)[1] for p in frozen_files.frozen_files()]
    assert names == ["__init__.py", "helper.py", "late.py", "mcp_server.py"]


def test_a_changed_file_fails_and_an_unused_one_doesnt(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "src" / "kfaas_gaps" / "unused.py").write_text("Z = 2\n")
    frozen_files.main(["--against", "v0"])
    assert "4 files are as tagged in v0" in capsys.readouterr().out
    (repo / "src" / "kfaas_gaps" / "late.py").write_text("Y = 2\n")
    with pytest.raises(SystemExit, match="late.py"):
        frozen_files.main(["--against", "v0"])


def test_a_deleted_dependency_counts_as_changed(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "src" / "kfaas_gaps" / "helper.py").unlink()
    with pytest.raises(SystemExit, match="helper.py"):
        frozen_files.main(["--against", "v0"])
