"""The files of src/kfaas_gaps/ the MCP server runs, by following its imports; with --against TAG,
fail if any differs from that tag (T1 through the MCP server, bench/plan.md: the method as tagged).

    python3 -I tools/frozen_files.py [--against v0.1.0]

Run from the repo root. Standard library only. Follows `import kfaas_gaps.x` and
`from kfaas_gaps.x import ...` (and relative imports) from kfaas_gaps.mcp_server, at any depth,
including imports inside functions, so a lazily imported module is counted too.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from collections.abc import Callable

PACKAGE = "kfaas_gaps"
ROOT = f"src/{PACKAGE}"
START = "mcp_server"


Read = Callable[[str], "str | None"]  # a file's text, or None when there's no such file


def _here(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _at(tag: str) -> Read:
    def read(path: str) -> str | None:
        shown = subprocess.run(["git", "show", f"{tag}:{path}"], capture_output=True, text=True)
        return shown.stdout if shown.returncode == 0 else None

    return read


def _file(module: str, read: Read) -> tuple[str, str] | None:
    """The source file of a kfaas_gaps module and its text, or None for one outside the package."""
    if module != PACKAGE and not module.startswith(PACKAGE + "."):
        return None
    rest = module.split(".")[1:]
    for path in ("/".join([ROOT, *rest]) + ".py", "/".join([ROOT, *rest, "__init__.py"])):
        text = read(path)
        if text is not None:
            return path, text
    return None


def _imports(path: str, text: str, module: str) -> set[str]:
    tree = ast.parse(text, path)
    package = module if path.endswith("__init__.py") else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                origin = ".".join([*base, node.module] if node.module else base)
            else:
                origin = node.module or ""
            found.add(origin)
            found.update(f"{origin}.{alias.name}" for alias in node.names)  # a submodule, if it is one
    return found


def frozen_files(read: Read = _here) -> list[str]:
    """The files the server's imports reach, as `read` sees the tree: the working tree, or a tag."""
    seen: dict[str, str] = {}
    todo = [f"{PACKAGE}.{START}"]
    while todo:
        module = todo.pop()
        found = _file(module, read)
        if not found or module in seen:
            continue
        path, text = found
        seen[module] = path
        parts = module.split(".")
        todo += [".".join(parts[:i]) for i in range(2, len(parts))]  # parent packages run first
        todo += sorted(_imports(path, text, module))
    init = f"{ROOT}/__init__.py"
    files = set(seen.values()) | ({init} if read(init) is not None else set())
    return sorted(files)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The files the MCP server runs, checked against a tag.")
    parser.add_argument("--against", help="a tag: fail if any of the files differs from it")
    args = parser.parse_args(argv)
    files = frozen_files()
    if not args.against:
        print("\n".join(files))
        return
    # the tag's own closure too, so a file the server needed then and is gone now counts as changed
    files = sorted(set(files) | set(frozen_files(_at(args.against))))
    changed = subprocess.run(
        ["git", "diff", "--name-only", args.against, "--", *files], capture_output=True, text=True, check=True
    ).stdout.split()
    if changed:
        raise SystemExit(f"these differ from {args.against}: {', '.join(changed)}")
    print(
        f"{len(files)} files are as tagged in {args.against}: {', '.join(os.path.basename(f) for f in files)}"
    )


if __name__ == "__main__":
    sys.exit(main())
