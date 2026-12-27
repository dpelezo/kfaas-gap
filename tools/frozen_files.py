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

PACKAGE = "kfaas_gaps"
ROOT = os.path.join("src", PACKAGE)
START = "mcp_server"


def _file(module: str) -> str | None:
    """The source file of a kfaas_gaps module, or None for one outside the package."""
    if module != PACKAGE and not module.startswith(PACKAGE + "."):
        return None
    rest = module.split(".")[1:]
    for path in (os.path.join(ROOT, *rest) + ".py", os.path.join(ROOT, *rest, "__init__.py")):
        if os.path.isfile(path):
            return path
    return None


def _imports(path: str, module: str) -> set[str]:
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), path)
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


def frozen_files() -> list[str]:
    seen: dict[str, str] = {}
    todo = [f"{PACKAGE}.{START}"]
    while todo:
        module = todo.pop()
        path = _file(module)
        if not path or module in seen:
            continue
        seen[module] = path
        parts = module.split(".")
        todo += [".".join(parts[:i]) for i in range(2, len(parts))]  # parent packages run first
        todo += sorted(_imports(path, module))
    init = os.path.join(ROOT, "__init__.py")
    files = set(seen.values()) | ({init} if os.path.isfile(init) else set())
    return sorted(p.replace(os.sep, "/") for p in files)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The files the MCP server runs, checked against a tag.")
    parser.add_argument("--against", help="a tag: fail if any of the files differs from it")
    args = parser.parse_args(argv)
    files = frozen_files()
    if not args.against:
        print("\n".join(files))
        return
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
