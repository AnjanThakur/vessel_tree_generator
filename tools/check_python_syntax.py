"""Compile tracked Python sources in memory without imports or bytecode writes."""

from __future__ import annotations

from pathlib import Path
import subprocess


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "*.py"], cwd=root
    ).decode("utf-8").split("\0")
    paths = {root / name for name in tracked if name}
    # Include new tools/tests while reviewing a change before staging it.
    paths.update((root / "tools").glob("*.py"))
    paths.update((root / "tests").glob("*.py"))
    for path in sorted(paths):
        compile(path.read_bytes(), str(path), "exec")
    print(f"PASS: {len(paths)} Python sources compile; no imports or bytecode written")


if __name__ == "__main__":
    main()
