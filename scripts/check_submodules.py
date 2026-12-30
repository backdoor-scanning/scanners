"""Checks each scanner's implementation/ folder against its manifest (`make check`).

For every scanner folder given:
  - implementation/ holds one git submodule and nothing else;
  - the commit this repo pins for it, the commit checked out, and the manifest's
    `implementation.commit` are the same, and its URL is the manifest's `repo`;
  - no file in it is changed, added or removed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, cwd: Path = ROOT) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def problems(scanner: str) -> list[str]:
    manifest = yaml.safe_load((ROOT / scanner / "scanner.yaml").read_text())
    wanted = manifest["implementation"]["commit"]
    repo = manifest["implementation"]["repo"]
    folder = f"{scanner}/implementation"

    # What this repo tracks under implementation/: one submodule (mode 160000).
    tracked = [line.split(maxsplit=3) for line in git("ls-files", "-s", "--", folder).splitlines()]
    links = [(sha, path) for mode, sha, _, path in tracked if mode == "160000"]
    others = [path for mode, _, _, path in tracked if mode != "160000"]
    found = [f"{path}: a file of this repo under implementation/" for path in others]
    on_disk = sorted(p.name for p in (ROOT / folder).iterdir())
    if len(links) != 1:
        return found + [f"{folder}: expected one submodule, found {len(links)}"]
    pinned, path = links[0]
    if on_disk != [Path(path).name]:
        found.append(f"{folder}: holds {on_disk}, expected only {Path(path).name}")

    if pinned != wanted:
        found.append(f"{path}: this repo pins {pinned}, and scanner.yaml says {wanted}")
    url = git("config", "-f", ".gitmodules", f"submodule.{path}.url").strip()
    if url.removesuffix(".git") != repo.removesuffix(".git"):
        found.append(f"{path}: .gitmodules says {url}, and scanner.yaml says {repo}")

    checkout = ROOT / path
    if not (checkout / ".git").exists():
        return found + [f"{path}: not checked out (run: git submodule update --init)"]
    head = git("rev-parse", "HEAD", cwd=checkout).strip()
    if head != wanted:
        found.append(f"{path}: {head} is checked out, and scanner.yaml says {wanted}")
    changed = git("status", "--porcelain", "--untracked-files=all", "--ignored", cwd=checkout)
    found += [f"{path}: changed: {line}" for line in changed.splitlines()]
    return found


def main(scanners: list[str]) -> int:
    failed = 0
    for scanner in scanners:
        found = problems(scanner)
        for problem in found:
            print(problem, file=sys.stderr)
        failed += bool(found)
        if not found:
            print(f"{scanner}: implementation is at its manifest's commit and unchanged")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
