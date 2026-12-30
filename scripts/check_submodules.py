"""Checks each scanner's implementation/ folder against its manifest (`make check`).

For every scanner folder given:
  - implementation/ holds one git submodule and nothing else;
  - the commit this repo pins for it, the commit checked out, and the manifest's
    `implementation.commit` are the same, and its URL is the manifest's `repo`;
  - no file in it is changed, added or removed. This doesn't rest on `git status`
    alone, which skips a file marked assume-unchanged or skip-worktree: every file of
    the commit is hashed from the disk and compared with the commit's own hash.
"""

from __future__ import annotations

import os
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


def differences(checkout: Path, path: str) -> list[str]:
    """Files on disk that aren't the files of the checked-out commit, however the index
    has been told to look at them."""
    found = []
    # A lower-case letter is assume-unchanged, S is skip-worktree: both hide changes.
    for line in git("ls-files", "-v", cwd=checkout).splitlines():
        if not line.startswith("H "):
            found.append(f"{path}: the index hides changes to {line[2:]} (flag {line[0]!r})")
    staged = git("diff-index", "--cached", "--name-only", "HEAD", cwd=checkout)
    found += [f"{path}: the index differs from the commit: {name}" for name in staged.splitlines()]

    entries = []  # (mode, hash, file name) for every file of the commit
    for entry in git("ls-tree", "-r", "-z", "HEAD", cwd=checkout).split("\0"):
        if entry:
            meta, name = entry.split("\t", 1)
            mode, _, sha = meta.split()
            entries.append((mode, sha, name))
    files = []
    for mode, sha, name in entries:
        file = checkout / name
        if mode == "120000":
            if not file.is_symlink():
                found.append(f"{path}: {name} is no longer a link")
                continue
            done = subprocess.run(
                ["git", "hash-object", "--stdin"],
                cwd=checkout,
                input=os.readlink(file).encode(),
                capture_output=True,
                check=True,
            )
            if done.stdout.decode().strip() != sha:
                found.append(f"{path}: {name} links somewhere else")
        elif mode in ("100644", "100755"):
            if file.is_symlink() or not file.is_file():
                found.append(f"{path}: {name} is missing or isn't a plain file")
            else:
                files.append((sha, name))
                if (mode == "100755") != os.access(file, os.X_OK):
                    found.append(f"{path}: {name} has another mode than the commit's")
        else:
            found.append(f"{path}: {name} has mode {mode}, which this check doesn't know")
    done = subprocess.run(
        ["git", "hash-object", "--stdin-paths"],
        cwd=checkout,
        input="".join(name + "\n" for _, name in files),
        capture_output=True,
        text=True,
        check=True,
    )
    hashes = done.stdout.split()
    if len(hashes) != len(files):
        return found + [f"{path}: hashed {len(hashes)} of {len(files)} files"]
    for (sha, name), on_disk in zip(files, hashes, strict=True):
        if sha != on_disk:
            found.append(f"{path}: {name} differs from the commit's file")
    return found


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
    found += differences(checkout, path)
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
