"""What an eval run ran with: code version, model, provider and hashes of its inputs.

``run_eval run`` writes ``manifest.json`` next to ``results.jsonl`` (plus ``uncommitted.diff``
when the package had changes not in the recorded commit), so two runs can be compared
knowing what changed between them. Hashes are sha256 (first 12 hex digits) over file paths and
contents; a directory hashes every file under it, in path order.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Protocol

import english_tutor

logger = logging.getLogger(__name__)
MANIFEST = "manifest.json"
DIFF = "uncommitted.diff"
PACKAGE = Path(english_tutor.__file__).resolve().parent
HASH_CHARS = 12
GIT_TIMEOUT_S = 10
# Inputs that change what the teacher says or how it is judged: (name, path under the package).
HASHED: tuple[tuple[str, str], ...] = (
    ("prompts", "prompts/templates"),
    ("personas", "data/personas.yaml"),
    ("scenarios", "data/scenarios.yaml"),
    ("blocked_terms", "data/blocked_terms.yaml"),
    ("cefr_wordlist", "data/cefr_wordlist.yaml"),
    ("cases", "evals/cases"),
    ("judge_instructions", "evals/judge_instructions.md"),
)


class _Routed(Protocol):
    def model_for(self, role: str) -> str: ...
    def provider_for(self, role: str) -> str | None: ...


def hash_path(path: Path) -> str:
    """sha256 of a file, or of every file under a directory (relative path + content)."""
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for file in files:
        if "__pycache__" in file.parts:
            continue
        digest.update(file.relative_to(path if path.is_dir() else path.parent).as_posix().encode())
        digest.update(b"\0")
        digest.update(file.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:HASH_CHARS]


def _git(root: Path, *args: str, ok: tuple[int, ...] = (0,)) -> str | None:
    """stdout of a git command run in ``root``, or None when git is missing or fails."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        # the manifest is a record, not a requirement: the run still counts without git info
        logger.warning("git %s failed in %s, manifest has no git state: %s", args[0], root, exc)
        return None
    return done.stdout if done.returncode in ok else None


def git_state(root: Path) -> dict[str, str | bool | None]:
    """Commit at HEAD and whether tracked or new files differ from it; None outside a repo."""
    commit = (_git(root, "rev-parse", "HEAD") or "").strip() or None
    status = _git(root, "status", "--porcelain") if commit else None
    branch = (_git(root, "branch", "--show-current") or "").strip() if commit else ""
    return {
        "commit": commit,
        "branch": branch or None,
        "dirty": bool(status.strip()) if status is not None else None,
    }


def uncommitted_diff(package: Path = PACKAGE) -> str:
    """Changes to the package not in HEAD, new files included, as a patch for ``git apply``.

    Only the package directory (``src/english_tutor``): never ``.env``, ``docs/`` or other files.
    Empty when nothing changed or outside a repo.
    """
    top = (_git(package, "rev-parse", "--show-toplevel") or "").strip()
    if not top:
        return ""
    root = Path(top)
    scope = package.relative_to(root).as_posix() if package.is_relative_to(root) else "."
    patch = _git(root, "diff", "--binary", "HEAD", "--", scope) or ""
    new_files = _git(root, "ls-files", "--others", "--exclude-standard", "--", scope) or ""
    for path in new_files.splitlines():
        # --no-index exits 1 when the files differ, which is always the case here
        patch += (
            _git(root, "diff", "--binary", "--no-index", "--", "/dev/null", path, ok=(1,)) or ""
        )
    return patch


def build_manifest(
    *,
    argv: list[str],
    provider: _Routed,
    started_at: datetime,
    finished_at: datetime,
    package: Path = PACKAGE,
) -> dict:
    """The manifest of a run: times, command line, git state, teacher route, input hashes."""
    return {
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "argv": argv,
        "git": git_state(package),
        "teacher": {
            "model": provider.model_for("teacher"),
            "provider": provider.provider_for("teacher"),
            "fallback": None,  # evals run without a fallback
        },
        "hashes": {name: hash_path(package / rel) for name, rel in HASHED},
    }


def write_manifest(run_dir: Path, manifest: dict, diff: str = "") -> None:
    """Write ``manifest.json``, and ``uncommitted.diff`` when the package had uncommitted changes.

    Rebuild the code of the run with ``git switch --detach <commit>`` then
    ``git apply <run_dir>/uncommitted.diff``.
    """
    manifest = {**manifest, "uncommitted_diff": DIFF if diff else None}
    if diff:
        (run_dir / DIFF).write_text(diff, encoding="utf-8")
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (run_dir / MANIFEST).write_text(text, encoding="utf-8")


def load_manifest(run_dir: Path) -> dict | None:
    """The run's manifest, or None for runs made before manifests existed."""
    path = run_dir / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def describe_code(manifest: dict) -> str:
    """One line for the report: commit, branch, uncommitted changes."""
    git = manifest.get("git") or {}
    if not git.get("commit"):
        return "unknown (not a git checkout)"
    text = git["commit"][:7]
    if git.get("branch"):
        text += f" on {git['branch']}"
    if git.get("dirty"):
        text += ", with uncommitted changes"
        if manifest.get("uncommitted_diff"):
            text += f" (package changes in {manifest['uncommitted_diff']})"
    return text


def changed_inputs(manifest: dict, baseline: dict) -> list[str]:
    """Names of hashed inputs that differ from the baseline's manifest."""
    ours, theirs = manifest.get("hashes", {}), baseline.get("hashes", {})
    return sorted(k for k in ours.keys() & theirs.keys() if ours[k] != theirs[k])
