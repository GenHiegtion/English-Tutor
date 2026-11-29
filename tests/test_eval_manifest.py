import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from english_tutor.evals.judges import CaseResult
from english_tutor.evals.manifest import (
    DIFF,
    HASHED,
    MANIFEST,
    PACKAGE,
    build_manifest,
    changed_inputs,
    describe_code,
    git_state,
    hash_path,
    load_manifest,
    uncommitted_diff,
    write_manifest,
)
from english_tutor.evals.run_eval import write_report

WHEN = datetime(2026, 11, 29, 10, 0, tzinfo=UTC)


class _Routed:
    def model_for(self, role: str) -> str:
        return "anthropic/claude-haiku-5.5"

    def provider_for(self, role: str) -> str | None:
        return "google-vertex"


def _manifest(**kw) -> dict:
    args = {"argv": ["run", "--repeat", "3"], "provider": _Routed(), "started_at": WHEN}
    return build_manifest(finished_at=WHEN, **{**args, **kw})


def test_hash_of_a_directory_changes_with_content_and_names(tmp_path):
    (tmp_path / "a.md").write_text("one")
    first = hash_path(tmp_path)
    assert hash_path(tmp_path) == first
    (tmp_path / "a.md").write_text("two")
    second = hash_path(tmp_path)
    (tmp_path / "a.md").rename(tmp_path / "b.md")
    assert len({first, second, hash_path(tmp_path)}) == 3


def test_every_hashed_input_exists():
    assert all((PACKAGE / rel).exists() for _, rel in HASHED)


def test_manifest_records_route_argv_and_hashes():
    m = _manifest()
    assert m["teacher"] == {
        "model": "anthropic/claude-haiku-5.5",
        "provider": "google-vertex",
        "fallback": None,
    }
    assert m["argv"] == ["run", "--repeat", "3"] and m["started_at"] == "2026-11-29T10:00:00+00:00"
    assert set(m["hashes"]) == {name for name, _ in HASHED}


COMMIT = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return done.stdout.decode()


def _repo(path: Path) -> Path:
    """A repo with a committed package at src/pkg and a file outside it."""
    (path / "src" / "pkg").mkdir(parents=True)
    (path / "src" / "pkg" / "prompt.md").write_text("old prompt\n")
    (path / "notes.md").write_text("notes\n")
    _git(path, "init", "-b", "main")
    _git(path, "add", ".")
    _git(path, *COMMIT, "commit", "-m", "init")
    return path


def test_git_state_in_a_repo_and_outside(tmp_path):
    assert git_state(tmp_path) == {"commit": None, "branch": None, "dirty": None}
    repo = _repo(tmp_path / "repo")
    clean = git_state(repo)
    assert clean["branch"] == "main" and clean["dirty"] is False and len(clean["commit"]) == 40
    (repo / "notes.md").write_text("changed\n")
    assert git_state(repo)["dirty"] is True


def test_uncommitted_diff_rebuilds_the_package_and_leaves_other_files_out(tmp_path):
    repo = _repo(tmp_path / "repo")
    package = repo / "src" / "pkg"
    assert uncommitted_diff(package) == "" and uncommitted_diff(tmp_path) == ""
    (package / "prompt.md").write_text("new prompt\n")
    (package / "added.md").write_text("a new file\n")
    (repo / "notes.md").write_text("private\n")
    diff = uncommitted_diff(package)
    assert "notes.md" not in diff and "private" not in diff

    run = tmp_path / "run"
    run.mkdir()
    write_manifest(run, _manifest(), diff)
    assert load_manifest(run)["uncommitted_diff"] == DIFF
    copy = tmp_path / "copy"
    _git(tmp_path, "clone", "-q", str(repo), str(copy))
    _git(copy, "apply", str(run / DIFF))
    assert (copy / "src/pkg/prompt.md").read_text() == "new prompt\n"
    assert (copy / "src/pkg/added.md").read_text() == "a new file\n"
    assert (copy / "notes.md").read_text() == "notes\n"


def test_no_diff_file_when_nothing_changed(tmp_path):
    write_manifest(tmp_path, _manifest())
    assert load_manifest(tmp_path)["uncommitted_diff"] is None
    assert not (tmp_path / DIFF).exists()


def test_describe_code_and_changed_inputs():
    m = {"git": {"commit": "abcdef0123", "branch": "main", "dirty": True}}
    assert describe_code(m) == "abcdef0 on main, with uncommitted changes"
    with_diff = {**m, "uncommitted_diff": DIFF}
    assert describe_code(with_diff).endswith(f"(package changes in {DIFF})")
    assert describe_code({"git": {"commit": None}}) == "unknown (not a git checkout)"
    ours = {"hashes": {"prompts": "1", "cases": "2", "new": "3"}}
    theirs = {"hashes": {"prompts": "1", "cases": "9"}}
    assert changed_inputs(ours, theirs) == ["cases"]


def _run_dir(path: Path, manifest: dict | None) -> Path:
    path.mkdir()
    result = CaseResult(id="x", mode="free_chat", cefr="A2", persona="lan", learner="hi")
    (path / "results.jsonl").write_text(result.model_dump_json() + "\n")
    if manifest is not None:
        write_manifest(path, manifest)
    return path


def test_report_names_the_code_and_what_changed_since_the_baseline(tmp_path):
    ours = _manifest()
    ours["git"] = {"commit": "1234567abc", "branch": "feature/x", "dirty": False}
    base = json.loads(json.dumps(ours))
    base["hashes"]["prompts"] = "different"
    run = _run_dir(tmp_path / "run", ours)
    assert load_manifest(run) == {**ours, "uncommitted_diff": None}

    report = write_report(run, _run_dir(tmp_path / "base", base))
    assert "- Code: 1234567 on feature/x\n" in report
    assert "- Changed since baseline: prompts\n" in report
    old = write_report(run, _run_dir(tmp_path / "old", None))
    assert f"unknown (baseline has no {MANIFEST})" in old


def test_report_of_a_run_without_manifest_is_unchanged(tmp_path):
    run = _run_dir(tmp_path / "run", None)
    assert "- Code:" not in write_report(run, None)
