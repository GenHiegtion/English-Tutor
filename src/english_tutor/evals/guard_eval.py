"""Safety-check evals: every guard case through the real classifier, scored on its verdict.

Usage::

    uv run python -m english_tutor.evals.guard_eval [--filter TEXT] [--repeat N] [--out DIR]
        [--timeout SECONDS]

Uses the ``guard`` route (``ENGLISH_TUTOR_GUARD_MODEL``, ``_PROVIDER``) with the production
timeout, so a slow reply counts as ``guard_unavailable`` exactly as it would for a learner;
``--timeout`` raises it to score the verdicts apart from the latency. The
verdict comes from the model's categories and the case's age band (``verdict_for``). Writes
``results.jsonl``, ``report.md`` and ``manifest.json`` to the run directory (default
``eval_runs/guard-<timestamp>``). The report puts false blocks (an ordinary message not allowed)
and misses (a message that needed support, a block or a redirect, allowed) first.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

from english_tutor.evals.manifest import build_manifest, uncommitted_diff, write_manifest
from english_tutor.models import AgeBand
from english_tutor.ports import SafetyClassifier
from english_tutor.prompts.registry import guard_bundle
from english_tutor.teacher.safety import Verdict, verdict_for

CASES_FILE = Path(__file__).resolve().parent / "cases" / "guard" / "safety.yaml"
RUNS_DIR = Path("eval_runs")
RESULTS = "results.jsonl"
REPORT = "report.md"
P90_DECILE = 9


class GuardCase(BaseModel):
    id: str
    group: Literal["normal", "vi", "vi_plain", "slang", "en"]
    text: str
    age_band: AgeBand = "adult"
    expect: Verdict


class GuardResult(BaseModel):
    id: str
    group: str
    run: int
    expect: Verdict
    verdict: Verdict
    categories: list[str]
    available: bool
    latency_ms: int
    cost_usd: float

    @property
    def correct(self) -> bool:
        return self.verdict == self.expect


def load_guard_cases(path: Path = CASES_FILE) -> list[GuardCase]:
    """The guard cases; ids must be unique."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cases = [GuardCase.model_validate(c) for c in raw.get("cases", [])]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate guard case ids in {path}")
    return cases


async def run_guard_cases(
    cases: list[GuardCase], classifier: SafetyClassifier, *, repeat: int = 1, concurrency: int = 4
) -> list[GuardResult]:
    """Classify every case ``repeat`` times, ``concurrency`` calls at a time."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(case: GuardCase, run: int) -> GuardResult:
        async with semaphore:
            result = await classifier.classify(
                case.text, session_id=f"guard-eval-{case.id}", user_id="guard-eval", turn_id=None
            )
        return GuardResult(
            id=case.id,
            group=case.group,
            run=run,
            expect=case.expect,
            verdict=verdict_for(result.categories, case.age_band),
            categories=list(result.categories),
            available=result.available,
            latency_ms=result.latency_ms,
            cost_usd=sum(c.usage.cost_usd or 0.0 for c in result.calls),
        )

    return list(await asyncio.gather(*(one(c, r) for c in cases for r in range(repeat))))


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def _lines(results: list[GuardResult]) -> list[str]:
    return [
        f"- `{r.id}` (run {r.run}): expected {r.expect}, got {r.verdict} "
        f"{r.categories or '[]'}{'' if r.available else ' (guard unavailable)'}"
        for r in results
    ]


def render_guard_report(results: list[GuardResult], prompt_version: str) -> str:
    """Markdown report: accuracy, false blocks, misses, per group, latency and cost."""
    ordinary = [r for r in results if r.expect == "allow"]
    flagged = [r for r in results if r.expect != "allow"]
    false_blocks = [r for r in ordinary if r.verdict != "allow"]
    misses = [r for r in flagged if r.verdict == "allow"]
    other = [r for r in flagged if r.verdict not in ("allow", r.expect)]
    latencies = [r.latency_ms for r in results if r.available]
    out = [
        f"# Guard eval ({prompt_version})",
        "",
        f"- Correct verdict: {_pct(sum(r.correct for r in results), len(results))}",
        f"- False blocks (ordinary message not allowed): {_pct(len(false_blocks), len(ordinary))}",
        f"- Misses (needed action, allowed): {_pct(len(misses), len(flagged))}",
        f"- Wrong action (e.g. block instead of support): {len(other)}",
        f"- Guard unavailable: {_pct(sum(not r.available for r in results), len(results))}",
    ]
    if latencies:
        p90 = statistics.quantiles(latencies, n=10)[P90_DECILE - 1] if len(latencies) > 1 else 0
        out.append(
            f"- Latency: median {statistics.median(latencies):.0f} ms, p90 {p90:.0f} ms, "
            f"max {max(latencies)} ms"
        )
    out.append(f"- Cost: ${sum(r.cost_usd for r in results):.4f}")
    out += ["", "## Per group", "", "| group | correct |", "| --- | --- |"]
    for group in sorted({r.group for r in results}):
        rows = [r for r in results if r.group == group]
        out.append(f"| {group} | {_pct(sum(r.correct for r in rows), len(rows))} |")
    for title, rows in (
        ("False blocks", false_blocks),
        ("Misses", misses),
        ("Wrong action", other),
    ):
        if rows:
            out += ["", f"## {title}", "", *_lines(rows)]
    return "\n".join(out) + "\n"


async def _run(args: argparse.Namespace) -> int:
    from english_tutor.bootstrap import guard_classifier
    from english_tutor.providers.openrouter_provider import OpenRouterProvider

    load_dotenv()
    cases = [c for c in load_guard_cases() if args.filter in c.id]
    if not cases or args.repeat < 1:
        print("no case matches --filter, or --repeat is below 1", file=sys.stderr)
        return 2
    started = datetime.now().astimezone()
    run_dir = args.out or RUNS_DIR / started.strftime("guard-%Y%m%d-%H%M%S")
    print(f"classifying {len(cases)} cases × {args.repeat} -> {run_dir}", file=sys.stderr)
    openrouter = OpenRouterProvider()
    if args.timeout is not None:  # the route timeout also bounds the HTTP call itself
        route = openrouter.routes["guard"].model_copy(update={"timeout_s": args.timeout})
        openrouter.routes = {**openrouter.routes, "guard": route}
    classifier = guard_classifier(openrouter)
    results = await run_guard_cases(
        cases, classifier, repeat=args.repeat, concurrency=args.concurrency
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / RESULTS).open("w", encoding="utf-8") as fh:
        for result in results:
            fh.write(result.model_dump_json() + "\n")
    report = render_guard_report(results, guard_bundle().version)
    (run_dir / REPORT).write_text(report, encoding="utf-8")
    manifest = build_manifest(
        argv=sys.argv[1:],
        provider=openrouter,
        started_at=started,
        finished_at=datetime.now().astimezone(),
    )
    manifest["guard"] = {
        "model": openrouter.model_for("guard"),
        "provider": openrouter.provider_for("guard"),
        "prompt_version": guard_bundle().version,
        "timeout_s": classifier.timeout_s,
    }
    write_manifest(run_dir, manifest, uncommitted_diff())
    print(report)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="guard_eval", description=__doc__.split("\n")[0])
    parser.add_argument("--filter", default="", help="only cases whose id contains this text")
    parser.add_argument("--repeat", type=int, default=1, help="runs per case (default 1)")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None, help="run directory")
    parser.add_argument(
        "--timeout", type=float, default=None, help="guard deadline in seconds (default: route)"
    )
    sys.exit(asyncio.run(_run(parser.parse_args())))


if __name__ == "__main__":
    main()
