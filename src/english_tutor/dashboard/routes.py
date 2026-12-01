"""Dashboard routes: the page, sign-in, and read-only JSON under ``/dashboard/api``.

Off (404) unless ``ENGLISH_TUTOR_DASHBOARD_PASSWORD`` is set and the service has a database.
Answers can hold learners' names and words, so every data route needs the session cookie
and nothing is cached by the browser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from english_tutor.api.errors import ApiError
from english_tutor.dashboard.auth import (
    DEVICE_COOKIE,
    DEVICE_TTL_S,
    FAILURE_WINDOW_S,
    SESSION_COOKIE,
    SESSION_TTL_S,
    DashboardKeys,
    FailureThrottle,
)
from english_tutor.dashboard.facts import LOCAL_TZ
from english_tutor.dashboard.reader import DashboardReader, parse_day
from english_tutor.dashboard.report import Filters, ReportError

PREFIX = "/dashboard"
DEFAULT_DAYS = 7
MAX_TURN_ID = 40  # messages.turn_id is String(40)
STATIC_DIR = Path(__file__).parent / "static"
ASSET_TYPES: dict[str, str] = {
    "app.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "charts.js": "text/javascript; charset=utf-8",
    "login.js": "text/javascript; charset=utf-8",
}
NO_STORE = {"Cache-Control": "no-store"}
PAGE_HEADERS = {
    **NO_STORE,
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex, nofollow",
}

router = APIRouter(prefix=PREFIX, include_in_schema=False)


@dataclass
class DashboardState:
    """The reader, the password keys and the wrong-password budgets."""

    reader: DashboardReader
    keys: DashboardKeys
    shared_throttle: FailureThrottle = field(default_factory=FailureThrottle)
    device_throttle: FailureThrottle = field(default_factory=FailureThrottle)


def _load(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


PAGES: dict[str, str] = {name: _load(name) for name in ("index.html", "login.html")}
ASSETS: dict[str, str] = {name: _load(name) for name in ASSET_TYPES}


def _state(request: Request) -> DashboardState:
    state = getattr(request.app.state, "dashboard", None)
    if state is None:
        raise ApiError(404, "not_found", "Not Found")
    return state


def _signed_in(request: Request, state: DashboardState) -> bool:
    return state.keys.valid("session", request.cookies.get(SESSION_COOKIE))


def _require_session(request: Request) -> DashboardState:
    state = _state(request)
    if not _signed_in(request, state):
        raise ApiError(401, "unauthorized", "sign in required")
    return state


Signed = Annotated[DashboardState, Depends(_require_session)]


def _filters(
    date_from: Annotated[str | None, Query(alias="from", max_length=10)] = None,
    date_to: Annotated[str | None, Query(alias="to", max_length=10)] = None,
    channel: Annotated[str | None, Query(max_length=10)] = None,
    mode: Annotated[str | None, Query(max_length=12)] = None,
    persona: Annotated[str | None, Query(max_length=40)] = None,
    scenario: Annotated[str | None, Query(max_length=60)] = None,
    user_id: Annotated[str | None, Query(max_length=36)] = None,
    session_id: Annotated[str | None, Query(max_length=36)] = None,
) -> Filters:
    today = today_local()
    try:
        end = parse_day(date_to, today)
        start = parse_day(date_from, end - timedelta(days=DEFAULT_DAYS - 1))
        return Filters(
            start,
            end,
            channel=channel or None,
            mode=mode or None,
            persona_id=persona or None,
            scenario_id=scenario or None,
            user_id=(user_id or "").strip() or None,
            session_id=(session_id or "").strip() or None,
        )
    except ReportError as exc:
        raise ApiError(400, "bad_request", str(exc)) from exc


FilterDep = Annotated[Filters, Depends(_filters)]


def _json(data: Any) -> JSONResponse:
    return JSONResponse(data, headers=NO_STORE)


async def _run(coro: Any) -> JSONResponse:
    try:
        return _json(await coro)
    except ReportError as exc:
        raise ApiError(400, "bad_request", str(exc)) from exc


def _is_https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    return request.url.scheme == "https" or forwarded == "https"


# ------------------------------------------------------------------------------- pages
@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
async def page(request: Request) -> HTMLResponse:
    """The dashboard when signed in, the sign-in form otherwise."""
    state = _state(request)
    name = "index.html" if _signed_in(request, state) else "login.html"
    return HTMLResponse(PAGES[name], headers=PAGE_HEADERS)


@router.get("/assets/{name}")
async def asset(name: str, request: Request) -> Response:
    """The dashboard's own CSS and JS (no data in them)."""
    _state(request)
    if name not in ASSETS:
        raise ApiError(404, "not_found", "Not Found")
    return Response(
        ASSETS[name],
        media_type=ASSET_TYPES[name],
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"},
    )


class Login(BaseModel):
    password: str = Field(max_length=500)


@router.post("/login")
async def login(request: Request, body: Login) -> JSONResponse:
    """Check the password and set the session cookie (HttpOnly, SameSite=Strict)."""
    state = _state(request)
    known = state.keys.valid("device", request.cookies.get(DEVICE_COOKIE))
    throttle = state.device_throttle if known else state.shared_throttle
    if throttle.blocked():
        raise ApiError(
            429,
            "rate_limited",
            "too many wrong passwords, try again in a minute",
            headers={"Retry-After": str(int(FAILURE_WINDOW_S))},
        )
    if not state.keys.password_matches(body.password):
        throttle.record_failure()
        raise ApiError(401, "unauthorized", "wrong password")
    secure = _is_https(request)
    response = _json({"ok": True})
    response.set_cookie(
        SESSION_COOKIE,
        state.keys.issue("session", SESSION_TTL_S),
        max_age=SESSION_TTL_S,
        path=PREFIX,
        httponly=True,
        samesite="strict",
        secure=secure,
    )
    response.set_cookie(
        DEVICE_COOKIE,
        state.keys.issue("device", DEVICE_TTL_S),
        max_age=DEVICE_TTL_S,
        path=f"{PREFIX}/login",
        httponly=True,
        samesite="strict",
        secure=secure,
    )
    return response


@router.post("/logout")
async def logout(request: Request) -> JSONResponse:
    """Clear the session cookie."""
    _state(request)
    response = _json({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path=PREFIX)
    return response


# -------------------------------------------------------------------------------- data
@router.get("/api/options")
async def options(state: Signed) -> JSONResponse:
    """Values for the filter menus."""
    return await _run(state.reader.options())


@router.get("/api/report")
async def report(state: Signed, filters: FilterDep) -> JSONResponse:
    """KPIs, series and breakdowns of the window (and the window before it)."""
    return await _run(state.reader.report(filters))


@router.get("/api/months")
async def months(state: Signed, filters: FilterDep) -> JSONResponse:
    """Totals of every month, with daily cost for same-days comparisons."""
    return await _run(state.reader.months(filters))


@router.get("/api/turns")
async def turns(
    state: Signed,
    filters: FilterDep,
    outcome: Annotated[str | None, Query(max_length=20)] = None,
    verdict: Annotated[str | None, Query(max_length=20)] = None,
    flag: Annotated[str | None, Query(max_length=40)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> JSONResponse:
    """One page of turns, newest first."""
    return await _run(
        state.reader.turn_list(
            filters,
            outcome=outcome or None,
            verdict=verdict or None,
            flag=flag or None,
            limit=limit,
            offset=offset,
        )
    )


@router.get("/api/sessions")
async def session_list(
    state: Signed,
    filters: FilterDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> JSONResponse:
    """One page of sessions, latest activity first."""
    return await _run(state.reader.session_list(filters, limit=limit, offset=offset))


@router.get("/api/turn/{turn_id}")
async def turn_detail(state: Signed, turn_id: str) -> JSONResponse:
    """One turn: its messages, calls and flags."""
    detail = await state.reader.turn_detail(turn_id) if len(turn_id) <= MAX_TURN_ID else None
    if detail is None:
        raise ApiError(404, "not_found", "unknown turn")
    return _json(detail)


@router.get("/api/session/{session_id}")
async def session_detail(state: Signed, session_id: str) -> JSONResponse:
    """One session: every message, grouped by turn, with each turn's calls."""
    detail = await state.reader.session_detail(session_id)
    if detail is None:
        raise ApiError(404, "not_found", "unknown session")
    return _json(detail)


def today_local() -> date:
    """Today in the dashboard's time zone."""
    return datetime.now(LOCAL_TZ).date()
