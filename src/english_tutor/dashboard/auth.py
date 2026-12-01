"""Password sign-in for the dashboard: a signed, expiring cookie and a wrong-password budget.

The cookie key is derived from the password with scrypt, so a stolen cookie does not make
guessing the password cheap, sign-ins survive redeploys, and changing the password signs
every browser out.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from collections import deque

SESSION_COOKIE = "et_dashboard"
SESSION_TTL_S = 12 * 3600
# Marks a browser that signed in before: no access by itself, only its own failure budget,
# so strangers who spend the shared budget cannot lock the owner out.
DEVICE_COOKIE = "et_dashboard_device"
DEVICE_TTL_S = 90 * 24 * 3600
FAILURE_LIMIT = 10
FAILURE_WINDOW_S = 60.0
_SCRYPT_SALT = b"english-tutor-dashboard"
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_MAX_STAMP_DIGITS = 12


class FailureThrottle:
    """Too many wrong passwords within the window block every sign-in on this budget."""

    def __init__(self, limit: int = FAILURE_LIMIT, window_s: float = FAILURE_WINDOW_S) -> None:
        self._limit = limit
        self._window_s = window_s
        self._failures: deque[float] = deque()

    def _prune(self, now: float) -> None:
        while self._failures and now - self._failures[0] > self._window_s:
            self._failures.popleft()

    def blocked(self) -> bool:
        """Whether the failure budget is spent."""
        self._prune(time.monotonic())
        return len(self._failures) >= self._limit

    def record_failure(self) -> None:
        """Count one wrong password."""
        now = time.monotonic()
        self._prune(now)
        self._failures.append(now)


class DashboardKeys:
    """Checks the password and signs/verifies the session and device cookies."""

    def __init__(self, password: str) -> None:
        self._password = password.encode()
        key = hashlib.scrypt(
            self._password, salt=_SCRYPT_SALT, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32
        )
        self._keys = {
            purpose: hmac.new(key, purpose.encode(), hashlib.sha256).digest()
            for purpose in ("session", "device")
        }

    def password_matches(self, supplied: str) -> bool:
        """Constant-time comparison with the configured password."""
        return hmac.compare_digest(supplied.encode(), self._password)

    def _sign(self, purpose: str, expires_at: int) -> str:
        return hmac.new(self._keys[purpose], str(expires_at).encode(), hashlib.sha256).hexdigest()

    def issue(self, purpose: str, ttl_s: int, now: float | None = None) -> str:
        """A ``<expiry>.<signature>`` token for ``purpose`` (session or device)."""
        expires_at = int((time.time() if now is None else now) + ttl_s)
        return f"{expires_at}.{self._sign(purpose, expires_at)}"

    def valid(self, purpose: str, token: str | None, now: float | None = None) -> bool:
        """Whether the token was signed for ``purpose`` and has not expired."""
        if not token:
            return False
        stamp, _, signature = token.partition(".")
        if not (stamp.isascii() and stamp.isdigit() and len(stamp) <= _MAX_STAMP_DIGITS):
            return False
        if not signature.isascii():
            return False
        expires_at = int(stamp)
        if expires_at <= (time.time() if now is None else now):
            return False
        return hmac.compare_digest(signature, self._sign(purpose, expires_at))
