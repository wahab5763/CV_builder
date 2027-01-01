"""Thread-safe in-memory sliding-window rate limiter (per-owner and per-IP)."""

import threading
import time
from collections import defaultdict, deque

from config import Settings
from guardrails import RateLimitError


class SlidingWindowRateLimiter:
    """Enforces per-IP request/min and per-owner session/hour ceilings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._ip_hits: dict[str, deque[float]] = defaultdict(deque)
        self._owner_sessions: dict[str, deque[float]] = defaultdict(deque)

    def check_ip_request(self, client_ip: str) -> None:
        """Enforce max requests per minute per client IP (HTTP 429)."""
        now = time.monotonic()
        cutoff = now - 60.0
        limit = self._settings.rate_limit_requests_per_minute
        with self._lock:
            q = self._ip_hits[client_ip]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                raise RateLimitError(
                    f"Rate limit exceeded ({limit} requests/minute). Please retry shortly."
                )
            q.append(now)

    def check_session_creation(self, owner_key: str) -> None:
        """Enforce max new sessions per hour per owner/IP (HTTP 429)."""
        now = time.monotonic()
        cutoff = now - 3600.0
        limit = self._settings.rate_limit_sessions_per_hour
        with self._lock:
            q = self._owner_sessions[owner_key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                raise RateLimitError(
                    f"Session creation limit reached ({limit}/hour). "
                    "Please delete or wait before starting another."
                )
            q.append(now)
