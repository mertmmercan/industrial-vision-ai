"""In-memory sliding-window rate limiter with bounded memory.

Suitable for a single API process. With several workers/replicas use a shared store (e.g. Redis)
or rate-limit at the reverse proxy as well.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque


class RateLimiter:
    def __init__(self, max_events: int, window_seconds: float = 60.0, max_keys: int = 10_000) -> None:
        self.max_events = max_events
        self.window = window_seconds
        self.max_keys = max_keys
        self._events: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str) -> bool:
        """Record an event for ``key``. Returns False if the limit is exceeded."""
        now = time.monotonic()
        with self._lock:
            q = self._events.get(key)
            if q is None:
                q = deque()
                self._events[key] = q
                if len(self._events) > self.max_keys:
                    self._events.popitem(last=False)  # evict least recently seen key
            else:
                self._events.move_to_end(key)
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.max_events:
                return False
            q.append(now)
            return True

    def blocked(self, key: str) -> bool:
        """True if ``key`` is currently over the limit (does not record an event)."""
        now = time.monotonic()
        with self._lock:
            q = self._events.get(key)
            if not q:
                return False
            while q and now - q[0] > self.window:
                q.popleft()
            return len(q) >= self.max_events
