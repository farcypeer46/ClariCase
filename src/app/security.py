"""Bounded single-process limits. Multi-instance deployments need a shared gateway."""
import threading
import time
from collections import OrderedDict


class RateLimiter:
    def __init__(self, limit=20, window=60, max_keys=10000):
        self.limit, self.window, self.max_keys = limit, window, max_keys
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def allow(self, key):
        now = time.monotonic()
        with self.lock:
            while self.entries and next(iter(self.entries.values()))[0] <= now - self.window:
                self.entries.popitem(last=False)
            start, count = self.entries.get(key, (now, 0))
            if count >= self.limit:
                return False
            if key not in self.entries and len(self.entries) >= self.max_keys:
                return False
            self.entries[key] = (start, count + 1)
            return True


login_limits = RateLimiter(5, 300)
track_limits = RateLimiter(20, 60)
