"""Consecutive-frame gate; evidence expires on gaps, failures or identity changes."""
from dataclasses import dataclass
from typing import Optional
from config import AUTH_MAX_GAP_SECONDS, AUTH_MIN_SECONDS, AUTH_REQUIRED_FRAMES


@dataclass
class VerificationGate:
    name: Optional[str] = None
    count: int = 0
    started: float = 0.0
    last: float = 0.0

    def reset(self):
        self.name, self.count, self.started, self.last = None, 0, 0.0, 0.0

    def update(self, name, live, now):
        if not live or not name:
            self.reset()
            return False
        if name != self.name or now - self.last > AUTH_MAX_GAP_SECONDS or now < self.last:
            self.reset()
            self.name, self.started = name, now
        self.count += 1
        self.last = now
        return self.count >= AUTH_REQUIRED_FRAMES and now - self.started >= AUTH_MIN_SECONDS
