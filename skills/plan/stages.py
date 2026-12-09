"""Stage machine with memory and retries: the 'plan' layer of a code policy.

A policy is a list of ``Stage`` objects. Each call, the active stage produces an
action chunk; its ``done`` check advances to the next stage, and its ``failed``
check sends the machine back to ``retry_to`` (bounded by ``max_retries``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

Act = Callable[[dict, dict], Any]
Check = Callable[[dict, dict], bool]


def _never(z, mem):
    return False


@dataclass
class Stage:
    name: str
    act: Act
    done: Check
    failed: Check = _never
    retry_to: str | None = None
    max_retries: int = 2


@dataclass
class StageMachine:
    stages: list[Stage]
    k: int = 0
    memory: dict = field(default_factory=dict)
    retries: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    def reset(self):
        self.k, self.memory, self.retries, self.log = 0, {}, {}, []

    @property
    def finished(self) -> bool:
        return self.k >= len(self.stages)

    @property
    def stage(self) -> str:
        return "finished" if self.finished else self.stages[self.k].name

    def _index(self, name: str) -> int:
        for i, s in enumerate(self.stages):
            if s.name == name:
                return i
        raise KeyError(name)

    def step(self, z: dict):
        """Update the stage from perception ``z`` and return the active stage's action (or None)."""
        while not self.finished:
            s = self.stages[self.k]
            if s.failed(z, self.memory) and s.retry_to is not None:
                n = self.retries.get(s.name, 0)
                if n < s.max_retries:
                    self.retries[s.name] = n + 1
                    self.log.append(f"{s.name} failed -> retry {s.retry_to} ({n + 1})")
                    self.k = self._index(s.retry_to)
                    continue
                self.log.append(f"{s.name} failed, retries exhausted")
            if s.done(z, self.memory):
                self.log.append(f"{s.name} done")
                self.k += 1
                continue
            return s.act(z, self.memory)
        return None
