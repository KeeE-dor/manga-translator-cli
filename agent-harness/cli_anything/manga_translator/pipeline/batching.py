"""Per-batch translation state and queue draining policy."""

from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event
from time import monotonic
from typing import Any


@dataclass
class TranslationBatch:
    active_pages: list[int] = field(default_factory=list)
    uncached_pages_map: dict[int, list[tuple[int, str]]] = field(default_factory=dict)
    uncached_line_counts_map: dict[int, dict[int, int]] = field(default_factory=dict)
    batch_obj: dict[str, Any] = field(default_factory=dict)
    translation_patch: dict[str, Any] = field(default_factory=lambda: {"dedup": {}, "pages": {}})
    missing_info: dict[str, Any] = field(default_factory=dict)
    last_refusal: bool = False
    last_tool_error: bool = False
    done_pages: list[int] = field(default_factory=list)
    fallback_pages: list[int] = field(default_factory=list)

    def partition(self) -> None:
        missing = {int(pair[0]) for pair in self.missing_info.get("missing_regions") or []}
        self.done_pages = [p for p in self.active_pages if p not in missing]
        self.fallback_pages = [p for p in self.active_pages if p in missing]


def pull_batch(source: Queue[int | None], stop: Event, limit: int, idle: float) -> tuple[list[int], bool]:
    """Return pages in order and whether the end marker was consumed."""
    pages = []
    deadline = monotonic() + idle
    while len(pages) < limit and not stop.is_set():
        try:
            page = source.get(timeout=0.05)
        except Empty:
            if pages and monotonic() >= deadline:
                break
            continue
        if page is None:
            return pages, True
        pages.append(page)
        deadline = monotonic() + idle
    return pages, False


def retry_attempts(limit: int, *, fallback: bool = False) -> range:
    """Splitting a failed batch guarantees one individual attempt even with zero retries."""
    return range(1, max(int(fallback), int(limit)) + 1)
