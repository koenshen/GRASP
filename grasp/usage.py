"""Thread-safe accounting for an opt-in instrumented run."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
from threading import Lock


_request_context = ContextVar("grasp_request_context", default=None)


@contextmanager
def usage_context(**fields):
    """Tag requests in this thread, preserving fields from an enclosing probe."""
    token = _request_context.set({**(_request_context.get() or {}), **fields})
    try:
        yield
    finally:
        _request_context.reset(token)


class UsageLedger:
    """One JSON line per API attempt. Both model roles share the same ledger."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = Lock()
        self.phase = "train_dev"

    def __deepcopy__(self, memo):
        # GRASP derives the proposal client from a copy of the executor config.
        return self

    def set_phase(self, phase):
        """Call before dispatching threads for this stage of the run."""
        self.phase = phase

    def record(self, event):
        event["context"] = _request_context.get() or {}
        line = json.dumps(event, ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def summary(self):
        """Sum provider-reported token counts; flag missing usage independently."""
        def empty():
            return {"calls": 0, "errors": 0, "truncated": 0, "missing_usage": 0,
                    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        phases = defaultdict(empty)
        if not self.path.exists():
            return {}
        with self._lock, self.path.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                stats = phases[event["phase"]]
                stats["calls"] += 1
                stats["errors"] += int(event["error_type"] is not None)
                stats["truncated"] += int(event["finish_reason"] == "length")
                usage = event["usage"]
                missing = False
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    count = usage.get(key)
                    if type(count) is int and count >= 0:
                        stats[key] += count
                    else:
                        missing = True
                stats["missing_usage"] += int(missing)
        return dict(phases)
