"""Talking to a running babayaga server (`make serve`)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path


class Client:
    def __init__(self, url: str = "http://127.0.0.1:7885", timeout: float = 120.0, retries: int = 3):
        self.url = url.rstrip("/") + "/v1/systemone"
        self.timeout = timeout
        self.retries = retries

    def ask(self, state: str, questions: dict, model: str | None = None) -> dict:
        """The `answers` object for one state. `model` is "<base>", "<base>:<adapter>" or ":<adapter>"."""
        body = {"state": state, "questions": questions}
        if model:
            body["model"] = model
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))["answers"]
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                if e.code < 500 or attempt == self.retries:
                    raise SystemExit(f"server answered {e.code}: {detail}")
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt == self.retries:
                    raise SystemExit(f"cannot reach {self.url}: {e}")
            time.sleep(1.0 * (attempt + 1))
        raise AssertionError("unreachable")


def answer_dist(ans: dict) -> dict[str, float]:
    """A served answer as a `gold` probabilities object (noul: false/true)."""
    if ans.get("type") == "noul":
        p = float(ans["noul"])
        return {"false": round(1.0 - p, 4), "true": round(p, 4)}
    return {str(k): float(v) for k, v in ans["probabilities"].items()}


def load_questions(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        q = json.load(f)
    if not isinstance(q, dict) or not q or not all(isinstance(v, dict) and "type" in v for v in q.values()):
        raise SystemExit(f"{path}: expected an object of questions, each with a `type`")
    return q
