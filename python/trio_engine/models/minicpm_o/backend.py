"""A task's result from an OpenAI-compatible backend, told back into the call that handed it off.

The checkpoint whose handoff is an action token reads a result as a tool turn (`layout.tool_turn`), the text
its training puts in `tool_content_before`.  The server asks the backend when it was told to
(`trio serve --delegate URL`, or a JSON file with `backend_base_url` and `backend_model_name`), and the result
comes back as a client's would: the same session, the same function call.  The request is one chat completion.
The user message is the demo's, `{"type": "delegate", "task_id", "query"}`; a reply whose content is
`{"content": "..."}` is that content, and any other text is itself.

Nothing here is the vendor's demo server.  There is no voice activity, no echo cancellation, and no reminder
clock: a task is asked when the model hands it off, and its result is told when the model may be told one.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from .layout import query_of

log = logging.getLogger(__name__)

#: Tasks in flight at once, unless the file says `max_pending_delegations`.  One more is told back as a failure,
#: so a model that hands off without stopping cannot open a request a task.
PENDING = 4
#: The reply's content when the backend cannot be asked.  The model is told it, and the call goes on.
UNAVAILABLE = "The reasoning backend is unavailable. Please try again."


def configuration(spec: str) -> dict:
    """`spec`: an OpenAI-compatible base URL (`https://host/v1`), or a JSON file with `backend_base_url` and
    `backend_model_name`.  A URL's model is `TRIO_BACKEND_MODEL`, or `backend`."""
    if spec.startswith(("http://", "https://")):
        return {"backend_base_url": spec, "backend_model_name": os.environ.get("TRIO_BACKEND_MODEL", "backend")}
    path = Path(spec)
    if not path.is_file():
        raise ValueError(
            f"--delegate for a model whose result is a tool turn is a URL or a JSON file with "
            f"backend_base_url and backend_model_name; {spec} is neither"
        )
    cfg = json.loads(path.read_text())
    if not cfg.get("backend_base_url") or not cfg.get("backend_model_name"):
        raise ValueError(f"{path} names backend_base_url and backend_model_name")
    return cfg


def content_of(result: dict) -> str:
    """The words the model is told, from a chat completion: a reply of `{"content": "..."}` is that, and any
    other text is itself."""
    raw = result["choices"][0]["message"].get("content")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("the backend returned no answer")
    text = raw.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(parsed, dict) and isinstance(parsed.get("content"), str) and parsed["content"].strip():
        return parsed["content"].strip()
    return text


class Backend:
    """The backend, from its URL or its JSON file; a call opens a session of it (`open`).  `post` asks one
    completion, in place of the HTTP, as a test does."""

    def __init__(self, spec: str, post: Callable | None = None):
        cfg = configuration(spec)
        self.url = str(cfg["backend_base_url"]).rstrip("/")
        self.model = str(cfg["backend_model_name"])
        self.max_tokens = int(cfg.get("backend_max_tokens", 256))
        self.timeout = float(cfg.get("backend_timeout_seconds", 60))
        self.pending = int(cfg.get("max_pending_delegations", PENDING))
        self.post = post or _post

    async def open(self, call: str, t=None, tokenizer=None) -> Jobs:
        return Jobs(self, call)

    def complete(self, task_id: str, query: str) -> str:
        """The words the backend gives for `query`.  A failure raises; the session tells the model it could
        not be asked."""
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": json.dumps({"type": "delegate", "task_id": task_id, "query": query}, ensure_ascii=False),
                }
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0.3,
        }
        headers = {"Content-Type": "application/json"}
        # Read where the request is made, and only then: a server with no key asks a backend that wants none.
        if key := os.environ.get("TRIO_BACKEND_API_KEY", "").strip():
            headers["Authorization"] = "Bearer " + key
        return content_of(self.post(self.url + "/chat/completions", body, headers, self.timeout))


class Jobs:
    """What one call asks the backend.  A task is asked as the model hands it off (`ask`); each result is the
    words the model is told, and whether the backend did the task (`ok`) or could not (`error`)."""

    def __init__(self, backend: Backend, call: str):
        self.backend, self.call = backend, call
        self.out: asyncio.Queue = asyncio.Queue()
        self.flying = 0
        self.closed = False
        self.tasks: set[asyncio.Task] = set()

    def heard(self, pcm: bytes) -> None:
        pass

    def shown(self, image: bytes) -> None:
        pass

    def said(self, words: str) -> None:
        pass

    def played(self) -> None:
        pass

    def turned(self) -> None:
        pass

    def ask(self, call_id: str, task: str) -> None:
        if self.closed:
            return
        if self.flying >= self.backend.pending:
            self.out.put_nowait((call_id, "Too many tasks are pending.", "error"))
            return
        self.flying += 1
        job = asyncio.ensure_future(self._ask(call_id, task))
        self.tasks.add(job)
        job.add_done_callback(self.tasks.discard)

    async def results(self) -> AsyncIterator[tuple[str, str, str]]:
        while True:
            item = await self.out.get()
            if item is None:
                return
            yield item

    async def close(self) -> None:
        self.closed = True
        for job in list(self.tasks):
            job.cancel()
        await self.out.put(None)

    async def _ask(self, call_id: str, task: str) -> None:
        try:
            content = await asyncio.to_thread(self.backend.complete, call_id, query_of(task))
            await self.out.put((call_id, content, "ok"))
        except Exception:  # the call goes on, and the model is told the task was not done
            log.exception("the backend did not answer call %s task %s", self.call, call_id)
            await self.out.put((call_id, UNAVAILABLE, "error"))
        finally:
            self.flying -= 1


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"the backend answered {err.code}") from err
