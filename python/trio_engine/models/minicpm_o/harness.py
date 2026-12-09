"""Realtime-Venus's own harness on the server: its vendor's `Realtime-Venus-Harness`, doing the tasks the model
hands off beside the call, as the vendor's demo does them (`trio serve ... --delegate CONFIG`).

The harness is the vendor's, as it is: its configuration file (which executor, which models, how long a task
may take), its routing, its executor (Codex, by its app server, unless the file says otherwise), what it makes
of a result for the model to say (at most three sentences, in the call's language) and when a result is stale.
Of a call it is given what its vendor's server gives it: the microphone as it comes and the camera's frames,
which a task may need to see or hear (`ingest_user_audio`, `ingest_user_video_frame`), what the model said
(`append_tts_text`) and when it was heard (`acknowledge_tts_playback`), when a turn of the model's ended
(`finish_model_turn`), and each task the model hands off.  Its own rule of when a result may be given back is
kept by what it is told: not while the caller speaks or the model's words are still to be heard, and after a
moment of quiet.  A task is the model's words for it, read where trio
reads them (`Delegating.tasks`), and is the harness's from there (`submit_delegate`): it decides what is done
with it, and when it has a result for the model, gives it back.

What it gives back goes into the call as a client's result does (`conversation.item.create`): a function call's
output, with the call id of the task it answers.  The model reads it as soon as it may be told one, by the
vendor's own rule (`Answers.quiet`).  A client sees the same events either way: the task asked, and its result
going in.  A server that does the tasks itself is one a client need not answer, and one it should not.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path

log = logging.getLogger(__name__)

#: The vendor's harness at the commit trio was checked against: what `--delegate` needs installed.
INSTALL = (
    "pip install 'Realtime-Venus-Harness @ git+https://github.com/inclusionAI/Realtime-Venus"
    "@e53ae8d5bde92b30364b26f2e4c13c9db7a8ffea#subdirectory=harness'"
)
#: What wraps a result the harness gives back (`VenusOmniDelegateBridge.backend_text`): the model's `<backend>`,
#: which trio puts around a result itself (`Delegating.told`).
OPEN, CLOSE = "<backend>", "</backend>"


def now_ms() -> int:
    """The harness's clock: milliseconds of the wall's, as its vendor's server dates what it gives it."""
    return time.time_ns() // 1_000_000


class Harness:
    """The vendor's harness, made from its configuration file (`config.json` of its package, edited: a workspace,
    an executor), one for the server; a call opens a session of it (`open`)."""

    def __init__(self, config: str | Path | None = None, agent=None):
        """Made by the configuration file `config`; or of an agent already made (the vendor's
        `VenusOmniAgentHarness`), as a test makes one of its own executors."""
        if agent is None:
            try:
                from harness.factory import load_harness
            except ImportError as e:  # what the message says to do
                raise ImportError(f"--delegate runs Realtime-Venus's own harness, not installed: {INSTALL}") from e
            agent = load_harness(str(config))
        self.agent = agent

    async def open(self, call: str, t, tokenizer) -> Errands:
        """A session for call `call` of a model whose tokens are `t` (`Tokens`), its text read by `tokenizer`."""
        marks = {
            "<|speak|>": t.speak, "<|listen|>": t.listen, "<|turn_eos|>": t.turn_eos, "<|chunk_eos|>": t.chunk_eos,
            "<unit>": t.unit, "</unit>": t.unit_end, "<image>": t.image, "</image>": t.image_end,
            "<delegate>": t.delegate, "</delegate>": t.delegate_end, "<backend>": t.backend, "</backend>": t.backend_end,
        }  # fmt: skip
        session = await self.agent.open_session(call, tokenizer=_Tokenizer(tokenizer), special_token_ids=marks)
        return Errands(self.agent, session)

    async def close(self) -> None:
        await self.agent.aclose()


class Errands:
    """What one call's session of the harness is told and gives back.  What it is told goes in order, one thing
    at a time, as the vendor's server gives it (one lane a session): a call's events never wait for it."""

    def __init__(self, agent, session):
        self.agent, self.session = agent, session
        self.lane: asyncio.Queue = asyncio.Queue()
        #: The call id of each task, by the harness's work id: what a result answers.
        self.calls: dict[str, str] = {}
        #: Where the call's microphone has got to, on the harness's clock: a piece of it follows the last.
        self.heard_to = 0
        #: Characters the model said, and of them those whose sound has gone out.
        self.spoken = self.played_to = 0
        self.telling = asyncio.ensure_future(self._tell())

    def heard(self, pcm: bytes) -> None:
        """A piece of the call's microphone: 16 kHz, 16-bit, as it came."""
        from harness.core.models import AudioChunk

        if not pcm:
            return
        span = max(1, round(len(pcm) / 32))  # 32 bytes a millisecond
        start = max(self.heard_to, now_ms() - span)
        self.heard_to = start + span
        self.lane.put_nowait(lambda: self.session.ingest_user_audio(AudioChunk(pcm, start, start + span)))

    def shown(self, image: bytes, mime: str = "image/jpeg") -> None:
        """What the call's camera showed: a JPEG or a PNG."""
        from harness.core.models import VideoFrame

        frame = VideoFrame(image, now_ms(), mime)
        self.lane.put_nowait(lambda: self.session.ingest_user_video_frame(frame))

    def said(self, words: str) -> None:
        """Words the model said: what the harness knows of the call's conversation besides what it heard.  They
        are still to be heard until `played`."""
        if words:
            call = self.session.session_id
            self.spoken += len(words)
            self.lane.put_nowait(lambda: self.agent.delegate_harness.append_tts_text(call, call, words))

    def played(self) -> None:
        """Every word the model said has gone out as sound."""
        if self.played_to < self.spoken:
            call, self.played_to = self.session.session_id, self.spoken
            n = self.played_to
            self.lane.put_nowait(lambda: self.agent.delegate_harness.acknowledge_tts_playback(call, call, n))

    def turned(self) -> None:
        """The model's turn is over: it listens."""
        call = self.session.session_id
        self.lane.put_nowait(lambda: self.agent.delegate_harness.finish_model_turn(call, at_ms=now_ms()))

    def ask(self, call_id: str, task: str) -> None:
        """A task the model handed off, the function call `call_id`: the harness's to do."""
        at = now_ms()

        async def submit() -> None:
            work = await self.agent.delegate_harness.submit_delegate(self.session.session_id, task, at_ms=at)
            self.calls[work] = call_id

        self.lane.put_nowait(submit)

    async def results(self) -> AsyncIterator[tuple[str, str]]:
        """Each result the harness has for the model, as it has it: the call id of the task it answers, and what
        the model is to read of it.  Ends when the session does."""
        while True:
            try:
                injection = await self.session.next_backend_injection()
            except (RuntimeError, KeyError):  # the session is closed
                return
            text = injection.text
            if text.startswith(OPEN) and text.endswith(CLOSE):
                text = text[len(OPEN) : -len(CLOSE)]
            await self.lane.join()  # its task has its call id
            yield self.calls.get(injection.work_id, injection.work_id), text

    async def close(self) -> None:
        self.telling.cancel()
        await self.session.close()

    async def _tell(self) -> None:
        while True:
            told = await self.lane.get()
            try:
                await told()
            except Exception:  # what the harness refuses of a call is no failure of the call
                log.exception("the harness refused what call %s gave it", self.session.session_id)
            finally:
                self.lane.task_done()


class _Tokenizer:
    """trio's tokenizer as the harness asks one: text of ids, with what marks them."""

    def __init__(self, tok):
        self.tok = tok

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.tok.decode(list(ids))
