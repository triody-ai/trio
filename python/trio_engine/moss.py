"""Single-session MOSS-VL streaming. Each tick can carry new evidence, even mid-answer."""

from __future__ import annotations

import argparse
import json
import sys

from .engine import Engine
from .models.moss_vl import MossVL
from .pipeline import Pipeline
from .recipe import START_STEPPER, Recipe


class Stream:
    """Drive from a single thread. A tick returns exactly one new raw token."""

    def __init__(self, model, *, device="cuda", memory=0.65):
        self.model = model
        self.pipe = Pipeline()
        self.pipe.output(self.pipe.add("moss_vl", self.pipe.input("event", 2), outputs=("text",)))
        recipe = Recipe("moss_vl", "", 1, {"moss_vl": dict(START_STEPPER, release="greedy")})
        self.engine = Engine(recipe, device, memory=memory, overlap=False)
        self.engine.add(model)
        self.events = []
        self.session = None

    def start(self, system, question):
        if self.session is not None:
            raise RuntimeError("close the previous stream first")
        initial = self.model.begin(system, question)
        self.model.reset()
        self.session = self.engine.open(self.pipe, {}, on_event=self.events.append)
        self.timestamp = -1
        return self._tick(initial)

    def step(self, frame=None, *, timestamp=None, prompt=None):
        if self.session is None:
            raise RuntimeError("start a stream first")
        if frame is None and prompt is None and self.model.pending == self.model.silence:
            raise ValueError("waiting for a new frame or prompt")
        if frame is not None and timestamp is not None and timestamp < self.timestamp:
            raise ValueError("timestamps must not go backwards")
        token = self._tick(self.model.prepare(frame, timestamp, prompt))
        if frame is not None:
            self.timestamp = timestamp
        return token

    def _tick(self, segment):
        self.events.clear()
        self.model.segment = segment
        try:
            self.engine.append(self.session, "event", [(("bytes", b""), 1)])
            while self.engine.step():
                pass
            if len(self.events) != 1 or self.events[0].kind != "output":
                raise RuntimeError(f"MOSS-VL step failed: {self.events}")
            return self.events[0].data[0]
        except Exception:
            self.close()
            raise
        finally:
            self.model.segment = None

    def close(self):
        if self.session is not None:
            self.engine.abort(self.session)
            self.session = None


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="trusted local MOSS-VL-Realtime-SGLANG directory")
    parser.add_argument("--text", type=int, default=2048)
    parser.add_argument("--vision", type=int, default=8192)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    model = MossVL.load(args.checkpoint, text=args.text, vision=args.vision, graphs=not args.eager)
    stream = Stream(model)
    try:
        for line in sys.stdin:
            event = json.loads(line)
            if "system" in event:
                stream.close()
                token = stream.start(event["system"], event["question"])
            elif "frame" in event:
                with Image.open(event["frame"]) as image:
                    token = stream.step(image, timestamp=event["timestamp"], prompt=event.get("prompt"))
            else:
                token = stream.step(prompt=event.get("prompt"))
            print(
                json.dumps(
                    dict(
                        token=token, silence=token == model.silence, piece=model.tokenizer.convert_ids_to_tokens(token)
                    )
                ),
                flush=True,
            )
    finally:
        stream.close()


if __name__ == "__main__":
    main()
