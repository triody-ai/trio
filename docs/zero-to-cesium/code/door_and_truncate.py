"""The door and truncation, on the real cesium engine (a CPU is enough).

    pip install cesium-engine
    python door_and_truncate.py

The door: an engine that may hold two sessions refuses the third, `sessions`; an engine with memory for two calls
refuses the third, `memory`; once the door is shut, everything is refused, `closing`.  Truncation: count is cut
back to position 2 halfway through what it says, and tenfold rolls back with it and starts again; a node that
writes two streams cannot be truncated.
"""

from cesium.engine import Engine, Refused
from cesium.pipeline import Pipeline
from cesium.stepper import Binding, Manifest, Stepper

KB = 1 << 10
jump = 1  # how much bigger count's next token is than its last; 100 after the truncation, to show what is said again


class Counter(Stepper):
    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=16,
        max_batch_size=4,
        kv_page_bytes=KB,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, steps):
        return [r.tokens[-1] + jump if r.sample else None for r in steps]


class Tenfold(Stepper):
    manifest = Manifest(name="tenfold", stride=2, max_num_batched_tokens=64, max_batch_size=4)

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, steps):
        outs = []
        for r in steps:
            got = [t for pos, n, (kind, v) in r.elements for t in v if pos >= r.from_pos]
            outs.append([(("tokens", [10 * t for t in got]), r.to_pos - r.from_pos)])
        return outs


class Encoder(Stepper):
    """A frame of microphone encoded into a page: a window that hands over pages, like PersonaPlex's mimi_enc."""

    manifest = Manifest(name="enc", stride=1, max_num_batched_tokens=64, max_batch_size=8, emit=KB)

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, steps):
        return [[] for _ in steps]


def refused(open_):
    try:
        open_()
        return "opened"
    except Refused as why:
        return f"refused: {why.args[0]}"


print("== The door: how many sessions ==")
e = Engine("cpu", memory=64 * KB, chunk_bytes=16 * KB, sessions=2)
e.add(Counter())
p = Pipeline()
p.output(p.add("count", outputs=("text",)))
for i in range(1, 4):
    print(f"  answer {i}:", refused(lambda: e.open(p, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 4}})))

print("\n== The door: a session the world feeds is counted for memory first ==")
e = Engine("cpu", memory=64 * KB, chunk_bytes=16 * KB)  # 4 chunks of 16 pages: 64 pages
e.add(Encoder())
e.add(Counter())
call = Pipeline()
# A call holds at most 24 pages: the buffer of enc.codes.
call.output(call.add("enc", call.input("mic", buffer=24), outputs=("codes",), buffer=24))
for i in range(1, 4):
    print(f"  call {i}:", refused(lambda: e.open(call, {})))
print("  an answer (its input is whole, not counted):", refused(lambda: e.open(p, {"count": ("tokens", [1, 2, 3])})))
e.shut()
print("  after the door is shut:", refused(lambda: e.open(p, {"count": ("tokens", [1, 2, 3])})))

print("\n== Truncation: count is cut back to position 2, and tenfold rolls back with it ==")
e = Engine("cpu", memory=64 * KB, chunk_bytes=16 * KB)
e.add(Counter())
e.add(Tenfold())
both = Pipeline()
said = both.add("count", outputs=("text",), buffer=8)
both.output(said, both.add("tenfold", said, outputs=("audio",)))  # the client reads both streams
heard = []


def show(when):
    for stream in ("count.text", "tenfold.audio"):
        got = [(x.pos, x.data) for x in heard if getattr(x, "stream", None) == stream]
        print(f"  {when:6} {stream:13} got (position, data): {got}")
    heard.clear()


s = e.open(both, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 6, "eos": []}}, on_event=heard.append)
for _ in range(5):
    e.step()
show("before")
e.truncate(s, "count.text", at=2)
jump = 100
while e.step():
    pass
show("after")

print("\n== Truncation: a node that writes two streams cannot be truncated ==")
jump = 1
two = Pipeline()
text, _ = two.add("count", outputs=("text", "hidden"))
two.output(text)
heard = []
s = e.open(two, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 4, "eos": []}}, on_event=heard.append)
e.step()
try:
    e.truncate(s, "count.text", at=1)
except ValueError as why:
    print("  refused:", why)
while e.step():
    pass
print(
    "  the refused truncation changed nothing: the session said all of",
    [t for x in heard if getattr(x, "stream", None) == "count.text" for t in x.data],
)
