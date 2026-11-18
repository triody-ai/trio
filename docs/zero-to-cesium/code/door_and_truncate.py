"""门和截断，跑在真实的 cesium 引擎上（CPU 即可）。

    pip install cesium-engine
    python door_and_truncate.py

门：一个只许开两个会话的引擎，第三个以 sessions 被拒；一个显存只够两通电话的引擎，第三通以 memory 被拒；
关门以后，一切以 closing 被拒。截断：count 说到一半，把它的话从第 2 个位置截掉，tenfold 跟着退回去重来；
一个写两条流的节点，截断被拒绝。
"""

from cesium.engine import Engine, Refused
from cesium.pipeline import Pipeline
from cesium.stepper import Binding, Manifest, Stepper

KB = 1 << 10
jump = 1  # count 的下一个 token 比上一个大多少；截断之后改成 100，好看出哪些是重新说的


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
    """一帧麦克风编码成一页：一个交页的窗口，像 PersonaPlex 的 mimi_enc。"""

    manifest = Manifest(name="enc", stride=1, max_num_batched_tokens=64, max_batch_size=8, emit=KB)

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, steps):
        return [[] for _ in steps]


def refused(open_):
    try:
        open_()
        return "打开"
    except Refused as why:
        return f"拒绝：{why.args[0]}"


print("== 门：会话数 ==")
e = Engine("cpu", memory=64 * KB, chunk_bytes=16 * KB, sessions=2)
e.add(Counter())
p = Pipeline()
p.output(p.add("count", outputs=("text",)))
for i in range(1, 4):
    print(f"  第 {i} 个回答：", refused(lambda: e.open(p, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 4}})))

print("\n== 门：外界喂着的会话，先算显存 ==")
e = Engine("cpu", memory=64 * KB, chunk_bytes=16 * KB)  # 4 块，一块 16 页，一共 64 页
e.add(Encoder())
e.add(Counter())
call = Pipeline()
call.output(call.add("enc", call.input("mic", buffer=24), outputs=("codes",), buffer=24))  # 一通电话最多压着 24 页
for i in range(1, 4):
    print(f"  第 {i} 通电话：", refused(lambda: e.open(call, {})))
print("  一个回答（输入是全的，不算账）：", refused(lambda: e.open(p, {"count": ("tokens", [1, 2, 3])})))
e.shut()
print("  关门以后：", refused(lambda: e.open(p, {"count": ("tokens", [1, 2, 3])})))

print("\n== 截断：count 的话从第 2 个位置截掉，tenfold 跟着退 ==")
e = Engine("cpu", memory=64 * KB, chunk_bytes=16 * KB)
e.add(Counter())
e.add(Tenfold())
both = Pipeline()
said = both.add("count", outputs=("text",), buffer=8)
both.output(said, both.add("tenfold", said, outputs=("audio",)))  # 客户端两条流都读
heard = []


def show(when):
    for stream in ("count.text", "tenfold.audio"):
        got = [(x.pos, x.data) for x in heard if getattr(x, "stream", None) == stream]
        print(f"  {when} {stream:13} 收到 (位置, 内容)：{got}")
    heard.clear()


s = e.open(both, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 6, "eos": []}}, on_event=heard.append)
for _ in range(5):
    e.step()
show("截断前")
e.truncate(s, "count.text", at=2)
jump = 100
while e.step():
    pass
show("截断后")

print("\n== 截断：写两条流的节点不能截 ==")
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
    print("  拒绝：", why)
while e.step():
    pass
print(
    "  被拒的截断什么也没改：会话照常说完",
    [t for x in heard if getattr(x, "stream", None) == "count.text" for t in x.data],
)
