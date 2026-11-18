"""截止时间优先和攒批，在真实的 cesium 调度器上（CPU 即可）。

    pip install cesium-engine
    python edf_and_hold.py

第一个实验：两个会话，先来的那个没有时钟，后来的那个有。一个 batch 只装得下一行，看谁先。
第二个实验：两通「电话」，各自的麦克风一帧一帧地来，截止时间都在一小时以后。第一通的帧先到，
它的那一步被攒着；第二通的帧到了，两步一起发。和 cesium 的测试
tests/engine/test_engine.py::test_input_that_comes_while_a_batch_is_held_is_ticked_for_at_once 是同一个设定。
"""

import threading
import time

import torch

from cesium import pipeline
from cesium.engine import Clock, Engine
from cesium.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Counter(Stepper):
    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=1,  # 一个 batch 只有一行：谁先谁后一目了然
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_class, (4, 256), torch.uint8)

    def step(self, steps):
        print(f"  count 跑会话 {[r.session for r in steps]}")
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


print("== 截止时间优先 ==")
engine = Engine("cpu", memory=8 * MB)
engine.add(Counter())
p = pipeline.llm("count")
first = engine.open(p, {"count": ("tokens", [1, 2])}, {"count": {"max_new": 2, "eos": []}})
second = engine.open(
    p,
    {"count": ("tokens", [3, 4])},
    {"count": {"max_new": 2, "eos": []}},
    clocks={"count.text": Clock(time.monotonic() + 1.0, 10.0)},  # 第一个 token 一秒后要
)
print(f"会话 {first} 先来，没有时钟；会话 {second} 后来，有时钟")
while engine.step():
    pass


class Frame(Stepper):
    """一个窗口，一步一帧。period 是它承诺的一步时长，代价模型还没有样本时，攒批靠它预测。"""

    manifest = Manifest(name="frame", stride=1, max_num_batched_tokens=64, max_batch_size=4, period=0.001)

    def bind(self, binding: Binding) -> None:
        self.stepped = threading.Event()

    def step(self, steps):
        print(f"  {time.monotonic() - t0:5.2f} s  frame 跑会话 {[r.session for r in steps]}")
        self.stepped.set()
        return [[(("bytes", b"\0"), 1)] for _ in steps]


print("\n== 攒批 ==")
p = pipeline.Pipeline()
p.output(p.add("frame", p.input("mic", 8), outputs=("out",), buffer=8))
engine = Engine("cpu", memory=8 * MB, overlap=True)
frame = Frame()
engine.add(frame)
a, b = engine.open(p, {}), engine.open(p, {})
clock = Clock(time.monotonic() + 3600, 10.0)  # 一小时以后才到期
for s in (a, b):
    engine.clock(s, "mic", clock)
    engine.clock(s, "frame.out", clock)
t0 = time.monotonic()
engine.append(a, "mic", [(("bytes", b"\0"), 1)])
print(f"  {time.monotonic() - t0:5.2f} s  会话 {a} 的一帧到了")
stop = threading.Event()
threading.Thread(target=engine.run, args=(stop,), daemon=True).start()
time.sleep(1.0)
print(f"  {time.monotonic() - t0:5.2f} s  一秒过去了，frame 还没跑：会话 {a} 的那一步被攒着")
engine.append(b, "mic", [(("bytes", b"\0"), 1)])
print(f"  {time.monotonic() - t0:5.2f} s  会话 {b} 的一帧到了")
frame.stepped.wait(10)
stop.set()
