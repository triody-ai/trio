"""Give the upstream batched server the same realtime wire, admission clock and unit accounting.

Run with the same server flags as Trio. No Trio scheduler, speech batching overrides,
header graphs or replacement kernels are installed. Only the receipt path is shared.
"""

from amphionlive1 import batched_server

from trio_engine.amphionlive import WorkerHealth


class MeteredEngine(batched_server.Engine):
    def _admit(self, s):
        # The encoder can have a frame of lookahead. It can't acknowledge
        # a packet the client hasn't sent. Apply the same gate as Trio.
        wants = s.wants_step
        s.wants_step = lambda: (s.tool is not None or s.f < len(s.block_rms)) and wants()
        super()._admit(s)

    def _step(self, ready):
        before = [s.f for s in ready]
        super()._step(ready)
        for s, frame in zip(ready, before, strict=True):
            if not s.closed and s.f == frame + 1:
                s.emit([{"type": "trio.unit.done", "unit": frame}])


class MeteredServer(WorkerHealth, batched_server.BatchedServer):
    pass


if __name__ == "__main__":
    batched_server.Engine = MeteredEngine
    batched_server.BatchedServer = MeteredServer
    batched_server.main()
