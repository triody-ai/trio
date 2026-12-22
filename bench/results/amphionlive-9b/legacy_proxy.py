import asyncio

import websockets

from trio_engine.amphion_wire import Realtime


async def serve(ws):
    w = Realtime(ws)
    await w.event("session.created", session={"id": w.session_id})
    async with websockets.connect("ws://127.0.0.1:8765/", compression=None, proxy=None) as up:
        await up.send(await w.recv())

        async def receive():
            async for msg in up:
                await w.send(msg)

        async def submit():
            async for pcm in w:
                await up.send(pcm)

        jobs = [asyncio.create_task(c()) for c in [submit, receive]]
        done, pending = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        for job in pending:
            job.cancel()
        for job in done:
            job.result()


async def main():
    async with websockets.serve(serve, "127.0.0.1", 8787, compression=None):
        await asyncio.Future()


asyncio.run(main())
