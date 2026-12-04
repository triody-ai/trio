"""A LiveKit agent that is a full-duplex model on a trio server: join a room, and talk with it.

    trio serve nvidia/personaplex-7b-v1                       # the model, on a machine with a GPU
    python integrations/livekit/agent.py dev                    # the agent; LIVEKIT_URL, LIVEKIT_API_KEY and
                                                                # LIVEKIT_API_SECRET say which LiveKit server

The room is LiveKit's: WebRTC, a telephone line, whatever reaches it.  The agent passes the room's audio to the
trio server at $TRIO_API_BASE (http://localhost:8000 unless said) and the model's back, and that is all it
does: there is no speech recognition, no turn detection and no text-to-speech here, because the model hears
and speaks itself, both at once.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli

sys.path.insert(0, str(Path(__file__).parent))  # a program, not a package: the plugin is beside it
from trio_livekit import RealtimeModel

#: Who the model is.  A call's instructions are said once, when it begins.
INSTRUCTIONS = os.environ.get("TRIO_INSTRUCTIONS", "You are a wise and friendly teacher.")


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    session = AgentSession(llm=RealtimeModel(voice=os.environ.get("TRIO_VOICE")))
    await session.start(room=ctx.room, agent=Agent(instructions=INSTRUCTIONS))


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
