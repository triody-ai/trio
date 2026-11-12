"""A video with sound from MiniMax-H3.  Nothing to install: the mp4 is written as it is made, a clip at a time,
and plays from its first clip on, so a player opened on --out while this runs shows the video arriving.

    pip install 'cesium-engine[h3]'
    cesium serve MiniMaxAI/MiniMax-H3
    python examples/video.py "A lighthouse at dusk, waves breaking below, a foghorn in the distance." --seconds 5
"""

import argparse
import json
import time
from urllib.request import Request, urlopen

p = argparse.ArgumentParser()
p.add_argument("prompt", nargs="?", default="A lighthouse at dusk, waves breaking below, a foghorn in the distance.")
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--seconds", type=float, default=5, help="5 to 15")
p.add_argument("--size", help="width x height, like 1344x768; 16:9 unless said")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--deadline", type=float, help="seconds from now it is wanted by: it goes ahead of videos without one")
p.add_argument("--out", default="video.mp4")
a = p.parse_args()

body = {k: v for k, v in vars(a).items() if k in ("prompt", "seconds", "size", "seed", "deadline") and v is not None}
request = Request(f"{a.url}/v1/videos", json.dumps(body).encode(), {"Content-Type": "application/json"})
video = json.load(urlopen(request))
t0 = time.perf_counter()
with urlopen(f"{a.url}/v1/videos/{video['id']}/content") as content, open(a.out, "wb") as f:  # waits for the first clip
    print(f"first clip after {time.perf_counter() - t0:.1f} s")
    while chunk := content.read(1 << 16):
        f.write(chunk)
        f.flush()
print(f"{a.out} in {time.perf_counter() - t0:.1f} s")
