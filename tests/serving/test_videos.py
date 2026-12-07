"""/v1/videos, the MiniMax-H3 server, as a client sees it."""

import io

import pytest

from support.h3 import PROMPT, canvas, keyframe_pair
from trio_engine.models import h3

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")


@pytest.fixture(scope="module")
def service(h3_checkpoint):
    """trio serve --pipeline h3 on CPU, the tiny checkpoint, as a client sees it; videos up to 141 frames of 64x64."""
    import argparse

    from starlette.testclient import TestClient

    from trio_engine import assembly, videos

    root, _ = h3_checkpoint
    a = argparse.Namespace(model=str(root), device="cpu", memory="1G", steps=3)
    largest = canvas(root, 141, 64, 64)
    with assembly.h3_engine(a, canvas(root), keyframes=True, largest=largest) as (engine, steppers):
        v = videos.Videos(engine, h3.Requests(str(root), largest), steppers[1].manifest.num_inference_steps)
        with TestClient(videos.app(v)) as client:
            yield client
        v.close()


def test_a_video_is_posted_followed_and_fetched(service):
    r = service.post("/v1/videos", json={"prompt": PROMPT, "seconds": 5, "size": "64x32", "seed": 3})
    assert r.status_code == 200, r.text
    video = r.json()
    assert video["object"] == "video" and video["status"] in ("queued", "in_progress", "completed")
    assert (video["size"], video["seconds"], video["task"]) == ("64x32", "5.167", "t2va")
    mp4 = service.get(f"/v1/videos/{video['id']}/content")
    assert mp4.status_code == 200 and mp4.headers["content-type"] == "video/mp4"
    with av.open(io.BytesIO(mp4.content)) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    done = service.get(f"/v1/videos/{video['id']}").json()
    assert done["status"] == "completed" and done["progress"] == 100


def test_draws_are_posted_together_and_each_streams_its_own_mp4(service):
    """n: 3 draws of one prompt, a video each, of seeds 3, 4 and 5; each fetched streams its own mp4."""
    r = service.post("/v1/videos", json={"prompt": PROMPT, "seconds": 5, "size": "64x32", "seed": 3, "n": 3})
    assert r.status_code == 200, r.text
    made = r.json()
    assert made["object"] == "list" and len(made["data"]) == 3
    mp4s = []
    for video in made["data"]:
        got = service.get(f"/v1/videos/{video['id']}/content")
        assert got.status_code == 200
        mp4s.append(got.content)
        with av.open(io.BytesIO(got.content)) as box:
            assert sum(1 for _ in box.decode(video=0)) == 124
        done = service.get(f"/v1/videos/{video['id']}").json()
        assert done["status"] == "completed" and done["progress"] == 100
    assert len(set(mp4s)) == 3
    assert service.post("/v1/videos", json={"prompt": PROMPT, "n": 9}).status_code == 400


def test_a_video_between_keyframes_is_posted_as_a_form(service):
    files = {}
    for name, image in zip(("image", "last_image"), keyframe_pair()):
        buf = io.BytesIO()
        image.save(buf, "PNG")
        files[name] = (f"{name}.png", buf.getvalue(), "image/png")
    r = service.post("/v1/videos", data={"prompt": PROMPT, "size": "64x32"}, files=files)
    assert r.status_code == 200, r.text
    assert r.json()["task"] == "fl2va"
    mp4 = service.get(f"/v1/videos/{r.json()['id']}/content")
    with av.open(io.BytesIO(mp4.content)) as box:
        assert (box.streams.video[0].width, box.streams.video[0].height) == (64, 32)


@pytest.mark.parametrize(
    "body,why",
    [
        ({"prompt": PROMPT, "seconds": 20}, "5 to 15 seconds"),
        ({"prompt": PROMPT, "seconds": 4}, "5 to 15 seconds"),
        ({"prompt": PROMPT, "size": "64x48"}, "multiple of 32"),
        ({"prompt": PROMPT, "seconds": 6, "size": "128x64"}, "larger than"),
        ({"seconds": 5}, "needs a prompt"),
    ],
)
def test_what_cannot_be_made_is_refused_when_posted(service, body, why):
    r = service.post("/v1/videos", json=body)
    assert r.status_code == 400 and why in r.json()["error"]["message"], r.text
    r = service.post("/v1/videos", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and "not JSON" in r.json()["error"]["message"], r.text


def test_a_cancelled_video_stops(service):
    first = service.post("/v1/videos", json={"prompt": PROMPT, "size": "64x32"}).json()
    second = service.post("/v1/videos", json={"prompt": PROMPT, "size": "64x32", "seed": 1}).json()
    gone = service.delete(f"/v1/videos/{second['id']}").json()
    assert gone["status"] == "cancelled"
    assert service.get(f"/v1/videos/{second['id']}/content").status_code == 409
    assert service.get(f"/v1/videos/{first['id']}/content").status_code == 200
    # The cancelled one came before the third: had it gone on, it would be whole by now, and completed.
    third = service.post("/v1/videos", json={"prompt": PROMPT, "size": "64x32", "seed": 2}).json()
    assert service.get(f"/v1/videos/{third['id']}/content").status_code == 200
    assert service.get(f"/v1/videos/{second['id']}").json()["status"] == "cancelled"
    assert service.get("/v1/videos/nothing").status_code == 404
