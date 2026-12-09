"""/v1/videos, the Self-Forcing server, as a client sees it: a video that plays as it is made, steered as it plays."""

import argparse
import io

import pytest

av = pytest.importorskip("av")
from support.self_forcing import SHAPE, TEXT_LEN, H, W, make  # noqa: E402


def words(text: str) -> list[int]:
    """Stands in for umT5's tokenizer: a letter a token, as many as the tiny encoder reads."""
    return [1 + ord(c) % 63 for c in text][:TEXT_LEN]


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    """trio serve gdhe17/Self-Forcing on CPU, the tiny checkpoint, as a client sees it."""
    from starlette.testclient import TestClient

    from trio_engine import live

    root = tmp_path_factory.mktemp("self-forcing")
    make(root)
    a = argparse.Namespace(model=str(root), device="cpu", memory="1G")
    with live.engine(a, str(root), **SHAPE) as (engine, (_, _, decoder)):
        lead = live.first_block(engine, words, decoder)
        made = live.Live(engine, words, decoder, lead)
        with TestClient(live.app(made)) as client:
            yield client
        made.close()


def frames(mp4: bytes) -> list:
    with av.open(io.BytesIO(mp4)) as box:
        assert (box.streams.video[0].width, box.streams.video[0].height) == (W, H)
        return [f.to_ndarray(format="rgb24") for f in box.decode(video=0)]


def test_a_video_is_posted_followed_and_fetched(service):
    """Two seconds are three blocks: 9 frames, then 12 and 12."""
    r = service.post("/v1/videos", json={"prompt": "A lighthouse at dusk.", "seconds": 2, "seed": 3})
    assert r.status_code == 200, r.text
    video = r.json()
    assert (video["object"], video["size"], video["seconds"]) == ("video", f"{W}x{H}", "2.062")
    mp4 = service.get(f"/v1/videos/{video['id']}/content")
    assert mp4.status_code == 200 and mp4.headers["content-type"] == "video/mp4"
    assert len(frames(mp4.content)) == 33
    done = service.get(f"/v1/videos/{video['id']}").json()
    assert (done["status"], done["progress"]) == ("completed", 100)
    again = service.post("/v1/videos", json={"prompt": "A lighthouse at dusk.", "seconds": 2, "seed": 3}).json()
    assert service.get(f"/v1/videos/{again['id']}/content").content == mp4.content, "a seed makes one video"
    steered = service.post(f"/v1/videos/{video['id']}/prompt", json={"prompt": "Now at noon."})
    assert steered.status_code == 409, "a video made whole has nothing left to steer"


def test_a_prompt_given_as_it_plays_steers_the_rest(service):
    """The same seed, steered as it plays: what it plays is not what the prompt it began with makes."""
    body = {"prompt": "A lighthouse at dusk.", "seconds": 20, "seed": 5}
    plain = service.post("/v1/videos", json=body).json()
    steered = service.post("/v1/videos", json=body).json()
    r = service.post(f"/v1/videos/{steered['id']}/prompt", json={"prompt": "Snow falls at noon."})
    assert r.status_code == 200, r.text
    assert r.json()["prompts"] == 2
    ours, theirs = (frames(service.get(f"/v1/videos/{v['id']}/content").content) for v in (steered, plain))
    assert len(ours) == len(theirs) == 321
    assert any((a != b).any() for a, b in zip(ours, theirs))
    assert service.get(f"/v1/videos/{steered['id']}").json()["status"] == "completed"


@pytest.mark.parametrize(
    "body,why",
    [
        ({"prompt": "A lighthouse.", "size": "832x480"}, f"makes {W}x{H}"),
        ({"prompt": "A lighthouse.", "seconds": -1}, "longer than no time"),
        ({"seconds": 5}, "needs a prompt"),
    ],
)
def test_what_cannot_be_made_is_refused_when_posted(service, body, why):
    r = service.post("/v1/videos", json=body)
    assert r.status_code == 400 and why in r.json()["error"]["message"], r.text


def test_a_cancelled_video_stops(service):
    video = service.post("/v1/videos", json={"prompt": "A long video.", "seconds": 60}).json()
    gone = service.delete(f"/v1/videos/{video['id']}").json()
    assert gone["status"] == "cancelled" and gone["progress"] < 100
    assert service.get(f"/v1/videos/{video['id']}").json()["status"] == "cancelled"
    assert service.post(f"/v1/videos/{video['id']}/prompt", json={"prompt": "More."}).status_code == 409
    assert service.get("/v1/videos/nothing").status_code == 404
