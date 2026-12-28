"""Video references (@Image 1 / @Video 1 / @Audio 1),
videos.edit(), videos.extend(), return_last_frame -> last_frame_url, and the
three API rules mirrored locally so a bad request never costs a round trip.

All against a mock transport: no network, no spend.
"""

import json

import httpx
import pytest

from corent import Corent, VideoBatchItem
from corent.errors import InvalidRequestError


def make_client(handler) -> Corent:
    c = Corent("co_live_test", base_url="https://api.test")
    c._http = httpx.Client(
        base_url="https://api.test",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer co_live_test"},
    )
    return c


def _recorder(response_for):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            {
                "path": request.url.path,
                "method": request.method,
                "body": json.loads(request.content) if request.content else None,
                "key": request.headers.get("Idempotency-Key"),
            }
        )
        return response_for(calls[-1], len(calls))

    return handler, calls


STARTED = {"id": "v1", "status": "processing", "task": "reference", "last_frame_url": None}
DONE = {
    "id": "v1",
    "status": "completed",
    "task": "reference",
    "duration_s": 8,
    "last_frame_url": "https://cdn/v1-last.png",
    "videos": [{"url": "https://cdn/v1.mp4", "width": 1280, "height": 720, "resolution": "720p", "duration_s": 8}],
    "meta": {"model": "corent-seedance-2.5", "cost_cents": 84},
}


def _submit_then_done(call, n):
    return httpx.Response(202, json=STARTED) if call["method"] == "POST" else httpx.Response(200, json=DONE)


# --- generate: the new fields ------------------------------------------------


def test_generate_sends_every_reference_field():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    video = client.videos.generate(
        "@Image 1 walks through the market while @Audio 1 plays",
        model="corent-seedance-2.5",
        reference_image_urls=["https://cdn/hero.png"],
        reference_video_urls=["https://cdn/motion.mp4"],
        reference_audio_urls=["https://cdn/beat.mp3"],
        task="reference",
        return_last_frame=True,
        output_format="mov",
        aspect_ratio="adaptive",
        duration_s=8,
    )
    body = calls[0]["body"]
    assert calls[0]["path"] == "/v1/videos/generate"
    assert calls[0]["key"], "a paid call must carry an Idempotency-Key"
    assert body["reference_image_urls"] == ["https://cdn/hero.png"]
    assert body["reference_video_urls"] == ["https://cdn/motion.mp4"]
    assert body["reference_audio_urls"] == ["https://cdn/beat.mp3"]
    assert body["task"] == "reference"
    assert body["return_last_frame"] is True
    assert body["output_format"] == "mov"
    assert body["aspect_ratio"] == "adaptive"
    # the result carries the chain-able frame, the task, and the ACTUAL length
    assert video.url == "https://cdn/v1.mp4"
    assert video.last_frame_url == "https://cdn/v1-last.png"
    assert video.task == "reference"
    assert video.duration_s == 8
    assert video.model == "corent-seedance-2.5"


def test_reference_fields_are_absent_when_not_given():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    client.videos.generate("a fox runs", quality="best")
    body = calls[0]["body"]
    for key in ("reference_image_urls", "reference_video_urls", "reference_audio_urls",
                "task", "return_last_frame", "output_format"):
        assert key not in body


def test_job_handle_carries_last_frame_task_and_duration():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    job = client.videos.generate("x", return_last_frame=True, wait=False)
    assert job.status == "processing"
    assert job.last_frame_url is None
    done = client.jobs.wait(job.id)
    assert done.last_frame_url == "https://cdn/v1-last.png"
    assert done.task == "reference"
    assert done.duration_s == 8
    got = client.jobs.get(job.id)
    assert got.last_frame_url == "https://cdn/v1-last.png"


def test_next_shot_starts_from_the_previous_last_frame():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    first = client.videos.generate("@Image 1 opens the door", model="corent-seedance-2.5",
                                   reference_image_urls=["https://cdn/hero.png"], return_last_frame=True)
    client.videos.generate("she steps inside", image_url=first.last_frame_url, return_last_frame=True)
    second = [c for c in calls if c["method"] == "POST"][1]["body"]
    assert second["image_url"] == "https://cdn/v1-last.png"
    assert "reference_image_urls" not in second
    assert "aspect_ratio" not in second


def test_reference_caps_are_enforced_locally():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    for key, n in (("reference_image_urls", 31), ("reference_video_urls", 11), ("reference_audio_urls", 11)):
        with pytest.raises(InvalidRequestError):
            client.videos.generate("x", **{key: [f"https://cdn/{i}" for i in range(n)]})
        with pytest.raises(InvalidRequestError):
            client.videos.generate("x", **{key: []})
    with pytest.raises(InvalidRequestError):
        client.videos.generate("x", task="remix", reference_video_urls=["https://cdn/s.mp4"])
    assert calls == []


# --- the three rules ---------------------------------------------------------


def test_rule_1_frames_and_references_cannot_mix():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    with pytest.raises(InvalidRequestError, match="cannot be combined"):
        client.videos.generate("x", image_url="https://cdn/first.png", reference_image_urls=["https://cdn/h.png"])
    with pytest.raises(InvalidRequestError, match="cannot be combined"):
        client.videos.generate("x", end_image_url="https://cdn/last.png", reference_audio_urls=["https://cdn/a.mp3"])
    assert calls == []


def test_rule_2_edit_takes_no_duration():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    with pytest.raises(InvalidRequestError, match="duration_s"):
        client.videos.generate("replace the car in @Video 1", task="edit",
                               reference_video_urls=["https://cdn/s.mp4"], duration_s=5)
    with pytest.raises(InvalidRequestError, match="duration_s"):
        client.videos.edit("replace the car in @Video 1", "https://cdn/s.mp4", duration_s=5)
    assert calls == []


def test_rule_3_source_shaped_tasks_take_no_aspect_ratio_but_adaptive():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    with pytest.raises(InvalidRequestError, match="aspect_ratio"):
        client.videos.generate("x", image_url="https://cdn/first.png", aspect_ratio="16:9")
    with pytest.raises(InvalidRequestError, match="aspect_ratio"):
        client.videos.edit("change @Video 1", "https://cdn/s.mp4", aspect_ratio="9:16")
    with pytest.raises(InvalidRequestError, match="aspect_ratio"):
        client.videos.extend("continue", "https://cdn/s.mp4", aspect_ratio="1:1")
    assert calls == []
    client.videos.generate("x", image_url="https://cdn/first.png", aspect_ratio="adaptive")
    assert calls[0]["body"]["aspect_ratio"] == "adaptive"


def test_edit_and_extend_need_a_reference_video():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    for task in ("edit", "extend"):
        with pytest.raises(InvalidRequestError, match="reference_video_urls"):
            client.videos.generate(f"{task} it", task=task)
    assert calls == []


# --- edit() / extend() -------------------------------------------------------


def test_edit_sets_task_source_and_default_model():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    video = client.videos.edit(
        "Replace the red car in @Video 1 with a blue bicycle",
        "https://cdn/src.mp4",
        reference_image_urls=["https://cdn/bike.png"],
        reference_audio_urls=["https://cdn/bell.mp3"],
        return_last_frame=True,
        idempotency_key="edit-1",
    )
    body = calls[0]["body"]
    assert calls[0]["path"] == "/v1/videos/generate"
    assert calls[0]["key"] == "edit-1"
    assert body["task"] == "edit"
    assert body["reference_video_urls"] == ["https://cdn/src.mp4"]
    assert body["reference_image_urls"] == ["https://cdn/bike.png"]
    assert body["reference_audio_urls"] == ["https://cdn/bell.mp3"]
    assert body["model"] == "corent-seedance-2.5"
    assert body["return_last_frame"] is True
    assert "duration_s" not in body and "aspect_ratio" not in body
    assert video.url == "https://cdn/v1.mp4"

    client.videos.edit("remove the logo from @Video 1", "https://cdn/src.mp4", model="corent-seedance-2.0", wait=False)
    assert calls[-1]["body"]["model"] == "corent-seedance-2.0", "a named model is honoured"


def test_extend_folds_the_direction_into_the_prompt():
    handler, calls = _recorder(_submit_then_done)
    client = make_client(handler)
    client.videos.extend("she reaches the door and knocks", "https://cdn/src.mp4", duration_s=5, wait=False)
    body = calls[0]["body"]
    assert body["task"] == "extend"
    assert body["prompt"] == "Extend @Video 1 forward. she reaches the door and knocks"
    assert body["reference_video_urls"] == ["https://cdn/src.mp4"]
    assert body["duration_s"] == 5
    assert body["model"] == "corent-seedance-2.5"
    assert calls[0]["key"]

    client.videos.extend("how she got there", "https://cdn/src.mp4", direction="backward", wait=False)
    assert calls[1]["body"]["prompt"] == "Extend @Video 1 backward. how she got there"
    assert "duration_s" not in calls[1]["body"]

    with pytest.raises(InvalidRequestError, match="direction"):
        client.videos.extend("x", "https://cdn/src.mp4", direction="sideways")
    assert len(calls) == 2


def test_an_incapable_model_400_is_an_invalid_request():
    handler, calls = _recorder(
        lambda call, n: httpx.Response(400, json={"detail": "corent-veo-3 does not support video edit"})
    )
    client = make_client(handler)
    with pytest.raises(InvalidRequestError, match="does not support"):
        client.videos.edit("remove the hat from @Video 1", "https://cdn/src.mp4", model="corent-veo-3")


# --- batches -----------------------------------------------------------------


def test_video_batch_items_take_the_reference_fields_and_are_checked():
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json={"batch_id": "b1", "job_ids": ["j1", "j2"]}))
    client = make_client(handler)
    client.batches.videos([
        VideoBatchItem(prompt="@Image 1 at the beach", model="corent-seedance-2.5",
                       reference_image_urls=["https://cdn/hero.png"], return_last_frame=True, aspect_ratio="9:16"),
        {"prompt": "plain clip", "duration_s": 5, "image_url": "https://cdn/still.png", "output_format": "mov"},
    ])
    items = calls[0]["body"]["items"]
    assert calls[0]["path"] == "/v1/videos/generate/batch"
    assert items[0]["reference_image_urls"] == ["https://cdn/hero.png"]
    assert items[0]["return_last_frame"] is True
    assert items[0]["model"] == "corent-seedance-2.5"
    assert items[1]["output_format"] == "mov"

    with pytest.raises(InvalidRequestError, match=r"^items\[1\]"):
        client.batches.videos([
            VideoBatchItem(prompt="fine"),
            VideoBatchItem(prompt="mixed", image_url="https://cdn/a.png", reference_video_urls=["https://cdn/b.mp4"]),
        ])
    assert len(calls) == 1, "a batch with one bad item must not be submitted at all"
