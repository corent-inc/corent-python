"""Reference images, webhooks, batches, caller-supplied idempotency keys, the
spendable balance, and the chat options text.generate forwards.
"""

import json

import httpx
import pytest

from corent import Corent, ImageBatchItem, VideoBatchItem
from corent.errors import InvalidRequestError


def make_client(handler) -> Corent:
    c = Corent("co_live_test", base_url="https://api.test")
    c._http = httpx.Client(
        base_url="https://api.test",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer co_live_test"},
    )
    return c


DONE_IMAGE = {
    "id": "j1",
    "status": "completed",
    "images": [{"url": "https://cdn/x.png", "width": 1024, "height": 1024}],
    "meta": {"model": "image-pro", "cost_cents": 6},
}


def _recorder(response_for):
    """Records every request, answers via response_for(request, calls)."""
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


# --- reference images --------------------------------------------------------


def test_reference_images_are_sent_for_character_consistency():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    client = make_client(handler)
    image = client.images.generate(
        "the same woman, on a beach",
        quality="best",
        reference_image_urls=["https://cdn/ref1.png", "https://cdn/ref2.png"],
    )
    assert calls[0]["body"]["reference_image_urls"] == ["https://cdn/ref1.png", "https://cdn/ref2.png"]
    assert image.url == "https://cdn/x.png"


@pytest.mark.parametrize("count", [0, 5])
def test_bad_reference_count_is_refused_before_a_request_is_spent(count):
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    client = make_client(handler)
    with pytest.raises(InvalidRequestError):
        client.images.generate("x", reference_image_urls=[f"https://cdn/{i}.png" for i in range(count)])
    assert calls == [], "an invalid request must never reach the API"


# --- webhooks ----------------------------------------------------------------


def test_a_webhook_url_returns_the_job_instead_of_polling():
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json={"id": "j2", "status": "processing"}))
    client = make_client(handler)
    job = client.images.generate("a fox", webhook_url="https://hooks.example/c", webhook_secret="shh")
    assert len(calls) == 1, "the server delivers the result; the SDK must not poll"
    assert calls[0]["body"]["webhook_url"] == "https://hooks.example/c"
    assert calls[0]["body"]["webhook_secret"] == "shh"
    assert "async" not in calls[0]["body"]
    assert job.id == "j2"


def test_video_webhook_and_style_reach_the_api():
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json={"id": "v1", "status": "processing"}))
    client = make_client(handler)
    job = client.videos.generate(
        "a drone shot", quality="best", style="cinematic", resolution="1080p",
        webhook_url="https://hooks.example/c",
    )
    body = calls[0]["body"]
    assert body["style"] == "cinematic"
    assert body["resolution"] == "1080p"
    assert "aspect_ratio" not in body, "an unnamed shape must stay unnamed"
    assert job.id == "v1"
    assert len(calls) == 1


# --- caller-supplied idempotency keys ----------------------------------------


def test_a_caller_key_is_used_verbatim_so_it_survives_a_restart():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    client = make_client(handler)
    client.images.generate("a fox", idempotency_key="order-4417")
    assert calls[0]["key"] == "order-4417"


def test_speech_sends_the_key_the_api_now_honours():
    handler, calls = _recorder(
        lambda call, n: httpx.Response(
            200, json={"id": "s1", "status": "completed", "audio_url": "https://cdn/a.mp3",
                       "meta": {"cost_cents": 29}}
        )
    )
    client = make_client(handler)
    speech = client.speech.generate("hello there", idempotency_key="line-7")
    assert calls[0]["key"] == "line-7"
    assert speech.cost_cents == 29


# --- batches -----------------------------------------------------------------


def _batch_handler(call, n):
    if call["path"].endswith("/batch"):
        return httpx.Response(202, json={"batch_id": "b1", "job_ids": ["j1", "j2"]})
    return httpx.Response(
        200,
        json={"batch_id": "b1", "total": 2, "completed": 1, "failed": 0, "pending": 1,
              "jobs": [{"id": "j1", "status": "completed"}, {"id": "j2", "status": "processing"}]},
    )


def test_batches_submit_and_report_progress():
    handler, calls = _recorder(_batch_handler)
    client = make_client(handler)

    submitted = client.batches.images(
        [ImageBatchItem(prompt="a", quality="best", max_cost_cents=20), ImageBatchItem(prompt="b", aspect_ratio="3:2")],
        idempotency_key="campaign-9",
    )
    assert calls[0]["path"] == "/v1/images/generate/batch"
    assert calls[0]["key"] == "campaign-9", "a batch retry without a key would buy 50 more generations"
    assert calls[0]["body"]["items"][0] == {"prompt": "a", "quality": "best", "max_cost_cents": 20}
    assert calls[0]["body"]["items"][1]["aspect_ratio"] == "3:2"
    assert submitted.job_ids == ["j1", "j2"]

    client.batches.videos([VideoBatchItem(prompt="clip", duration_s=5, resolution="720p")])
    assert calls[1]["path"] == "/v1/videos/generate/batch"
    assert calls[1]["body"]["items"][0]["duration_s"] == 5

    progress = client.batches.progress("b1")
    assert calls[2]["path"] == "/v1/batches/b1"
    assert progress.completed == 1 and progress.pending == 1


def test_batch_items_may_be_plain_dicts():
    handler, calls = _recorder(_batch_handler)
    client = make_client(handler)
    client.batches.images([{"prompt": "a", "quality": "best"}])
    assert calls[0]["body"]["items"] == [{"prompt": "a", "quality": "best"}]


@pytest.mark.parametrize("count", [0, 51])
def test_an_out_of_range_batch_is_refused_locally(count):
    handler, calls = _recorder(_batch_handler)
    client = make_client(handler)
    with pytest.raises(InvalidRequestError):
        client.batches.images([{"prompt": f"p{i}"} for i in range(count)])
    assert calls == []


# --- account -----------------------------------------------------------------


def test_balance_reports_what_a_new_request_can_actually_spend():
    handler, _ = _recorder(
        lambda call, n: httpx.Response(200, json={"balance_cents": 1000, "held_cents": 250,
                                                  "available_cents": 750})
    )
    client = make_client(handler)
    balance = client.balance()
    assert balance.available_cents == 750
    assert balance.held_cents == 250


# --- text --------------------------------------------------------------------


def test_text_generate_forwards_the_options_it_used_to_drop():
    """tools / tool_choice / response_format reach generate() as well as chat()."""
    handler, calls = _recorder(
        lambda call, n: httpx.Response(
            200,
            json={"id": "c1", "model": "corent/text",
                  "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                  "usage": {}, "corent": {"cost_cents": 1}},
        )
    )
    client = make_client(handler)
    client.text.generate(
        "give me json",
        quality="best",
        max_completion_tokens=256,
        tools=[{"type": "function", "function": {"name": "f"}}],
        tool_choice="required",
        response_format={"type": "json_object"},
    )
    body = calls[0]["body"]
    assert body["max_completion_tokens"] == 256
    assert body["tool_choice"] == "required"
    assert body["response_format"] == {"type": "json_object"}
    assert len(body["tools"]) == 1


# --- per-request settings ----------------------------------------------------


def test_image_generate_carries_every_new_setting():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    client = make_client(handler)
    client.images.generate(
        "a logo",
        seed=42,
        negative_prompt="text, watermark",
        source_image_url="https://cdn/base.png",
        strength=0.4,
        output_format="png",
        transparent=True,
        width=1536,
        height=1024,
        enhance_prompt=False,
    )
    body = calls[0]["body"]
    assert body["seed"] == 42
    assert body["negative_prompt"] == "text, watermark"
    assert body["source_image_url"] == "https://cdn/base.png"
    assert body["strength"] == 0.4
    assert body["transparent"] is True
    assert (body["width"], body["height"]) == (1536, 1024)
    assert body["enhance_prompt"] is False


def test_generate_many_returns_every_image_and_the_total_charge():
    handler, calls = _recorder(
        lambda call, n: httpx.Response(
            200,
            json={
                "id": "j1", "status": "completed",
                "images": [{"url": "https://cdn/a.png"}, {"url": "https://cdn/b.png"},
                           {"url": "https://cdn/c.png"}],
                "meta": {"model": "image-routed", "cost_cents": 18},
            },
        )
    )
    client = make_client(handler)
    images = client.images.generate_many("a fox", 3, quality="best")
    assert calls[0]["body"]["n"] == 3
    assert calls[0]["body"]["quality"] == "best"
    assert len(images) == 3
    assert images[0].cost_cents == 18, "the charge is the total for every image that landed"
    assert images[1].cost_cents is None, "the total must not be repeated per image"


@pytest.mark.parametrize("count", [1, 11])
def test_generate_many_refuses_counts_outside_its_range(count):
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    client = make_client(handler)
    with pytest.raises(InvalidRequestError):
        client.images.generate_many("x", count)
    assert calls == []


def test_video_can_ask_for_sound_an_end_frame_and_a_camera_move():
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json={"id": "v1", "status": "processing"}))
    client = make_client(handler)
    client.videos.generate(
        "a drone shot", audio=True, end_image_url="https://cdn/last.png",
        camera="orbit_left", negative_prompt="text", seed=7, fps=24, wait=False,
    )
    body = calls[0]["body"]
    assert body["audio"] is True
    assert body["end_image_url"] == "https://cdn/last.png"
    assert body["camera"] == "orbit_left"
    assert body["seed"] == 7 and body["fps"] == 24


def test_speech_can_shape_the_delivery():
    handler, calls = _recorder(
        lambda call, n: httpx.Response(
            200, json={"id": "s1", "audio_url": "https://cdn/a.mp3", "meta": {"cost_cents": 29}}
        )
    )
    client = make_client(handler)
    client.speech.generate("hello", stability=0.3, similarity=0.8, speed=1.1, language="en")
    body = calls[0]["body"]
    assert body["stability"] == 0.3
    assert body["similarity"] == 0.8
    assert body["speed"] == 1.1
    assert body["language"] == "en"


def test_voices_lists_what_speech_generate_will_accept():
    handler, calls = _recorder(
        lambda call, n: httpx.Response(200, json={"voices": [{"voice_id": "abc12345", "name": "Narrator"}]})
    )
    client = make_client(handler)
    voices = client.voices()
    assert calls[0]["path"] == "/v1/voices"
    assert voices[0]["voice_id"] == "abc12345"


def test_cancel_stops_a_job_and_says_whether_it_caught_it():
    handler, calls = _recorder(
        lambda call, n: httpx.Response(200, json={"id": "j1", "status": "cancelled", "cancelled": True})
    )
    client = make_client(handler)
    out = client.jobs.cancel("j1")
    assert calls[0]["path"] == "/v1/jobs/j1/cancel"
    assert calls[0]["method"] == "POST"
    assert out["cancelled"] is True
