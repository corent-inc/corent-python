"""Uploads, customer_id on every generating call, and
the image tools (upscale, remove-background, edit) that the API already had.

All against a mock transport: no network, no spend.
"""

import json

import httpx
import pytest

from corent import Corent, ImageBatchItem, Upload, VideoBatchItem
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
        content_type = request.headers.get("Content-Type", "")
        calls.append(
            {
                "path": request.url.path,
                "method": request.method,
                "query": dict(request.url.params),
                "content_type": content_type,
                "body": json.loads(request.content) if content_type.startswith("application/json") else None,
                "raw": request.content,
                "key": request.headers.get("Idempotency-Key"),
            }
        )
        return response_for(calls[-1], len(calls))

    return handler, calls


UPLOADED = {"url": "https://cdn/u/abc.png", "id": "up_abc", "content_type": "image/png", "bytes": 4}
DONE_IMAGE = {
    "id": "j1", "status": "completed",
    "images": [{"url": "https://cdn/x.png", "width": 1024, "height": 1024}],
    "meta": {"model": "image-pro", "cost_cents": 6},
}
TOOL_DONE = {
    "id": "t1", "status": "completed",
    "images": [{"url": "https://cdn/big.png", "width": 0, "height": 0}],
    "meta": {"model": "image-upscale", "cost_cents": 3, "duration_ms": 900},
}
CHAT_OK = {
    "id": "c1", "model": "corent/text",
    "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
    "usage": {}, "corent": {"cost_cents": 1},
}


# --- uploads -----------------------------------------------------------------


def test_upload_sends_multipart_and_sniffs_the_type_from_the_filename(tmp_path):
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=UPLOADED))
    path = tmp_path / "mask.png"
    path.write_bytes(b"\x89PNG")
    up = make_client(handler).upload(path)
    call = calls[0]
    assert (call["method"], call["path"]) == ("POST", "/v1/uploads")
    assert call["content_type"].startswith("multipart/form-data")
    assert b'name="file"; filename="mask.png"' in call["raw"]
    assert b"Content-Type: image/png" in call["raw"]
    assert b"\x89PNG" in call["raw"]
    assert isinstance(up, Upload)
    assert (up.url, up.id, up.content_type, up.bytes) == ("https://cdn/u/abc.png", "up_abc", "image/png", 4)


def test_upload_takes_raw_bytes_with_an_explicit_type_and_customer():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=UPLOADED))
    make_client(handler).upload(b"RIFF....WEBP", content_type="image/webp", filename="a.webp",
                                customer_id="acme")
    raw = calls[0]["raw"]
    assert b'filename="a.webp"' in raw
    assert b"Content-Type: image/webp" in raw
    assert b'name="customer_id"' in raw and b"acme" in raw


def test_upload_falls_back_to_octet_stream_for_untyped_bytes():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=UPLOADED))
    make_client(handler).upload(b"????")
    assert b"Content-Type: application/octet-stream" in calls[0]["raw"]


def test_upload_refuses_more_than_25mb_before_sending():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=UPLOADED))
    with pytest.raises(InvalidRequestError, match="25 MB"):
        make_client(handler).upload(b"x" * (25 * 1024 * 1024 + 1))
    assert calls == []


def test_an_uploaded_url_is_usable_as_a_reference():
    def reply(call, n):
        return httpx.Response(200, json=UPLOADED if call["path"] == "/v1/uploads" else DONE_IMAGE)

    handler, calls = _recorder(reply)
    client = make_client(handler)
    up = client.upload(b"\x89PNG", filename="her.png")
    client.images.generate("the same woman, on a beach", quality="best", reference_image_urls=[up.url])
    assert calls[1]["body"]["reference_image_urls"] == ["https://cdn/u/abc.png"]


# --- customer_id on every generating call ------------------------------------


def test_customer_id_rides_on_image_video_speech_and_text():
    def reply(call, n):
        if call["path"] == "/v1/chat/completions":
            return httpx.Response(200, json=CHAT_OK)
        if call["path"] == "/v1/audio/speech":
            return httpx.Response(200, json={"id": "s1", "audio_url": "https://cdn/a.mp3", "meta": {}})
        if call["path"] == "/v1/videos/generate":
            return httpx.Response(202, json={"id": "v1", "status": "processing"})
        return httpx.Response(200, json=DONE_IMAGE)

    handler, calls = _recorder(reply)
    client = make_client(handler)
    client.images.generate("a fox", customer_id="cust_1")
    client.images.generate_many("a fox", 2, customer_id="cust_2")
    client.videos.generate("a fox runs", customer_id="cust_3", wait=False)
    client.speech.generate("hello", customer_id="cust_4")
    client.text.generate("hi", customer_id="cust_5")
    client.text.chat([{"role": "user", "content": "hi"}], customer_id="cust_6")
    assert [c["body"]["customer_id"] for c in calls] == [
        "cust_1", "cust_2", "cust_3", "cust_4", "cust_5", "cust_6",
    ]


def test_customer_id_is_absent_when_not_given():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    make_client(handler).images.generate("a fox")
    assert "customer_id" not in calls[0]["body"]


@pytest.mark.parametrize("bad", ["", "x" * 129, 42])
def test_a_bad_customer_id_is_refused_locally(bad):
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    with pytest.raises(InvalidRequestError, match="customer_id"):
        make_client(handler).images.generate("a fox", customer_id=bad)
    assert calls == []


def test_batches_take_a_default_customer_and_a_per_item_override():
    handler, calls = _recorder(
        lambda call, n: httpx.Response(202, json={"batch_id": "b1", "job_ids": ["j1", "j2"]})
    )
    client = make_client(handler)
    client.batches.images(
        [ImageBatchItem(prompt="a"), ImageBatchItem(prompt="b", customer_id="vip")],
        customer_id="shared",
    )
    body = calls[0]["body"]
    assert body["customer_id"] == "shared"
    assert "customer_id" not in body["items"][0]
    assert body["items"][1]["customer_id"] == "vip"

    client.batches.videos([VideoBatchItem(prompt="clip", customer_id="v_cust")])
    assert calls[1]["body"]["items"][0]["customer_id"] == "v_cust"
    assert "customer_id" not in calls[1]["body"]

    client.batches.images([{"prompt": "c", "customer_id": "dict_cust"}])
    assert calls[2]["body"]["items"][0]["customer_id"] == "dict_cust"


def test_usage_can_be_filtered_by_customer():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json={"total_spent_cents": 12}))
    client = make_client(handler)
    client.usage()
    client.usage(customer_id="acme")
    assert calls[0]["query"] == {}
    assert calls[1]["query"] == {"customer_id": "acme"}
    assert calls[1]["path"] == "/v1/account/usage"


# --- image tools -------------------------------------------------------------


def test_upscale_posts_the_url_and_optional_guidance_with_a_key():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=TOOL_DONE))
    out = make_client(handler).images.upscale(
        "https://cdn/small.png", prompt="keep the film grain", idempotency_key="up-1", customer_id="c9",
    )
    call = calls[0]
    assert (call["method"], call["path"]) == ("POST", "/v1/images/upscale")
    assert call["body"] == {"image_url": "https://cdn/small.png", "prompt": "keep the film grain",
                            "customer_id": "c9"}
    assert call["key"] == "up-1"
    assert (out.id, out.url, out.model, out.cost_cents) == ("t1", "https://cdn/big.png", "image-upscale", 3)
    assert out.width is None and out.height is None, "0 from the API means unmeasured, not 0 pixels"


# A setting that was not used must be visible to the caller.
def test_a_setting_the_serving_route_could_not_use_is_on_the_result():
    ignored = {**TOOL_DONE, "meta": {**TOOL_DONE["meta"], "unsupported_options": ["prompt"]}}
    handler, _ = _recorder(lambda call, n: httpx.Response(200, json=ignored))
    out = make_client(handler).images.upscale("https://cdn/small.png", prompt="keep the film grain")
    assert out.unsupported_options == ["prompt"]


def test_nothing_is_listed_when_every_setting_was_used():
    handler, _ = _recorder(lambda call, n: httpx.Response(200, json=TOOL_DONE))
    assert make_client(handler).images.upscale("https://cdn/small.png").unsupported_options is None


def test_a_generated_image_carries_the_same_list():
    dropped = {**DONE_IMAGE, "meta": {**DONE_IMAGE["meta"], "unsupported_options": ["negative_prompt"]}}
    handler, _ = _recorder(lambda call, n: httpx.Response(200, json=dropped))
    assert make_client(handler).images.generate("a fox").unsupported_options == ["negative_prompt"]
    handler, _ = _recorder(lambda call, n: httpx.Response(200, json=DONE_IMAGE))
    assert make_client(handler).images.generate("a fox").unsupported_options is None


def test_remove_background_and_edit_hit_their_routes():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=TOOL_DONE))
    client = make_client(handler)
    client.images.remove_background("https://cdn/product.jpg")
    assert calls[0]["path"] == "/v1/images/remove-background"
    assert calls[0]["body"] == {"image_url": "https://cdn/product.jpg"}
    assert calls[0]["key"], "tools are billed, so a retry must carry a key"

    with pytest.warns(DeprecationWarning, match="tier is deprecated"):
        client.images.edit("https://cdn/ad.png", "https://cdn/mask.png", "a red can", tier="pro")
    assert calls[1]["path"] == "/v1/images/edit"
    assert calls[1]["body"] == {"image_url": "https://cdn/ad.png", "mask_url": "https://cdn/mask.png",
                                "prompt": "a red can", "tier": "pro"}

    client.images.edit("https://cdn/ad.png", "https://cdn/mask.png", "a red can")
    assert "tier" not in calls[2]["body"], "tier is only sent when named"


def test_an_in_flight_tool_replay_is_polled_to_completion(monkeypatch):
    import corent.client as client_mod
    monkeypatch.setattr(client_mod, "POLL_INTERVAL_S", 0)

    def reply(call, n):
        if call["path"] == "/v1/images/upscale":
            return httpx.Response(202, json={"id": "t1", "status": "processing"})
        return httpx.Response(200, json=TOOL_DONE)

    handler, calls = _recorder(reply)
    out = make_client(handler).images.upscale("https://cdn/small.png", idempotency_key="up-1")
    assert calls[1]["path"] == "/v1/jobs/t1"
    assert out.url == "https://cdn/big.png"
