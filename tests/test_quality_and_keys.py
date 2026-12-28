"""Every generate call takes quality="best" and
max_cost_cents; tier still works but warns; receipts carry quality,
quality_source, hint and model_from_prompt; API keys can be listed, created,
changed (PATCH) and revoked. Mock transport only: no network, no spend."""

import json
import warnings

import httpx
import pytest

import corent
import corent.client as client_mod
from corent import ApiKey, Corent, ImageBatchItem, ModelFromPrompt, VideoBatchItem
from corent.errors import InvalidRequestError

RECEIPT = {
    "quality": "best",
    "quality_source": "prompt",
    "hint": "You asked for Seedance 2.5 in your prompt, so we used it.",
    "model_from_prompt": {"name": "Seedance 2.5", "used": True, "reason": None},
}


def make_client(handler) -> Corent:
    c = Corent("co_live_test", base_url="https://api.test")
    c._http = httpx.Client(
        base_url="https://api.test",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer co_live_test"},
    )
    return c


def recorder(answer):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        call = {
            "method": request.method,
            "path": request.url.path,
            "body": json.loads(request.content) if request.content else None,
            "ua": request.headers.get("User-Agent"),
        }
        calls.append(call)
        return answer(call)

    return handler, calls


def done_image(call):
    return httpx.Response(200, json={
        "id": "j1", "status": "completed",
        "images": [{"url": "https://cdn/x.png", "width": 1024, "height": 1024}],
        "meta": {"model": "image-routed", "cost_cents": 6, **RECEIPT},
    })


def test_version_and_user_agent_are_0_7_0():
    assert corent.__version__ == "0.10.0"
    c = Corent("co_live_test")
    assert c._http.headers["User-Agent"] == "corent-python/0.10.0"


def test_quality_and_max_cost_cents_go_out_and_tier_does_not_by_default():
    handler, calls = recorder(done_image)
    client = make_client(handler)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the new options never warn
        client.images.generate("a fox", quality="best", max_cost_cents=20)
        client.images.generate("a fox")
    assert calls[0]["body"]["quality"] == "best"
    assert calls[0]["body"]["max_cost_cents"] == 20
    assert "quality" not in calls[1]["body"] and "max_cost_cents" not in calls[1]["body"]
    assert not any("tier" in c["body"] for c in calls)


def test_the_receipt_comes_back_typed():
    handler, _ = recorder(done_image)
    image = make_client(handler).images.generate("use seedance 2.5: a fox")
    assert image.quality == "best"
    assert image.quality_source == "prompt"
    assert image.hint.startswith("You asked for Seedance 2.5")
    assert image.model_from_prompt == ModelFromPrompt(name="Seedance 2.5", used=True, reason=None)


def test_a_receipt_without_the_new_fields_reads_as_none():
    def answer(call):
        return httpx.Response(200, json={
            "id": "j1", "status": "completed", "images": [{"url": "https://cdn/x.png"}],
            "meta": {"model": "image-routed", "cost_cents": 6},
        })

    handler, _ = recorder(answer)
    image = make_client(handler).images.generate("a fox")
    assert (image.quality, image.quality_source, image.hint, image.model_from_prompt) == (None, None, None, None)


def test_video_speech_and_text_take_the_options_and_return_the_receipt(monkeypatch):
    monkeypatch.setattr(client_mod, "POLL_INTERVAL_S", 0)

    def answer(call):
        if call["path"] == "/v1/videos/generate":
            return httpx.Response(202, json={"id": "v1", "status": "processing"})
        if call["path"].startswith("/v1/jobs/"):
            return httpx.Response(200, json={
                "id": "v1", "status": "completed", "videos": [{"url": "https://cdn/v.mp4"}],
                "meta": {"model": "video-routed", "cost_cents": 52}, **RECEIPT,
            })
        if call["path"] == "/v1/audio/speech":
            return httpx.Response(200, json={
                "id": "s1", "status": "completed", "audio_url": "https://cdn/a.mp3",
                "meta": {"model": "corent-speech-tts", "cost_cents": 30, "hint": "Made with best quality."},
            })
        return httpx.Response(200, json={
            "id": "c1", "model": "corent/text",
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {},
            "corent": {"cost_cents": 1, "quality": "default", "quality_source": "key",
                       "hint": 'Made with Corent\'s default. Add "quality": "best" for top quality.'},
        })

    handler, calls = recorder(answer)
    client = make_client(handler)
    video = client.videos.generate("a fox runs", quality="best", max_cost_cents=90)
    speech = client.speech.generate("hello", quality="best", max_cost_cents=40)
    text = client.text.generate("hi", max_cost_cents=2)

    assert (calls[0]["body"]["quality"], calls[0]["body"]["max_cost_cents"]) == ("best", 90)
    speech_call = next(c for c in calls if c["path"] == "/v1/audio/speech")
    assert (speech_call["body"]["quality"], speech_call["body"]["max_cost_cents"]) == ("best", 40)
    chat_call = calls[-1]
    assert chat_call["body"]["model"] == "corent"  # the one routed name, never a retired spelling
    assert chat_call["body"]["max_cost_cents"] == 2
    assert video.quality_source == "prompt" and video.model_from_prompt.used is True
    assert speech.hint == "Made with best quality."
    assert (text.quality, text.quality_source) == ("default", "key")
    assert '"quality": "best"' in text.hint


def test_edit_and_extend_pass_the_price_limit_through(monkeypatch):
    handler, calls = recorder(lambda call: httpx.Response(202, json={"id": "v1", "status": "processing"}))
    client = make_client(handler)
    client.videos.edit("Replace the car in @Video 1", "https://cdn/a.mp4", max_cost_cents=150, wait=False)
    client.videos.extend("then it rains", "https://cdn/a.mp4", max_cost_cents=150, wait=False)
    assert [c["body"]["max_cost_cents"] for c in calls] == [150, 150]


@pytest.mark.parametrize("bad", [0, -5, 1.5, "10", True])
def test_a_bad_price_limit_is_refused_before_anything_is_sent(bad):
    handler, calls = recorder(done_image)
    client = make_client(handler)
    with pytest.raises(InvalidRequestError, match="max_cost_cents"):
        client.images.generate("a fox", max_cost_cents=bad)
    with pytest.raises(InvalidRequestError, match="max_cost_cents"):
        client.batches.images([{"prompt": "a", "max_cost_cents": bad}])
    assert calls == []


def test_tier_still_works_but_warns_and_still_goes_out(monkeypatch):
    monkeypatch.setattr(client_mod, "POLL_INTERVAL_S", 0)

    def answer(call):
        if call["path"] == "/v1/videos/generate":
            return httpx.Response(202, json={"id": "v1", "status": "processing"})
        if call["path"].endswith("/batch"):
            return httpx.Response(202, json={"batch_id": "b1", "job_ids": ["j1"]})
        if call["path"] == "/v1/tiers":
            return httpx.Response(200, json={"tiers": [{"name": "image-lite"}]})
        return done_image(call)

    handler, calls = recorder(answer)
    client = make_client(handler)
    with pytest.warns(DeprecationWarning, match="tier is deprecated"):
        client.images.generate("a fox", tier="pro")
    with pytest.warns(DeprecationWarning):
        client.images.generate_many("a fox", 2, tier="pro")
    with pytest.warns(DeprecationWarning):
        client.videos.generate("a fox runs", tier="premium", wait=False)
    with pytest.warns(DeprecationWarning):
        client.batches.images([ImageBatchItem(prompt="a", tier="air")])
    with pytest.warns(DeprecationWarning):
        client.batches.videos([VideoBatchItem(prompt="a", tier="pro")])
    with pytest.warns(DeprecationWarning):
        client.batches.images([{"prompt": "a", "tier": "lite"}])
    with pytest.warns(DeprecationWarning):
        assert client.tiers() == [{"name": "image-lite"}]
    sent = [c["body"] for c in calls if c["method"] == "POST"]
    assert sent[0]["tier"] == "pro"
    assert sent[1]["tier"] == "pro"
    assert sent[2]["tier"] == "premium"
    assert sent[3]["items"][0]["tier"] == "air"
    assert sent[4]["items"][0]["tier"] == "pro"
    assert sent[5]["items"][0]["tier"] == "lite"


def test_batch_items_carry_quality_and_a_limit():
    handler, calls = recorder(lambda call: httpx.Response(202, json={"batch_id": "b1", "job_ids": ["j1"]}))
    client = make_client(handler)
    client.batches.videos([VideoBatchItem(prompt="clip", quality="best", max_cost_cents=120, duration_s=5)])
    assert calls[0]["body"]["items"][0] == {"prompt": "clip", "quality": "best", "max_cost_cents": 120, "duration_s": 5}


def test_video_batch_items_carry_their_own_model_audio_and_seed():
    """A video batch item takes a model, audio and seed exactly like a single
    clip; both item shapes send them."""
    handler, calls = recorder(lambda call: httpx.Response(202, json={"batch_id": "b1", "job_ids": ["j1", "j2"]}))
    client = make_client(handler)
    client.batches.videos([
        VideoBatchItem(prompt="a fox", model="corent-seedance-2.5", audio=True, seed=7, duration_s=5),
        {"prompt": "a heron", "audio": False, "seed": 0},
    ])
    items = calls[0]["body"]["items"]
    assert items[0] == {"prompt": "a fox", "model": "corent-seedance-2.5", "audio": True, "seed": 7, "duration_s": 5}
    assert items[1] == {"prompt": "a heron", "audio": False, "seed": 0}


# --- API keys ---------------------------------------------------------------

KEY_ROW = {
    "id": "k1", "name": "prod", "key_prefix": "co_live_ab12", "scopes": None, "allowed_models": None,
    "default_quality": None, "default_max_cost_cents": None, "kind": "api",
    "created_at": "2026-10-21T10:00:00Z", "last_used_at": None, "revoked_at": None,
}


def test_create_api_key_is_full_access_unless_told_otherwise():
    handler, calls = recorder(lambda call: httpx.Response(200, json={**KEY_ROW, "api_key": "co_live_secret"}))
    client = make_client(handler)
    key = client.create_api_key("prod")
    assert calls[0]["method"] == "POST" and calls[0]["path"] == "/v1/account/api-keys"
    assert calls[0]["body"] == {"name": "prod"}, "nothing restricted by default"
    assert isinstance(key, ApiKey) and key.api_key == "co_live_secret"
    assert "co_live_secret" not in repr(key), "the secret never lands in a log line"

    client.create_api_key("batch", default_quality="best", default_max_cost_cents=50)
    assert calls[1]["body"] == {"name": "batch", "default_quality": "best", "default_max_cost_cents": 50}


def test_update_api_key_patches_only_what_was_passed_and_none_clears():
    handler, calls = recorder(lambda call: httpx.Response(200, json={**KEY_ROW, "default_quality": "best"}))
    client = make_client(handler)
    key = client.update_api_key("k1", default_quality="best")
    assert calls[0]["method"] == "PATCH"
    assert calls[0]["path"] == "/v1/account/api-keys/k1"
    assert calls[0]["body"] == {"default_quality": "best"}
    assert key.default_quality == "best"

    client.update_api_key("k1", default_quality=None, default_max_cost_cents=None)
    assert calls[1]["body"] == {"default_quality": None, "default_max_cost_cents": None}

    client.update_api_key("k1", name="renamed", scopes=["image", "video"], allowed_models=[])
    assert calls[2]["body"] == {"name": "renamed", "scopes": ["image", "video"], "allowed_models": []}


def test_update_api_key_refuses_nothing_to_change_and_a_bad_cap_locally():
    handler, calls = recorder(lambda call: httpx.Response(200, json=KEY_ROW))
    client = make_client(handler)
    with pytest.raises(InvalidRequestError, match="at least one"):
        client.update_api_key("k1")
    with pytest.raises(InvalidRequestError, match="default_max_cost_cents"):
        client.update_api_key("k1", default_max_cost_cents=0)
    with pytest.raises(InvalidRequestError, match="default_max_cost_cents"):
        client.create_api_key("x", default_max_cost_cents=-1)
    assert calls == []


def test_list_and_revoke_api_keys():
    def answer(call):
        if call["method"] == "DELETE":
            return httpx.Response(200, json={"revoked": True})
        return httpx.Response(200, json=[KEY_ROW])

    handler, calls = recorder(answer)
    client = make_client(handler)
    keys = client.list_api_keys()
    assert [k.id for k in keys] == ["k1"]
    assert keys[0].api_key is None
    assert client.revoke_api_key("k1") is True
    assert (calls[1]["method"], calls[1]["path"]) == ("DELETE", "/v1/account/api-keys/k1")


def test_no_tier_words_or_dashes_in_the_public_docstrings():
    import re

    words = re.compile(r"\b(air|lite|premium|max_pro)\b", re.I)
    dashes = re.compile("[–—]")
    for obj in (
        corent, client_mod.Corent, client_mod._Images.generate, client_mod._Videos.generate,
        client_mod._Speech.generate, client_mod._Text.generate, client_mod._Text.chat,
        client_mod.Corent.create_api_key, client_mod.Corent.update_api_key, corent.ApiKey,
        corent.ModelFromPrompt, corent.ImageBatchItem, corent.VideoBatchItem,
    ):
        doc = obj.__doc__ or ""
        assert not words.search(doc), f"{obj}: {words.search(doc).group(0)}"
        assert not dashes.search(doc), f"{obj} has a dash"
