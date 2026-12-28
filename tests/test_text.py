"""Text-lane tests against a mock transport: no network, no spend."""

import json

import httpx
import pytest

from corent import Corent, CorentError, InsufficientBalanceError

CHAT_OK = {
    "id": "chatcmpl-j1",
    "object": "chat.completion",
    "model": "corent/text",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "four"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
    "corent": {"cost_cents": 1, "job_id": "j1"},
}


def make_client(handler) -> Corent:
    c = Corent("co_live_test", base_url="https://api.test")
    c._http = httpx.Client(
        base_url="https://api.test",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer co_live_test"},
    )
    return c


def test_text_generate_posts_openai_shape_and_returns_the_receipt():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=CHAT_OK)

    out = make_client(handler).text.generate("what is 2+2", system="one word", max_tokens=16)
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "one word"},
        {"role": "user", "content": "what is 2+2"},
    ]
    assert seen["body"]["max_tokens"] == 16
    assert (out.text, out.model, out.cost_cents) == ("four", "corent/text", 1)
    assert (out.prompt_tokens, out.completion_tokens, out.finish_reason) == (9, 1, "stop")


def test_corent_picks_by_default_and_a_pinned_model_passes_through():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=CHAT_OK)

    client = make_client(handler)
    client.text.generate("hi")
    client.text.generate("hi", quality="best", max_cost_cents=3)
    client.text.generate("hi", model="corent-claude-opus-5")  # published spelling
    client.text.generate("hi", model="claude-opus-5")  # older spelling, still accepted
    # Whatever the caller pins goes out verbatim: the SDK never rewrites a
    # model name, so the API stays the single authority on which spellings
    # resolve.
    # Every routed call sends "corent"; quality and max_cost_cents ride in their own fields.
    assert [b["model"] for b in bodies] == ["corent", "corent", "corent-claude-opus-5", "claude-opus-5"]
    assert "quality" not in bodies[0] and "max_cost_cents" not in bodies[0]
    assert (bodies[1]["quality"], bodies[1]["max_cost_cents"]) == ("best", 3)
    assert not any("tier" in b for b in bodies)


def test_quality_goes_out_as_its_own_field_and_a_tier_still_wins_the_name():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=CHAT_OK)

    client = make_client(handler)
    client.text.generate("hi", quality=" High ")
    client.text.generate("hi", quality="default")
    with pytest.warns(DeprecationWarning):
        client.text.generate("hi", quality="best", tier="lite")
    assert [b["model"] for b in bodies] == ["corent", "corent", "corent/text-lite"]
    assert [b["quality"] for b in bodies] == [" High ", "default", "best"]


def test_no_retired_routing_name_is_ever_sent_with_or_without_a_price_limit():
    """Every routed call sends "corent"; only an explicit tier= keeps its old name."""
    models = []

    def handler(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=CHAT_OK)

    client = make_client(handler)
    client.text.generate("hi", quality="best", max_cost_cents=2)
    client.text.generate("hi", max_cost_cents=2)
    client.text.chat([{"role": "user", "content": "hi"}], max_cost_cents=2)
    client.text.generate("hi", quality="best")
    client.text.generate("hi", model="corent-claude-opus-5", max_cost_cents=2)
    assert models == ["corent", "corent", "corent", "corent", "corent-claude-opus-5"]
    for name in models:
        for word in ("lite", "max_pro", "premium", "pro", "air", "/text"):
            assert word not in name, name


def test_text_calls_carry_an_idempotency_key_like_every_other_paid_call():
    """A key is generated per call, or the caller's own goes out."""
    keys = []

    def handler(request):
        keys.append(request.headers.get("Idempotency-Key"))
        return httpx.Response(200, json=CHAT_OK)

    client = make_client(handler)
    client.text.generate("hi")
    client.text.generate("hi")
    client.text.chat([{"role": "user", "content": "hi"}], idempotency_key="order-77")
    assert keys[0] and keys[1] and keys[0] != keys[1], "a fresh key per call"
    assert keys[2] == "order-77"


def test_a_legacy_tier_still_goes_out_the_old_way_with_a_warning():
    models = []

    def handler(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=CHAT_OK)

    client = make_client(handler)
    with pytest.warns(DeprecationWarning, match='quality="best"'):
        client.text.generate("hi", tier="max_pro")
    with pytest.warns(DeprecationWarning):
        client.text.chat([{"role": "user", "content": "hi"}], tier="lite")
    assert models == ["corent/text-max_pro", "corent/text-lite"]


def test_chat_passes_the_conversation_and_surfaces_tool_calls():
    seen = {}
    reply = {
        "id": "chatcmpl-j2",
        "model": "claude-opus-5",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function"}]},
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        "corent": {"cost_cents": 2},
    }

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=reply)

    messages = [{"role": "system", "content": "be terse"}, {"role": "user", "content": "weather?"}]
    out = make_client(handler).text.chat(messages, model="claude-opus-5", tools=[{"type": "function"}])
    assert seen["body"]["messages"] == messages
    assert seen["body"]["tools"] == [{"type": "function"}]
    assert out.tool_calls == [{"id": "t1", "type": "function"}]
    assert out.text == ""  # null content normalizes to empty, never "None"


def test_network_error_on_the_text_lane_is_never_retried():
    attempts = []

    def handler(request):
        attempts.append(1)
        raise httpx.ConnectError("boom")

    with pytest.raises(CorentError):
        make_client(handler).text.generate("hi")
    assert len(attempts) == 1  # retrying could bill the same tokens twice


def test_402_on_the_text_lane_maps_to_insufficient_balance():
    def handler(request):
        return httpx.Response(402, json={"detail": "Insufficient balance"})

    with pytest.raises(InsufficientBalanceError):
        make_client(handler).text.generate("hi")
