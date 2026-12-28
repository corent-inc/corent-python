"""The key only travels over https, and an unkeyed call is sent once."""
import httpx
import pytest

from corent import Corent, CorentError


def client_for(handler, **kw):
    c = Corent("co_live_test", base_url="https://api.test", **kw)
    c._http = httpx.Client(base_url="https://api.test", transport=httpx.MockTransport(handler))
    return c


def test_plain_http_base_urls_are_refused_except_for_this_machine():
    with pytest.raises(CorentError):
        Corent("co_live_x", base_url="http://api.example.com")
    Corent("co_live_x", base_url="http://localhost:8000").close()
    Corent("co_live_x", base_url="https://api.example.com").close()


def test_a_502_on_an_unkeyed_post_is_not_sent_again(monkeypatch):
    monkeypatch.setattr("corent.client.time.sleep", lambda s: None)
    seen = []

    def handler(request):
        seen.append(request.method)
        return httpx.Response(502, json={"detail": "bad gateway"})

    c = client_for(handler)
    with pytest.raises(Exception):
        c._request("POST", "/v1/account/api-keys", json={"name": "x"})
    assert seen == ["POST"]


def test_a_502_on_a_read_or_a_keyed_call_is_still_retried(monkeypatch):
    monkeypatch.setattr("corent.client.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json={"ok": True}) if calls["n"] == 2 else httpx.Response(502, json={})

    assert client_for(handler)._request("GET", "/v1/account/balance") == {"ok": True}
    calls["n"] = 0
    assert client_for(handler)._request("POST", "/v1/images/generate", json={}, idempotent=True) == {"ok": True}
