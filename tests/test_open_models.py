"""One call that waits: mock transport, no network, no spend."""
import json

import httpx
import pytest

import corent.client as client_mod
from corent import Corent

ID = "00000000-0000-4000-8000-000000000001"


def make_client(handler) -> Corent:
    c = Corent("co_live_test", base_url="https://api.test")
    c._http = httpx.Client(base_url="https://api.test", transport=httpx.MockTransport(handler))
    return c


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda _: None)


def test_asks_once_then_reads_until_done():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path, request.url.params.get("wait")))
        if request.method == "POST":
            assert request.headers["Idempotency-Key"] == "job-1"
            assert json.loads(request.content)["max_cost_cents"] == 19
            return httpx.Response(202, json={"id": ID, "state": "waiting_capacity", "done": False})
        done = len(calls) > 2
        return httpx.Response(200 if done else 202, json={"id": ID, "state": "completed" if done else "running",
                                                         "done": done})

    result = make_client(handler).open_run_and_wait("m", {"prompt": "Hi"}, max_cost_cents=19,
                                                    idempotency_key="job-1")
    assert result["state"] == "completed"
    assert [c[0] for c in calls] == ["POST", "GET", "GET"] and calls[0][2] == "45"


def test_a_lost_reply_repeats_the_same_key_only():
    keys = []

    def handler(request):
        keys.append(request.headers["Idempotency-Key"])
        if len(keys) == 1:
            raise httpx.ReadTimeout("lost")
        return httpx.Response(200, json={"id": ID, "state": "completed", "done": True})

    result = make_client(handler).open_run_and_wait("m", {}, max_cost_cents=19, idempotency_key="job-2")
    assert result["done"] and keys == ["job-2", "job-2"]


def test_time_up_returns_the_unfinished_request():
    def handler(request):
        return httpx.Response(202, json={"id": ID, "state": "waiting_capacity", "done": False})

    result = make_client(handler).open_run_and_wait("m", {}, max_cost_cents=19, idempotency_key="k", timeout_s=0)
    assert result["done"] is False and result["id"] == ID


def test_receipts_are_reads():
    paths = []

    def handler(request):
        paths.append((request.method, request.url.path))
        return httpx.Response(200, json={})

    client = make_client(handler)
    client.open_invocation_receipt(ID)
    client.open_run_receipt(ID)
    assert paths == [("GET", f"/v1/open/invocations/{ID}/receipt"), ("GET", f"/v1/open/runs/{ID}/receipt")]
