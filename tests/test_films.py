"""Films. One sentence in, one finished video with sound
out: films.plan() (free), films.create() (capped by max_cost_cents),
films.get(), films.wait(), films.cancel(), films.list().

All against a mock transport: no network, no spend.
"""

import json

import httpx
import pytest

import corent
from corent import (
    Corent,
    CorentError,
    Film,
    FilmCancelledError,
    FilmCharacter,
    FilmPlan,
    FilmScene,
    GenerationFailedError,
    InsufficientBalanceError,
    InvalidRequestError,
)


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
                "params": dict(request.url.params),
                "body": json.loads(request.content) if request.content else None,
                "key": request.headers.get("Idempotency-Key"),
            }
        )
        return response_for(calls[-1], len(calls))

    return handler, calls


BRIEF = "a 50 second parody where 5 founders start a startup, know nothing, and the AI part is easy because they used Corent"

PLAN = {
    "plan_id": "plan_1",
    "title": "Five Founders",
    "logline": "Five founders, zero clues, one key.",
    "style": "bright mockumentary",
    "characters": [
        {"id": "c1", "name": "Kai", "description": "overconfident CEO"},
        {"id": "c2", "name": "Aiko", "description": "reads the docs"},
    ],
    "scenes": [
        {
            "index": 0, "duration_s": 8, "setting": "dorm room", "action": "Kai announces the startup",
            "camera": "handheld", "characters": ["c1", "c2"],
            "dialogue": [{"character_id": "c1", "line": "We are building AI."}],
        }
    ],
    "total_duration_s": 50,
    "estimated_cost_cents": 1400,
    "estimated_cost_range": {"min": 1000, "max": 2000},
    "expires_at": "2026-09-13T12:00:00Z",
}

QUEUED = {"film_id": "film_1", "status": "queued", "estimated_cost_cents": 1400}

DONE = {
    "film_id": "film_1",
    "status": "completed",
    "progress_percent": 100,
    "stage_detail": "Done",
    "title": "Five Founders",
    "characters": [{"id": "c1", "name": "Kai", "image_url": "https://cdn/kai.png"}],
    "scenes": [{"index": 0, "status": "completed", "video_url": "https://cdn/s0.mp4", "last_frame_url": None, "reshoots": 1}],
    "video_url": "https://cdn/film_1.mp4",
    "duration_s": 50,
    "cost_cents": 1312,
    "billed": True,
    "quality_notes": ["Scene 3 was reshot once."],
    "error": None,
    "error_message": None,
    "created_at": "2026-09-12T12:00:00Z",
    "completed_at": "2026-09-12T12:22:00Z",
    "customer_id": "acct_1",
}


def test_version_is_0_7_0():
    assert corent.__version__ == "0.11.0"


def test_plan_sends_the_brief_and_options_and_returns_typed_script_and_price():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=PLAN))
    client = make_client(handler)
    plan = client.films.plan(BRIEF, duration_s=50, aspect_ratio="9:16", resolution="720p",
                             language="en", customer_id="acct_1")
    assert calls[0]["path"] == "/v1/films/plan"
    assert calls[0]["method"] == "POST"
    assert calls[0]["body"] == {
        "brief": BRIEF, "duration_s": 50, "aspect_ratio": "9:16", "resolution": "720p",
        "language": "en", "customer_id": "acct_1",
    }
    assert isinstance(plan, FilmPlan)
    assert plan.plan_id == "plan_1"
    assert plan.estimated_cost_cents == 1400
    assert plan.estimated_cost_range == {"min": 1000, "max": 2000}
    assert plan.total_duration_s == 50
    assert isinstance(plan.characters[0], FilmCharacter) and plan.characters[0].name == "Kai"
    assert isinstance(plan.scenes[0], FilmScene)
    assert plan.scenes[0].characters == ["c1", "c2"]
    assert plan.scenes[0].dialogue[0]["line"] == "We are building AI."


def test_plan_sends_only_the_brief_when_no_options_are_named():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=PLAN))
    make_client(handler).films.plan(BRIEF)
    assert calls[0]["body"] == {"brief": BRIEF}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"brief": ""},
        {"brief": "   "},
        {"brief": None},
        {"brief": "x" * 2001},
        {"brief": BRIEF, "duration_s": 9},
        {"brief": BRIEF, "duration_s": 121},
        {"brief": BRIEF, "duration_s": 30.5},
        {"brief": BRIEF, "duration_s": True},
        {"brief": BRIEF, "aspect_ratio": "4:3"},
        {"brief": BRIEF, "resolution": "4k"},
    ],
)
def test_plan_refuses_bad_input_before_sending(kwargs):
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=PLAN))
    with pytest.raises(InvalidRequestError):
        make_client(handler).films.plan(**kwargs)
    assert calls == []


def test_create_from_a_plan_sends_the_ceiling_with_an_idempotency_key():
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json=QUEUED))
    client = make_client(handler)
    film = client.films.create(
        "plan_1", max_cost_cents=1600, webhook_url="https://hooks/film", webhook_secret="s3cret",
        customer_id="acct_1", idempotency_key="film-order-9",
    )
    assert calls[0]["path"] == "/v1/films"
    assert calls[0]["method"] == "POST"
    assert calls[0]["key"] == "film-order-9"
    assert calls[0]["body"] == {
        "plan_id": "plan_1", "max_cost_cents": 1600, "webhook_url": "https://hooks/film",
        "webhook_secret": "s3cret", "customer_id": "acct_1",
    }
    assert isinstance(film, Film)
    assert film.film_id == "film_1"
    assert film.status == "queued"
    assert film.estimated_cost_cents == 1400


def test_create_auto_generates_an_idempotency_key():
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json=QUEUED))
    make_client(handler).films.create("plan_1", max_cost_cents=1600)
    assert calls[0]["key"], "a paid call must carry an Idempotency-Key"


def test_create_from_a_brief_carries_the_options():
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json=QUEUED))
    make_client(handler).films.create(brief=BRIEF, duration_s=30, aspect_ratio="16:9", max_cost_cents=900)
    assert calls[0]["body"] == {"brief": BRIEF, "duration_s": 30, "aspect_ratio": "16:9", "max_cost_cents": 900}


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (("plan_1",), {}),
        (("plan_1",), {"max_cost_cents": 0}),
        (("plan_1",), {"max_cost_cents": True}),
        (("plan_1",), {"max_cost_cents": 12.5}),
        ((), {"max_cost_cents": 1000}),
        (("plan_1",), {"max_cost_cents": 1000, "duration_s": 60}),
        (("plan_1",), {"max_cost_cents": 1000, "brief": BRIEF}),
        ((), {"brief": BRIEF, "duration_s": 200, "max_cost_cents": 1000}),
    ],
)
def test_create_refuses_bad_input_before_spending(args, kwargs):
    handler, calls = _recorder(lambda call, n: httpx.Response(202, json=QUEUED))
    with pytest.raises(InvalidRequestError):
        make_client(handler).films.create(*args, **kwargs)
    assert calls == []


def test_create_surfaces_an_estimate_above_the_ceiling_and_a_low_balance():
    over, _ = _recorder(lambda call, n: httpx.Response(400, json={"detail": "Estimate 1400 is above max_cost_cents 500"}))
    with pytest.raises(InvalidRequestError, match="max_cost_cents"):
        make_client(over).films.create("plan_1", max_cost_cents=500)
    broke, _ = _recorder(lambda call, n: httpx.Response(402, json={"detail": "Insufficient balance"}))
    with pytest.raises(InsufficientBalanceError):
        make_client(broke).films.create("plan_1", max_cost_cents=1600)


DAILY_LIMIT = {
    "detail": {
        "error": "rate_limited",
        "limit": "daily_cost_cap",
        "message": (
            "This API key's daily limit is 500 cents. It has used 480 cents today (holds included) and this "
            "request could cost up to 40 cents, so it was not started. The limit resets at midnight UTC, or "
            "raise it on the keys page."
        ),
    }
}


def test_create_stops_at_once_on_the_keys_daily_limit_with_its_sentence(monkeypatch):
    """The daily limit lifts at midnight UTC, so waiting and asking again is no help."""
    import corent.client as client_mod

    slept = []
    monkeypatch.setattr(client_mod.time, "sleep", slept.append)
    handler, calls = _recorder(
        lambda call, n: httpx.Response(429, headers={"Retry-After": "3600"}, json=DAILY_LIMIT)
        if n == 1 else httpx.Response(202, json={"film_id": "film_1", "status": "failed", "estimated_cost_cents": 40})
    )
    with pytest.raises(corent.RateLimitedError) as caught:
        make_client(handler).films.create("plan_1", max_cost_cents=1600)
    assert len(calls) == 1 and slept == []
    assert "daily limit is 500 cents" in str(caught.value)
    assert caught.value.status_code == 429 and caught.value.retry_after_s == 3600


def test_another_429_is_still_waited_out_and_sent_again_with_the_same_key(monkeypatch):
    import corent.client as client_mod

    slept = []
    monkeypatch.setattr(client_mod.time, "sleep", slept.append)
    busy = {"detail": {"error": "rate_limited", "limit": "requests_per_minute", "message": "Slow down."}}
    handler, calls = _recorder(
        lambda call, n: httpx.Response(429, headers={"Retry-After": "2"}, json=busy)
        if n == 1 else httpx.Response(202, json=QUEUED)
    )
    film = make_client(handler).films.create("plan_1", max_cost_cents=1600)
    assert film.status == "queued" and slept == [2.0]
    assert len(calls) == 2 and calls[0]["key"] == calls[1]["key"]


def test_get_parses_a_finished_film():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=DONE))
    film = make_client(handler).films.get("film_1")
    assert calls[0]["path"] == "/v1/films/film_1"
    assert calls[0]["method"] == "GET"
    assert film.video_url == "https://cdn/film_1.mp4"
    assert film.cost_cents == 1312
    assert film.billed is True
    assert film.quality_notes == ["Scene 3 was reshot once."]
    assert film.scenes[0].reshoots == 1
    assert film.characters[0].image_url == "https://cdn/kai.png"
    assert film.customer_id == "acct_1"


def test_wait_polls_through_the_stages_and_returns_the_finished_film():
    stages = [
        {"film_id": "film_1", "status": "writing", "progress_percent": 5},
        {"film_id": "film_1", "status": "shooting", "progress_percent": 40},
        DONE,
    ]
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=stages[n - 1]))
    film = make_client(handler).films.wait("film_1", poll_interval=0)
    assert len(calls) == 3
    assert all(c["path"] == "/v1/films/film_1" for c in calls)
    assert film.status == "completed"
    assert film.video_url == "https://cdn/film_1.mp4"


def test_wait_raises_on_a_failed_film_with_the_film_attached():
    failed = {"film_id": "film_1", "status": "failed", "billed": False, "error": "shoot_failed",
              "error_message": "Scene 4 could not be shot."}
    handler, _ = _recorder(lambda call, n: httpx.Response(200, json=failed))
    with pytest.raises(GenerationFailedError, match="Scene 4") as exc:
        make_client(handler).films.wait("film_1", poll_interval=0)
    assert not isinstance(exc.value, FilmCancelledError)
    assert exc.value.film.billed is False


def test_wait_raises_film_cancelled_error_on_a_cancelled_film():
    handler, _ = _recorder(lambda call, n: httpx.Response(200, json={"film_id": "film_1", "status": "cancelled", "billed": False}))
    with pytest.raises(FilmCancelledError) as exc:
        make_client(handler).films.wait("film_1", poll_interval=0)
    assert isinstance(exc.value, GenerationFailedError)
    assert exc.value.film.status == "cancelled"


def test_wait_gives_up_after_the_timeout_without_losing_the_film():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json={"film_id": "film_1", "status": "editing"}))
    with pytest.raises(CorentError, match="still editing"):
        make_client(handler).films.wait("film_1", poll_interval=0, timeout=0)
    assert len(calls) == 1


def test_cancel_posts_to_the_cancel_endpoint():
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json={"status": "cancelled", "billed": False, "cost_cents": 0}))
    film = make_client(handler).films.cancel("film_1")
    assert calls[0]["path"] == "/v1/films/film_1/cancel"
    assert calls[0]["method"] == "POST"
    assert film.film_id == "film_1", "the id is kept even when the reply omits it"
    assert film.status == "cancelled"
    assert film.billed is False


def test_list_filters_by_customer_and_pages():
    page = {"films": [DONE, {"film_id": "film_2", "status": "shooting"}], "next_cursor": "cur_2"}
    handler, calls = _recorder(lambda call, n: httpx.Response(200, json=page))
    films = make_client(handler).films.list(customer_id="acct_1", limit=2)
    assert calls[0]["path"] == "/v1/films"
    assert calls[0]["method"] == "GET"
    assert calls[0]["params"] == {"customer_id": "acct_1", "limit": "2"}
    assert len(films) == 2
    assert [f.film_id for f in films] == ["film_1", "film_2"]
    assert films.next_cursor == "cur_2"
    with pytest.raises(InvalidRequestError):
        make_client(handler).films.list(customer_id="")
