from __future__ import annotations

"""The Corent client. Hides everything the raw HTTP caller has to hand-roll:
auth headers, idempotency keys, 429/5xx retries with backoff, and job polling.

Design choices worth knowing:

- Image generation submits with async=true and polls the job. A finished
  render can then never be lost to a client-side timeout: the job id exists
  from the first response, and the SDK just resumes polling.
- Every generate call sends an auto-generated Idempotency-Key, so the SDK's
  own retries (and yours) can never double-charge.
- Failed generations surface as GenerationFailedError with the API's
  sanitized error code.
- Every generate call takes quality="best" (the top model
  for the job, costs more) and max_cost_cents (the most one call may cost).
  Leave both out and Corent picks the model. The old tier argument still
  works and still goes out, with a DeprecationWarning.
"""

import mimetypes
import os
import time
import uuid
import warnings

import httpx

from .errors import (
    CorentError,
    FilmCancelledError,
    GenerationFailedError,
    InsufficientBalanceError,
    InvalidRequestError,
    RateLimitedError,
)
from .types import (
    ApiKey,
    Balance,
    BatchProgress,
    Film,
    FilmCharacter,
    FilmList,
    FilmPlan,
    FilmScene,
    GeneratedImage,
    GeneratedSpeech,
    GeneratedText,
    GeneratedVideo,
    ImageBatchItem,
    Job,
    ModelFromPrompt,
    SubmittedBatch,
    Upload,
    VideoBatchItem,
)

DEFAULT_BASE_URL = "https://api.corent.tech"
MAX_RETRIES = 3
# One waiting request is held at most this long (under the client's 60 second timeout).
OPEN_WAIT_S = 45
OPEN_PAUSE_S = 2.0
OPEN_FINISHED = ("completed", "failed", "cancelled", "blocked", "expired")
MAX_BATCH_ITEMS = 50
MAX_IMAGES_PER_REQUEST = 10
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_CUSTOMER_ID_LEN = 128
# Video references: the prompt points at them as
# "@Image 1", "@Video 1", "@Audio 1" in the order given.
MAX_REFERENCE_IMAGES = 30
MAX_REFERENCE_VIDEOS = 10
MAX_REFERENCE_AUDIO = 10
VIDEO_TASKS = ("auto", "reference", "edit", "extend")
DEFAULT_EDIT_MODEL = "corent-seedance-2.5"
POLL_INTERVAL_S = 3.0
# Films: one sentence in, one finished video with sound out.
MAX_FILM_BRIEF_CHARS = 2000
MIN_FILM_DURATION_S = 10
MAX_FILM_DURATION_S = 120
FILM_ASPECTS = ("16:9", "9:16", "1:1")
FILM_RESOLUTIONS = ("720p", "1080p")
FILM_POLL_INTERVAL_S = 60
FILM_WAIT_TIMEOUT_S = 3600  # a film takes about 15 to 30 minutes
DEFAULT_WAIT_TIMEOUT_S = 900  # videos can take minutes; images far less
# The chat `model` value that lets Corent pick the text model. quality and
# max_cost_cents ride in their own fields. Only an explicit, deprecated tier=
# still goes out the old way, as "corent/text-<tier>".
ROUTED_TEXT_MODEL = "corent"
TIER_DEPRECATION = (
    'tier is deprecated: tiers are gone. Pass quality="best" for top quality, or leave it out '
    "and Corent picks the model. tier still works for now."
)
# "Not passed" for update_api_key, where None has a meaning of its own (clear
# the setting).
_UNSET = object()


def _warn_tier(stacklevel: int = 3) -> None:
    warnings.warn(TIER_DEPRECATION, DeprecationWarning, stacklevel=stacklevel)


def _check_max_cost(max_cost_cents, name: str = "max_cost_cents") -> None:
    if max_cost_cents is None:
        return
    if isinstance(max_cost_cents, bool) or not isinstance(max_cost_cents, int) or max_cost_cents < 1:
        raise InvalidRequestError(f"{name} must be a whole number of cents, 1 or more", 400)


def _routing(body: dict, quality: str | None, max_cost_cents: int | None, tier: str | None = None) -> dict:
    """Put the routing options on a request body. quality goes out as given
    (the API also accepts its synonyms and answers a 422 for anything else);
    max_cost_cents is checked locally so a bad limit never costs a round trip.
    A legacy tier still goes out, so old code keeps its old price contract."""
    _check_max_cost(max_cost_cents)
    if quality:
        body["quality"] = quality
    if max_cost_cents is not None:
        body["max_cost_cents"] = max_cost_cents
    if tier:
        body["tier"] = tier
    return body


def _receipt(*sources) -> dict:
    """The receipt fields a routed result carries (quality, quality_source,
    hint, model_from_prompt), taken from the first source that has each one:
    the response's meta, the top level, or the chat `corent` object."""
    found: dict = {}
    for key in ("quality", "quality_source", "hint", "model_from_prompt"):
        for source in sources:
            if isinstance(source, dict) and source.get(key) is not None:
                found[key] = source[key]
                break
    mfp = found.get("model_from_prompt")
    if isinstance(mfp, dict):
        found["model_from_prompt"] = ModelFromPrompt(
            name=mfp.get("name"), used=mfp.get("used"), reason=mfp.get("reason"),
        )
    elif mfp is not None:
        found.pop("model_from_prompt")
    return found


def _unsupported(meta: dict) -> list[str] | None:
    """meta.unsupported_options as a list, or None when nothing was dropped:
    an ignored setting must never look applied."""
    found = meta.get("unsupported_options")
    if isinstance(found, list) and found:
        return [str(x) for x in found]
    return None


def _customer(body: dict, customer_id: str | None) -> dict:
    """Tag a request body with the caller's own end-customer id, so usage
    can be split per customer later. Checked locally so a bad id never
    costs a round trip."""
    if customer_id is None:
        return body
    if not isinstance(customer_id, str) or not (1 <= len(customer_id) <= MAX_CUSTOMER_ID_LEN):
        raise InvalidRequestError(
            f"customer_id must be a string of 1 to {MAX_CUSTOMER_ID_LEN} characters", 400
        )
    body["customer_id"] = customer_id
    return body


def _check_video_rules(body: dict, where: str = "") -> None:
    """The rules POST /v1/videos/generate enforces, mirrored here so a bad
    combination is refused before it costs a round trip:

    - first/last frame (image_url / end_image_url) and reference_* cannot be
      mixed;
    - an edit task keeps the source clip's length, so duration_s must be
      omitted;
    - on first/last-frame, edit and extend tasks the clip keeps the source's
      shape, so aspect_ratio must be omitted or "adaptive".
    edit and extend also need at least one reference video (the source)."""
    def bad(message: str) -> None:
        raise InvalidRequestError(f"{where}{message}", 400)

    for key, cap in (
        ("reference_image_urls", MAX_REFERENCE_IMAGES),
        ("reference_video_urls", MAX_REFERENCE_VIDEOS),
        ("reference_audio_urls", MAX_REFERENCE_AUDIO),
    ):
        urls = body.get(key)
        if urls is not None and not (1 <= len(urls) <= cap):
            bad(f"{key} takes 1 to {cap} URLs, got {len(urls)}")
    task = body.get("task") or "auto"
    if task not in VIDEO_TASKS:
        bad(f"task must be one of {', '.join(VIDEO_TASKS)}; got {task!r}")
    frames = bool(body.get("image_url") or body.get("end_image_url"))
    refs = any(body.get(k) for k in ("reference_image_urls", "reference_video_urls", "reference_audio_urls"))
    if frames and refs:
        bad("image_url/end_image_url (first/last frame) cannot be combined with reference_*: "
            "pick one way to guide the clip")
    if task in ("edit", "extend") and not body.get("reference_video_urls"):
        bad(f"task {task} needs at least one reference_video_urls entry: the clip to {task}")
    if task == "edit" and body.get("duration_s") is not None:
        bad("omit duration_s on an edit task: the edited clip keeps the source clip's length")
    if (frames or task in ("edit", "extend")) and body.get("aspect_ratio") not in (None, "adaptive"):
        bad('aspect_ratio must be omitted or "adaptive" on first/last-frame, edit and extend tasks: '
            "the clip keeps the source's shape")


def _check_base_url(base_url: str) -> None:
    """The key travels in every request, so the address must be https (plain http only for this machine)."""
    parsed = httpx.URL(base_url)
    local = parsed.host in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        raise CorentError("base_url must start with https:// (http:// is allowed only for localhost)")


def _daily_limit_message(resp: httpx.Response) -> str | None:
    """The API's sentence when a 429 is the key's own daily limit, else None."""
    try:
        detail = resp.json().get("detail")
    except Exception:
        return None
    if isinstance(detail, dict) and detail.get("limit") == "daily_cost_cap":
        return str(detail.get("message") or "This API key has reached its daily limit.")
    return None


class Corent:
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
    ):
        _check_base_url(base_url)
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "corent-python/0.11.0",
            },
        )
        self.images = _Images(self)
        self.videos = _Videos(self)
        self.speech = _Speech(self)
        self.text = _Text(self)
        self.jobs = _Jobs(self)
        self.batches = _Batches(self)
        self.films = _Films(self)

    # -- account & discovery -------------------------------------------------

    def balance_cents(self) -> int:
        """The total balance. See balance() for what is actually spendable."""
        return self._request("GET", "/v1/account/balance")["balance_cents"]

    def balance(self) -> Balance:
        """The full picture: the total, what running generations have
        reserved, and what a new request can actually spend. available_cents
        is the number a 402 is decided against -- check that one before an
        expensive batch."""
        r = self._request("GET", "/v1/account/balance")
        return Balance(
            balance_cents=r["balance_cents"],
            held_cents=r.get("held_cents", 0),
            available_cents=r.get("available_cents", r["balance_cents"]),
        )

    def voices(self) -> list[dict]:
        """The voices speech.generate will accept as voice_id, with neutral
        descriptors (name, gender, age, accent, use case) and a preview clip."""
        return self._request("GET", "/v1/voices")["voices"]

    def usage(self, customer_id: str | None = None) -> dict:
        """What this account has spent, by lane and over time. customer_id
        narrows it to the jobs you tagged with that id."""
        params = _customer({}, customer_id)
        return self._request("GET", "/v1/account/usage", params=params or None)

    def upload(
        self,
        file: "str | os.PathLike | bytes",
        content_type: str | None = None,
        filename: str | None = None,
        customer_id: str | None = None,
    ) -> Upload:
        """Host a file on Corent and get back a URL every other call accepts
        as image_url, mask_url, source_image_url or a reference image.

        `file` is a path or raw bytes. Up to 25 MB. The content type is read
        from the filename's extension when you don't name one; with raw
        bytes and no filename it goes out as application/octet-stream, so
        pass filename= or content_type= for bytes you want typed."""
        if isinstance(file, (bytes, bytearray, memoryview)):
            data = bytes(file)
            name = filename or "upload"
        else:
            path = os.fspath(file)
            with open(path, "rb") as fh:
                data = fh.read()
            name = filename or os.path.basename(path)
        if len(data) > MAX_UPLOAD_BYTES:
            raise InvalidRequestError(
                f"upload is {len(data)} bytes; the limit is {MAX_UPLOAD_BYTES} (25 MB)", 400
            )
        ctype = content_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
        form = _customer({}, customer_id)
        r = self._request(
            "POST", "/v1/uploads", files={"file": (name, data, ctype)}, data=form or None,
        )
        return Upload(
            url=r["url"], id=r.get("id"), content_type=r.get("content_type", ctype),
            bytes=r.get("bytes", len(data)),
        )

    def status(self) -> dict:
        """Live status of Corent's four lanes (image, video, text, voice):
        operational, degraded or down. Public."""
        return self._request("GET", "/v1/status")

    def tiers(self) -> list[dict]:
        """Deprecated: tiers are gone. Kept so old code still runs; it reads
        the old catalog the API still serves. Pass quality="best" for top
        quality and max_cost_cents for a limit instead."""
        _warn_tier()
        return self._request("GET", "/v1/tiers")["tiers"]

    def models(self) -> list[dict]:
        """The direct-access menu: every model you can pin by name, with its
        kind, quality score, live status and price (price_cents, in the unit
        price_unit states). The exact charge comes back on each generation.
        Public endpoint.

        Names come back in Corent's published spelling, "corent-<model>" --
        e.g. "corent-seedream-5.0". Older spellings you may already have
        hard-coded still resolve; the SDK sends whatever you pass, untouched."""
        return self._request("GET", "/v1/models")["models"]

    def connect_compute(self, *, name: str, base_url: str, model_id: str,
                        api_key: str, display_name: str,
                        input_cents_per_mtok: float = 0,
                        output_cents_per_mtok: float = 0) -> dict:
        """Connect your own text endpoint. Requires a management key.

        The returned model works with text.generate/chat; connecting alone does
        not certify availability. api_key is the upstream server credential.
        Rates are the caller's own upstream costs, before Corent's fee.
        """
        return self._request("POST", "/v1/compute/endpoints", json=dict(
            name=name, base_url=base_url, model_id=model_id, api_key=api_key,
            display_name=display_name, input_cents_per_mtok=input_cents_per_mtok,
            output_cents_per_mtok=output_cents_per_mtok))

    def compute_endpoints(self) -> list[dict]:
        """List this account's connections without upstream credentials."""
        return self._request("GET", "/v1/compute/endpoints")["endpoints"]

    def pause_compute(self, endpoint_id: str) -> dict:
        """Stop new requests to an owned endpoint; does not delete it."""
        from urllib.parse import quote
        return self._request("POST", f"/v1/compute/endpoints/{quote(endpoint_id, safe='')}/pause")

    def workspace(self) -> dict:
        """Read this generation key's private workspace identity."""
        return self._request("GET", "/v1/workspace")

    def memory_list(self, *, namespace: str = "default", limit: int = 100, offset: int = 0) -> dict:
        return self._request("GET", "/v1/workspace/memory", params={
            "namespace": namespace, "limit": limit, "offset": offset})

    def memory_get(self, name: str, *, namespace: str = "default") -> dict:
        return self._request("GET", self._memory_path(namespace, name))

    def memory_put(self, name: str, value, *, expected_version: int, namespace: str = "default") -> dict:
        """Save JSON privately for this key; version 0 creates a new item.

        Read first before updating. A 409 means another request changed the item.
        After a lost response, read the item instead of blindly writing again.
        """
        return self._request("PUT", self._memory_path(namespace, name), json={
            "value": value, "expected_version": expected_version}, retry_transport=False)

    def memory_delete(self, name: str, *, expected_version: int, namespace: str = "default") -> dict:
        return self._request("DELETE", self._memory_path(namespace, name), params={
            "expected_version": expected_version}, retry_transport=False)

    @staticmethod
    def _memory_path(namespace: str, name: str) -> str:
        import re
        if any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", v)
               for v in (namespace, name)):
            raise ValueError("Memory namespace and name must be plain identifiers up to 64 characters")
        return f"/v1/workspace/memory/{namespace}/{name}"

    def open_models(self, *, query: str = "", category: str = "", offset: int = 0,
                    limit: int = 100) -> dict:
        """Browse setup candidates. Listed does not mean available for inference."""
        return self._request("GET", "/v1/open/models", params={
            "query": query, "category": category, "offset": offset, "limit": limit})

    def open_available_models(self) -> dict:
        """Qualified builds and their maximum charges for this authenticated key."""
        return self._request("GET", "/v1/open/availability")

    def open_activation_options(self, *, offset: int = 0, limit: int = 100) -> dict:
        """Reviewed setup eligibility; eligible does not mean already running."""
        return self._request("GET", "/v1/open/activation-options", params={"offset": offset, "limit": limit})

    def open_activate(self, model: str, *, idempotency_key: str) -> dict:
        """Request platform-funded setup. Poll until ready before inference."""
        return self._request("POST", "/v1/open/activations", json={"model": model},
                             idempotent=True, retry_transport=False, idempotency_key=idempotency_key)

    def open_activation_status(self, activation_id: str) -> dict:
        from uuid import UUID
        return self._request("GET", f"/v1/open/activations/{UUID(activation_id)}")

    def open_invoke(self, model: str, inputs: dict, *, max_cost_cents: int,
                    idempotency_key: str, expires_in_seconds: int = 3600) -> dict:
        """Prepare if needed, wait for capacity, then run one durable request.

        Poll the returned parent ID. Setup has no customer charge; inference
        uses max_cost_cents as its ceiling. Reuse the same key after uncertainty.
        """
        return self._request("POST", "/v1/open/invocations", json={
            "model": model, "input": inputs, "max_cost_cents": max_cost_cents,
            "expires_in_seconds": expires_in_seconds}, idempotent=True,
            retry_transport=False, idempotency_key=idempotency_key)

    def open_run_and_wait(self, model: str, inputs: dict, *, max_cost_cents: int,
                          idempotency_key: str, timeout_s: float = 600.0,
                          expires_in_seconds: int = 3600) -> dict:
        """One call: ask, wait in line, run and return the finished request.

        max_cost_cents is the most you will pay; a failed run costs nothing.
        The answer has done=True when it has ended (read "state": completed,
        failed, cancelled, blocked or expired). After timeout_s it comes back
        with done=False: call again with the SAME idempotency_key to keep
        waiting. That never runs or charges the request twice.
        """
        body = {"model": model, "input": inputs, "max_cost_cents": max_cost_cents,
                "expires_in_seconds": expires_in_seconds}
        deadline = time.monotonic() + timeout_s
        result = None
        while True:
            left = max(0.0, deadline - time.monotonic())
            wait = {"wait": max(1, min(OPEN_WAIT_S, int(left)))}
            asked = time.monotonic()
            try:
                if result is None:
                    # Safe to repeat after a lost reply: same key, same request.
                    result = self._request("POST", "/v1/open/invocations", json=body, params=wait,
                                           idempotent=True, retry_transport=True,
                                           idempotency_key=idempotency_key)
                else:
                    result = self._request("GET", f"/v1/open/invocations/{result['id']}", params=wait)
            except CorentError:
                if result is None or time.monotonic() >= deadline:
                    raise
            if result.get("done", result.get("state") in OPEN_FINISHED):
                return result
            if time.monotonic() >= deadline:
                return result
            if time.monotonic() - asked < OPEN_PAUSE_S:
                time.sleep(OPEN_PAUSE_S)

    def open_invocation_status(self, invocation_id: str) -> dict:
        """Read this key's invocation and fresh authorized output URLs."""
        from uuid import UUID
        return self._request("GET", f"/v1/open/invocations/{UUID(invocation_id)}")

    def open_invocation_receipt(self, invocation_id: str) -> dict:
        """Most allowed, held, charged and returned, in cents. Reads only."""
        from uuid import UUID
        return self._request("GET", f"/v1/open/invocations/{UUID(invocation_id)}/receipt")

    def open_run_receipt(self, run_id: str) -> dict:
        """The receipt of a direct run. Reads only."""
        from uuid import UUID
        return self._request("GET", f"/v1/open/runs/{UUID(run_id)}/receipt")

    def open_invocation_reconcile(self, invocation_id: str) -> dict:
        """Advance the same request; never create a second invocation."""
        from uuid import UUID
        return self._request("POST", f"/v1/open/invocations/{UUID(invocation_id)}/reconcile", retry_transport=False)

    def open_invocation_stop(self, invocation_id: str) -> dict:
        """Cancel this request; running credit waits for confirmed cleanup."""
        from uuid import UUID
        return self._request("POST", f"/v1/open/invocations/{UUID(invocation_id)}/stop", retry_transport=False)

    def open_run(self, model: str, prompt: str, *, max_cost_cents: int,
                 idempotency_key: str, max_new_tokens: int = 128) -> dict:
        """Run a qualified cloud model. Reuse the key after an uncertain reply."""
        return self._request("POST", "/v1/open/runs", json={
            "model": model, "input": {"prompt": prompt, "max_new_tokens": max_new_tokens},
            "max_cost_cents": max_cost_cents}, idempotent=True,
            retry_transport=False, idempotency_key=idempotency_key)

    def open_generate(self, model: str, inputs: dict, *, max_cost_cents: int,
                      idempotency_key: str) -> dict:
        """Run a qualified image, video, text or tool build with its typed input.

        Use open_available_models first. A catalogue listing alone is not
        execution approval. Reuse the request key after an uncertain reply.
        """
        return self._request("POST", "/v1/open/runs", json={
            "model": model, "input": inputs, "max_cost_cents": max_cost_cents},
            idempotent=True, retry_transport=False, idempotency_key=idempotency_key)

    def open_run_status(self, run_id: str) -> dict:
        from uuid import UUID
        return self._request("GET", f"/v1/open/runs/{UUID(run_id)}")

    def open_run_reconcile(self, run_id: str) -> dict:
        from uuid import UUID
        return self._request("POST", f"/v1/open/runs/{UUID(run_id)}/reconcile", retry_transport=False)

    def open_run_stop(self, run_id: str) -> dict:
        """Request cleanup. Credit stays held until cleanup is confirmed."""
        from uuid import UUID
        return self._request("POST", f"/v1/open/runs/{UUID(run_id)}/stop", retry_transport=False)

    # -- API keys --------------------------------------------------------------
    # These need a management key (or a signed-in session): a key made only to
    # manage the account. A generating key gets a 403 here.

    def list_api_keys(self) -> list[ApiKey]:
        """Every key on the account, newest first. The secret itself is never
        returned after creation; key_prefix identifies it."""
        rows = self._request("GET", "/v1/account/api-keys")
        return [_api_key(r) for r in rows or []]

    def create_api_key(
        self,
        name: str = "default",
        scopes: list[str] | None = None,
        allowed_models: list[str] | None = None,
        default_quality: str | None = None,
        default_max_cost_cents: int | None = None,
    ) -> ApiKey:
        """Make a new key. With nothing but a name it can do everything: every
        lane, Corent's choice of model or any model you name.

        scopes narrows it to some lanes ("image", "video", "llm", "voice").
        allowed_models=[] means Corent always chooses the model; a list of
        names means only those models, including open cloud models by their
        full ID ("corent/open/<id>"): that key can run, activate and list only
        them, and any other open model is refused with a 403. default_quality="best" makes every
        request on this key use the top model unless the request says
        otherwise; default_max_cost_cents caps every request on it.

        The full key is in .api_key on the result, once. Store it now."""
        _check_max_cost(default_max_cost_cents, "default_max_cost_cents")
        body: dict = {"name": name}
        if scopes is not None:
            body["scopes"] = scopes
        if allowed_models is not None:
            body["allowed_models"] = allowed_models
        if default_quality is not None:
            body["default_quality"] = default_quality
        if default_max_cost_cents is not None:
            body["default_max_cost_cents"] = default_max_cost_cents
        return _api_key(self._request("POST", "/v1/account/api-keys", json=body))

    def update_api_key(
        self,
        key_id: str,
        *,
        name=_UNSET,
        scopes=_UNSET,
        allowed_models=_UNSET,
        default_quality=_UNSET,
        default_max_cost_cents=_UNSET,
    ) -> ApiKey:
        """Change a key's settings. Only what you pass is changed.

        Passing None clears a setting: default_quality=None goes back to
        Corent's default, default_max_cost_cents=None removes the cap,
        scopes=None and allowed_models=None open the key to everything.
        allowed_models=[] makes Corent always choose the model.

        A change reaches requests within a minute."""
        body: dict = {}
        for field_name, value in (
            ("name", name), ("scopes", scopes), ("allowed_models", allowed_models),
            ("default_quality", default_quality), ("default_max_cost_cents", default_max_cost_cents),
        ):
            if value is not _UNSET:
                body[field_name] = value
        if not body:
            raise InvalidRequestError("pass at least one setting to change", 400)
        if body.get("default_max_cost_cents") is not None:
            _check_max_cost(body["default_max_cost_cents"], "default_max_cost_cents")
        r = self._request("PATCH", f"/v1/account/api-keys/{key_id}", json=body)
        return _api_key(r if isinstance(r, dict) else {}, key_id)

    def revoke_api_key(self, key_id: str) -> bool:
        """Turn a key off for good. Requests using it stop within a minute."""
        return bool(self._request("DELETE", f"/v1/account/api-keys/{key_id}").get("revoked"))

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- plumbing ------------------------------------------------------------

    def _request(self, method: str, path: str, json: dict | None = None,
                 idempotent: bool = False, retry_transport: bool = True,
                 idempotency_key: str | None = None, params: dict | None = None,
                 files: dict | None = None, data: dict | None = None) -> dict:
        headers = {}
        if idempotent:
            # A caller-supplied key survives a process restart, so a job queue
            # can dedupe across workers; the generated one only covers this
            # call's own retries.
            headers["Idempotency-Key"] = idempotency_key or str(uuid.uuid4())
        # A call may be sent again only when sending it twice cannot act twice: a read, or a
        # call carrying an Idempotency-Key the API replays. Anything else is sent exactly once.
        replay_safe = retry_transport and (method.upper() == "GET" or idempotent)
        last_exc: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = self._http.request(
                    method, path, json=json, headers=headers, params=params, files=files, data=data,
                )
            except httpx.TransportError as exc:
                # A transport error leaves it unknown whether the server ran the
                # request. Media calls carry an Idempotency-Key the API replays,
                # so a retry can't double-charge. /v1/chat/completions carries
                # one too, but the API does not replay an answer there, so the
                # error is surfaced instead of retried.
                if not replay_safe:
                    raise CorentError(f"request failed: {exc}")
                last_exc = exc
                time.sleep(min(2**attempt, 8))
                continue
            if resp.status_code < 400:
                return resp.json()
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
                daily = _daily_limit_message(resp)
                if daily is not None:
                    # The key's own daily limit lifts at midnight UTC, so waiting a few
                    # seconds cannot help: stop here with the API's own sentence.
                    raise RateLimitedError(daily, retry_after_s=retry_after)
                if attempt < MAX_RETRIES:
                    time.sleep(min(retry_after, 30))
                    continue
                raise RateLimitedError("rate limited", retry_after_s=retry_after)
            if resp.status_code in (502, 503) and replay_safe and attempt < MAX_RETRIES:
                time.sleep(min(2 ** (attempt + 1), 8))
                continue
            self._raise_for(resp)
        raise CorentError(f"request failed after {MAX_RETRIES} retries: {last_exc}")

    @staticmethod
    def _raise_for(resp: httpx.Response) -> None:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        message = detail if isinstance(detail, str) else str(detail)
        if resp.status_code == 402:
            raise InsufficientBalanceError(message, 402)
        if resp.status_code in (400, 422):
            raise InvalidRequestError(message, resp.status_code)
        raise CorentError(message, resp.status_code)

    def _wait(self, job_id: str, timeout_s: float) -> dict:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            job = self._request("GET", f"/v1/jobs/{job_id}")
            if job["status"] == "completed":
                return job
            if job["status"] in ("failed", "cancelled"):
                raise GenerationFailedError(job.get("error") or (
                    "cancelled" if job["status"] == "cancelled" else "generation_failed"))
            time.sleep(POLL_INTERVAL_S)
        raise CorentError(f"job {job_id} still processing after {timeout_s:.0f}s; "
                          f"poll client.jobs.get('{job_id}') to resume")


class _Images:
    def __init__(self, client: Corent):
        self._c = client

    def generate(
        self,
        prompt: str,
        tier: str | None = None,
        model: str | None = None,
        style: str | None = None,
        aspect_ratio: str = "1:1",
        reference_image_urls: list[str] | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        source_image_url: str | None = None,
        strength: float | None = None,
        output_format: str | None = None,
        transparent: bool = False,
        width: int | None = None,
        height: int | None = None,
        enhance_prompt: bool = True,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        idempotency_key: str | None = None,
        customer_id: str | None = None,
        wait: bool = True,
        timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        quality: str | None = None,
        max_cost_cents: int | None = None,
    ) -> "GeneratedImage | Job":
        """Render an image. Corent picks the model.

        quality="best" uses the top model for the job and costs more; leave
        it out for Corent's default. max_cost_cents is the most this request
        may cost: refused up front (InvalidRequestError, nothing spent) when
        no model fits under it, never exceeded. A model named in the prompt
        ("generate with seedream 5 a city at night") is used when it can do the
        job; the result's hint and model_from_prompt say what happened.

        tier is deprecated (DeprecationWarning). It still goes out, so old
        code keeps working; use quality="best" instead.

        customer_id (1 to 128 characters) tags the job with your own end
        customer, so client.usage(customer_id=...) can split spend per
        customer. Accepted on every generating call.

        model pins an exact model from client.models() (e.g.
        "corent-seedream-5.0") instead of letting Corent choose: never
        substituted, and .model echoes the name back.
        max_cost_cents still applies; quality does not. wait=False returns the
        Job immediately; poll with client.jobs.

        reference_image_urls: 1 to 4 public https image URLs that keep a
        character, face, or product CONSISTENT across generations: the prompt
        is applied as an edit of these references, and Corent sends it only
        to a model that can edit. Omit for plain text-to-image.

        webhook_url: have the server deliver the finished job to your own
        https endpoint instead of polling. Returns the Job immediately.
        webhook_secret signs each delivery (HMAC-SHA256).

        idempotency_key: your own key, so a retry from another process or
        after a restart replays the original job instead of generating
        again.

        seed makes a render repeatable: the same seed, prompt and model give
        the same image, so you can run it again and change one thing.
        negative_prompt says what must NOT appear. source_image_url plus
        strength starts from an existing picture. transparent (png only) is
        for logos and cutouts. enhance_prompt=False sends your prompt exactly
        as typed. Not every model takes every setting: `meta` reports
        anything the chosen model could not honour."""
        if reference_image_urls is not None and not (1 <= len(reference_image_urls) <= 4):
            raise InvalidRequestError("reference_image_urls must contain 1 to 4 image URLs", 400)
        if tier:
            _warn_tier()
        body: dict = _routing({"prompt": prompt, "aspect_ratio": aspect_ratio, "async": True},
                              quality, max_cost_cents, tier)
        if model:
            body["model"] = model
        if style:
            body["style"] = style
        if reference_image_urls:
            body["reference_image_urls"] = reference_image_urls
        if seed is not None:
            body["seed"] = seed
        if negative_prompt:
            body["negative_prompt"] = negative_prompt
        if source_image_url:
            body["source_image_url"] = source_image_url
        if strength is not None:
            body["strength"] = strength
        if output_format:
            body["output_format"] = output_format
        if transparent:
            body["transparent"] = True
        if width is not None or height is not None:
            body["width"], body["height"] = width, height
        if not enhance_prompt:
            body["enhance_prompt"] = False
        if webhook_url:
            body["webhook_url"] = webhook_url
            if webhook_secret:
                body["webhook_secret"] = webhook_secret
            # The server delivers the result itself, so there is nothing to
            # wait on and no reason to ask for the async-poll shape.
            body.pop("async", None)
        _customer(body, customer_id)
        submitted = self._c._request(
            "POST", "/v1/images/generate", json=body, idempotent=True, idempotency_key=idempotency_key
        )
        if submitted["status"] == "completed":  # idempotent replay of a finished job
            return _image_from_job(submitted)
        if webhook_url or not wait:
            return Job(id=submitted["id"], status=submitted["status"], raw=submitted)
        return _image_from_job(self._c._wait(submitted["id"], timeout_s))

    def generate_many(self, prompt: str, count: int, **kwargs) -> list[GeneratedImage]:
        """Render several versions of ONE prompt in a single call, 2 to 10.

        Each is a real render at the normal price, so asking for four costs
        four images. Partial success is a real outcome: if three of four land
        you get three and are billed for three.

        Different from client.batches.images(), which runs DIFFERENT prompts
        and hands back job ids to poll. This one runs the same prompt and
        waits. Takes the same keyword settings as generate()."""
        if not (2 <= count <= MAX_IMAGES_PER_REQUEST):
            raise InvalidRequestError(
                f"generate_many takes 2 to {MAX_IMAGES_PER_REQUEST}; use generate() for one", 400
            )
        kwargs.pop("wait", None)
        kwargs.pop("timeout_s", None)
        idempotency_key = kwargs.pop("idempotency_key", None)
        tier = kwargs.pop("tier", None)
        if tier:
            _warn_tier()
        body: dict = _routing(
            {"prompt": prompt, "n": count, "aspect_ratio": kwargs.pop("aspect_ratio", "1:1")},
            kwargs.pop("quality", None), kwargs.pop("max_cost_cents", None), tier,
        )
        for name in ("model", "style", "reference_image_urls", "seed", "negative_prompt",
                     "source_image_url", "strength", "output_format", "width", "height"):
            value = kwargs.pop(name, None)
            if value is not None:
                body[name] = value
        if kwargs.pop("transparent", False):
            body["transparent"] = True
        if kwargs.pop("enhance_prompt", True) is False:
            body["enhance_prompt"] = False
        _customer(body, kwargs.pop("customer_id", None))
        r = self._c._request(
            "POST", "/v1/images/generate", json=body, idempotent=True, idempotency_key=idempotency_key
        )
        meta = r.get("meta") or {}
        receipt = _receipt(meta, r)
        return [
            GeneratedImage(
                id=r.get("id"), url=image.get("url"), width=image.get("width"),
                height=image.get("height"), model=meta.get("model"),
                # The charge is per REQUEST here, not per image: it is the
                # total for every image that landed, carried on the first row.
                cost_cents=meta.get("cost_cents") if index == 0 else None,
                unsupported_options=_unsupported(meta),
                **receipt,
            )
            for index, image in enumerate(r.get("images") or [])
        ]

    # -- image tools: fixed price, synchronous ---------------------------------

    def upscale(
        self,
        image_url: str,
        prompt: str | None = None,
        idempotency_key: str | None = None,
        customer_id: str | None = None,
        max_cost_cents: int | None = None,
    ) -> GeneratedImage:
        """Make an existing image bigger and sharper. max_cost_cents caps the charge.
        prompt optionally guides the added detail; omit to enlarge faithfully.

        Returns the finished image. width/height come back None: these tools
        report a URL, not measured pixels; client.jobs.get(id) has them."""
        body = _customer({"image_url": image_url}, customer_id)
        if prompt:
            body["prompt"] = prompt
        _routing(body, None, max_cost_cents)
        return self._tool("/v1/images/upscale", body, idempotency_key)

    def remove_background(
        self,
        image_url: str,
        idempotency_key: str | None = None,
        customer_id: str | None = None,
        max_cost_cents: int | None = None,
    ) -> GeneratedImage:
        """Cut the subject out. Returns a PNG with a real transparent
        background, for logos, product shots and compositing."""
        body = _customer({"image_url": image_url}, customer_id)
        _routing(body, None, max_cost_cents)
        return self._tool("/v1/images/remove-background", body, idempotency_key)

    def edit(
        self,
        image_url: str,
        mask_url: str,
        prompt: str,
        tier: str | None = None,
        idempotency_key: str | None = None,
        customer_id: str | None = None,
        max_cost_cents: int | None = None,
    ) -> GeneratedImage:
        """Regenerate ONLY the masked region and leave every other pixel
        alone. mask_url is a black-and-white mask the same size as the image:
        WHITE is regenerated, BLACK is preserved pixel for pixel (the result
        is a lossless PNG, so those are identical values re-encoded).

        Different from reference_image_urls on generate(), which regenerates
        the subject from a likeness. This keeps the unmasked pixels exactly,
        which is what an advertisement needs when the product carries someone
        else's trademark. The result's cost_cents is the price.

        tier is deprecated (DeprecationWarning) and has no effect here; it is
        still sent when you name one, so old code keeps working."""
        body = _customer({"image_url": image_url, "mask_url": mask_url, "prompt": prompt}, customer_id)
        if tier:
            _warn_tier()
            body["tier"] = tier
        _routing(body, None, max_cost_cents)
        return self._tool("/v1/images/edit", body, idempotency_key)

    def _tool(self, path: str, body: dict, idempotency_key: str | None) -> GeneratedImage:
        r = self._c._request("POST", path, json=body, idempotent=True, idempotency_key=idempotency_key)
        if r.get("status") not in (None, "completed"):
            # An idempotent replay of a tool job that is still running.
            r = self._c._wait(r["id"], DEFAULT_WAIT_TIMEOUT_S)
        return _image_from_tool(r)


class _Videos:
    def __init__(self, client: Corent):
        self._c = client

    def generate(
        self,
        prompt: str,
        tier: str | None = None,
        model: str | None = None,
        style: str | None = None,
        aspect_ratio: str | None = None,
        duration_s: int | None = None,
        resolution: str | None = None,
        image_url: str | None = None,
        audio: bool | None = None,
        end_image_url: str | None = None,
        camera: str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
        fps: int | None = None,
        enhance_prompt: bool = True,
        reference_image_urls: list[str] | None = None,
        reference_video_urls: list[str] | None = None,
        reference_audio_urls: list[str] | None = None,
        task: str | None = None,
        return_last_frame: bool | None = None,
        output_format: str | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        idempotency_key: str | None = None,
        customer_id: str | None = None,
        wait: bool = True,
        timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        quality: str | None = None,
        max_cost_cents: int | None = None,
    ) -> "GeneratedVideo | Job":
        """Render a video (1-5 minutes typical). Corent picks the model.

        quality="best" uses the top model for the job and costs more; leave
        it out for Corent's default. max_cost_cents is the most this clip may
        cost (length and resolution included): refused up front when no model
        fits under it, never exceeded. A model named in the prompt ("use
        seedance 2.5: a fox running in snow") is used when it can do the job.
        tier is deprecated (DeprecationWarning) but still goes out.

        resolution: 720p | 1080p | 4k. If the chosen model tops out lower it
        steps down to the closest it offers, never refused. image_url animates
        an existing image (the FIRST frame) instead of starting from text; a
        previous clip's last_frame_url there continues the shot.

        References (model="corent-seedance-2.5" or "corent-seedance-2.6"):
        reference_image_urls (up to 30), reference_video_urls (up to 10) and
        reference_audio_urls (up to 10) are named in the prompt as "@Image 1",
        "@Video 1", "@Audio 1" in the order given, so "the character in
        @Image 1 walks through the market" keeps that character. task says
        what to do with them: "auto" (default), "reference", "edit" (change
        something in @Video 1; keeps its length, so omit duration_s) or
        "extend" (continue @Video 1). videos.edit() and videos.extend() set
        that up for you. Photos of REAL people are rejected as
        references; characters generated inside Corent are accepted.

        return_last_frame=True also stores a PNG of the final frame and
        returns it as last_frame_url, so the next clip can start exactly
        there (pass it as image_url). output_format: "mp4" (default) | "mov".

        Three rules the API enforces are checked here first (InvalidRequestError,
        nothing sent): first/last frame and reference_* cannot be mixed; an
        edit takes no duration_s; on first/last-frame, edit and extend the
        aspect_ratio must be omitted or "adaptive". client.models() reports
        supports_reference_images, supports_video_edit, supports_video_extend
        and supports_last_frame per video model; an incapable model answers 400.

        aspect_ratio is only sent when you name one. It used to default to
        "16:9", which made "I want landscape" and "I said nothing" the same
        request -- so animating an image could not be expressed at all: those
        models render the source still's own shape and now refuse a named shape
        outright rather than quietly returning a different one. Omit it with
        image_url; omit it for text-to-video to take the model's own default.

        model pins an exact model from client.models() (e.g.
        "corent-seedance-2.0"): never substituted, and duration/resolution
        snap to THAT model's own menu. max_cost_cents still applies; quality
        does not.

        webhook_url: have the server deliver the finished clip to your own
        https endpoint instead of polling -- the recommended shape for video,
        which takes 1 to 5 minutes. Returns the Job immediately.

        audio asks for native sound: True routes only to models that actually
        render it, so a silent model can never quietly serve the request;
        False prefers a silent one; omit to let routing choose.
        end_image_url is the frame the clip should END on -- paired with
        image_url that is the go-from-A-to-B effect. camera takes a move
        (static, pan_left, pan_right, zoom_in, zoom_out, orbit_left,
        orbit_right, tilt_up, tilt_down)."""
        body: dict = {"prompt": prompt}
        if aspect_ratio:
            body["aspect_ratio"] = aspect_ratio
        if tier:
            _warn_tier()
        _routing(body, quality, max_cost_cents, tier)
        if model:
            body["model"] = model
        if style:
            body["style"] = style
        if duration_s is not None:
            body["duration_s"] = duration_s
        if resolution:
            body["resolution"] = resolution
        if image_url:
            body["image_url"] = image_url
        if audio is not None:
            body["audio"] = audio
        if end_image_url:
            body["end_image_url"] = end_image_url
        if camera:
            body["camera"] = camera
        if negative_prompt:
            body["negative_prompt"] = negative_prompt
        if seed is not None:
            body["seed"] = seed
        if fps is not None:
            body["fps"] = fps
        if not enhance_prompt:
            body["enhance_prompt"] = False
        if reference_image_urls is not None:
            body["reference_image_urls"] = list(reference_image_urls)
        if reference_video_urls is not None:
            body["reference_video_urls"] = list(reference_video_urls)
        if reference_audio_urls is not None:
            body["reference_audio_urls"] = list(reference_audio_urls)
        if task:
            body["task"] = task
        if return_last_frame is not None:
            body["return_last_frame"] = return_last_frame
        if output_format:
            body["output_format"] = output_format
        _check_video_rules(body)
        if webhook_url:
            body["webhook_url"] = webhook_url
            if webhook_secret:
                body["webhook_secret"] = webhook_secret
        _customer(body, customer_id)
        submitted = self._c._request(
            "POST", "/v1/videos/generate", json=body, idempotent=True, idempotency_key=idempotency_key
        )
        if webhook_url or not wait:
            return _job(submitted)
        return _video_from_job(self._c._wait(submitted["id"], timeout_s))

    def edit(
        self,
        prompt: str,
        video_url: str,
        reference_image_urls: list[str] | None = None,
        reference_audio_urls: list[str] | None = None,
        model: str | None = None,
        **kwargs,
    ) -> "GeneratedVideo | Job":
        """Change something in an existing clip: add, remove, replace or
        change, named in the prompt as @Video 1 ("Replace the red car in
        @Video 1 with a blue bicycle"). The result keeps the source clip's
        length and shape, so duration_s and aspect_ratio are refused. You pay
        for the length of the source clip as well as the edited clip.

        Runs on corent-seedance-2.5 unless you pass model. Extra images/audio
        ride as @Image 1 / @Audio 1. Everything
        else (resolution, audio, seed, return_last_frame, output_format,
        webhook_url, wait, ...) is passed through to generate()."""
        return self.generate(
            prompt,
            model=model or DEFAULT_EDIT_MODEL,
            task="edit",
            reference_video_urls=[video_url],
            reference_image_urls=reference_image_urls,
            reference_audio_urls=reference_audio_urls,
            **kwargs,
        )

    def extend(
        self,
        prompt: str,
        video_url: str,
        duration_s: int | None = None,
        direction: str = "forward",
        reference_image_urls: list[str] | None = None,
        reference_audio_urls: list[str] | None = None,
        model: str | None = None,
        **kwargs,
    ) -> "GeneratedVideo | Job":
        """Continue an existing clip (@Video 1) with what happens next
        (direction="forward", the default) or before ("backward"). The
        direction line is folded into the prompt for you; duration_s is the
        seconds of NEW footage. You get the WHOLE extended video back, and you
        pay for the new seconds plus the source clip. With duration_s set and
        a clip you uploaded to Corent, only a few seconds of it are counted.
        Keeps the source shape, so aspect_ratio is refused. Pair with return_last_frame=True to chain further shots."""
        if direction not in ("forward", "backward"):
            raise InvalidRequestError('direction must be "forward" or "backward"', 400)
        return self.generate(
            f"Extend @Video 1 {direction}. {prompt}",
            model=model or DEFAULT_EDIT_MODEL,
            task="extend",
            reference_video_urls=[video_url],
            reference_image_urls=reference_image_urls,
            reference_audio_urls=reference_audio_urls,
            duration_s=duration_s,
            **kwargs,
        )


class _Speech:
    def __init__(self, client: Corent):
        self._c = client

    def generate(self, text: str, voice_id: str | None = None, model: str | None = None,
                 stability: float | None = None, similarity: float | None = None,
                 style: float | None = None, speed: float | None = None,
                 language: str | None = None, output_format: str | None = None,
                 idempotency_key: str | None = None,
                 customer_id: str | None = None,
                 quality: str | None = None,
                 max_cost_cents: int | None = None) -> GeneratedSpeech:
        """Text to speech; synchronous, returns the finished audio.
        Corent picks the model; quality="best" asks for the top one and
        max_cost_cents caps the charge. A model named at the start of the text
        ("using eleven v3, read this: hello") is used when it can be, and
        those words are not read aloud. model pins an exact speech model from
        client.models() (kind "speech"), e.g. "corent-eleven-multilingual-v2".

        The call carries an Idempotency-Key, so a retry is never charged a
        second time.

        stability, similarity, style and speed shape the delivery (low
        stability is more expressive and more variable, high is steadier).
        Use client.voices() to find a voice_id."""
        body: dict = _routing({"text": text}, quality, max_cost_cents)
        if voice_id:
            body["voice_id"] = voice_id
        if model:
            body["model"] = model
        for name, value in (
            ("stability", stability), ("similarity", similarity), ("style", style),
            ("speed", speed), ("language", language), ("output_format", output_format),
        ):
            if value is not None:
                body[name] = value
        _customer(body, customer_id)
        r = self._c._request(
            "POST", "/v1/audio/speech", json=body, idempotent=True, idempotency_key=idempotency_key
        )
        meta = r.get("meta") or {}
        return GeneratedSpeech(id=r["id"], url=r["audio_url"],
                               model=meta.get("model"), cost_cents=meta.get("cost_cents"),
                               **_receipt(meta, r))


class _Text:
    def __init__(self, client: Corent):
        self._c = client

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        tier: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[dict] | None = None,
        tool_choice: object | None = None,
        response_format: dict | None = None,
        customer_id: str | None = None,
        quality: str | None = None,
        max_cost_cents: int | None = None,
        idempotency_key: str | None = None,
    ) -> GeneratedText:
        """One prompt in, the finished text out. system frames the request.

        Corent picks the model. quality="best" asks for the top model and
        costs more; max_cost_cents is the most this answer may cost (priced
        on max_tokens), refused up front when no model fits. model pins an
        exact text model from client.models() (kind "text"), e.g.
        "corent-claude-opus-5". A model named inside a chat prompt is not
        picked up: pin it with model. tier is deprecated (DeprecationWarning)
        but still works.

        tools / tool_choice / response_format are forwarded exactly as chat()
        forwards them.

        idempotency_key: your own key for this call (one is generated when
        you pass none), sent as the Idempotency-Key header like every other
        paid call."""
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        if tier:
            _warn_tier()
        return self._chat(
            messages, tier=tier, model=model, max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens, temperature=temperature,
            tools=tools, tool_choice=tool_choice, response_format=response_format,
            customer_id=customer_id, quality=quality, max_cost_cents=max_cost_cents,
            idempotency_key=idempotency_key,
        )

    def chat(
        self,
        messages: list[dict],
        tier: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[dict] | None = None,
        tool_choice: object | None = None,
        response_format: dict | None = None,
        customer_id: str | None = None,
        quality: str | None = None,
        max_cost_cents: int | None = None,
        idempotency_key: str | None = None,
    ) -> GeneratedText:
        """A full OpenAI-shaped conversation, including tool results. Takes the
        same quality, max_cost_cents, model and idempotency_key as generate().
        Streaming is not wrapped here: point any OpenAI client at
        https://api.corent.tech/v1 with your Corent key for that."""
        if tier:
            _warn_tier()
        return self._chat(
            messages, tier=tier, model=model, max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens, temperature=temperature,
            tools=tools, tool_choice=tool_choice, response_format=response_format,
            customer_id=customer_id, quality=quality, max_cost_cents=max_cost_cents,
            idempotency_key=idempotency_key,
        )

    def _chat(self, messages, tier, model, max_tokens, max_completion_tokens, temperature,
              tools, tool_choice, response_format, customer_id, quality, max_cost_cents,
              idempotency_key=None) -> GeneratedText:
        # The API's `model` field carries both modes: a pinned catalog name
        # ("corent-claude-opus-5"), or "corent", where Corent picks (see
        # ROUTED_TEXT_MODEL); quality and max_cost_cents ride in their own
        # fields. A legacy tier still goes out the way it always did, as
        # "corent/text-<tier>", so old code keeps its old price contract. A
        # pinned name goes out exactly as you typed it; the SDK never rewrites
        # it.
        routed = f"corent/text-{tier}" if tier else ROUTED_TEXT_MODEL
        body: dict = _routing({"model": model or routed, "messages": messages}, quality, max_cost_cents)
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if max_completion_tokens is not None:
            body["max_completion_tokens"] = max_completion_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format:
            body["response_format"] = response_format
        _customer(body, customer_id)
        # Keyed like every other paid call. The API does not replay an answer
        # on /v1/chat/completions, so a transport error is surfaced rather than
        # retried (see _request).
        r = self._c._request(
            "POST", "/v1/chat/completions", json=body, idempotent=True, idempotency_key=idempotency_key,
            retry_transport=False,
        )
        choice = (r.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = r.get("usage") or {}
        extension = r.get("corent") or {}
        receipt = _receipt(extension, r)
        receipt.pop("model_from_prompt", None)  # chat never reads models out of a prompt
        return GeneratedText(
            id=r.get("id"), text=message.get("content") or "", model=r.get("model"),
            finish_reason=choice.get("finish_reason"), tool_calls=message.get("tool_calls"),
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
            cost_cents=extension.get("cost_cents"), **receipt,
        )


class _Batches:
    """Up to 50 renders in one call. Every item bills at the normal rate, so a
    30-item image batch costs 30 generations -- check client.balance() first.
    Asynchronous: submit returns immediately, then poll progress(), or give the
    server a webhook_url and let it deliver each item as it lands."""

    def __init__(self, client: Corent):
        self._c = client

    def images(
        self,
        items: list[ImageBatchItem | dict],
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        idempotency_key: str | None = None,
        customer_id: str | None = None,
    ) -> SubmittedBatch:
        """Submit 1 to 50 image requests. Corent picks the model for each
        item, and each item takes its own quality and max_cost_cents. To pin
        an exact model, use client.images.generate() one at a time.

        customer_id here is the default for every item; an item's own
        customer_id overrides it."""
        return self._submit(
            "/v1/images/generate/batch", [_image_item_body(i) for i in items],
            webhook_url, webhook_secret, idempotency_key, customer_id,
        )

    def videos(
        self,
        items: list[VideoBatchItem | dict],
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        idempotency_key: str | None = None,
        customer_id: str | None = None,
    ) -> SubmittedBatch:
        """Submit 1 to 50 video requests. Video is the expensive lane: a
        10-item batch can run to several dollars, so give each item a
        max_cost_cents."""
        return self._submit(
            "/v1/videos/generate/batch", [_video_item_body(i) for i in items],
            webhook_url, webhook_secret, idempotency_key, customer_id,
        )

    def progress(self, batch_id: str) -> BatchProgress:
        """How far along a submitted batch is, and each item's job id. Fetch a
        finished item's media with client.jobs.get()."""
        r = self._c._request("GET", f"/v1/batches/{batch_id}")
        return BatchProgress(
            batch_id=r["batch_id"], total=r["total"], completed=r["completed"],
            failed=r["failed"], pending=r["pending"], jobs=r.get("jobs") or [],
        )

    def _submit(self, path, items, webhook_url, webhook_secret, idempotency_key,
                customer_id=None) -> SubmittedBatch:
        if not (1 <= len(items) <= MAX_BATCH_ITEMS):
            raise InvalidRequestError(
                f"a batch takes 1 to {MAX_BATCH_ITEMS} items, got {len(items)}", 400
            )
        for i, item in enumerate(items):
            _customer({}, item.get("customer_id"))  # same local check as the batch level
            _check_max_cost(item.get("max_cost_cents"), f"items[{i}].max_cost_cents")
            if path.startswith("/v1/videos"):
                _check_video_rules(item, where=f"items[{i}]: ")
        body: dict = _customer({"items": items}, customer_id)
        if webhook_url:
            body["webhook_url"] = webhook_url
            if webhook_secret:
                body["webhook_secret"] = webhook_secret
        # Keyed: a batch is the most expensive call here, and a blind retry
        # without this would fan out a second 50 items.
        r = self._c._request(
            "POST", path, json=body, idempotent=True, idempotency_key=idempotency_key
        )
        return SubmittedBatch(batch_id=r["batch_id"], job_ids=r.get("job_ids") or [])


def _item_dict(item: dict) -> dict:
    body = {k: v for k, v in item.items() if v is not None}
    if body.get("tier"):
        _warn_tier(stacklevel=5)
    return body


def _image_item_body(item) -> dict:
    if isinstance(item, dict):
        return _item_dict(item)
    if getattr(item, "tier", None):
        _warn_tier(stacklevel=5)
    body = {"prompt": item.prompt}
    for key in ("quality", "max_cost_cents", "tier", "style", "aspect_ratio", "customer_id"):
        value = getattr(item, key, None)
        if value is not None:
            body[key] = value
    return body


def _video_item_body(item) -> dict:
    if isinstance(item, dict):
        return _item_dict(item)
    if getattr(item, "tier", None):
        _warn_tier(stacklevel=5)
    body = {"prompt": item.prompt}
    # An omitted aspect_ratio means "no shape asked", which is a different
    # request from naming one -- same contract as videos.generate().
    for key in (
        "quality", "max_cost_cents", "tier", "model", "style", "aspect_ratio", "duration_s", "resolution",
        "image_url", "end_image_url", "audio", "seed",
        "reference_image_urls", "reference_video_urls", "reference_audio_urls",
        "task", "return_last_frame", "output_format", "customer_id",
    ):
        value = getattr(item, key, None)
        if value is not None:
            body[key] = value
    return body


def _film_options(brief, duration_s, aspect_ratio, resolution, language) -> dict:
    """The brief and its options, checked locally so a bad request never
    costs a round trip."""
    if not isinstance(brief, str) or not brief.strip():
        raise InvalidRequestError("brief is required: describe the film in a sentence", 400)
    if len(brief) > MAX_FILM_BRIEF_CHARS:
        raise InvalidRequestError(
            f"brief is {len(brief)} characters; the limit is {MAX_FILM_BRIEF_CHARS}", 400
        )
    body: dict = {"brief": brief}
    if duration_s is not None:
        if (
            isinstance(duration_s, bool)
            or not isinstance(duration_s, int)
            or not (MIN_FILM_DURATION_S <= duration_s <= MAX_FILM_DURATION_S)
        ):
            raise InvalidRequestError(
                f"duration_s must be a whole number of seconds from {MIN_FILM_DURATION_S} "
                f"to {MAX_FILM_DURATION_S}; got {duration_s!r}", 400,
            )
        body["duration_s"] = duration_s
    if aspect_ratio is not None:
        if aspect_ratio not in FILM_ASPECTS:
            raise InvalidRequestError(f"aspect_ratio must be one of {', '.join(FILM_ASPECTS)}", 400)
        body["aspect_ratio"] = aspect_ratio
    if resolution is not None:
        if resolution not in FILM_RESOLUTIONS:
            raise InvalidRequestError(f"resolution must be one of {', '.join(FILM_RESOLUTIONS)}", 400)
        body["resolution"] = resolution
    if language:
        body["language"] = language
    return body


class _Films:
    """One sentence in, one finished film with sound out. Corent writes the
    script, creates the characters once, shoots every scene with those
    characters and their dialogue, checks quality, reshoots a bad scene once,
    and joins it all into one video.

    plan() is free and shows the price. create() spends, and the charge never
    goes above max_cost_cents. A 50 second 720p film with five characters
    costs roughly $10 to $20 and takes about 15 to 30 minutes."""

    def __init__(self, client: Corent):
        self._c = client

    def plan(
        self,
        brief: str,
        duration_s: int | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        language: str | None = None,
        customer_id: str | None = None,
    ) -> FilmPlan:
        """Write the film without making it: title, logline, characters, every
        scene with its dialogue, and the estimated price. Free. The plan is
        kept for 24 hours.

        brief: the film in a sentence, up to 2000 characters. duration_s: 10
        to 120 (default 30). aspect_ratio: "16:9" (default), "9:16" or "1:1".
        resolution: "720p" (default) or "1080p". language: what the
        characters speak, e.g. "en"."""
        body = _customer(_film_options(brief, duration_s, aspect_ratio, resolution, language), customer_id)
        return _film_plan(self._c._request("POST", "/v1/films/plan", json=body))

    def create(
        self,
        plan_id: str | None = None,
        *,
        max_cost_cents: int | None = None,
        brief: str | None = None,
        duration_s: int | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        language: str | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        customer_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> Film:
        """Start making a film. Returns at once with film_id and status
        "queued"; follow it with wait() or get(), or pass webhook_url.

        Pass the plan_id from plan() (the plan and price you showed), or a
        brief with the same options as plan() to plan and make in one go.
        max_cost_cents is required: if the estimate is above it the API
        refuses it with a 400 before anything runs, and the charge never
        goes above it. A low balance is a 402 (InsufficientBalanceError).

        Sends an Idempotency-Key, so a retry can never start a second film.
        Pass your own idempotency_key to make that survive a restart."""
        if (
            max_cost_cents is None
            or isinstance(max_cost_cents, bool)
            or not isinstance(max_cost_cents, int)
            or max_cost_cents < 1
        ):
            raise InvalidRequestError(
                "max_cost_cents is required: the most this film may cost, in whole cents", 400
            )
        if plan_id:
            if brief is not None or any(
                v is not None for v in (duration_s, aspect_ratio, resolution, language)
            ):
                raise InvalidRequestError(
                    "a plan already fixes the story, length, shape and resolution: pass plan_id "
                    "on its own, or call plan() again with the new options", 400,
                )
            body: dict = {"plan_id": plan_id}
        elif brief is not None:
            body = _film_options(brief, duration_s, aspect_ratio, resolution, language)
        else:
            raise InvalidRequestError("pass the plan_id from films.plan(), or a brief", 400)
        body["max_cost_cents"] = max_cost_cents
        if webhook_url:
            body["webhook_url"] = webhook_url
            if webhook_secret:
                body["webhook_secret"] = webhook_secret
        _customer(body, customer_id)
        r = self._c._request(
            "POST", "/v1/films", json=body, idempotent=True, idempotency_key=idempotency_key
        )
        return _film(r)

    def get(self, film_id: str) -> Film:
        """Where a film is: its stage, progress_percent, each scene, and when
        completed the finished video_url and cost_cents."""
        return _film(self._c._request("GET", f"/v1/films/{film_id}"), film_id)

    def wait(self, film_id: str, poll_interval: float = FILM_POLL_INTERVAL_S,
             timeout: float = FILM_WAIT_TIMEOUT_S) -> Film:
        """Check the film every poll_interval seconds until it is done and
        return the finished Film (video_url set).

        Raises GenerationFailedError if it failed and FilmCancelledError if it
        was cancelled; the Film is on the error as .film. Raises CorentError
        after timeout seconds with the film still going: call wait() again to
        keep waiting."""
        deadline = time.monotonic() + timeout
        while True:
            film = self.get(film_id)
            if film.status == "completed":
                return film
            if film.status in ("failed", "cancelled"):
                cls = FilmCancelledError if film.status == "cancelled" else GenerationFailedError
                err = cls(film.error_message or film.error or f"film_{film.status}")
                err.film = film
                raise err
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CorentError(
                    f"film {film_id} is still {film.status} after {timeout:.0f}s; "
                    f"call client.films.wait('{film_id}') to keep waiting"
                )
            time.sleep(min(poll_interval, remaining))

    def cancel(self, film_id: str) -> Film:
        """Stop a film that has not finished. A film that already finished
        stays completed. The footage and pictures already bought for it,
        including a shot still being made, are charged, never more than the
        estimate. cost_cents in the reply is None then: get() shows 0 until
        the charge lands, then the amount."""
        return _film(self._c._request("POST", f"/v1/films/{film_id}/cancel"), film_id)

    def list(self, customer_id: str | None = None, limit: int | None = None,
             cursor: str | None = None) -> FilmList:
        """This account's films, newest first, one page at a time.
        customer_id narrows it to the films you tagged with that id."""
        params = _customer({}, customer_id)
        if limit is not None:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        r = self._c._request("GET", "/v1/films", params=params or None)
        if isinstance(r, list):
            rows, next_cursor = r, None
        else:
            rows = r.get("films") or r.get("items") or r.get("data") or []
            next_cursor = r.get("next_cursor") or r.get("next")
        return FilmList(films=[_film(row) for row in rows], next_cursor=next_cursor)


def _film_character(raw: dict) -> FilmCharacter:
    return FilmCharacter(
        id=raw.get("id"), name=raw.get("name"), description=raw.get("description"),
        image_url=raw.get("image_url"),
    )


def _film_scene(raw: dict) -> FilmScene:
    return FilmScene(
        index=raw.get("index"), duration_s=raw.get("duration_s"), setting=raw.get("setting"),
        action=raw.get("action"), camera=raw.get("camera"),
        characters=list(raw.get("characters") or []), dialogue=list(raw.get("dialogue") or []),
        status=raw.get("status"), video_url=raw.get("video_url"),
        last_frame_url=raw.get("last_frame_url"), reshoots=raw.get("reshoots"),
    )


def _film_plan(raw: dict) -> FilmPlan:
    return FilmPlan(
        plan_id=raw["plan_id"], title=raw.get("title"), logline=raw.get("logline"),
        style=raw.get("style"),
        characters=[_film_character(c) for c in raw.get("characters") or []],
        scenes=[_film_scene(s) for s in raw.get("scenes") or []],
        total_duration_s=raw.get("total_duration_s"),
        estimated_cost_cents=raw.get("estimated_cost_cents"),
        estimated_cost_range=raw.get("estimated_cost_range"),
        expires_at=raw.get("expires_at"), raw=raw,
    )


def _film(raw: dict, film_id: str | None = None) -> Film:
    return Film(
        film_id=raw.get("film_id") or film_id, status=raw.get("status"),
        progress_percent=raw.get("progress_percent"), stage_detail=raw.get("stage_detail"),
        title=raw.get("title"),
        characters=[_film_character(c) for c in raw.get("characters") or []],
        scenes=[_film_scene(s) for s in raw.get("scenes") or []],
        video_url=raw.get("video_url"), duration_s=raw.get("duration_s"),
        estimated_cost_cents=raw.get("estimated_cost_cents"), cost_cents=raw.get("cost_cents"),
        billed=raw.get("billed"), quality_notes=list(raw.get("quality_notes") or []),
        error=raw.get("error"), error_message=raw.get("error_message"),
        created_at=raw.get("created_at"), completed_at=raw.get("completed_at"),
        customer_id=raw.get("customer_id"), raw=raw,
    )


class _Jobs:
    def __init__(self, client: Corent):
        self._c = client

    def get(self, job_id: str) -> Job:
        return _job(self._c._request("GET", f"/v1/jobs/{job_id}"))

    def cancel(self, job_id: str) -> dict:
        """Stop a job that has not finished.

        Free when it has not started yet. A video already started is
        charged, never more than its hold; `cost_cents` in the reply is None
        when the amount is not known yet (read the job for it later). A job
        that completed just before the cancel landed stays completed and stays billed for what was really delivered; the
        `cancelled` flag in the reply says which happened."""
        return self._c._request("POST", f"/v1/jobs/{job_id}/cancel")

    def wait(self, job_id: str, timeout_s: float = DEFAULT_WAIT_TIMEOUT_S) -> Job:
        return _job(self._c._wait(job_id, timeout_s))


def _job(raw: dict) -> Job:
    video = (raw.get("videos") or [{}])[0]
    duration = raw.get("duration_s")
    if duration is None:
        duration = video.get("duration_s")
    return Job(
        id=raw["id"], status=raw["status"], raw=raw,
        last_frame_url=raw.get("last_frame_url"), task=raw.get("task"), duration_s=duration,
    )


def _image_from_job(job: dict) -> GeneratedImage:
    image = (job.get("images") or [{}])[0]
    meta = job.get("meta") or {}
    return GeneratedImage(
        id=job["id"], url=image.get("url"), width=image.get("width"),
        height=image.get("height"), model=meta.get("model"), cost_cents=meta.get("cost_cents"),
        unsupported_options=_unsupported(meta), **_receipt(meta, job),
    )


def _image_from_tool(job: dict) -> GeneratedImage:
    """Image-tool responses carry width/height 0, meaning "not measured";
    report that as None rather than a fake size."""
    image = (job.get("images") or [{}])[0]
    meta = job.get("meta") or {}
    return GeneratedImage(
        id=job["id"], url=image.get("url"), width=image.get("width") or None,
        height=image.get("height") or None, model=meta.get("model"), cost_cents=meta.get("cost_cents"),
        unsupported_options=_unsupported(meta),
    )


def _video_from_job(job: dict) -> GeneratedVideo:
    video = (job.get("videos") or [{}])[0]
    meta = job.get("meta") or {}
    # The job's own duration_s is the ACTUAL length; older
    # responses only carried it on the video entry.
    duration = job.get("duration_s")
    if duration is None:
        duration = video.get("duration_s")
    return GeneratedVideo(
        id=job["id"], url=video.get("url"), width=video.get("width"),
        height=video.get("height"), resolution=video.get("resolution"),
        duration_s=duration, model=meta.get("model"),
        cost_cents=meta.get("cost_cents"),
        last_frame_url=job.get("last_frame_url"), task=job.get("task"),
        **_receipt(meta, job),
    )


def _api_key(raw: dict, key_id: str | None = None) -> ApiKey:
    return ApiKey(
        id=raw.get("id") or key_id, name=raw.get("name"), key_prefix=raw.get("key_prefix"),
        scopes=raw.get("scopes"), allowed_models=raw.get("allowed_models"),
        default_quality=raw.get("default_quality"),
        default_max_cost_cents=raw.get("default_max_cost_cents"),
        kind=raw.get("kind"), created_at=raw.get("created_at"),
        last_used_at=raw.get("last_used_at"), revoked_at=raw.get("revoked_at"),
        api_key=raw.get("api_key"), raw=raw,
    )
