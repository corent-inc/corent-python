# Changelog

## 0.11.0 (2026-12-30)

- `open_run_and_wait`: one call that waits for the finished result under your `max_cost_cents`. Calling again with the same `idempotency_key` never runs or charges twice.
- `open_invocation_receipt` and `open_run_receipt`: what was allowed, held, charged and returned.
- Images and image tools carry `unsupported_options`: what you sent that the model or tool could not use.
- A 429 for the key's own daily limit raises `RateLimitedError` at once with the API's sentence, instead of being waited out and sent again.
- A call is sent again after a network error, a 502 or a 503 only when sending it twice cannot act twice: a read, or a call carrying an `Idempotency-Key` the API replays.
- `base_url` must start with `https://`, because the key travels in every request. Plain `http://` is allowed only for localhost.

## 0.10.0 (2026-11-25)

- `open_invoke`, `open_invocation_status`, `open_invocation_reconcile` and `open_invocation_stop`: run an open model with one request that waits in line for you.

## 0.9.0 (2026-11-25)

- `open_activation_options`, `open_activate` and `open_activation_status`: ask for an open model to be set up and follow its progress. Setup is free.

## 0.8.0 (2026-11-25)

- Run open models with an explicit price limit and idempotency key.
- Private workspace memory for each key, with version checks.

## 0.7.0 (2026-10-22)

- `quality="best"` and `max_cost_cents` on every generate call, every batch item, and films (`max_cost_cents`). A bad limit is refused before anything is sent. Version 0.6.0 dropped both settings silently: upgrade before relying on either.
- `model` pins an exact model on images, video, speech, text and video batch items.
- Video batch items take their own `audio` and `seed`.
- Every result carries a receipt: `quality`, `quality_source`, `hint` and, when the prompt named a model, `model_from_prompt`.
- Key settings: `create_api_key`, `update_api_key`, `list_api_keys` and `revoke_api_key`.
- Every paid call carries an `Idempotency-Key`, text included.
- `tier=` is deprecated. It still works, with a `DeprecationWarning`.

## 0.6.0 (2026-09-12)

- Films: `client.films.plan`, `create`, `wait` and `cancel`.
- `customer_id` on every generate call, uploads, and the image tools (upscale, cut out, edit).
