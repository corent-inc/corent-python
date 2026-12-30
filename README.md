# Corent for Python

[Corent](https://corent.tech) is one API for every AI model: 1000+ models from 50+ labs for image, video, voice and text, on one key. This is the official Python SDK.

```bash
pip install corent
```

Python 3.9 or newer. The only dependency is `httpx`.

## Quick start

Create a key at [corent.tech/dashboard/api-keys](https://corent.tech/dashboard/api-keys) and keep it on your server:

```bash
export CORENT_API_KEY="co_live_..."
```

```python
import os
from corent import Corent

client = Corent(os.environ["CORENT_API_KEY"])

image = client.images.generate("a lighthouse at dusk", aspect_ratio="16:9", max_cost_cents=20)
print(image.url, image.cost_cents)
```

You describe what you want and Corent picks the model. `max_cost_cents` is the most that call may cost: if nothing can do the job for that, the call is refused and nothing is charged.

```python
# The picture above, moving.
video = client.videos.generate("slow push in, waves rolling", image_url=image.url,
                               duration_s=5, max_cost_cents=150)
print(video.url, video.duration_s, video.cost_cents)

speech = client.speech.generate("Welcome to Corent.", max_cost_cents=20)
print(speech.url, speech.cost_cents)

answer = client.text.generate("Name three uses for a paperclip.", max_cost_cents=10)
print(answer.text, answer.cost_cents)
```

More to copy and run: [corent-examples](https://github.com/corent-inc/corent-examples).

## Quality and price

Every generate call takes two optional settings:

- `max_cost_cents` is the most one request may cost. A request that cannot fit is refused with `InvalidRequestError` before anything runs, and the charge never goes above the limit.
- `quality="best"` uses the top model for the job. It costs more. Leave it out and Corent picks a model that does the job well at a lower price.

```python
image = client.images.generate("a product shot of a watch", quality="best", max_cost_cents=30)
print(image.quality, image.quality_source, image.hint)
```

Every result carries a receipt: `cost_cents` is the exact charge, `quality` is `"default"` or `"best"`, `quality_source` says where that came from, and `hint` is one plain sentence about it.

## Pick a model yourself

```python
image = client.images.generate("a lighthouse at dusk", model="corent-seedream-5.0", max_cost_cents=20)
print(image.model)

for m in client.models():
    print(m["model"], m["kind"], m["status"], m["price_cents"], m["price_unit"])
```

A pinned model is never swapped for another. If it cannot deliver, the call fails. `max_cost_cents` still applies; `quality` does not.

You can also name a model in an image, video or speech prompt, for example `"use seedance 2.5: a fox running in snow"`. If Corent could not use it, `model_from_prompt.reason` says why. Text chat never reads model names out of a prompt: pass `model=` there.

## Text

```python
answer = client.text.generate("Explain compound interest.",
                              system="Answer in two sentences.", max_cost_cents=10)
print(answer.text, answer.prompt_tokens, answer.completion_tokens, answer.cost_cents)

reply = client.text.chat(
    [{"role": "system", "content": "Be brief."},
     {"role": "user", "content": "What is a haiku?"}],
    model="corent-claude-opus-5", max_cost_cents=20,
)
```

For streaming, point any OpenAI-compatible client at `https://api.corent.tech/v1` with your Corent key.

## Your own files

```python
up = client.upload("product.png")     # or bytes: client.upload(data, filename="product.png")

client.images.generate("the same bottle, on a beach", reference_image_urls=[up.url], max_cost_cents=20)
client.videos.generate("the bottle slowly rotates", image_url=up.url, max_cost_cents=150)
```

Up to 25 MB. The type comes from the file name unless you pass `content_type`.

## Consistent characters and longer shots

Pass 1 to 4 `reference_image_urls` to keep the same face, character or product in a new picture. For video, make the character once, then point at it in the prompt as `@Image 1`:

```python
hero = client.images.generate("a young sailor in a yellow raincoat, plain background", max_cost_cents=20)

shot1 = client.videos.generate(
    "@Image 1 pushes a rowing boat off a misty shore",
    model="corent-seedance-2.5", reference_image_urls=[hero.url],
    aspect_ratio="16:9", duration_s=8, return_last_frame=True, max_cost_cents=300,
)
shot2 = client.videos.generate(
    "the boat drifts out and she looks back at the shore",
    image_url=shot1.last_frame_url, max_cost_cents=300,
)
```

`client.videos.edit(prompt, video_url)` changes something in a clip and `client.videos.extend(prompt, video_url)` continues it. You pay for the source clip as well as the new footage. Photos of real people are rejected as references; characters made on Corent are accepted. A first or last frame (`image_url`, `end_image_url`) cannot be combined with references.

## A film from one sentence

Corent writes the script, creates the characters, shoots each scene with dialogue and joins it into one video with sound. The plan and its price are free.

```python
plan = client.films.plan("a 30 second film about a lighthouse keeper who befriends a storm", duration_s=30)
print(plan.title, plan.estimated_cost_cents)

film = client.films.create(plan.plan_id, max_cost_cents=int(plan.estimated_cost_cents * 1.1) + 1)
film = client.films.wait(film.film_id)     # about 15 to 30 minutes
print(film.video_url, film.cost_cents)
```

Films cost dollars, not cents. Show the plan and its price to a person before calling `create`.

## Image tools

```python
bigger = client.images.upscale(up.url, max_cost_cents=20)
cutout = client.images.remove_background(up.url, max_cost_cents=20)       # PNG with transparency
mask = client.upload("mask.png")                                          # white = change, black = keep
edited = client.images.edit(up.url, mask.url, "a red can instead of the blue one", max_cost_cents=30)
```

An edit keeps every pixel outside the mask exactly as you sent it. If a tool could not use something you sent, such as the optional upscale `prompt`, the result lists it in `unsupported_options` (0.11.0 and later).

## Batches, webhooks and background jobs

```python
from corent import ImageBatchItem

batch = client.batches.images(                     # up to 50, each at its normal price
    [ImageBatchItem(prompt="a fox", max_cost_cents=10), ImageBatchItem(prompt="a heron", max_cost_cents=10)],
    idempotency_key="campaign-9",                  # sending it again replays the batch, it does not pay twice
)
print(client.batches.progress(batch.batch_id))

job = client.videos.generate("a paper boat at sea", max_cost_cents=150, wait=False)
job = client.jobs.wait(job.id)                     # from any process, at any time

client.videos.generate("a drone shot", max_cost_cents=150,
                       webhook_url="https://example.com/webhooks/corent",
                       webhook_secret="your_shared_secret")
```

Deliveries carry `X-Corent-Signature`. See the [webhook example](https://github.com/corent-inc/corent-examples/blob/main/python/webhook_server.py) for how to verify it.

## Spend and keys

```python
client.balance()                              # balance_cents, held_cents, available_cents
client.usage(customer_id="acct_8812")         # what one of your own customers has spent
client.images.generate("a fox", customer_id="acct_8812", max_cost_cents=20)
```

A key can carry its own defaults and its own price limit. Set them in the console, or from code with a [management key](https://corent.tech/dashboard/management-keys), which manages keys and cannot generate anything:

```python
admin = Corent(os.environ["CORENT_MANAGEMENT_KEY"])
key = admin.create_api_key("production", default_max_cost_cents=50)
print(key.api_key)                            # shown once: store it now
admin.update_api_key(key.id, default_quality="best")
admin.revoke_api_key(key.id)
```

## What the SDK handles for you

- **Finished work is never lost.** Images and videos run as jobs, so a dropped connection cannot lose a result you paid for.
- **Retries cannot double-charge.** Paid calls carry an `Idempotency-Key`. Pass your own `idempotency_key` to make that survive a restart. Text calls are not retried after a network error.
- **Waiting is handled.** Busy replies are retried after the time the API asks for. From 0.11.0, a key's own daily limit is raised at once, because waiting a few seconds would not help.

## Errors

| Error | When |
| --- | --- |
| `InvalidRequestError` | The request was refused, for example it could not fit under `max_cost_cents`. |
| `InsufficientBalanceError` | Add funds in the console. |
| `RateLimitedError` | Too many requests, or the key's daily limit. |
| `GenerationFailedError` | The job failed. |
| `FilmCancelledError` | `films.wait()` found the film cancelled. |
| `CorentError` | The base class of all of these. |

## Open models and tools

Running open models by id, private workspace memory and receipts are covered in [docs/open-models.md](https://github.com/corent-inc/corent-python/blob/main/docs/open-models.md).

## Links

[Docs](https://corent.tech/docs) · [Models](https://corent.tech/models) · [Pricing](https://corent.tech/pricing) · [JavaScript SDK](https://github.com/corent-inc/corent-js) · [MCP connector](https://github.com/corent-inc/corent-mcp) · [Changelog](https://github.com/corent-inc/corent-python/blob/main/CHANGELOG.md)

Questions: [support@corent.tech](mailto:support@corent.tech). Security: see [SECURITY.md](https://github.com/corent-inc/corent-python/blob/main/SECURITY.md). Licensed under [MIT](https://github.com/corent-inc/corent-python/blob/main/LICENSE).
