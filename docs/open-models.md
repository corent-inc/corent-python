# Open models, tools and workspace memory

These methods run open models and media tools by id. The list is public, no key needed: [api.corent.tech/v1/open/public-models](https://api.corent.tech/v1/open/public-models).

## Run one and wait

`open_run_and_wait` is in the source here and ships in the next release after 0.10.0. On 0.10.0, use the two calls in the next section.

```python
result = client.open_run_and_wait(
    "corent/open/qwen-qwen3-1.7b-64739e94", {"prompt": "Say hello in one sentence."},
    max_cost_cents=20, idempotency_key="hello-001",
)
print(result["state"], result.get("output"))
print(client.open_invocation_receipt(result["id"]))     # allowed, held, charged and returned, in cents
```

It waits up to 10 minutes (`timeout_s`). If it comes back with `done` false, call it again with the same `idempotency_key` to keep waiting. That never runs or charges the request twice. A failed run costs nothing.

## Start one and check on it

```python
job = client.open_invoke(
    "corent/open/qwen-qwen3-1.7b-64739e94", {"prompt": "Say hello in one sentence."},
    max_cost_cents=20, idempotency_key="hello-001",
)
job = client.open_invocation_status(job["id"])
client.open_invocation_stop(job["id"])                  # cancel
```

- The request waits in line for a free machine, then runs once. Nothing is charged while it waits.
- Reuse the same `idempotency_key` if a reply is lost. A different request with the same key is refused.
- `state` ends as `completed`, `failed`, `cancelled`, `blocked` or `expired`.
- Finished files are in `output.artifacts`. Their links expire, so read the status again for fresh ones.

`open_available_models()` lists what your key can run right now, with the highest charge for each.

## Tools take an upload id

Tools and image editing take the `id` of an upload, not a URL. Upload with the same key you run with:

```python
source = client.upload("speech.wav", content_type="audio/wav")
job = client.open_invoke(
    "corent/tool/auto-editor", {"operation": "remove-silence", "audio": source.id},
    max_cost_cents=20, idempotency_key="trim-001",
)
```

Speech to text also needs `"rights_confirmed": True` in the input. It confirms that you have the right to process the file, including any consent needed from the people in it.

## Direct runs

`open_run(model, prompt, ...)` and `open_generate(model, inputs, ...)` start at once or are refused. They do not wait in line. Follow them with `open_run_status(id)`, `open_run_reconcile(id)` and `open_run_stop(id)`.

## Workspace memory

Each key has its own private storage. Corent never adds it to your prompts for you.

```python
created = client.memory_put("project", {"style": "warm editorial"}, expected_version=0)     # 0 creates
updated = client.memory_put("project", {"style": "minimal"}, expected_version=created["version"])
print(client.memory_get("project"))
client.memory_delete("project", expected_version=updated["version"])
```

A version conflict means something else changed the item. Read it again before you write.
