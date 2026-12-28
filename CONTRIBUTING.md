# Contributing

Bug reports, fixes and small improvements to the Corent Python SDK are welcome.

- **Something is broken:** open an issue with the version, what you ran, and what happened. Remove your API key first.
- **A bigger change:** open an issue before you write it, so we can agree on the shape.
- **Your account, a charge or a job:** email [support@corent.tech](mailto:support@corent.tech) instead. Issues are public.
- **A security problem:** follow [SECURITY.md](SECURITY.md).

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . "pytest>=8"
python -m pytest
```

The tests run against a fake server. They need no API key and spend nothing. Please add one for whatever you change.

By sending a change you agree that it is licensed under the license in this repository.
