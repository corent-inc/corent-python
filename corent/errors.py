from __future__ import annotations


class CorentError(Exception):
    """Base error: carries the HTTP status and the API's error detail."""

    def __init__(self, message: str, status_code: int | None = None):
        self.status_code = status_code
        super().__init__(message)


class InvalidRequestError(CorentError):
    """400/422: fix the highlighted field and resend."""


class InsufficientBalanceError(CorentError):
    """402: add funds at https://corent.tech/dashboard."""


class RateLimitedError(CorentError):
    """429 after retries were exhausted: slow down or raise your key limits."""

    def __init__(self, message: str, retry_after_s: float | None = None):
        self.retry_after_s = retry_after_s
        super().__init__(message, 429)


class GenerationFailedError(CorentError):
    """The job reached a terminal failed state."""


class FilmCancelledError(GenerationFailedError):
    """client.films.wait() found the film cancelled."""
