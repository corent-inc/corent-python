"""Corent Python SDK: one API for AI image, video, voice, and text.

    from corent import Corent

    client = Corent("co_live_...")
    image = client.images.generate("a lighthouse at dusk")
    print(image.url, image.cost_cents, image.hint)

    # Top quality, with a limit on what this one request may cost:
    best = client.images.generate("a lighthouse at dusk", quality="best", max_cost_cents=20)
"""

from .client import Corent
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

__all__ = [
    "Corent",
    "CorentError",
    "InsufficientBalanceError",
    "InvalidRequestError",
    "RateLimitedError",
    "GenerationFailedError",
    "FilmCancelledError",
    "Film",
    "FilmPlan",
    "FilmScene",
    "FilmCharacter",
    "FilmList",
    "GeneratedImage",
    "GeneratedVideo",
    "GeneratedSpeech",
    "GeneratedText",
    "Job",
    "Balance",
    "ImageBatchItem",
    "VideoBatchItem",
    "SubmittedBatch",
    "BatchProgress",
    "Upload",
    "ApiKey",
    "ModelFromPrompt",
]

__version__ = "0.11.0"
