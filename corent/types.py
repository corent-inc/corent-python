from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelFromPrompt:
    """A model the prompt named ("use seedance 2.5: ..."), and what Corent did
    with it. used is False when it could not be used here, and reason says
    why in a plain sentence (it cannot do this job, it costs more than your
    limit, the key does not allow it, it is down right now)."""

    name: str | None = None
    used: bool | None = None
    reason: str | None = None


# The receipt every routed result carries. On each Generated* type:
#   quality         "default" or "best": what this request ran at.
#   quality_source  where that came from: "request", "key" (the key's own
#                   default), "prompt" (a model named in it), "legacy" (an old
#                   tier word) or "default".
#   hint            one plain line, e.g. 'Made with Corent's default. Add
#                   "quality": "best" for top quality.'
#   model_from_prompt  a ModelFromPrompt, when the prompt named a model.
# All four are None when the API did not send them.


@dataclass
class GeneratedImage:
    """A finished image. width/height are the MEASURED pixels of the delivered
    file (Corent parses the file itself, never echoes your request)."""

    id: str
    url: str
    width: int | None
    height: int | None
    # The lane label when Corent chose the model, or the model you pinned,
    # in Corent's published spelling ("corent-seedream-5.0").
    model: str | None
    cost_cents: int | None
    quality: str | None = None
    quality_source: str | None = None
    hint: str | None = None
    model_from_prompt: ModelFromPrompt | None = None
    # What you sent that the model or tool could not use, e.g. ["prompt"] on an
    # upscale that took no prompt. None when everything was used
    # (meta.unsupported_options).
    unsupported_options: list[str] | None = None


@dataclass
class GeneratedVideo:
    id: str
    url: str
    width: int | None
    height: int | None
    resolution: str | None
    # The ACTUAL length of the delivered clip, not the one you asked for.
    duration_s: int | None
    # The lane label when Corent chose the model, or the pinned model
    # ("corent-seedance-2.5").
    model: str | None
    cost_cents: int | None
    # A PNG of the final frame, stored by Corent, when return_last_frame=True
    # was asked for. Pass it as the next clip's image_url to continue the shot.
    last_frame_url: str | None = None
    # What the model did: "auto" | "reference" | "edit" | "extend".
    task: str | None = None
    quality: str | None = None
    quality_source: str | None = None
    hint: str | None = None
    model_from_prompt: ModelFromPrompt | None = None


@dataclass
class GeneratedSpeech:
    id: str
    url: str
    model: str | None  # Corent's speech label, or the model you pinned
    cost_cents: int | None
    quality: str | None = None
    quality_source: str | None = None
    hint: str | None = None
    model_from_prompt: ModelFromPrompt | None = None


@dataclass
class GeneratedText:
    """A finished text completion. model is Corent's routed name when Corent
    chose, or the exact model you pinned, in Corent's published spelling
    ("corent-claude-opus-5"). quality, quality_source and hint are the
    receipt; chat never reads a model out of the prompt."""

    id: str
    text: str
    model: str | None
    finish_reason: str | None
    tool_calls: list[dict] | None  # set when the model answered with tool calls
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_cents: int | None
    quality: str | None = None
    quality_source: str | None = None
    hint: str | None = None


@dataclass
class Job:
    """Raw job state for callers driving their own polling."""

    id: str
    status: str  # "processing" | "completed" | "failed"
    raw: dict
    # Video jobs only, once completed: the stored final frame (when
    # return_last_frame was asked for), the task that ran, the actual length.
    last_frame_url: str | None = None
    task: str | None = None
    duration_s: int | None = None


@dataclass
class Balance:
    """What the account holds, and what it can actually spend right now."""

    balance_cents: int
    held_cents: int  # reserved by generations still running
    available_cents: int  # balance minus holds: the number a 402 is decided against


@dataclass
class Upload:
    """A file Corent now hosts for you. Pass `url` anywhere a call takes an
    image_url, mask_url, reference or source image."""

    url: str
    id: str
    content_type: str | None
    bytes: int | None


@dataclass
class ImageBatchItem:
    """One image in a batch. Corent picks the model for each item: to pin an
    exact model, use client.images.generate() one at a time.

    quality="best" asks for the top model; max_cost_cents caps this item.
    tier is deprecated (DeprecationWarning) but still goes out."""

    prompt: str
    tier: str | None = None
    style: str | None = None
    aspect_ratio: str | None = None
    # Overrides the batch-level customer_id for this one item.
    customer_id: str | None = None
    quality: str | None = None
    max_cost_cents: int | None = None


@dataclass
class VideoBatchItem:
    """One video in a batch. Takes the same reference fields as
    client.videos.generate(); the same three rules are checked locally.
    quality="best" asks for the top model; max_cost_cents caps this item.
    tier is deprecated (DeprecationWarning) but still goes out."""

    prompt: str
    tier: str | None = None
    model: str | None = None
    style: str | None = None
    # Omitted means "no shape asked", never a silent 16:9. "adaptive" keeps
    # the source's shape on first/last-frame, edit and extend items.
    aspect_ratio: str | None = None
    duration_s: int | None = None
    resolution: str | None = None
    image_url: str | None = None
    end_image_url: str | None = None
    audio: bool | None = None
    seed: int | None = None
    # @Image 1, @Video 1, @Audio 1 in the prompt, in the order given.
    reference_image_urls: list[str] | None = None
    reference_video_urls: list[str] | None = None
    reference_audio_urls: list[str] | None = None
    task: str | None = None  # "auto" | "reference" | "edit" | "extend"
    return_last_frame: bool | None = None
    output_format: str | None = None  # "mp4" | "mov"
    customer_id: str | None = None
    quality: str | None = None
    max_cost_cents: int | None = None


@dataclass
class ApiKey:
    """One API key's settings. api_key (the full secret) is set only on the
    result of create_api_key, once; store it then.

    scopes None means every lane; a list narrows it ("image", "video", "llm",
    "voice"). allowed_models None means any model or Corent's choice, []
    means Corent always chooses, a list means only those models.
    default_quality "best" makes every request on the key use the top model
    unless the request says otherwise; default_max_cost_cents caps every
    request on it."""

    id: str
    name: str | None = None
    key_prefix: str | None = None
    scopes: list[str] | None = None
    allowed_models: list[str] | None = None
    default_quality: str | None = None
    default_max_cost_cents: int | None = None
    kind: str | None = None  # "api" or "management"
    created_at: str | None = None
    last_used_at: str | None = None
    revoked_at: str | None = None
    api_key: str | None = field(default=None, repr=False)
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class SubmittedBatch:
    """The 202 from a batch submission: the batch id and one job id per item."""

    batch_id: str
    job_ids: list[str]


@dataclass
class FilmCharacter:
    """One character in a film. Created once, then used in every scene, so
    the same face and voice carry through. image_url is set once the
    character has been created."""

    id: str
    name: str | None = None
    description: str | None = None
    image_url: str | None = None


@dataclass
class FilmScene:
    """One scene. On a plan it carries the script (setting, action, camera,
    who is in it and what they say); on a running film it also carries its
    own status, its clip and how many times it was reshot."""

    index: int
    duration_s: int | None = None
    setting: str | None = None
    action: str | None = None
    camera: str | None = None
    characters: list[str] = field(default_factory=list)  # FilmCharacter ids
    dialogue: list[dict] = field(default_factory=list)  # [{"character_id", "line"}]
    status: str | None = None
    video_url: str | None = None
    last_frame_url: str | None = None
    reshoots: int | None = None


@dataclass
class FilmPlan:
    """What client.films.plan() returns, for free: the script and the price.
    Show it, get a yes, then client.films.create(plan.plan_id, ...).
    A plan is kept for 24 hours (expires_at)."""

    plan_id: str
    title: str | None = None
    logline: str | None = None
    style: str | None = None
    characters: list[FilmCharacter] = field(default_factory=list)
    scenes: list[FilmScene] = field(default_factory=list)
    total_duration_s: int | None = None
    estimated_cost_cents: int | None = None
    estimated_cost_range: dict | None = None  # {"min": cents, "max": cents}
    expires_at: str | None = None
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class Film:
    """A film being made, or a finished one.

    status: queued | writing | casting | shooting | checking | editing |
    completed | failed | cancelled. When completed, video_url is the whole
    film with sound and cost_cents is the charge. billed: whether a charge
    was made."""

    film_id: str
    status: str
    progress_percent: int | None = None
    stage_detail: str | None = None
    title: str | None = None
    characters: list[FilmCharacter] = field(default_factory=list)
    scenes: list[FilmScene] = field(default_factory=list)
    video_url: str | None = None
    duration_s: int | None = None
    estimated_cost_cents: int | None = None
    cost_cents: int | None = None
    billed: bool | None = None
    quality_notes: list[str] = field(default_factory=list)
    error: str | None = None
    error_message: str | None = None
    created_at: str | None = None
    completed_at: str | None = None
    customer_id: str | None = None
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class FilmList:
    """One page of client.films.list(). Iterate it like a list; pass
    next_cursor back as cursor= for the next page."""

    films: list[Film]
    next_cursor: str | None = None

    def __iter__(self):
        return iter(self.films)

    def __len__(self) -> int:
        return len(self.films)


@dataclass
class BatchProgress:
    batch_id: str
    total: int
    completed: int
    failed: int
    pending: int
    jobs: list[dict]
