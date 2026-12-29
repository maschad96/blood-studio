"""Core Pydantic v2 data models and persistence layer for Blood Studio."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AssetType(str, Enum):
    CHARACTER = "Character"
    LOCATION = "Location"
    PROP = "Prop"


class AssetStatus(str, Enum):
    PENDING = "pending"
    GENERATING = "generating"
    GENERATED = "generated"
    APPROVED = "approved"
    FAILED = "failed"


class SceneTempo(str, Enum):
    SLOW = "Slow"
    STEADY = "Steady"
    FAST = "Fast"
    RAPID = "Rapid"


class SceneGenre(str, Enum):
    THRILLER = "Thriller"
    FIGHT = "Fight"
    ACTION = "Action"
    DRAMA = "Drama"
    SCIFI = "Sci-Fi"


class SceneStatus(str, Enum):
    PENDING = "pending"
    DRAFTING = "drafting"
    DRAFT_READY = "draft_ready"
    APPROVED = "approved"
    RENDERING_FINAL = "rendering_final"
    FINAL_READY = "final_ready"
    FAILED = "failed"


class Resolution(str, Enum):
    DRAFT_480P = "480p"
    FINAL_1080P = "1080p"


class ProjectMode(str, Enum):
    ORIGINAL_IDEA = "original_idea"
    YOUTUBE_REMAKE = "youtube_remake"
    LOCAL_VIDEO = "local_video"


class StudioProfile(str, Enum):
    ANIME_STUDIO = "anime_studio"
    CINEMA_STUDIO = "cinema_studio"
    SEEDANCE_OMNI = "seedance_omni"
    KLING_STUDIO = "kling_studio"
    FLUX_STUDIO = "flux_studio"
    WAN_STUDIO = "wan_studio"
    VEO_STUDIO = "veo_studio"
    GENERAL_VIDEO = "general_video"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ANIME_STYLE_PRESETS: tuple[str, ...] = (
    "1990s Retro Cel",
    "Modern TV Anime",
    "Action",
    "Hand-Painted Storybook",
    "Cyberpunk OVA",
)

STYLE_PRESETS: list[str] = [
    "1990s Retro Cel",
    "Modern TV Anime",
    "Action",
    "Hand-Painted Storybook",
    "Cyberpunk OVA",
    "Cinematic 35mm Film",
    "Photorealistic Live-Action",
    "Neo-Noir Thriller",
    "Sci-Fi Blockbuster",
    "Commercial Studio",
    "Documentary Natural",
    "3D Stylized Feature",
]

ALLOWED_FPS: list[int] = [8, 12, 16, 24, 30, 60]
DEFAULT_FPS: int = 24
ASPECT_RATIOS: list[str] = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
MAX_SCENE_DURATION_S: float = 45.0
MAX_TARGET_DURATION_S: float = 3600.0

STUDIO_PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    StudioProfile.ANIME_STUDIO.value: {
        "label": "Anime Studio",
        "video_model": "animation_studio_video",
        "image_model": "nano_banana_3",
        "default_fps": 24,
        "min_scene_duration_s": 3.0,
        "max_scene_duration_s": 45.0,
        "default_style": "1990s Retro Cel",
    },
    StudioProfile.CINEMA_STUDIO.value: {
        "label": "Cinema Studio 4.0",
        "video_model": "cinematic_studio_video_4_0",
        "image_model": "nano_banana_3",
        "default_fps": 24,
        "min_scene_duration_s": 4.0,
        "max_scene_duration_s": 30.0,
        "default_style": "Cinematic 35mm Film",
    },
    StudioProfile.SEEDANCE_OMNI.value: {
        "label": "Seedance 2.6 Omni",
        "video_model": "seedance_2_6",
        "image_model": "nano_banana_3",
        "default_fps": 24,
        "min_scene_duration_s": 4.0,
        "max_scene_duration_s": 30.0,
        "default_style": "Sci-Fi Blockbuster",
    },
    StudioProfile.KLING_STUDIO.value: {
        "label": "Kling 4.5 Studio",
        "video_model": "kling_4_5_preview",
        "image_model": "kling_image_4_0",
        "default_fps": 24,
        "min_scene_duration_s": 3.0,
        "max_scene_duration_s": 45.0,
        "default_style": "Photorealistic Live-Action",
    },
    StudioProfile.FLUX_STUDIO.value: {
        "label": "FLUX 3 Studio",
        "video_model": "flux_3_video",
        "image_model": "flux_3_1_image",
        "default_fps": 24,
        "min_scene_duration_s": 5.0,
        "max_scene_duration_s": 20.0,
        "default_style": "Commercial Studio",
    },
    StudioProfile.WAN_STUDIO.value: {
        "label": "Wan 3.0 Studio",
        "video_model": "wan3_0",
        "image_model": "nano_banana_3",
        "default_fps": 24,
        "min_scene_duration_s": 2.0,
        "max_scene_duration_s": 30.0,
        "default_style": "Neo-Noir Thriller",
    },
    StudioProfile.VEO_STUDIO.value: {
        "label": "Veo 3.1 Studio",
        "video_model": "veo3_1",
        "image_model": "nano_banana_3",
        "default_fps": 24,
        "min_scene_duration_s": 4.0,
        "max_scene_duration_s": 8.0,
        "duration_options": [4, 6, 8],
        "default_style": "Photorealistic Live-Action",
    },
    StudioProfile.GENERAL_VIDEO.value: {
        "label": "General Video Studio",
        "video_model": "seedance_2_6",
        "image_model": "nano_banana_3",
        "default_fps": 24,
        "min_scene_duration_s": 4.0,
        "max_scene_duration_s": 30.0,
        "default_style": "Cinematic 35mm Film",
    },
}

CREDIT_RATE_DRAFT_480P: float = 1.0  # credits/sec
CREDIT_RATE_FINAL_1080P: float = 2.5  # credits/sec
CREDIT_RATE_CAST_MIN: float = 1.0
CREDIT_RATE_CAST_MAX: float = 2.75
CREDIT_RATE_CAST_DEFAULT: float = 0.75

DEFAULT_CAST_VARIANTS: int = 4
DEFAULT_CAST_RESOLUTION: str = "2k"
DEFAULT_CAST_THINKING: str = "high"
CAST_RESOLUTIONS: list[str] = ["1k", "2k", "4k"]
CAST_THINKING_LEVELS: list[str] = ["minimal", "medium", "high"]

LIP_SYNC_DIRECTIVE: str = (
    "CINEMATOGRAPHY & LIP-SYNC RULE: Frame dialogue via reflective visors, "
    "over-the-shoulder angles, silhouettes, or wide shots (no close-up frontal lip-sync). "
    "AUDIO: muted / raw ambient only, no music, no dialogue."
)
MUTED_AUDIO_DIRECTIVE: str = (
    "AUDIO: muted / raw ambient only, no music, no dialogue."
)

DEFAULT_PROJECTS_DIR: Path = Path(__file__).resolve().parent / "projects"

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VALID_STUDIO_PROFILES: set[str] = {p.value for p in StudioProfile}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _normalize_tag(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("Tag must be a string")
    cleaned = re.sub(r"\s+", "", raw).lstrip("@")
    if not cleaned:
        raise ValueError("Tag must be non-empty")
    return f"@{cleaned}"


def _deterministic_asset_id(tag: str) -> str:
    """Return a deterministic 8-hex-char identifier for a normalized cast tag."""
    return hashlib.sha256(tag.strip().lower().encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Public utility functions
# ---------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    """Format seconds as M:SS (or H:MM:SS when >= 1 hour)."""
    total = int(round(max(0.0, float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def slugify(text: str) -> str:
    """Convert arbitrary text into a strict lowercase project slug."""
    raw = text.strip().lower()
    raw = re.sub(r"[^a-z0-9_-]+", "-", raw)
    raw = re.sub(r"-{2,}", "-", raw)
    raw = raw.strip("-_")
    if len(raw) > 64:
        raw = raw[:64].rstrip("-_")
    if not raw or not raw[0].isalnum():
        raw = re.sub(r"^[^a-z0-9]+", "", raw)
    if not raw:
        return "project"
    return raw


def asset_file_stem(asset: CastAsset) -> str:
    """Return a collision-safe filename stem for a CastAsset.

    Preserves exact backward-compatible stems (e.g. ``cooper`` for ``@Cooper``)
    whenever ``slugify(asset.tag)`` is lossless and matches ``asset.asset_id``.
    Disambiguates lossy tags (e.g. ``@A.B`` vs ``@A-B``) or renamed assets with
    ``_<asset_id>`` so distinct assets never overwrite each other on disk.
    """
    raw_body = asset.tag.lstrip("@").strip().lower()
    base = slugify(asset.tag)
    expected_id = _deterministic_asset_id(asset.tag)
    if raw_body == base and asset.asset_id == expected_id:
        return base
    suffix = asset.asset_id or expected_id
    trimmed_base = base[: max(1, 55 - len(suffix))].rstrip("-_") or "asset"
    return f"{trimmed_base}_{suffix}"


def project_dir_for(slug: str, base_dir: Path = DEFAULT_PROJECTS_DIR) -> Path:
    """Return the validated directory path for a project slug."""
    normalized = slug.strip().lower()
    if not _SLUG_RE.fullmatch(normalized):
        raise ValueError(
            f"Invalid project slug {slug!r}; must match {_SLUG_RE.pattern}"
        )
    return Path(base_dir) / normalized


def ensure_project_dirs(slug: str, base_dir: Path = DEFAULT_PROJECTS_DIR) -> Path:
    """Create the project directory layout and return the project root path."""
    root = project_dir_for(slug, base_dir=base_dir)
    subdirs = (
        root / "work",
        root / "work" / "previews",
        root / "work" / "normalized",
        root / "work" / "scene_audio",
        root / "work" / "normalized_audio",
        root / "cast",
        root / "cast" / "source_refs",
        root / "cast" / "variants",
        root / "scenes" / "drafts",
        root / "scenes" / "finals",
        root / "output",
    )
    for subdir in subdirs:
        subdir.mkdir(parents=True, exist_ok=True)
    return root


# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------


class CastVariant(BaseModel):
    index: int = Field(..., ge=1)
    local_path: str | None = None
    remote_url: str | None = None
    mcp_asset_id: str | None = None
    job_id: str | None = None
    created_at: str | None = None


class CastAsset(BaseModel):
    tag: str
    asset_type: AssetType
    prompt: str
    asset_id: str = ""
    status: AssetStatus = AssetStatus.PENDING
    local_path: str | None = None
    remote_url: str | None = None
    mcp_asset_id: str | None = None
    estimated_credits: float = Field(default=CREDIT_RATE_CAST_DEFAULT, ge=0.0)
    error: str | None = None
    source_ref_timestamp_s: float | None = Field(default=None, ge=0.0)
    source_appearances_s: list[float] = Field(default_factory=list)  # sampled frames used to tag remake scenes
    source_ref_path: str | None = None
    source_ref_media_id: str | None = None
    variant_count: int = Field(default=DEFAULT_CAST_VARIANTS, ge=1, le=8)
    resolution: str = DEFAULT_CAST_RESOLUTION
    thinking_level: str = DEFAULT_CAST_THINKING
    variants: list[CastVariant] = Field(default_factory=list)
    selected_variant_index: int | None = Field(default=None, ge=1)
    contact_sheet_path: str | None = None
    include_in_refs: bool | None = None
    image_model: str | None = None

    @field_validator("tag", mode="before")
    @classmethod
    def _validate_tag(cls, value: Any) -> str:
        return _normalize_tag(value)

    @field_validator("resolution", mode="before")
    @classmethod
    def _validate_resolution(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("resolution must be a string")
        normalized = value.strip().lower()
        if normalized not in CAST_RESOLUTIONS:
            raise ValueError(
                f"resolution must be one of {CAST_RESOLUTIONS}, got {value!r}"
            )
        return normalized

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _validate_thinking_level(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("thinking_level must be a string")
        normalized = value.strip().lower()
        if normalized == "low":
            normalized = "minimal"
        if normalized not in CAST_THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {CAST_THINKING_LEVELS}, got {value!r}"
            )
        return normalized

    @model_validator(mode="after")
    def _normalize_ref_inclusion(self) -> CastAsset:
        if not self.asset_id or not self.asset_id.strip():
            self.asset_id = _deterministic_asset_id(self.tag)
        else:
            self.asset_id = self.asset_id.strip()
        if self.asset_type == AssetType.CHARACTER:
            self.include_in_refs = True
        elif self.include_in_refs is None:
            self.include_in_refs = self.status == AssetStatus.APPROVED
        return self

    @property
    def is_approved(self) -> bool:
        return self.status == AssetStatus.APPROVED

    @property
    def is_required_character(self) -> bool:
        return self.asset_type == AssetType.CHARACTER

    @property
    def is_active_ref(self) -> bool:
        return self.is_required_character or bool(self.include_in_refs)

    def selected_variant(self) -> CastVariant | None:
        if self.selected_variant_index is None:
            return None
        for variant in self.variants:
            if variant.index == self.selected_variant_index:
                return variant
        return None

    def select_variant(self, index: int) -> CastVariant:
        for variant in self.variants:
            if variant.index == index:
                self.selected_variant_index = index
                self.local_path = variant.local_path
                self.remote_url = variant.remote_url
                self.mcp_asset_id = variant.mcp_asset_id
                return variant
        raise ValueError(
            f"Variant index {index} not found for cast asset {self.tag}"
        )

    def estimate_generation_credits(self) -> float:
        return round(self.estimated_credits * self.variant_count, 2)


class SceneSpec(BaseModel):
    scene_number: int = Field(..., ge=1)
    start_s: float = Field(..., ge=0.0)
    end_s: float
    duration_s: float = Field(default=0.0)
    tempo: SceneTempo = SceneTempo.STEADY
    genre: SceneGenre = SceneGenre.THRILLER
    prompt: str
    cast_tags: list[str] = Field(default_factory=list)
    include_lip_sync_rule: bool = True
    audio_enabled: bool | None = None
    video_model: str | None = None
    source_audio_slice_path: str | None = None
    start_frame_path: str | None = None
    source_frame_path: str | None = None  # the original shot, for a remake to follow
    draft_480p_path: str | None = None
    final_1080p_path: str | None = None
    status: SceneStatus = SceneStatus.PENDING
    approved_for_final: bool = False
    draft_job_id: str | None = None
    last_job_id: str | None = None
    draft_fingerprint: str | None = None
    final_fingerprint: str | None = None
    error: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _autofill_duration(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "duration_s" not in data or data["duration_s"] is None:
                start_s = data.get("start_s")
                end_s = data.get("end_s")
                if start_s is not None and end_s is not None:
                    try:
                        computed = round(float(end_s) - float(start_s), 3)
                    except (TypeError, ValueError):
                        return data
                    updated = dict(data)
                    updated["duration_s"] = computed
                    return updated
        return data

    @field_validator("cast_tags", mode="before")
    @classmethod
    def _validate_cast_tags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, (list, tuple, set)):
            raise ValueError("cast_tags must be a list of strings")
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            if isinstance(item, str) and not item.strip().lstrip("@"):
                continue
            tag = _normalize_tag(item)
            if tag not in seen:
                seen.add(tag)
                normalized.append(tag)
        return normalized

    @model_validator(mode="after")
    def _validate_timing(self) -> SceneSpec:
        if self.end_s <= self.start_s:
            raise ValueError(
                f"end_s ({self.end_s}) must be strictly greater than start_s ({self.start_s})"
            )
        if self.duration_s <= 0.0:
            raise ValueError(f"duration_s ({self.duration_s}) must be > 0")
        if self.duration_s > MAX_SCENE_DURATION_S:
            raise ValueError(
                f"duration_s ({self.duration_s}) exceeds maximum allowed {MAX_SCENE_DURATION_S}s"
            )
        expected = round(self.end_s - self.start_s, 3)
        if abs(self.duration_s - expected) > 0.05:
            raise ValueError(
                f"duration_s ({self.duration_s}) does not match end_s - start_s ({expected})"
            )
        return self

    def window_label(self) -> str:
        return f"{format_timestamp(self.start_s)}\u2013{format_timestamp(self.end_s)}"

    def estimate_credits(self, resolution: Resolution) -> float:
        res = Resolution(resolution)
        rate = (
            CREDIT_RATE_DRAFT_480P
            if res == Resolution.DRAFT_480P
            else CREDIT_RATE_FINAL_1080P
        )
        return round(self.duration_s * rate, 2)

    def build_full_prompt(
        self,
        style_preset: str,
        approved_cast: list[CastAsset],
        use_original_audio: bool | None = None,
        studio_profile: str | None = None,
    ) -> str:
        tag_set = {tag.lower() for tag in self.cast_tags}
        matched_cast = [
            asset
            for asset in approved_cast
            if asset.is_approved
            and asset.is_active_ref
            and asset.tag.lower() in tag_set
        ]

        lines: list[str] = [
            f"STYLE: {style_preset}",
            f"GENRE: {self.genre.value} | TEMPO: {self.tempo.value}",
        ]
        if studio_profile:
            lines.append(f"STUDIO: {studio_profile}")
        lines.append(
            f"SCENE {self.scene_number} ({self.window_label()}, {self.duration_s:.1f}s):"
        )
        if matched_cast:
            lines.append("CONTINUITY CAST REFERENCES:")
            for asset in matched_cast:
                lines.append(
                    f"- {asset.tag} ({asset.asset_type.value}): {asset.prompt}"
                )
        lines.append(f"ACTION: {self.prompt.strip()}")

        # Original-audio mode (or legacy None callers): preserve lip-sync & muted audio directives.
        # Native AI audio mode (use_original_audio is False): allow natural dialogue & sound design.
        if use_original_audio is not False:
            directive = (
                LIP_SYNC_DIRECTIVE
                if self.include_lip_sync_rule
                else MUTED_AUDIO_DIRECTIVE
            )
            lines.append(directive)
        return "\n".join(lines)

    def input_fingerprint(self, project: Project) -> str:
        """Deterministic SHA-256 hash of all inputs that affect this scene's render."""
        tag_set = {tag.lower() for tag in self.cast_tags}
        matched_cast = sorted(
            (
                asset.tag.lower(),
                asset.mcp_asset_id or "",
                asset.local_path or "",
            )
            for asset in project.approved_cast()
            if asset.tag.lower() in tag_set
        )
        payload = {
            "video_model": self.video_model or project.video_model or "",
            "prompt": self.prompt.strip(),
            "tempo": self.tempo.value,
            "genre": self.genre.value,
            "style_preset": project.style_preset or "",
            "studio_profile": project.studio_profile or "",
            "approved_cast": matched_cast,
            "start_frame_path": self.start_frame_path or "",
            "source_audio_slice_path": (
                self.source_audio_slice_path or ""
                if project.use_original_audio
                else ""
            ),
            "duration_s": round(self.duration_s, 3),
            "effective_scene_audio": project.effective_scene_audio(self),
            "effective_lip_sync": project.effective_lip_sync(self),
            "aspect_ratio": project.aspect_ratio,
            "fps": project.fps,
            "creative_controls": project.creative_controls,
        }
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=str
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def is_draft_stale(self, project: Project) -> bool:
        """Return True if a recorded draft fingerprint no longer matches current scene inputs."""
        if self.draft_fingerprint is None:
            return False
        return self.draft_fingerprint != self.input_fingerprint(project)

    def is_final_stale(self, project: Project) -> bool:
        """Return True if a recorded final fingerprint no longer matches current scene inputs."""
        if self.final_fingerprint is None:
            return False
        return self.final_fingerprint != self.input_fingerprint(project)


def seedance_final_params(draft_job_id: str, prompt: str, *, generate_audio: bool) -> dict[str, Any]:
    """Higgsfield prices an ID alone but Seedance validates the prompt again on submission."""
    if not draft_job_id.strip():
        raise ValueError("A final needs a completed draft job.")
    if not prompt.strip():
        raise ValueError("A 1080p final needs the saved draft prompt.")
    return {"model": "seedance_2_5", "resolution": "1080p", "draft_job_id": draft_job_id,
            "prompt": prompt, "generate_audio": generate_audio}


class ContinuityNote(BaseModel):
    """An action visible in the source. Applies to new edits, independent of drawing style."""

    source_key: str
    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=300)


class FrameCorrection(BaseModel):
    """A transparent, frame-for-frame overlay belonging to a specific generated performance."""

    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    clip_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class RemakePart(BaseModel):
    """Source frame interval [start, stop) and the exact request approved for it."""

    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    media_id: str = ""
    price: float = Field(ge=0, allow_inf_nan=False)
    draft_job_id: str = ""
    job_id: str = ""
    submitted: bool = False
    charged: bool = False
    local: bool = False  # No remote submission, including on resume or a final pass.
    animation_id: str = Field(default="", pattern=r"^(?:[0-9a-f]{64})?$")
    animation_name: str = Field(default="", max_length=48)
    trace_approved: bool = False
    direction: str = ""  # Frozen with the quote. Finals must repeat the exact draft prompt.

    @property
    def needs_animation(self) -> bool:
        return self.local and not self.animation_id and not self.trace_approved


class Remake(BaseModel):
    """A whole-footage pass, independent of the editable scene timeline."""

    uid: UUID = Field(default_factory=uuid4)
    source_key: str
    style: str
    prompt: str
    resolution: Resolution
    frames: int = Field(gt=0)
    parts: list[RemakePart] = Field(min_length=1)
    audio: bool
    boundaries: list[int] = Field(default_factory=list)  # zero-based shot starts and visible end
    traced: list[int] = Field(default_factory=list)  # shots switched to source motion in Review
    corrections: list[FrameCorrection] = Field(default_factory=list)
    complete: bool = False
    error: str = ""

    def params(self, part: RemakePart) -> dict:
        if part.local:
            raise ValueError("A local section has no paid generation parameters.")
        prompt = self.prompt + part.direction
        if self.resolution == Resolution.FINAL_1080P:
            return seedance_final_params(part.draft_job_id, prompt, generate_audio=False)
        params = {"model": "seedance_2_5", "resolution": self.resolution.value, "generate_audio": False}
        if not part.media_id:
            raise ValueError("A draft needs a confirmed video.")
        return {**params, "mode": "video_edit", "prompt": prompt, "draft": True,
                "medias": [{"role": "video_references", "value": part.media_id}]}


class Project(BaseModel):
    slug: str
    title: str = ""
    mode: ProjectMode | None = None
    source_url_or_path: str = ""
    idea_prompt: str = ""
    target_duration_s: float | None = Field(
        default=None, ge=3.0, le=MAX_TARGET_DURATION_S
    )
    style_preset: str | None = None
    studio_profile: str | None = None
    video_model: str | None = None
    image_model: str = "nano_banana_3"
    aspect_ratio: str = "16:9"
    fps: int = DEFAULT_FPS
    use_original_audio: bool | None = None
    audio_offset_ms: int = Field(default=0, ge=-5000, le=5000)
    include_environments: bool = False
    creative_controls: dict[str, Any] = Field(default_factory=dict)
    source_credit: str = ""  # YouTube attribution written to CREDITS.txt on export
    cast_scanned: bool = False  # also true after an empty scan or after deleting detected characters
    removed_tags: list[str] = Field(default_factory=list)  # deleted cast a rebuild must not re-add
    storyboard_outdated: bool = False  # concept/style settings changed since the last build
    source_video_path: str | None = None
    original_audio_path: str | None = None
    source_duration_s: float | None = None
    source_fps: float | None = None
    cast: list[CastAsset] = Field(default_factory=list)
    scenes: list[SceneSpec] = Field(default_factory=list)
    remakes: list[Remake] = Field(default_factory=list)
    continuity: list[ContinuityNote] = Field(default_factory=list)
    final_output_path: str | None = None
    credits_spent: float = 0.0
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)

    @field_validator("slug", mode="before")
    @classmethod
    def _validate_slug(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("slug must be a string")
        normalized = value.strip().lower()
        if not _SLUG_RE.fullmatch(normalized):
            raise ValueError(
                f"Invalid slug {value!r}; must match {_SLUG_RE.pattern}"
            )
        return normalized

    @field_validator("fps")
    @classmethod
    def _validate_fps(cls, value: int) -> int:
        if value not in ALLOWED_FPS:
            raise ValueError(f"fps must be one of {ALLOWED_FPS}, got {value}")
        return value

    @field_validator("aspect_ratio", mode="before")
    @classmethod
    def _validate_aspect_ratio(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("aspect_ratio must be a string")
        normalized = value.strip()
        if normalized not in ASPECT_RATIOS:
            raise ValueError(
                f"aspect_ratio must be one of {ASPECT_RATIOS}, got {value!r}"
            )
        return normalized

    @field_validator("studio_profile", mode="before")
    @classmethod
    def _validate_studio_profile(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, StudioProfile):
            return value.value
        if not isinstance(value, str):
            raise ValueError("studio_profile must be a string or StudioProfile")
        normalized = value.strip().lower()
        if not normalized:
            return None
        if normalized not in _VALID_STUDIO_PROFILES:
            raise ValueError(
                f"studio_profile must be one of {sorted(_VALID_STUDIO_PROFILES)}, got {value!r}"
            )
        return normalized

    @model_validator(mode="after")
    def _normalize_project_defaults(self) -> Project:
        # 1. Mode default
        if self.mode is None:
            src = self.source_url_or_path.strip()
            if src.lower().startswith(("http://", "https://")):
                self.mode = ProjectMode.YOUTUBE_REMAKE
            elif src:
                self.mode = ProjectMode.LOCAL_VIDEO
            else:
                self.mode = ProjectMode.ORIGINAL_IDEA

        # 2. Target duration default (strictly in [3.0, MAX_TARGET_DURATION_S])
        if self.target_duration_s is None:
            if self.source_duration_s is not None and self.source_duration_s > 0:
                self.target_duration_s = round(
                    min(
                        MAX_TARGET_DURATION_S,
                        max(3.0, float(self.source_duration_s)),
                    ),
                    3,
                )
            else:
                self.target_duration_s = 60.0

        # 3. Opt-in original audio default (True ONLY for legacy original-audio/Interstellar projects)
        if self.use_original_audio is None:
            self.use_original_audio = bool(self.original_audio_path)

        # 4. Studio profile default
        clean_style = (self.style_preset or "").strip()
        if self.studio_profile is None:
            if (
                (clean_style and clean_style in ANIME_STYLE_PRESETS)
            ):
                self.studio_profile = StudioProfile.ANIME_STUDIO.value
            else:
                self.studio_profile = StudioProfile.CINEMA_STUDIO.value

        defaults = STUDIO_PROFILE_DEFAULTS.get(
            self.studio_profile,
            STUDIO_PROFILE_DEFAULTS[StudioProfile.CINEMA_STUDIO.value],
        )

        # 5. Style preset default from resolved studio profile
        if not clean_style:
            self.style_preset = str(defaults["default_style"])
        else:
            self.style_preset = clean_style

        # 6. Video model inferred from studio profile when unset
        if not self.video_model:
            self.video_model = str(defaults["video_model"])

        return self

    def effective_scene_audio(self, scene: SceneSpec) -> bool:
        """Single source of truth for whether native AI audio is enabled for a scene."""
        if scene.audio_enabled is not None:
            return bool(scene.audio_enabled)
        return not bool(self.use_original_audio)

    def effective_lip_sync(self, scene: SceneSpec) -> bool:
        """Single source of truth for whether lip-sync suppression applies to a scene."""
        return bool(self.use_original_audio) and bool(scene.include_lip_sync_rule)

    def approved_cast(self) -> list[CastAsset]:
        return [
            asset
            for asset in self.cast
            if asset.is_approved and asset.is_active_ref
        ]

    def total_scene_duration_s(self) -> float:
        return round(sum(scene.duration_s for scene in self.scenes), 3)

    def estimate_pending_cast_credits(self) -> float:
        pending_statuses = {AssetStatus.PENDING, AssetStatus.FAILED}
        return round(
            sum(
                asset.estimate_generation_credits()
                for asset in self.cast
                if asset.is_active_ref and asset.status in pending_statuses
            ),
            2,
        )

    def estimate_draft_credits(self, only_missing: bool = True) -> float:
        done_statuses = {
            SceneStatus.DRAFT_READY,
            SceneStatus.APPROVED,
            SceneStatus.RENDERING_FINAL,
            SceneStatus.FINAL_READY,
        }
        total = 0.0
        for scene in self.scenes:
            if only_missing and (
                bool(scene.draft_480p_path) or scene.status in done_statuses
            ):
                continue
            total += scene.estimate_credits(Resolution.DRAFT_480P)
        return round(total, 2)

    def estimate_final_credits(
        self, only_approved: bool = True, only_missing: bool = True
    ) -> float:
        total = 0.0
        for scene in self.scenes:
            if only_approved and not (
                scene.approved_for_final or scene.status == SceneStatus.APPROVED
            ):
                continue
            if only_missing and (
                bool(scene.final_1080p_path)
                or scene.status == SceneStatus.FINAL_READY
            ):
                continue
            total += scene.estimate_credits(Resolution.FINAL_1080P)
        return round(total, 2)

    def duration_matches_source(self, tolerance_s: float = 0.25) -> bool:
        if self.source_duration_s is None:
            return False
        return abs(self.total_scene_duration_s() - self.source_duration_s) <= tolerance_s

    def resolve_path(
        self,
        rel_or_abs: str | None,
        base_dir: Path = DEFAULT_PROJECTS_DIR,
        project_dir: Path | None = None,
    ) -> Path | None:
        if not rel_or_abs:
            return None
        path = Path(rel_or_abs)
        if path.is_absolute():
            return path
        root = (
            Path(project_dir)
            if project_dir is not None
            else project_dir_for(self.slug, base_dir=base_dir)
        )
        return root / path


class QuickLabEntry(BaseModel):
    id: str
    kind: Literal["image", "video", "audio"]
    prompt: str
    model_id: str
    resolution: str
    aspect_ratio: str = "16:9"
    duration_s: float | None = None
    fps: int | None = None
    audio_enabled: bool = True
    thinking_level: str | None = None
    variants: list[CastVariant] = Field(default_factory=list)
    selected_variant_index: int | None = None
    contact_sheet_path: str | None = None
    local_path: str | None = None
    remote_url: str | None = None
    job_id: str | None = None
    credits_estimated: float = 0.0
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Persistence functions
# ---------------------------------------------------------------------------


def save_project(
    project: Project, base_dir: Path = DEFAULT_PROJECTS_DIR
) -> Path:
    """Validate and persist project.json atomically via a temporary file and os.replace."""
    # Re-validate full model before touching disk so an unloadable manifest can never be saved.
    now_iso = _utc_now_iso()
    candidate = project.model_dump(mode="python")
    candidate["updated_at"] = now_iso
    validated = Project.model_validate(candidate)
    payload = validated.model_dump_json(indent=2) + "\n"
    # Round-trip check guarantees the serialized JSON is 100% reloadable.
    Project.model_validate_json(payload)

    root = ensure_project_dirs(validated.slug, base_dir=base_dir)
    project.updated_at = now_iso
    target = root / "project.json"
    tmp_path = root / f".project.{os.getpid()}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def load_project(slug: str, base_dir: Path = DEFAULT_PROJECTS_DIR) -> Project:
    """Load and validate a Project from <base_dir>/<slug>/project.json."""
    target = project_dir_for(slug, base_dir=base_dir) / "project.json"
    if not target.is_file():
        raise FileNotFoundError(f"Project manifest not found: {target}")
    return Project.model_validate_json(target.read_text(encoding="utf-8"))


def list_projects(base_dir: Path = DEFAULT_PROJECTS_DIR) -> list[Project]:
    """List all valid saved projects under base_dir, sorted by updated_at descending."""
    root = Path(base_dir)
    if not root.is_dir():
        return []
    projects: list[Project] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        manifest = entry / "project.json"
        if not manifest.is_file():
            continue
        try:
            projects.append(
                Project.model_validate_json(manifest.read_text(encoding="utf-8"))
            )
        except Exception:
            continue
    projects.sort(key=lambda p: (p.updated_at, p.slug), reverse=True)
    return projects


def load_quick_lab_history(
    base_dir: Path = DEFAULT_PROJECTS_DIR,
) -> list[QuickLabEntry]:
    """Load persisted Quick Lab history entries from <base_dir>/_quick_lab/history.json."""
    history_path = Path(base_dir) / "_quick_lab" / "history.json"
    if not history_path.is_file():
        return []
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    entries: list[QuickLabEntry] = []
    for item in raw:
        try:
            entries.append(QuickLabEntry.model_validate(item))
        except Exception:
            continue
    return entries


def save_quick_lab_history(
    entries: list[QuickLabEntry],
    base_dir: Path = DEFAULT_PROJECTS_DIR,
) -> Path:
    """Persist Quick Lab history atomically to <base_dir>/_quick_lab/history.json."""
    lab_dir = Path(base_dir) / "_quick_lab"
    lab_dir.mkdir(parents=True, exist_ok=True)
    target = lab_dir / "history.json"
    tmp_path = lab_dir / f".history.{os.getpid()}.tmp"
    payload = json.dumps(
        [entry.model_dump(mode="json") for entry in entries],
        indent=2,
    ) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target
