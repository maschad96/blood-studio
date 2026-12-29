"""Dynamic Multi-Studio Higgsfield MCP client with live model catalog discovery
(all 75+ video, 64+ image, and 13+ audio models via `models_explore`), media-type-
scoped lookups, model capability gating, full Creative Controls metadata
(Cinema Studio 4.0 & Anime Studio 92 styles), immutable GenerationPlan quote-to-
execution parity, OAuth 2.1 PKCE auto-refresh, local image/audio upload
(`media_upload` -> HTTP PUT 200 -> `media_confirm`), per-job record pairing,
Quick Studio Lab (Image, Video, and Audio), credit safety, and streaming downloads.

All asset, video, and audio generation goes exclusively through the Higgsfield
MCP server (https://mcp.higgsfield.ai/mcp). REST V2V endpoints are disallowed.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import math
import mimetypes
import os
import re
import time
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import parse_qsl, urlparse

import httpx
from pydantic import BaseModel, Field

from models import (
    DEFAULT_CAST_RESOLUTION,
    DEFAULT_CAST_THINKING,
    DEFAULT_CAST_VARIANTS,
    MUTED_AUDIO_DIRECTIVE,
    CastAsset,
    CastVariant,
    Project,
    Resolution,
    SceneSpec,
    seedance_final_params,
    slugify,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HIGGSFIELD_MCP_URL: str = "https://mcp.higgsfield.ai/mcp"
HIGGSFIELD_OAUTH_METADATA_URL: str = (
    "https://mcp.higgsfield.ai/.well-known/oauth-protected-resource/mcp"
)
HIGGSFIELD_OAUTH_ISSUER: str = "https://higgsfield.ai/_clerk"

MAX_SSE_EVENT_SIZE: int = 32 * 1024 * 1024  # 32 MiB
MAX_DOWNLOAD_BYTES: int = 512 * 1024 * 1024  # 512 MiB safety ceiling
CATALOG_CACHE_TTL_S: float = 6 * 3600.0  # 6 hours

LIVE_CAST_MODEL: str = "nano_banana_3"
LIVE_VIDEO_MODEL: str = "animation_studio_video"
LIVE_AUDIO_MODEL: str = "elevenlabs_music_v2_5"

# Core generation keys that creative_controls must NEVER overwrite unchecked
CORE_PROTECTED_PARAMS: frozenset[str] = frozenset(
    {
        "model",
        "prompt",
        "duration",
        "resolution",
        "aspect_ratio",
        "fps",
        "sound",
        "generate_audio",
        "audio",
        "medias",
        "mode",
        "batch_size",
        "count",
        "draft_job_id",
        "thinking_level",
    }
)

# Parameters that generic prompt/style/duration generation supplies automatically
_AUTO_SUPPLIED_REQUIRED_PARAMS: frozenset[str] = frozenset(
    {"prompt", "style", "duration", "dialogue"}
)

# Models requiring dedicated post-FX / workflow-specific inputs (not generic T2V/T2I)
_VIDEO_POSTFX_ONLY_ROLES: frozenset[str] = frozenset({"video_references", "input_video"})
_WORKFLOW_RESTRICTED_VIDEO_MODELS: frozenset[str] = frozenset(
    {
        "realtor_studio_video",
        "realtor_studio_video_lite",
        "videoshop_edit",
        "videoshop_relight",
        "videoshop_camera_move",
        "videoshop_genjutsu",
        "flux_3_video_edit",
        "kling_video_edit",
        "kling3_0_motion_control",
        "hf_mult_motion_control",
        "hf_mult_motion_control_flash",
        "hf_mult_replace_object",
        "hf_mult_replace_object_flash",
        "ad_multiplier_v2",
        "marketing_studio_v2_reference2video",
        "cameo",
        "sync_so",
        "bytedance_video_upscale",
        "topaz_video",
        "topaz_hyperion_2_5",
        "video_upscale",
        "video_deflicker",
        "video_background_remover",
        "depth_anything_video",
        "sam_3_video",
        "reframe",
    }
)
_WORKFLOW_RESTRICTED_IMAGE_MODELS: frozenset[str] = frozenset(
    {
        "realtor_studio_still",
        "realtor_studio_still_5_5",
        "realtor_studio_render_still",
        "image_background_remover",
        "bytedance_image_upscale",
        "outpaint",
        "flux_2_pro_outpaint",
        "image_decompose",
        "nano_banana_3_layer_separation",
        "ideogram_4_6_precise_edit",
    }
)

STYLE_PRESET_TO_HIGGSFIELD_ID: dict[str, str] = {
    "1990s retro cel": "retro90",
    "modern tv anime": "modern_tv",
    "action": "shounen",
    "shounen action": "shounen",
    "studio ghibli painterly": "film",
    "hand-drawn anime film": "film",
    "cyberpunk ova": "neon80",
    "1980s retro sci-fi": "neon80",
    "realistic seinen": "seinen",
    "shoujo": "shoujo",
    "indie animation": "indie",
    "mekha": "mekha",
    "chibi": "chibi",
    "dark sakuga": "darksak",
}

ASSET_TYPE_TO_USE_CASE: dict[str, str] = {
    "character": "characters",
    "location": "places",
    "prop": "product",
}

FEATURED_VIDEO_MODEL_IDS: tuple[str, ...] = (
    "cinematic_studio_video_4_0",
    "animation_studio_video",
    "seedance_2_6",
    "kling_4_5_preview",
    "kling4_0",
    "flux_3_video",
    "happy_wan",
    "wan3_0",
    "veo3_1",
    "veo3_1_lite",
    "seedance_2_5",
    "magi_2",
    "kling3_0",
    "minimax_h3",
    "grok_video_v15",
)

FEATURED_IMAGE_MODEL_IDS: tuple[str, ...] = (
    "nano_banana_3",
    "animation_studio_image",
    "animation_studio_location",
    "animation_studio_prop",
    "cinematic_studio_2_5",
    "soul_2",
    "gpt_image_2_6",
    "flux_3_1_image",
    "seedream_5_5",
    "kling_image_4_0",
    "ideogram_4_6",
    "minimax_h3_image",
)

FEATURED_AUDIO_MODEL_IDS: tuple[str, ...] = (
    "elevenlabs_music_v2_5",
    "mirelo_text_to_audio",
    "sonilo_music",
    "seed_audio_1_5",
    "elevenlabs_music_v2",
    "elevenlabs_v4",
    "elevenlabs_v4_turbo",
    "seed_audio",
)

_KEY_LIVE_TOOLS_FOR_LOG: frozenset[str] = frozenset(
    {
        "generate_image",
        "generate_image_batch",
        "generate_video",
        "generate_video_batch",
        "generate_audio",
        "media_upload",
        "media_confirm",
        "media_import_url",
        "job_status",
        "jobs_wait",
        "estimate_image_cost",
        "estimate_video_cost",
        "estimate_audio_cost",
        "balance",
        "models_explore",
        "elements_create",
    }
)

_DISALLOWED_REST_HOSTS: frozenset[str] = frozenset(
    {
        "api.higgsfield.ai",
        "platform.higgsfield.ai",
        "cloud.higgsfield.ai",
    }
)
_DISALLOWED_REST_PATH_FRAGMENTS: tuple[str, ...] = (
    "/v1/",
    "/v2/",
    "/v2v",
    "/video-to-video",
    "/video_to_video",
    "/generations",
    "/rest/",
)
_DISALLOWED_SECRET_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "token",
        "access_token",
        "api_key",
        "apikey",
        "secret",
        "api_secret",
        "key",
        "auth",
        "authorization",
    }
)

_TERMINAL_SUCCESS_STATUSES: frozenset[str] = frozenset(
    {"completed", "complete", "succeeded", "success", "ready", "done", "finished"}
)
_TERMINAL_FAILURE_STATUSES: frozenset[str] = frozenset(
    {
        "failed",
        "error",
        "errored",
        "cancelled",
        "canceled",
        "rejected",
        "expired",
        "timeout",
        "nsfw",
        "ip_detected",
        "lookup_failed",
    }
)
_IN_PROGRESS_STATUSES: frozenset[str] = frozenset(
    {
        "pending",
        "waiting",
        "queued",
        "dna",
        "script",
        "visuals",
        "vision",
        "flow",
        "ip_detect",
        "running",
        "processing",
        "in_progress",
        "generating",
        "rendering",
        "starting",
        "submitted",
        "created",
    }
)
_INPUT_SUBTREE_KEYS: frozenset[str] = frozenset(
    {"params", "prepared_params", "input_check"}
)

_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_UUID_SEARCH_RE = re.compile(
    r"\b([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b"
)
_JOB_ID_TEXT_RE = re.compile(
    r"(?:job[_\s-]?id|jobId|task[_\s-]?id|request[_\s-]?id|generation[_\s-]?id)\s*[:=]\s*['\"]?([A-Za-z0-9._:-]+)",
    re.IGNORECASE,
)
_MEDIA_ID_TEXT_RE = re.compile(
    r"(?:media[_\s-]?id|mediaId)\s*[:=]\s*['\"]?([0-9a-fA-F-]{36}|[A-Za-z0-9._:-]+)",
    re.IGNORECASE,
)
_POLL_AFTER_TEXT_RE = re.compile(
    r"poll[_\s-]?after[_\s-]?seconds\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)

ToolCategory = Literal["anime_cast", "anime_studio", "job_status", "other"]
MediaKind = Literal["image", "video", "audio"]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class HiggsfieldMCPError(RuntimeError):
    """Base error for all Higgsfield MCP client failures."""


class MCPNotConnectedError(HiggsfieldMCPError):
    """Raised when an MCP operation is attempted without an active session."""


class MCPAuthError(HiggsfieldMCPError):
    """Raised when Higgsfield MCP rejects credentials or requires OAuth sign-in."""


class CreditSafetyError(HiggsfieldMCPError):
    """Raised when an operation violates 480p-draft-first credit safety rules."""


class RemakeFailed(HiggsfieldMCPError):
    """The service explicitly rejected a request or reported a terminal generation failure."""


class RemakeDeclined(RemakeFailed):
    """The provider declined the input footage. Never retry this clip."""


class MCPToolNotFoundError(HiggsfieldMCPError):
    """Raised when no discovered MCP tool matches the required category."""


# ---------------------------------------------------------------------------
# Pydantic Models: Tools, Results, GenerationPlan, ModelSpec & ModelCatalog
# ---------------------------------------------------------------------------


class ToolInfo(BaseModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    category: ToolCategory = "other"

    def required_params(self) -> list[str]:
        req = self.input_schema.get("required")
        if isinstance(req, list):
            return [str(item) for item in req]
        return []


class GenerationResult(BaseModel):
    tool_name: str
    job_id: str | None = None
    local_path: str | None = None
    remote_url: str | None = None
    mcp_asset_id: str | None = None
    credits_estimated: float = 0.0
    variants: list[CastVariant] = Field(default_factory=list)
    contact_sheet_path: str | None = None
    source_ref_media_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    raw_response: dict[str, Any] = Field(default_factory=dict)


class GenerationPlan(BaseModel):
    """Immutable generation plan shared identically between quote and execution."""

    kind: MediaKind
    tool_name: str
    model_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    batch_chunks: list[int] = Field(default_factory=lambda: [1])
    total_items: int = 1
    is_draft_finalization: bool = False
    effective_resolution: str | None = None
    effective_duration: int | None = None
    effective_fps: int | None = None
    effective_audio: bool | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def batch_calls(self) -> int:
        return len(self.batch_chunks)


class ModelSpec(BaseModel):
    """Schema-driven capability spec for any live Higgsfield MCP model."""

    model_id: str
    display_name: str
    media_type: Literal["video", "image", "audio", "3d"]
    provider: str = ""
    studio_group: str = ""
    description: str = ""

    resolutions: list[str] = Field(default_factory=list)
    default_resolution: str | None = None
    aspect_ratios: list[str] = Field(default_factory=list)
    fps_options: list[int] = Field(default_factory=list)
    fps_min: int | None = None
    fps_max: int | None = None
    default_fps: int | None = None
    duration_min: float | None = None
    duration_max: float | None = None
    duration_options: list[int] = Field(default_factory=list)
    default_duration: int | None = None

    audio_param: str | None = None
    audio_param_type: Literal["bool", "on_off", "none"] = "none"
    audio_default: bool | None = None

    thinking_levels: list[str] = Field(default_factory=list)
    max_batch: int = 1

    supports_image_references: bool = False
    max_image_references: int = 0
    supports_start_image: bool = False
    supports_end_image: bool = False
    supports_audio_references: bool = False
    supports_video_references: bool = False
    supports_reference_elements: bool = False
    supports_draft_job_id: bool = False
    forbids_start_with_refs: bool = False

    requires_style: bool = False
    styles: list[dict[str, Any]] = Field(default_factory=list)
    creative_controls: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)

    # Capability gating (Codex #9 / Medium #6, #8)
    required_extra_params: list[str] = Field(default_factory=list)
    requires_source_video: bool = False
    requires_source_audio: bool = False
    requires_source_image: bool = False
    supported_in_generic_ui: bool = True
    unsupported_reason: str | None = None

    # Extra live schema metadata
    media_roles: list[str] = Field(default_factory=list)
    mode_options: list[str] = Field(default_factory=list)
    supported_param_names: list[str] = Field(default_factory=list)
    output_formats: list[str] = Field(default_factory=list)
    details_hydrated: bool = False

    def snap_duration(self, requested_s: float | None) -> int | None:
        """Clamp or snap duration_s to exact allowed duration values, or None if unsupported."""
        if requested_s is None:
            return None
        if self.duration_options:
            return min(self.duration_options, key=lambda opt: abs(opt - requested_s))
        if self.duration_min is None and self.duration_max is None:
            return None
        lo = max(1.0, float(self.duration_min or 1.0))
        hi = (
            float(self.duration_max)
            if self.duration_max is not None
            else max(lo, float(requested_s))
        )
        return int(round(max(lo, min(hi, float(requested_s)))))

    def resolve_fps(self, requested_fps: int | None) -> int | None:
        """Return valid FPS ONLY when this model declares generative FPS controls."""
        if self.fps_options:
            if requested_fps is None:
                return (
                    self.default_fps
                    if self.default_fps in self.fps_options
                    else self.fps_options[-1]
                )
            if requested_fps in self.fps_options:
                return requested_fps
            return min(self.fps_options, key=lambda opt: abs(opt - requested_fps))
        if self.fps_min is not None or self.fps_max is not None:
            if requested_fps is None:
                return self.default_fps
            lo = self.fps_min if self.fps_min is not None else requested_fps
            hi = self.fps_max if self.fps_max is not None else requested_fps
            return max(lo, min(hi, int(requested_fps)))
        return None

    def resolve_resolution(
        self,
        requested: str | Resolution | None,
        *,
        prefer_draft: bool = False,
    ) -> str | None:
        """Map a requested resolution onto this model's exact supported options."""
        if not self.resolutions:
            return None
        req_str = (
            requested.value
            if isinstance(requested, Resolution)
            else (str(requested).strip() if requested else "")
        )
        # MiniMax Hailuo: 512 is incompatible with default minimax-2.3 variant!
        usable_res = [
            r
            for r in self.resolutions
            if not (self.model_id == "minimax_hailuo" and r.strip() == "512")
        ] or list(self.resolutions)

        by_lower = {r.lower(): r for r in usable_res}
        if req_str and req_str.lower() in by_lower:
            return by_lower[req_str.lower()]

        if self.media_type == "video":
            if prefer_draft or req_str.lower() == "480p":
                for cand in ("480p", "720p", "768p", "768", "1080p", "1080", "2k"):
                    if cand in by_lower:
                        return by_lower[cand]
                return usable_res[0]
            for cand in ("1080p", "1080", "2k", "4k", "720p"):
                if cand in by_lower:
                    return by_lower[cand]
            return usable_res[-1]

        for cand in ("2k", "1.5k", "1k", "4k"):
            if cand in by_lower:
                return by_lower[cand]
        return self.default_resolution or usable_res[0]

    def resolve_aspect_ratio(self, requested: str | None) -> str | None:
        if not self.aspect_ratios:
            return None
        if requested and requested in self.aspect_ratios:
            return requested
        for fallback in ("16:9", "auto", "1:1"):
            if fallback in self.aspect_ratios:
                return fallback
        return self.aspect_ratios[0]

    def format_audio_value(self, enable_audio: bool) -> tuple[str, Any] | None:
        if not self.audio_param or self.audio_param_type == "none":
            return None
        if self.audio_param_type == "on_off":
            return (self.audio_param, "on" if enable_audio else "off")
        return (self.audio_param, bool(enable_audio))

    def primary_image_ref_role(self) -> str | None:
        if self.supports_image_references and "image_references" in self.media_roles:
            return "image_references"
        if "image" in self.media_roles:
            return "image"
        if self.supports_image_references:
            return "image_references"
        if self.supports_start_image:
            return "start_image"
        return None


class ModelCatalog(BaseModel):
    """Full multi-studio Higgsfield MCP model catalog keyed by (media_type, model_id)."""

    video_models: list[ModelSpec] = Field(default_factory=list)
    image_models: list[ModelSpec] = Field(default_factory=list)
    audio_models: list[ModelSpec] = Field(default_factory=list)
    fetched_at: str | None = None
    source: Literal["live", "cache", "fallback"] = "fallback"

    def video_by_id(self) -> dict[str, ModelSpec]:
        return {m.model_id: m for m in self.video_models}

    def image_by_id(self) -> dict[str, ModelSpec]:
        return {m.model_id: m for m in self.image_models}

    def audio_by_id(self) -> dict[str, ModelSpec]:
        return {m.model_id: m for m in self.audio_models}

    def get_model(
        self,
        model_id: str,
        media_type: Literal["video", "image", "audio", "3d"] | None = None,
    ) -> ModelSpec | None:
        """Media-type-scoped lookup (prevents image `auto` resolving to video `auto`)."""
        if not model_id:
            return None
        buckets: list[tuple[dict[str, ModelSpec], list[ModelSpec]]]
        if media_type == "video":
            buckets = [(self.video_by_id(), self.video_models)]
        elif media_type == "image":
            buckets = [(self.image_by_id(), self.image_models)]
        elif media_type == "audio":
            buckets = [(self.audio_by_id(), self.audio_models)]
        else:
            buckets = [
                (self.video_by_id(), self.video_models),
                (self.image_by_id(), self.image_models),
                (self.audio_by_id(), self.audio_models),
            ]

        for mapping, _ in buckets:
            if model_id in mapping:
                return mapping[model_id]
        mid_l = model_id.strip().lower()
        for _, lst in buckets:
            for m in lst:
                if m.model_id.lower() == mid_l:
                    return m
        return None

    def generic_video_models(self) -> list[ModelSpec]:
        return [m for m in self.video_models if m.supported_in_generic_ui]

    def generic_image_models(self) -> list[ModelSpec]:
        return [m for m in self.image_models if m.supported_in_generic_ui]

    def generic_audio_models(self) -> list[ModelSpec]:
        return [m for m in self.audio_models if m.supported_in_generic_ui]

    def featured_video_models(self) -> list[ModelSpec]:
        by_id = self.video_by_id()
        out = [
            by_id[mid]
            for mid in FEATURED_VIDEO_MODEL_IDS
            if mid in by_id and by_id[mid].supported_in_generic_ui
        ]
        return out or self.generic_video_models()[:12]

    def featured_image_models(self) -> list[ModelSpec]:
        by_id = self.image_by_id()
        out = [
            by_id[mid]
            for mid in FEATURED_IMAGE_MODEL_IDS
            if mid in by_id and by_id[mid].supported_in_generic_ui
        ]
        return out or self.generic_image_models()[:12]

    def featured_audio_models(self) -> list[ModelSpec]:
        by_id = self.audio_by_id()
        out = [
            by_id[mid]
            for mid in FEATURED_AUDIO_MODEL_IDS
            if mid in by_id and by_id[mid].supported_in_generic_ui
        ]
        return out or self.generic_audio_models()[:12]

    def search_models(
        self,
        query: str = "",
        media_type: Literal["video", "image", "audio", "3d"] | None = None,
        *,
        include_unsupported: bool = False,
    ) -> list[ModelSpec]:
        pools: list[ModelSpec] = []
        if media_type in (None, "video"):
            pools.extend(self.video_models)
        if media_type in (None, "image"):
            pools.extend(self.image_models)
        if media_type in (None, "audio"):
            pools.extend(self.audio_models)
        if not include_unsupported:
            pools = [m for m in pools if m.supported_in_generic_ui]
        q = query.strip().lower()
        if not q:
            return pools
        tokens = [tok for tok in q.split() if tok]
        results: list[ModelSpec] = []
        for m in pools:
            hay = " ".join(
                [m.model_id, m.display_name, m.provider, m.studio_group, m.description]
            ).lower()
            if all(tok in hay for tok in tokens):
                results.append(m)
        return results


def _infer_studio_group(model_id: str, media_type: str, provider: str) -> str:
    mid = model_id.lower()
    if "animation_studio" in mid:
        return "Anime Studio"
    if "cinematic_studio" in mid or "soul" in mid:
        return "Cinema Studio"
    if "seedance" in mid or mid == "auto":
        return "Seedance Omni" if media_type == "video" else "Auto Image"
    if "kling" in mid:
        return "Kling Studio"
    if "flux" in mid:
        return "FLUX Studio"
    if "veo" in mid or "nano_banana" in mid or "gemini" in mid:
        return "Google Studio"
    if "wan" in mid:
        return "Wan Studio"
    if "gpt_image" in mid:
        return "OpenAI Image"
    if "seedream" in mid:
        return "Seedream Studio"
    if "ideogram" in mid:
        return "Ideogram"
    if "elevenlabs" in mid or media_type == "audio":
        return "Audio Studio"
    if "marketing" in mid or "ad_" in mid:
        return "Marketing Studio"
    if "videoshop" in mid:
        return "Editing Room"
    return provider or media_type.title()


def _parse_max_refs_for_role(desc: str, role: str, default_val: int = 10) -> int:
    """Parse role-specific image reference limit from combined media descriptions."""
    # Split pipe-delimited role clauses so we read only the matching role's limit
    segment = desc
    for clause in desc.split("|"):
        if role in clause.lower():
            segment = clause
            break
    if re.search(r"\b(?:one|single|1)\s+(?:image|picture|photo|source)\b", segment, re.I):
        return 1
    m = re.search(r"(?:max|up to|at most)\s+(\d+)", segment, re.I)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    word_map = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "seven": 7,
        "nine": 9,
        "ten": 10,
        "fourteen": 14,
        "sixteen": 16,
    }
    for word, val in word_map.items():
        if re.search(rf"(?:up to|at most)\s+{word}\b", segment, re.I):
            return val
    return default_val


def _normalize_control_option(item: Any) -> dict[str, Any] | None:
    """Preserve FULL creative control option metadata (id, name, value, params, prompt_token)."""
    if isinstance(item, str) and item.strip():
        s = item.strip()
        return {"id": s, "name": s, "value": s, "params": {}, "prompt_token": None}
    if not isinstance(item, dict):
        return None
    name = str(item.get("name") or item.get("label") or item.get("id") or item.get("key") or "")
    params_dict = item.get("params") if isinstance(item.get("params"), dict) else {}
    prompt_token = item.get("prompt_token")
    # Derive canonical option ID from explicit id/key or nested params payload
    opt_id = str(item.get("id") or item.get("key") or item.get("value") or "")
    if not opt_id and params_dict:
        # Extract leaf value (e.g. {"style": {"source": "higgsfield", "id": "retro90"}} -> "retro90")
        for pv in params_dict.values():
            if isinstance(pv, dict) and pv.get("id"):
                opt_id = str(pv["id"])
                break
            if isinstance(pv, str) and pv and pv != "preset":
                opt_id = pv
                break
    if not opt_id and isinstance(prompt_token, str) and prompt_token:
        opt_id = prompt_token
    if not opt_id:
        opt_id = name
    if not opt_id and not name:
        return None
    return {
        "id": opt_id,
        "name": name or opt_id,
        "value": item.get("value", opt_id),
        "params": dict(params_dict),
        "prompt_token": str(prompt_token) if prompt_token else None,
        "raw": dict(item),
    }


def _model_spec_from_live_dict(
    raw: dict[str, Any], media_type_hint: Literal["video", "image", "audio", "3d"]
) -> ModelSpec:
    """Build a normalized, capability-gated ModelSpec from a live `models_explore` item."""
    mid = str(raw.get("id") or "")
    name = str(raw.get("name") or mid)
    provider = str(raw.get("provider_name") or "")
    out_type = str(raw.get("output_type") or media_type_hint)
    media_type: Literal["video", "image", "audio", "3d"] = (
        out_type if out_type in ("video", "image", "audio", "3d") else media_type_hint  # type: ignore[assignment]
    )
    desc = str(raw.get("description") or "")

    raw_params = raw.get("parameters") if isinstance(raw.get("parameters"), list) else []
    params_by_name: dict[str, dict[str, Any]] = {
        str(p["name"]): p for p in raw_params if isinstance(p, dict) and p.get("name")
    }

    # Detect extra required parameters not auto-supplied by generic generation
    required_extra_params: list[str] = []
    for pname, pdef in params_by_name.items():
        if str(pdef.get("required") or "").lower() == "required":
            if pname not in _AUTO_SUPPLIED_REQUIRED_PARAMS:
                required_extra_params.append(pname)

    res_p = params_by_name.get("resolution") or {}
    resolutions = [str(x) for x in (res_p.get("options") or [])]
    default_res = str(res_p["default"]) if res_p.get("default") is not None else None

    aspect_ratios = [str(x) for x in (raw.get("aspect_ratios") or [])]

    fps_p = params_by_name.get("fps") or {}
    fps_opts_raw = fps_p.get("options") or []
    fps_options = [int(x) for x in fps_opts_raw if isinstance(x, (int, float))]
    fps_min = int(fps_p["min"]) if isinstance(fps_p.get("min"), (int, float)) else None
    fps_max = int(fps_p["max"]) if isinstance(fps_p.get("max"), (int, float)) else None
    default_fps = (
        int(fps_p["default"])
        if isinstance(fps_p.get("default"), (int, float))
        else None
    )

    dur_p = params_by_name.get("duration") or {}
    dur_opts_raw = dur_p.get("options") or []
    duration_options = [int(x) for x in dur_opts_raw if isinstance(x, (int, float))]
    raw_dmin = dur_p.get("min")
    dur_min = float(raw_dmin) if isinstance(raw_dmin, (int, float)) else None
    dur_max = float(dur_p["max"]) if isinstance(dur_p.get("max"), (int, float)) else None
    # Preserve Wan 3.0's documented 2s floor when API encodes `-1` auto sentinel
    if dur_min is not None and dur_min <= 0:
        dur_min = 2.0 if mid.lower().startswith("wan3_0") else 1.0
    default_dur = (
        int(dur_p["default"])
        if isinstance(dur_p.get("default"), (int, float)) and dur_p["default"] > 0
        else None
    )

    audio_param: str | None = None
    audio_param_type: Literal["bool", "on_off", "none"] = "none"
    audio_default: bool | None = None
    for cand in ("sound", "generate_audio", "audio", "with_audio"):
        if cand in params_by_name:
            ap = params_by_name[cand]
            audio_param = cand
            opts_l = [str(x).lower() for x in (ap.get("options") or [])]
            if "on" in opts_l and "off" in opts_l:
                audio_param_type = "on_off"
                audio_default = str(ap.get("default", "on")).lower() == "on"
            else:
                audio_param_type = "bool"
                audio_default = bool(ap.get("default", True))
            break

    th_p = params_by_name.get("thinking_level") or {}
    thinking_levels = [str(x).lower() for x in (th_p.get("options") or [])]

    bs_p = params_by_name.get("batch_size") or params_by_name.get("count") or {}
    max_batch = (
        int(bs_p["max"])
        if isinstance(bs_p.get("max"), (int, float)) and bs_p["max"] >= 1
        else 1
    )

    mode_p = params_by_name.get("mode") or {}
    mode_options = [str(x) for x in (mode_p.get("options") or [])]

    fmt_p = params_by_name.get("output_format") or {}
    output_formats = [str(x) for x in (fmt_p.get("options") or [])]

    media_roles: list[str] = []
    max_img_refs = 0
    forbids_start_with_refs = False
    for md in raw.get("medias") or []:
        if not isinstance(md, dict):
            continue
        roles = [str(r) for r in (md.get("roles") or [])]
        for r in roles:
            if r not in media_roles:
                media_roles.append(r)
        md_desc = str(md.get("description") or "")
        if "cannot be combined with reference media" in md_desc.lower() or (
            "cannot be combined with start_image" in md_desc.lower()
        ):
            forbids_start_with_refs = True
        if "image_references" in roles:
            max_img_refs = max(
                max_img_refs,
                _parse_max_refs_for_role(md_desc, "image_references", 10),
            )
        elif "image" in roles:
            max_img_refs = max(
                max_img_refs, _parse_max_refs_for_role(md_desc, "image", 1)
            )

    supports_img_refs = ("image_references" in media_roles) or ("image" in media_roles)
    if supports_img_refs and max_img_refs == 0:
        max_img_refs = 1 if "image" in media_roles and "image_references" not in media_roles else 10
    if mid == "image_background_remover":
        max_img_refs = 1

    ref_el = raw.get("reference_elements")
    supports_ref_el = bool(isinstance(ref_el, dict) and ref_el.get("supported"))
    supports_draft = "draft_job_id" in params_by_name

    style_p = params_by_name.get("style") or {}
    requires_style = str(style_p.get("required") or "").lower() == "required"

    # Capability gating classification
    roles_set = set(media_roles)
    requires_source_video = False
    requires_source_audio = False
    requires_source_image = False
    supported_in_generic_ui = True
    unsupported_reason: str | None = None

    if media_type == "video":
        if "input_video" in roles_set or (
            roles_set and roles_set <= _VIDEO_POSTFX_ONLY_ROLES
        ):
            requires_source_video = True
        if "input_audio" in roles_set:
            requires_source_audio = True
        if mid in _WORKFLOW_RESTRICTED_VIDEO_MODELS:
            supported_in_generic_ui = False
            if "realtor_studio" in mid:
                unsupported_reason = "Restricted to Property Studio workflow."
            else:
                requires_source_video = True
                unsupported_reason = "Requires source video/post-FX editing workflow."
        elif required_extra_params:
            supported_in_generic_ui = False
            unsupported_reason = (
                f"Requires specialized params: {', '.join(required_extra_params)}"
            )
        elif requires_source_video or requires_source_audio:
            supported_in_generic_ui = False
            unsupported_reason = "Requires source video/audio input (post-FX model)."
    elif media_type == "image":
        if mid in _WORKFLOW_RESTRICTED_IMAGE_MODELS:
            requires_source_image = True
            supported_in_generic_ui = False
            unsupported_reason = (
                "Restricted to Property Studio workflow."
                if "realtor_studio" in mid
                else "Requires image editing/upscale/post-FX workflow."
            )
        elif required_extra_params:
            supported_in_generic_ui = False
            unsupported_reason = (
                f"Requires specialized params: {', '.join(required_extra_params)}"
            )
    elif media_type == "audio":
        if mid in {"audio_dubbing", "realtor_studio_voice"} or required_extra_params:
            supported_in_generic_ui = False
            unsupported_reason = (
                f"Requires specialized params: {', '.join(required_extra_params)}"
                if required_extra_params
                else "Workflow-restricted audio model."
            )

    # Preserve FULL creative_controls metadata (id, name, params, prompt_token)
    styles: list[dict[str, Any]] = []
    creative_controls: dict[str, list[dict[str, Any]]] = {}
    hydrated = False
    for cc in raw.get("creative_controls") or []:
        if not isinstance(cc, dict) or not cc.get("key"):
            continue
        ckey = str(cc["key"])
        opts_raw = cc.get("options") or cc.get("items") or cc.get("values") or []
        parsed_opts: list[dict[str, Any]] = []
        for item in opts_raw:
            norm = _normalize_control_option(item)
            if norm is not None:
                parsed_opts.append(norm)
        if parsed_opts:
            hydrated = True
            creative_controls[ckey] = parsed_opts
            if ckey == "style":
                styles = parsed_opts

    return ModelSpec(
        model_id=mid,
        display_name=name,
        media_type=media_type,
        provider=provider,
        studio_group=_infer_studio_group(mid, media_type, provider),
        description=desc,
        resolutions=resolutions,
        default_resolution=default_res,
        aspect_ratios=aspect_ratios,
        fps_options=fps_options,
        fps_min=fps_min,
        fps_max=fps_max,
        default_fps=default_fps,
        duration_min=dur_min,
        duration_max=dur_max,
        duration_options=duration_options,
        default_duration=default_dur,
        audio_param=audio_param,
        audio_param_type=audio_param_type,
        audio_default=audio_default,
        thinking_levels=thinking_levels,
        max_batch=max_batch,
        supports_image_references=supports_img_refs,
        max_image_references=max_img_refs,
        supports_start_image="start_image" in media_roles,
        supports_end_image="end_image" in media_roles,
        supports_audio_references="audio_references" in media_roles,
        supports_video_references="video_references" in media_roles,
        supports_reference_elements=supports_ref_el,
        supports_draft_job_id=supports_draft,
        forbids_start_with_refs=forbids_start_with_refs,
        requires_style=requires_style,
        styles=styles,
        creative_controls=creative_controls,
        required_extra_params=required_extra_params,
        requires_source_video=requires_source_video,
        requires_source_audio=requires_source_audio,
        requires_source_image=requires_source_image,
        supported_in_generic_ui=supported_in_generic_ui,
        unsupported_reason=unsupported_reason,
        media_roles=media_roles,
        mode_options=mode_options,
        supported_param_names=list(params_by_name.keys()),
        output_formats=output_formats,
        details_hydrated=hydrated,
    )


def build_fallback_catalog() -> ModelCatalog:
    """Return an offline-ready catalog seeded with exact live schemas from #54."""
    anime_styles_seed: list[dict[str, Any]] = [
        {"id": "retro90", "name": "1990s Retro Cel", "params": {"style": {"source": "higgsfield", "id": "retro90"}}},
        {"id": "modern_tv", "name": "Modern TV Anime", "params": {"style": {"source": "higgsfield", "id": "modern_tv"}}},
        {"id": "shoujo", "name": "Shoujo", "params": {"style": {"source": "higgsfield", "id": "shoujo"}}},
        {"id": "shounen", "name": "Shounen Action", "params": {"style": {"source": "higgsfield", "id": "shounen"}}},
        {"id": "seinen", "name": "Realistic Seinen", "params": {"style": {"source": "higgsfield", "id": "seinen"}}},
        {"id": "film", "name": "Hand-Drawn Anime Film", "params": {"style": {"source": "higgsfield", "id": "film"}}},
        {"id": "neon80", "name": "1980s Retro Sci-Fi", "params": {"style": {"source": "higgsfield", "id": "neon80"}}},
        {"id": "indie", "name": "Indie Animation", "params": {"style": {"source": "higgsfield", "id": "indie"}}},
        {"id": "mekha", "name": "Mekha", "params": {"style": {"source": "higgsfield", "id": "mekha"}}},
        {"id": "darksak", "name": "Dark Sakuga", "params": {"style": {"source": "higgsfield", "id": "darksak"}}},
    ]

    video_models = [
        ModelSpec(
            model_id="animation_studio_video",
            display_name="Anime Studio",
            media_type="video",
            provider="Higgsfield",
            studio_group="Anime Studio",
            description="Hand-drawn multi-shot anime studio with 92 styles, 20 palettes, 8/12/16/24 FPS, 480p draft -> 1080p final.",
            resolutions=["480p", "1080p"],
            default_resolution="480p",
            aspect_ratios=["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
            fps_options=[8, 12, 16, 24],
            default_fps=24,
            duration_min=3.0,
            duration_max=45.0,
            default_duration=10,
            audio_param="sound",
            audio_param_type="bool",
            audio_default=True,
            max_batch=4,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_draft_job_id=True,
            forbids_start_with_refs=True,
            styles=anime_styles_seed,
            media_roles=["start_image", "end_image", "image_references"],
            supported_param_names=[
                "style", "palette", "tempo", "direction", "language",
                "fps", "sound", "duration", "resolution", "batch_size", "draft_job_id",
            ],
        ),
        ModelSpec(
            model_id="cinematic_studio_video_4_0",
            display_name="Cinema Studio 4.0",
            media_type="video",
            provider="Higgsfield",
            studio_group="Cinema Studio",
            description="Flagship cinema studio with 35mm/8mm cameras, anamorphic lenses, 33 camera moves, 50 film palettes, and multimodal refs.",
            resolutions=["480p", "720p", "1080p"],
            default_resolution="720p",
            aspect_ratios=["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=4.0,
            duration_max=30.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            supports_reference_elements=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            mode_options=["t2v", "omni_reference", "video_edit", "video_extension"],
            supported_param_names=[
                "mode", "duration", "resolution", "generate_audio", "bitrate_mode",
                "era_id", "camera_model_id", "camera_lens_id", "camera_aperture_id",
                "pacing_id", "genre_id", "light", "light_id", "color_palette",
            ],
        ),
        ModelSpec(
            model_id="seedance_2_6",
            display_name="Seedance 2.6",
            media_type="video",
            provider="Bytedance",
            studio_group="Seedance Omni",
            description="Bytedance Seedance 2.6 multimodal omni-reference video up to 4K with native audio.",
            resolutions=["720p", "1080p", "4k"],
            default_resolution="720p",
            aspect_ratios=["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=4.0,
            duration_max=30.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            supports_reference_elements=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            mode_options=["t2v", "omni_reference", "video_edit", "video_extension"],
            supported_param_names=["mode", "duration", "resolution", "generate_audio", "bitrate_mode"],
        ),
        ModelSpec(
            model_id="auto",
            display_name="Auto (Seedance 2.6)",
            media_type="video",
            provider="Bytedance",
            studio_group="Seedance Omni",
            description="Default Higgsfield video model (Seedance 2.6).",
            resolutions=["720p", "1080p", "4k"],
            default_resolution="720p",
            aspect_ratios=["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=4.0,
            duration_max=30.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            supports_reference_elements=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            mode_options=["t2v", "omni_reference", "video_edit", "video_extension"],
            supported_param_names=["mode", "duration", "resolution", "generate_audio", "bitrate_mode"],
        ),
        ModelSpec(
            model_id="seedance_2_5",
            display_name="Seedance 2.5",
            media_type="video",
            provider="Bytedance",
            studio_group="Seedance Omni",
            description="Bytedance Seedance 2.5 omni-reference video with 480p draft -> 4K finalization.",
            resolutions=["480p", "720p", "1080p", "4k"],
            default_resolution="720p",
            aspect_ratios=["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=4.0,
            duration_max=30.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            supports_reference_elements=True,
            supports_draft_job_id=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            mode_options=["t2v", "omni_reference", "video_edit", "video_extension"],
            supported_param_names=["mode", "duration", "resolution", "generate_audio", "draft", "draft_job_id"],
        ),
        ModelSpec(
            model_id="kling_4_5_preview",
            display_name="Kling 4.5 Preview",
            media_type="video",
            provider="Kling",
            studio_group="Kling Studio",
            description="Kling 4.5 long-form 3..45s multi-shot video with 480p draft -> 1080p final.",
            resolutions=["480p", "1080p"],
            default_resolution="1080p",
            aspect_ratios=["21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "auto"],
            duration_min=3.0,
            duration_max=45.0,
            default_duration=10,
            max_batch=4,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_draft_job_id=True,
            forbids_start_with_refs=True,
            media_roles=["start_image", "end_image", "image_references"],
            supported_param_names=["duration", "resolution", "draft", "draft_job_id", "prompt_mode", "batch_size"],
        ),
        ModelSpec(
            model_id="kling4_0",
            display_name="Kling 4.0",
            media_type="video",
            provider="Kling",
            studio_group="Kling Studio",
            description="Kling 4.0 cinema video up to 4K with reference-to-video and HDR support.",
            resolutions=["720p", "1080p", "4k"],
            default_resolution="1080p",
            aspect_ratios=["21:9", "16:9", "9:16", "1:1", "auto"],
            duration_min=3.0,
            duration_max=30.0,
            default_duration=10,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_video_references=True,
            supports_reference_elements=True,
            media_roles=["start_image", "end_image", "image_references", "video_references"],
            mode_options=["text-to-video", "image-to-video", "reference-to-video", "video-edit"],
            supported_param_names=["mode", "resolution", "dynamic_range", "duration"],
        ),
        ModelSpec(
            model_id="kling3_0",
            display_name="Kling v3.0",
            media_type="video",
            provider="Kling",
            studio_group="Kling Studio",
            description="Kling v3.0 image/frame-to-video with native audio (`on`/`off`).",
            aspect_ratios=["16:9", "9:16", "1:1"],
            duration_min=3.0,
            duration_max=15.0,
            default_duration=5,
            audio_param="sound",
            audio_param_type="on_off",
            audio_default=True,
            supports_start_image=True,
            supports_end_image=True,
            supports_reference_elements=True,
            media_roles=["start_image", "end_image"],
            mode_options=["std", "pro", "4k"],
            supported_param_names=["duration", "mode", "sound"],
        ),
        ModelSpec(
            model_id="flux_3_video",
            display_name="FLUX 3 Video",
            media_type="video",
            provider="Black Forest Labs",
            studio_group="FLUX Studio",
            description="Black Forest Labs FLUX 3 Video up to 4K with native audio.",
            resolutions=["720p", "1080p", "2k", "4k"],
            default_resolution="720p",
            aspect_ratios=["auto", "21:9", "2:1", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=5.0,
            duration_max=20.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_video_references=True,
            media_roles=["start_image", "end_image", "image_references", "video_references"],
            supported_param_names=["duration", "resolution", "generate_audio"],
        ),
        ModelSpec(
            model_id="happy_wan",
            display_name="Happy Wan",
            media_type="video",
            provider="Falcon",
            studio_group="Wan Studio",
            description="Long-form 2..45s multimodal reference video with native audio.",
            resolutions=["480p", "720p", "1080p"],
            default_resolution="720p",
            aspect_ratios=["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=2.0,
            duration_max=45.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=50,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            supports_reference_elements=True,
            forbids_start_with_refs=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            mode_options=["generate", "video_edit", "video_extend"],
            supported_param_names=["mode", "duration", "resolution", "generate_audio"],
        ),
        ModelSpec(
            model_id="wan3_0",
            display_name="Wan 3.0",
            media_type="video",
            provider="Wan",
            studio_group="Wan Studio",
            description="Wan 3.0 multimodal video generation (2..30s) with native audio.",
            resolutions=["480p", "720p", "1080p"],
            default_resolution="720p",
            aspect_ratios=["auto", "16:9", "9:16", "1:1", "4:3", "3:4"],
            duration_min=2.0,
            duration_max=30.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            forbids_start_with_refs=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            supported_param_names=["duration", "resolution", "generate_audio", "enable_thinking"],
        ),
        ModelSpec(
            model_id="veo3_1",
            display_name="Google Veo 3.1",
            media_type="video",
            provider="Google",
            studio_group="Google Studio",
            description="Google Veo 3.1 high-fidelity 4/6/8s video generation.",
            aspect_ratios=["16:9", "9:16"],
            duration_options=[4, 6, 8],
            default_duration=8,
            supports_start_image=True,
            media_roles=["start_image"],
            supported_param_names=["duration", "quality", "variant"],
        ),
        ModelSpec(
            model_id="veo3_1_lite",
            display_name="Google Veo 3.1 Lite",
            media_type="video",
            provider="Google",
            studio_group="Google Studio",
            description="Google Veo 3.1 Lite fast 4/6/8s video with optional native audio.",
            aspect_ratios=["16:9", "9:16", "auto"],
            duration_options=[4, 6, 8],
            default_duration=8,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=False,
            supports_start_image=True,
            supports_end_image=True,
            media_roles=["start_image", "end_image"],
            supported_param_names=["duration", "generate_audio"],
        ),
        ModelSpec(
            model_id="magi_2",
            display_name="MAGI-2",
            media_type="video",
            provider="Sand AI",
            studio_group="Sand AI",
            description="Sand AI MAGI-2 1080p 4..30s video with native audio and multimodal refs.",
            resolutions=["1080p"],
            default_resolution="1080p",
            aspect_ratios=["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=4.0,
            duration_max=30.0,
            default_duration=5,
            audio_param="generate_audio",
            audio_param_type="bool",
            audio_default=True,
            supports_image_references=True,
            max_image_references=10,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            supports_reference_elements=True,
            forbids_start_with_refs=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            supported_param_names=["duration", "resolution", "generate_audio", "enhance_prompt"],
        ),
        ModelSpec(
            model_id="minimax_h3",
            display_name="MiniMax H3",
            media_type="video",
            provider="MiniMax",
            studio_group="MiniMax",
            description="MiniMax H3 2K 4..15s multimodal reference video.",
            resolutions=["2K"],
            default_resolution="2K",
            aspect_ratios=["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
            duration_min=4.0,
            duration_max=15.0,
            default_duration=5,
            max_batch=4,
            supports_image_references=True,
            max_image_references=9,
            supports_start_image=True,
            supports_end_image=True,
            supports_audio_references=True,
            supports_video_references=True,
            supports_reference_elements=True,
            media_roles=["start_image", "end_image", "image_references", "video_references", "audio_references"],
            supported_param_names=["duration", "resolution", "batch_size"],
        ),
        ModelSpec(
            model_id="grok_video_v15",
            display_name="Grok Video 1.5",
            media_type="video",
            provider="xAI",
            studio_group="xAI",
            description="xAI Grok Video 1.5 2..15s video with image & audio refs.",
            resolutions=["480p", "720p", "1080p"],
            default_resolution="720p",
            duration_min=2.0,
            duration_max=15.0,
            default_duration=5,
            supports_image_references=True,
            max_image_references=7,
            supports_start_image=True,
            supports_audio_references=True,
            supports_reference_elements=True,
            media_roles=["start_image", "image_references", "audio_references"],
            supported_param_names=["resolution", "duration"],
        ),
    ]

    image_models = [
        ModelSpec(
            model_id="nano_banana_3",
            display_name="Nano Banana 3",
            media_type="image",
            provider="Google",
            studio_group="Google Studio",
            description="Google Nano Banana 3 up to 8K with thinking_level (minimal/medium/high), batch 1..4, and up to 14 image refs.",
            resolutions=["1k", "2k", "4k", "8k"],
            default_resolution="2k",
            aspect_ratios=["auto", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "5:4", "9:16", "16:9", "21:9"],
            thinking_levels=["minimal", "medium", "high"],
            max_batch=4,
            supports_image_references=True,
            max_image_references=14,
            supports_video_references=True,
            supports_reference_elements=True,
            media_roles=["image_references", "video_references", "mask"],
            output_formats=["png", "jpg", "webp", "svg"],
            supported_param_names=["resolution", "output_format", "background", "thinking_level", "batch_size"],
        ),
        ModelSpec(
            model_id="auto",
            display_name="Auto (Image)",
            media_type="image",
            provider="Higgsfield",
            studio_group="Auto Image",
            description="Server-picked default image model (1k..8k, batch 1..4, thinking_level).",
            resolutions=["1k", "2k", "4k", "8k"],
            default_resolution="2k",
            aspect_ratios=["auto", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "5:4", "9:16", "16:9", "21:9"],
            thinking_levels=["minimal", "medium", "high"],
            max_batch=4,
            supports_image_references=True,
            max_image_references=14,
            supports_video_references=True,
            media_roles=["image_references", "video_references", "mask"],
            output_formats=["png", "jpg", "webp"],
            supported_param_names=["resolution", "output_format", "thinking_level", "batch_size"],
        ),
        ModelSpec(
            model_id="animation_studio_image",
            display_name="Anime Cast",
            media_type="image",
            provider="Higgsfield",
            studio_group="Anime Studio",
            description="Official Anime Studio character turnaround sheet with 92 curated anime styles.",
            resolutions=["1k", "2k", "4k"],
            default_resolution="2k",
            max_batch=4,
            supports_image_references=True,
            max_image_references=5,
            requires_style=True,
            styles=anime_styles_seed,
            media_roles=["image_references"],
            supported_param_names=["style", "character", "batch_size", "resolution", "reference_focus"],
        ),
        ModelSpec(
            model_id="animation_studio_location",
            display_name="Anime Locations",
            media_type="image",
            provider="Higgsfield",
            studio_group="Anime Studio",
            description="Official Anime Studio background & location sheet with 92 anime styles.",
            resolutions=["1k", "2k", "4k"],
            default_resolution="2k",
            max_batch=4,
            supports_image_references=True,
            max_image_references=5,
            requires_style=True,
            styles=anime_styles_seed,
            media_roles=["image_references"],
            supported_param_names=["style", "batch_size", "resolution", "reference_focus"],
        ),
        ModelSpec(
            model_id="animation_studio_prop",
            display_name="Anime Props",
            media_type="image",
            provider="Higgsfield",
            studio_group="Anime Studio",
            description="Official Anime Studio mechanical/object prop sheet with 92 anime styles.",
            resolutions=["1k", "2k", "4k"],
            default_resolution="2k",
            max_batch=4,
            supports_image_references=True,
            max_image_references=5,
            requires_style=True,
            styles=anime_styles_seed,
            media_roles=["image_references"],
            supported_param_names=["style", "batch_size", "resolution", "reference_focus"],
        ),
        ModelSpec(
            model_id="cinematic_studio_2_5",
            display_name="Cinema Studio Image 2.5",
            media_type="image",
            provider="Higgsfield",
            studio_group="Cinema Studio",
            description="Cinema Studio 2.5 photorealistic stills up to 4K.",
            resolutions=["1k", "2k", "4k"],
            default_resolution="2k",
            aspect_ratios=["1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "5:4", "16:9", "9:16", "21:9"],
            supports_image_references=True,
            max_image_references=1,
            supports_reference_elements=True,
            media_roles=["image"],
            supported_param_names=["resolution"],
        ),
        ModelSpec(
            model_id="soul_2",
            display_name="Higgsfield Soul 2.0",
            media_type="image",
            provider="Higgsfield",
            studio_group="Cinema Studio",
            description="Higgsfield Soul 2.0 editorial/photorealistic portrait & character photography.",
            aspect_ratios=["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"],
            supports_image_references=True,
            max_image_references=1,
            media_roles=["image"],
            supported_param_names=["quality", "style_id", "soul_id"],
        ),
        ModelSpec(
            model_id="gpt_image_2_6",
            display_name="GPT Image 2.6",
            media_type="image",
            provider="OpenAI",
            studio_group="OpenAI Image",
            description="OpenAI GPT Image 2.6 up to 4K with batch 1..4 and up to 16 image refs.",
            resolutions=["1k", "2k", "4k"],
            default_resolution="2k",
            aspect_ratios=["auto", "1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9"],
            max_batch=4,
            supports_image_references=True,
            max_image_references=16,
            supports_reference_elements=True,
            media_roles=["image_references"],
            output_formats=["png", "jpeg", "webp"],
            supported_param_names=["quality", "resolution", "background", "batch_size", "output_format"],
        ),
        ModelSpec(
            model_id="flux_3_1_image",
            display_name="FLUX 3.1 Image",
            media_type="image",
            provider="Black Forest Labs",
            studio_group="FLUX Studio",
            description="BFL FLUX 3.1 Image up to 4K with batch 1..4 and up to 10 image refs.",
            resolutions=["1k", "2k", "4k"],
            default_resolution="2k",
            aspect_ratios=["auto", "21:9", "16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16"],
            max_batch=4,
            supports_image_references=True,
            max_image_references=10,
            supports_reference_elements=True,
            media_roles=["image_references", "mask"],
            mode_options=["fast", "quality"],
            output_formats=["jpeg", "png"],
            supported_param_names=["mode", "resolution", "output_format", "batch_size"],
        ),
        ModelSpec(
            model_id="seedream_5_5",
            display_name="Seedream 5.5",
            media_type="image",
            provider="Bytedance",
            studio_group="Seedream Studio",
            description="Bytedance Seedream 5.5 high-detail image generation up to 4K.",
            resolutions=["1k", "1.5k", "2k", "4k"],
            default_resolution="2k",
            aspect_ratios=["auto", "1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "21:9"],
            supports_image_references=True,
            max_image_references=10,
            supports_reference_elements=True,
            media_roles=["image_references"],
            supported_param_names=["resolution", "background"],
        ),
        ModelSpec(
            model_id="kling_image_4_0",
            display_name="Kling Image 4.0",
            media_type="image",
            provider="Kling",
            studio_group="Kling Studio",
            description="Kling Image 4.0 2K..8K with up to 10 image refs.",
            resolutions=["2k", "4k", "8k"],
            default_resolution="2k",
            aspect_ratios=["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"],
            supports_image_references=True,
            max_image_references=10,
            supports_reference_elements=True,
            media_roles=["image_references"],
            supported_param_names=["result_type", "resolution"],
        ),
        ModelSpec(
            model_id="ideogram_4_6",
            display_name="Ideogram 4.6",
            media_type="image",
            provider="Ideogram",
            studio_group="Ideogram",
            description="Ideogram 4.6 typography & graphic design image generation (2K/4K, batch 1..4).",
            resolutions=["2k", "4k"],
            default_resolution="2k",
            aspect_ratios=["auto", "1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9"],
            max_batch=4,
            supports_image_references=True,
            max_image_references=5,
            media_roles=["image_references", "mask"],
            supported_param_names=["quality", "batch_size", "resolution", "magic_prompt", "background"],
        ),
        ModelSpec(
            model_id="minimax_h3_image",
            display_name="MiniMax H3 Image",
            media_type="image",
            provider="MiniMax",
            studio_group="MiniMax",
            description="MiniMax H3 Image up to 4K with batch 1..4 and up to 16 image refs.",
            resolutions=["1k", "2k", "4k"],
            default_resolution="2k",
            max_batch=4,
            supports_image_references=True,
            max_image_references=16,
            supports_reference_elements=True,
            media_roles=["image_references"],
            supported_param_names=["resolution", "batch_size"],
        ),
    ]

    audio_models = [
        ModelSpec(
            model_id="elevenlabs_v4",
            display_name="Eleven v4",
            media_type="audio",
            provider="ElevenLabs",
            studio_group="Audio Studio",
            description="ElevenLabs v4 multi-speaker expressive dialogue synthesis.",
            max_batch=4,
            supported_param_names=["dialogue", "stability", "similarity_boost", "batch_size"],
        ),
        ModelSpec(
            model_id="elevenlabs_v4_turbo",
            display_name="Eleven v4 Turbo",
            media_type="audio",
            provider="ElevenLabs",
            studio_group="Audio Studio",
            description="ElevenLabs v4 Turbo low-latency dialogue synthesis.",
            max_batch=4,
            supported_param_names=["dialogue", "stability", "similarity_boost", "batch_size"],
        ),
        ModelSpec(
            model_id="elevenlabs_music_v2_5",
            display_name="ElevenLabs Music v2.5",
            media_type="audio",
            provider="ElevenLabs",
            studio_group="Audio Studio",
            description="ElevenLabs Music v2.5 soundtrack composition (3..600s).",
            duration_min=3.0,
            duration_max=600.0,
            default_duration=30,
            max_batch=4,
            supported_param_names=["duration", "force_instrumental", "lyrics", "batch_size"],
        ),
        ModelSpec(
            model_id="mirelo_text_to_audio",
            display_name="Mirelo Text to Audio",
            media_type="audio",
            provider="FAL",
            studio_group="Audio Studio",
            description="Text-to-SFX and ambient foley audio generation.",
            duration_min=1.0,
            duration_max=30.0,
            default_duration=8,
            supported_param_names=["duration"],
        ),
    ]

    return ModelCatalog(
        video_models=video_models,
        image_models=image_models,
        audio_models=audio_models,
        fetched_at=None,
        source="fallback",
    )


# ---------------------------------------------------------------------------
# Internal helpers: time, validation, atomic file I/O, classification
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _is_uuid(value: str | None) -> bool:
    return bool(value and _UUID_RE.fullmatch(value.strip()))


def _style_preset_to_higgsfield_id(
    style_preset: str, spec: ModelSpec | None = None
) -> str:
    cleaned = style_preset.strip().lower()
    if spec and spec.styles:
        for opt in spec.styles:
            if (
                str(opt.get("id", "")).lower() == cleaned
                or str(opt.get("name", "")).lower() == cleaned
            ):
                return str(opt["id"])
    return STYLE_PRESET_TO_HIGGSFIELD_ID.get(cleaned, "retro90")


def _normalize_thinking_level(level: str | None) -> str:
    raw = (level or DEFAULT_CAST_THINKING).strip().lower()
    if raw == "low":
        return "minimal"
    if raw in {"minimal", "medium", "high"}:
        return raw
    return DEFAULT_CAST_THINKING


def _apply_creative_controls(
    spec: ModelSpec,
    prompt: str,
    params: dict[str, Any],
    creative_controls: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    """Safely merge creative controls onto (prompt, params) without touching core params."""
    if not creative_controls:
        return prompt, params

    updated_prompt = prompt
    updated_params = dict(params)
    allowed_param_names = set(spec.supported_param_names)

    for ckey, cval in creative_controls.items():
        if cval is None or cval == "":
            continue
        ckey_str = str(ckey).strip()
        if ckey_str in CORE_PROTECTED_PARAMS:
            continue

        # 1. Check hydrated control group (e.g. camera_movement, color_palette, light, style, palette)
        group_opts = spec.creative_controls.get(ckey_str) or (
            spec.styles if ckey_str == "style" else []
        )
        matched_opt: dict[str, Any] | None = None
        if group_opts and isinstance(cval, str):
            cval_l = cval.strip().lower()
            for opt in group_opts:
                if (
                    str(opt.get("id", "")).lower() == cval_l
                    or str(opt.get("name", "")).lower() == cval_l
                    or str(opt.get("prompt_token") or "").lower() == cval_l
                ):
                    matched_opt = opt
                    break

        if matched_opt is not None:
            token = matched_opt.get("prompt_token")
            if isinstance(token, str) and token and token not in updated_prompt:
                updated_prompt = f"{updated_prompt.rstrip()} {token}"
            opt_params = matched_opt.get("params")
            if isinstance(opt_params, dict):
                for pk, pv in opt_params.items():
                    if pk not in CORE_PROTECTED_PARAMS and (
                        not allowed_param_names or pk in allowed_param_names
                    ):
                        updated_params[pk] = pv
            continue

        # 2. Direct prompt_token value (e.g. "<<<movement:...>>>")
        if isinstance(cval, str) and cval.startswith("<<<") and cval.endswith(">>>"):
            if cval not in updated_prompt:
                updated_prompt = f"{updated_prompt.rstrip()} {cval}"
            continue

        # 3. Direct whitelisted non-core schema param (e.g. camera_model_id, era_id, palette)
        if not allowed_param_names or ckey_str in allowed_param_names:
            if ckey_str == "style" and isinstance(cval, str):
                updated_params["style"] = {
                    "source": "higgsfield",
                    "id": _style_preset_to_higgsfield_id(cval, spec),
                }
            else:
                updated_params[ckey_str] = cval

    return updated_prompt, updated_params


def _validate_mcp_endpoint(raw_endpoint: str) -> str:
    endpoint = raw_endpoint.strip()
    if not endpoint:
        raise HiggsfieldMCPError("MCP endpoint URL must not be empty.")
    parsed = urlparse(endpoint)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise HiggsfieldMCPError(
            f"Invalid MCP endpoint scheme {parsed.scheme!r}; expected http:// or https://"
        )
    host = (parsed.hostname or "").lower()
    if not host:
        raise HiggsfieldMCPError(
            f"Invalid MCP endpoint URL (missing host): {endpoint!r}"
        )

    if host in _DISALLOWED_REST_HOSTS or host.endswith(".api.higgsfield.ai"):
        raise HiggsfieldMCPError(
            f"Refused non-MCP REST host {host!r}. Only Higgsfield MCP endpoints "
            f"(e.g., {HIGGSFIELD_MCP_URL}) are allowed."
        )

    path_lower = (parsed.path or "").lower()
    for fragment in _DISALLOWED_REST_PATH_FRAGMENTS:
        if fragment in path_lower:
            raise HiggsfieldMCPError(
                f"Refused REST/V2V endpoint path {parsed.path!r}. "
                f"All generation must use Higgsfield MCP ({HIGGSFIELD_MCP_URL})."
            )

    if parsed.query:
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
            if key.lower() in _DISALLOWED_SECRET_QUERY_KEYS:
                raise HiggsfieldMCPError(
                    f"Refused secret query parameter {key!r} in MCP endpoint URL. "
                    "Pass authentication tokens strictly via HTTP headers / environment variables."
                )

    return endpoint


def _clean_secret(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _write_text_atomic_secure(content: str, dest_path: Path, mode: int = 0o600) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _update_env_token_atomic(env_path: Path, key: str, value: str) -> None:
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    prefix = f"{key}="
    replaced = False
    out_lines: list[str] = []
    for line in lines:
        if line.startswith(prefix):
            out_lines.append(f"{key}={value}")
            replaced = True
        else:
            out_lines.append(line)
    if not replaced:
        out_lines.append(f"{key}={value}")

    _write_text_atomic_secure("\n".join(out_lines) + "\n", env_path, mode=0o600)


def _flatten_exceptions(exc: BaseException) -> list[BaseException]:
    result: list[BaseException] = []
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(current, BaseExceptionGroup):
            stack.extend(reversed(current.exceptions))
        else:
            result.append(current)
            if current.__cause__ is not None:
                stack.append(current.__cause__)
    return result


def _extract_http_status(exc: BaseException) -> tuple[int | None, str | None]:
    for item in _flatten_exceptions(exc):
        resp = getattr(item, "response", None)
        if resp is not None:
            resp_status = getattr(resp, "status_code", None)
            if isinstance(resp_status, int):
                resp_headers = getattr(resp, "headers", None)
                www_auth = (
                    resp_headers.get("www-authenticate")
                    if resp_headers is not None and hasattr(resp_headers, "get")
                    else None
                )
                return resp_status, www_auth
        status_code = getattr(item, "status_code", None)
        if isinstance(status_code, int):
            return status_code, None
        msg = str(item)
        match = re.search(r"\b(401|403|404|405|406|415|501)\b", msg)
        if match:
            return int(match.group(1)), None
        if "unauthorized" in msg.lower():
            return 401, None
    return None, None


def _classify_tool(
    name: str, description: str, input_schema: dict[str, Any]
) -> ToolCategory:
    name_l = name.lower().strip()
    desc_l = (description or "").lower()
    props = input_schema.get("properties") if isinstance(input_schema, dict) else None
    prop_names = {str(k).lower() for k in props.keys()} if isinstance(props, dict) else set()

    if name_l in {"generate_image", "generate_image_batch"}:
        return "anime_cast"
    if name_l in {"generate_video", "generate_video_batch"}:
        return "anime_studio"
    if name_l in {"job_status", "jobs_wait"}:
        return "job_status"
    if name_l in {
        "media_upload",
        "media_confirm",
        "media_import_url",
        "estimate_image_cost",
        "estimate_video_cost",
        "estimate_audio_cost",
        "balance",
        "models_explore",
        "generate_audio",
        "generate_audio_batch",
    } or name_l.startswith(("elements_", "estimate_", "list_", "delete_", "show_", "search_")):
        return "other"

    status_name_hits = (
        "status", "poll", "get_job", "check_job", "job_info", "job_result",
        "get_result", "fetch_result", "task_status", "generation_status",
    )
    has_prompt_prop = bool(
        prop_names & {"prompt", "description", "scene_prompt", "text", "script"}
    )
    has_job_id_prop = bool(
        prop_names
        & {"job_id", "jobid", "task_id", "request_id", "generation_id", "operation_id", "run_id"}
    )
    if any(tok in name_l for tok in status_name_hits) and not has_prompt_prop:
        return "job_status"
    if (
        has_job_id_prop
        and not has_prompt_prop
        and any(tok in f"{name_l} {desc_l}" for tok in ("status", "poll", "result", "progress", "job"))
    ):
        return "job_status"

    cast_score = _score_for_category(name_l, desc_l, prop_names, "anime_cast")
    studio_score = _score_for_category(name_l, desc_l, prop_names, "anime_studio")

    if cast_score >= 25 or studio_score >= 25:
        if cast_score > studio_score:
            return "anime_cast"
        if studio_score > cast_score:
            return "anime_studio"
        if prop_names & {"duration", "duration_s", "duration_seconds", "resolution", "fps"}:
            return "anime_studio"
        return "anime_cast"

    return "other"


def _score_for_category(
    name_l: str,
    desc_l: str,
    prop_names: set[str],
    category: Literal["anime_cast", "anime_studio", "job_status"],
) -> int:
    score = 0
    combined = f"{name_l} {desc_l}"

    if category == "job_status":
        if name_l == "job_status":
            return 220
        if name_l == "jobs_wait":
            return 140
        if any(k in name_l for k in ("job_status", "poll_job", "get_job_status", "check_status")):
            score += 100
        if any(k in name_l for k in ("status", "poll", "result")):
            score += 60
        if any(k in desc_l for k in ("job status", "poll", "generation status", "check status")):
            score += 35
        if prop_names & {"job_id", "jobid", "task_id", "request_id", "generation_id"}:
            score += 30
        if prop_names & {"prompt", "scene_prompt"}:
            score -= 60
        return score

    if category == "anime_cast":
        if name_l == "generate_image":
            return 220
        if name_l == "generate_image_batch":
            return 160
        if any(k in combined for k in ("anime_cast", "anime-cast", "anime cast")):
            score += 110
        if "cast" in name_l:
            score += 55
        elif "cast" in desc_l:
            score += 20
        if any(k in name_l for k in ("character", "location", "prop", "portrait", "reference", "asset")):
            score += 35
        elif any(k in desc_l for k in ("character", "location", "prop", "reference sheet")):
            score += 15
        if "anime" in name_l:
            score += 15
        if any(k in name_l for k in ("create", "generate", "design", "make")):
            score += 10
        if prop_names & {"asset_type", "cast_type", "character_name"}:
            score += 35
        if any(k in name_l for k in ("video", "scene", "studio", "render", "status", "poll")):
            score -= 40
        return score

    if category == "anime_studio":
        if name_l == "generate_video":
            return 220
        if name_l == "generate_video_batch":
            return 160
        if any(k in combined for k in ("anime_studio", "anime-studio", "anime studio")):
            score += 110
        if "scene" in name_l:
            score += 55
        elif "scene" in desc_l:
            score += 20
        if "studio" in name_l:
            score += 45
        elif "studio" in desc_l:
            score += 15
        if any(k in name_l for k in ("video", "render", "clip", "shot", "episode", "animate")):
            score += 35
        elif any(k in desc_l for k in ("anime video", "scene clip", "render video", "multi-shot")):
            score += 15
        if "anime" in name_l:
            score += 15
        if prop_names & {"duration", "duration_s", "duration_seconds", "resolution", "fps", "tempo"}:
            score += 35
        if any(k in name_l for k in ("status", "poll", "list_", "delete_")):
            score -= 50
        return score

    return 0


def _match_enum(value: Any, enum_values: list[Any] | None) -> Any:
    if not enum_values:
        return value
    if value in enum_values:
        return value

    val_s = str(value).strip().lower()
    str_map = {str(ev).strip().lower(): ev for ev in enum_values}
    if val_s in str_map:
        return str_map[val_s]

    synonyms: dict[str, tuple[str, ...]] = {
        "480p": ("480p", "480", "draft", "sd", "low", "preview", "854x480"),
        "1080p": ("1080p", "1080", "final", "hd", "fhd", "high", "full_hd", "1920x1080"),
        "muted": ("muted", "mute", "none", "off", "silent", "ambient", "disabled"),
        "minimal": ("minimal", "low"),
        "character": ("character", "characters", "char", "person", "actor"),
        "location": ("location", "locations", "places", "loc", "environment", "background", "setting"),
        "prop": ("prop", "props", "product", "object", "item"),
    }
    for cand_group in synonyms.values():
        if val_s in cand_group:
            for alt in cand_group:
                if alt in str_map:
                    return str_map[alt]

    norm_val = re.sub(r"[^a-z0-9]+", "", val_s)
    for ev in enum_values:
        if re.sub(r"[^a-z0-9]+", "", str(ev).lower()) == norm_val:
            return ev
    return value


def _coerce_scalar(value: Any, prop_schema: dict[str, Any]) -> Any:
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        value = _match_enum(value, enum_vals)

    prop_type = prop_schema.get("type")
    if isinstance(prop_type, list):
        non_null = [t for t in prop_type if t != "null"]
        prop_type = non_null[0] if non_null else None

    if prop_type == "integer":
        if isinstance(value, bool):
            return int(value)
        try:
            return int(round(float(value)))
        except (TypeError, ValueError):
            return value
    if prop_type == "number":
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if prop_type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "on"}
        return bool(value)
    if prop_type == "string":
        if isinstance(value, list):
            return ", ".join(str(v) for v in value)
        return str(value)
    return value


def _extract_call_result(result: Any) -> dict[str, Any]:
    """Normalize an MCP CallToolResult (mcp 1.x or 2.x, or dict) into a dict."""
    if isinstance(result, dict):
        data = dict(result)
        return {
            "is_error": bool(data.get("isError") or data.get("is_error")),
            "structured": data,
            "texts": [],
            "resource_links": [],
            "inline_media": None,
            "inline_medias": [],
            "raw": data,
        }

    is_error = bool(
        getattr(result, "is_error", False) or getattr(result, "isError", False)
    )
    structured: dict[str, Any] = {}
    texts: list[str] = []
    resource_links: list[str] = []
    inline_medias: list[dict[str, Any]] = []

    sc = getattr(result, "structured_content", None)
    if sc is None:
        sc = getattr(result, "structuredContent", None)
    if isinstance(sc, dict):
        structured.update(sc)

    content_blocks = getattr(result, "content", None) or []
    serialized_blocks: list[Any] = []
    for block in content_blocks:
        if hasattr(block, "model_dump"):
            serialized_blocks.append(block.model_dump(mode="json"))
        elif isinstance(block, dict):
            serialized_blocks.append(block)
        else:
            serialized_blocks.append(str(block))

        block_type = getattr(block, "type", None) or (
            block.get("type") if isinstance(block, dict) else None
        )
        if block_type == "text":
            text_val = getattr(block, "text", None)
            if text_val is None and isinstance(block, dict):
                text_val = block.get("text")
            if isinstance(text_val, str) and text_val.strip():
                texts.append(text_val)
                try:
                    parsed_json = json.loads(text_val)
                    if isinstance(parsed_json, dict):
                        for k, v in parsed_json.items():
                            structured.setdefault(k, v)
                    elif isinstance(parsed_json, list):
                        structured.setdefault("items", parsed_json)
                except json.JSONDecodeError:
                    pass
        elif block_type == "resource_link":
            uri = getattr(block, "uri", None) or (
                block.get("uri") if isinstance(block, dict) else None
            )
            if uri and str(uri).startswith(("http://", "https://")):
                resource_links.append(str(uri))
        elif block_type in {"image", "audio"}:
            b64_data = getattr(block, "data", None) or (
                block.get("data") if isinstance(block, dict) else None
            )
            mime_type = (
                getattr(block, "mime_type", None)
                or getattr(block, "mimeType", None)
                or (
                    block.get("mime_type") or block.get("mimeType")
                    if isinstance(block, dict)
                    else None
                )
            )
            if isinstance(b64_data, str) and b64_data:
                default_mime = "audio/mpeg" if block_type == "audio" else "image/png"
                inline_medias.append(
                    {
                        "data_b64": b64_data,
                        "mime_type": mime_type or default_mime,
                    }
                )
        elif block_type == "resource":
            resource = getattr(block, "resource", None) or (
                block.get("resource") if isinstance(block, dict) else None
            )
            if resource is not None:
                uri = getattr(resource, "uri", None) or (
                    resource.get("uri") if isinstance(resource, dict) else None
                )
                blob = getattr(resource, "blob", None) or (
                    resource.get("blob") if isinstance(resource, dict) else None
                )
                res_text = getattr(resource, "text", None) or (
                    resource.get("text") if isinstance(resource, dict) else None
                )
                mime_type = (
                    getattr(resource, "mime_type", None)
                    or getattr(resource, "mimeType", None)
                    or (
                        resource.get("mime_type") or resource.get("mimeType")
                        if isinstance(resource, dict)
                        else None
                    )
                )
                if uri and str(uri).startswith(("http://", "https://")):
                    resource_links.append(str(uri))
                if isinstance(blob, str) and blob:
                    inline_medias.append(
                        {
                            "data_b64": blob,
                            "mime_type": mime_type or "application/octet-stream",
                        }
                    )
                if isinstance(res_text, str) and res_text.strip():
                    texts.append(res_text)
                    try:
                        parsed_json = json.loads(res_text)
                        if isinstance(parsed_json, dict):
                            for k, v in parsed_json.items():
                                structured.setdefault(k, v)
                    except json.JSONDecodeError:
                        pass

    raw: dict[str, Any] = {
        "isError": is_error,
        "content": serialized_blocks,
    }
    if sc is not None:
        raw["structuredContent"] = sc
    if structured:
        raw["parsed"] = structured

    return {
        "is_error": is_error,
        "structured": structured,
        "texts": texts,
        "resource_links": resource_links,
        "inline_media": inline_medias[0] if inline_medias else None,
        "inline_medias": inline_medias,
        "raw": raw,
    }


def _walk_values(
    obj: Any, skip_keys: frozenset[str] = frozenset()
) -> list[tuple[str, Any]]:
    pairs: list[tuple[str, Any]] = []
    queue: list[Any] = [obj]
    while queue:
        curr = queue.pop(0)
        if isinstance(curr, dict):
            for k, v in curr.items():
                kl = str(k).lower()
                if kl in skip_keys:
                    continue
                pairs.append((kl, v))
                if isinstance(v, (dict, list)):
                    queue.append(v)
        elif isinstance(curr, list):
            for item in curr:
                if isinstance(item, (dict, list)):
                    queue.append(item)
    return pairs


def _extract_generation_record_url(
    record: dict[str, Any], prefer_media: MediaKind
) -> str | None:
    res_obj = record.get("results")
    if isinstance(res_obj, dict):
        priority = (
            ("rawUrl", "raw_url", "audioUrl", "audio_url", "url", "minUrl", "min_url")
            if prefer_media == "audio"
            else (
                "rawUrl", "raw_url", "videoUrl", "video_url", "imageUrl", "image_url",
                "url", "minUrl", "min_url",
            )
        )
        for k in priority:
            val = res_obj.get(k)
            if isinstance(val, str) and val.startswith(("http://", "https://")):
                return val
    elif isinstance(res_obj, list):
        for item in res_obj:
            if isinstance(item, str) and item.startswith(("http://", "https://")):
                return item
            if isinstance(item, dict):
                for k in ("rawUrl", "raw_url", "audio_url", "video_url", "image_url", "url", "minUrl"):
                    val = item.get(k)
                    if isinstance(val, str) and val.startswith(("http://", "https://")):
                        return val
    url_keys = (
        ("rawUrl", "raw_url", "audio_url", "output_url", "url")
        if prefer_media == "audio"
        else (
            ("rawUrl", "raw_url", "video_url", "output_url", "url")
            if prefer_media == "video"
            else ("rawUrl", "raw_url", "image_url", "output_url", "url")
        )
    )
    for k in url_keys:
        val = record.get(k)
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    return None


def _inline_matches_kind(inline: dict[str, Any] | None, kind: MediaKind) -> bool:
    """Prevent an inline image thumbnail from being treated as a video/audio file."""
    if not inline or not inline.get("data_b64"):
        return False
    mime = str(inline.get("mime_type") or "").split(";")[0].strip().lower()
    if kind == "video":
        return mime.startswith("video/") or mime == "application/octet-stream"
    if kind == "audio":
        return mime.startswith("audio/") or mime == "application/octet-stream"
    return mime.startswith("image/") or mime == "application/octet-stream"


def _extract_fields(
    extracted: dict[str, Any], prefer_media: MediaKind
) -> dict[str, Any]:
    """Pull canonical fields AND strict per-job `records` tuples so failures never mis-pair URLs."""
    structured = extracted.get("structured") or {}
    texts = extracted.get("texts") or []
    resource_links = extracted.get("resource_links") or []
    pairs = _walk_values(structured, skip_keys=_INPUT_SUBTREE_KEYS)

    status: str | None = None
    job_ids: list[str] = []
    candidate_urls: list[str] = []
    credits_val: float | None = None
    mcp_asset_id: str | None = None
    records: list[dict[str, Any]] = []

    def _add_job_id(val: Any) -> None:
        if val not in (None, "") and isinstance(val, (str, int)):
            s = str(val).strip()
            if s and s not in job_ids:
                job_ids.append(s)

    def _add_url(u: Any) -> None:
        if not isinstance(u, str):
            return
        cleaned = u.strip().rstrip(".,;:)")
        if cleaned.startswith(("http://", "https://")) and cleaned not in candidate_urls:
            candidate_urls.append(cleaned)

    # 1. Authoritative single `generation` record (job_status)
    gen_obj = structured.get("generation")
    if isinstance(gen_obj, dict):
        st = str(gen_obj.get("status") or "").strip().lower() or None
        status = st
        gid = str(gen_obj["id"]).strip() if gen_obj.get("id") else None
        if gid:
            _add_job_id(gid)
            mcp_asset_id = gid
        gen_url = _extract_generation_record_url(gen_obj, prefer_media)
        if gen_url:
            _add_url(gen_url)
        payment = gen_obj.get("payment")
        rec_credits: float | None = None
        if isinstance(payment, dict) and isinstance(payment.get("credits"), (int, float)):
            if not isinstance(payment["credits"], bool):
                rec_credits = float(payment["credits"])
                credits_val = rec_credits
        rec_err = (
            str(gen_obj.get("error") or gen_obj.get("error_message") or "")
            if st in _TERMINAL_FAILURE_STATUSES
            else None
        )
        records.append(
            {
                "job_id": gid,
                "asset_id": gid,
                "status": st,
                "url": gen_url,
                "inline": None,
                "credits": rec_credits,
                "error": rec_err or (f"status={st}" if st in _TERMINAL_FAILURE_STATUSES else None),
            }
        )

    # 2. Authoritative `results` list (generate_image / generate_video / generate_audio)
    results_list = structured.get("results")
    if isinstance(results_list, list) and results_list:
        statuses_seen: list[str] = []
        total_payment_credits = 0.0
        saw_payment_credits = False
        for item in results_list:
            if not isinstance(item, dict):
                continue
            item_id_raw = item.get("id") or item.get("job_id") or item.get("jobId")
            item_id = str(item_id_raw).strip() if item_id_raw not in (None, "") else None
            _add_job_id(item_id)
            if not mcp_asset_id and item_id:
                mcp_asset_id = item_id
            st = str(item.get("status") or "").strip().lower() or None
            if st:
                statuses_seen.append(st)
            item_url = _extract_generation_record_url(item, prefer_media)
            if item_url and st not in _TERMINAL_FAILURE_STATUSES:
                _add_url(item_url)
            else:
                item_url = None if st in _TERMINAL_FAILURE_STATUSES else item_url
            pay = item.get("payment")
            item_cr: float | None = None
            if isinstance(pay, dict) and isinstance(pay.get("credits"), (int, float)):
                if not isinstance(pay["credits"], bool):
                    item_cr = float(pay["credits"])
                    total_payment_credits += item_cr
                    saw_payment_credits = True
            item_err: str | None = None
            if st in _TERMINAL_FAILURE_STATUSES:
                item_err = (
                    str(item.get("error") or item.get("error_message") or item.get("detail") or "")
                    or f"Job {item_id or '?'} failed (status={st})"
                )
            records.append(
                {
                    "job_id": item_id,
                    "asset_id": item_id,
                    "status": st,
                    "url": item_url,
                    "inline": None,
                    "credits": item_cr,
                    "error": item_err,
                }
            )
        if saw_payment_credits and credits_val is None:
            credits_val = round(total_payment_credits, 4)
        if not status and statuses_seen:
            if any(s in _IN_PROGRESS_STATUSES for s in statuses_seen):
                status = next(s for s in statuses_seen if s in _IN_PROGRESS_STATUSES)
            elif all(s in _TERMINAL_SUCCESS_STATUSES for s in statuses_seen):
                status = "completed"
            elif all(s in _TERMINAL_FAILURE_STATUSES for s in statuses_seen):
                status = statuses_seen[0]
            else:
                # Partial success (some completed, some failed): keep non-fatal overall status
                status = "completed" if any(s in _TERMINAL_SUCCESS_STATUSES for s in statuses_seen) else statuses_seen[0]

    if not status:
        for key in ("status", "state", "job_status", "phase"):
            for k, v in pairs:
                if k == key and isinstance(v, str) and v.strip():
                    status = v.strip().lower()
                    break
            if status:
                break

    for key in ("job_id", "jobid", "task_id", "request_id", "generation_id", "operation_id", "run_id"):
        for k, v in pairs:
            if k == key:
                _add_job_id(v)
    for k, v in pairs:
        if k in ("job_ids", "jobids") and isinstance(v, list):
            for item in v:
                _add_job_id(item)

    if not mcp_asset_id:
        for key in ("mcp_asset_id", "asset_id", "cast_id", "character_id", "media_id", "mediaid", "item_id"):
            for k, v in pairs:
                if k == key and v not in (None, "") and isinstance(v, (str, int)):
                    mcp_asset_id = str(v)
                    break
            if mcp_asset_id:
                break

    generic_id: str | None = None
    for k, v in pairs:
        if k == "id" and v not in (None, "") and isinstance(v, (str, int)):
            generic_id = str(v)
            break

    poll_after_seconds: float | None = None
    for k, v in pairs:
        if k in ("poll_after_seconds", "pollafterseconds", "retry_after") and isinstance(v, (int, float)):
            if not isinstance(v, bool) and v >= 0:
                poll_after_seconds = float(v)
                break

    url_priority = (
        (
            "rawurl", "raw_url", "audio_url", "audiourl", "output_url",
            "media_url", "download_url", "result_url", "file_url", "url", "uri", "src",
        )
        if prefer_media == "audio"
        else (
            (
                "rawurl", "raw_url", "video_url", "videourl", "output_url",
                "media_url", "download_url", "result_url", "file_url", "url", "uri", "src",
            )
            if prefer_media == "video"
            else (
                "rawurl", "raw_url", "image_url", "imageurl", "asset_url", "output_url",
                "media_url", "download_url", "result_url", "file_url", "url", "uri", "src",
            )
        )
    )
    preferred_exts = (
        (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")
        if prefer_media == "audio"
        else (
            (".mp4", ".mov", ".webm", ".mkv")
            if prefer_media == "video"
            else (".png", ".jpg", ".jpeg", ".webp")
        )
    )
    excluded_exts = (
        (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov")
        if prefer_media == "audio"
        else (
            (".png", ".jpg", ".jpeg", ".webp")
            if prefer_media == "video"
            else (".mp4", ".mov", ".webm", ".mkv")
        )
    )

    for key in url_priority:
        for k, v in pairs:
            if k == key and isinstance(v, str):
                _add_url(v)
            elif k in ("urls", "image_urls", "video_urls", "audio_urls", "output_urls", "images", "videos") and isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        _add_url(item)

    for link in resource_links:
        _add_url(link)

    for txt in texts:
        for match in _URL_RE.findall(txt):
            _add_url(match)
        if not job_ids:
            m_job = _JOB_ID_TEXT_RE.search(txt)
            if m_job:
                _add_job_id(m_job.group(1))
            else:
                m_live_job = re.search(
                    r"\bJob\s+([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b",
                    txt,
                )
                if m_live_job:
                    _add_job_id(m_live_job.group(1))
        if poll_after_seconds is None:
            m_poll = _POLL_AFTER_TEXT_RE.search(txt)
            if m_poll:
                try:
                    poll_after_seconds = float(m_poll.group(1))
                except ValueError:
                    pass

    non_thumb_urls = [
        u for u in candidate_urls if "_min." not in urlparse(u).path.lower()
    ]
    working_urls = non_thumb_urls or candidate_urls

    preferred_urls: list[str] = []
    neutral_urls: list[str] = []
    for url in working_urls:
        path_l = urlparse(url).path.lower()
        if any(path_l.endswith(ext) for ext in preferred_exts):
            preferred_urls.append(url)
        elif not any(path_l.endswith(ext) for ext in excluded_exts):
            neutral_urls.append(url)

    remote_urls: list[str] = preferred_urls or neutral_urls or working_urls
    remote_url: str | None = remote_urls[0] if remote_urls else None

    # Filter inline media strictly to matching media kind (prevents thumbnail -> .mp4 bug!)
    raw_inlines = extracted.get("inline_medias") or []
    matching_inlines = [im for im in raw_inlines if _inline_matches_kind(im, prefer_media)]
    matching_inline = matching_inlines[0] if matching_inlines else None

    job_id: str | None = job_ids[0] if job_ids else None
    if generic_id:
        if not job_id and (
            status in _IN_PROGRESS_STATUSES
            or (not remote_url and not matching_inline)
        ):
            job_id = generic_id
            _add_job_id(generic_id)
        elif not mcp_asset_id:
            mcp_asset_id = generic_id

    if credits_val is None:
        for key in ("credits_used", "credits_estimated", "credits", "cost"):
            for k, v in pairs:
                if k == key and isinstance(v, (int, float)) and not isinstance(v, bool):
                    credits_val = float(v)
                    break
            if credits_val is not None:
                break

    error_msg: str | None = None
    if extracted.get("is_error") or (status in _TERMINAL_FAILURE_STATUSES):
        for key in ("error", "error_message", "detail", "message"):
            for k, v in pairs:
                if k == key and isinstance(v, str) and v.strip():
                    error_msg = v.strip()
                    break
            if error_msg:
                break
        if not error_msg and texts:
            error_msg = " ".join(t.strip() for t in texts if t.strip())
        if not error_msg:
            error_msg = f"MCP tool reported failure (status={status!r})"

    return {
        "status": status,
        "job_id": job_id,
        "job_ids": job_ids,
        "remote_url": remote_url,
        "remote_urls": remote_urls,
        "mcp_asset_id": mcp_asset_id,
        "poll_after_seconds": poll_after_seconds,
        "credits": credits_val,
        "error": error_msg,
        "inline_media": matching_inline,
        "inline_medias": matching_inlines,
        "records": records,
    }


def _extension_for_image(url: str | None = None, mime_type: str | None = None) -> str:
    if url:
        suffix = Path(urlparse(url).path).suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            return suffix
    if mime_type:
        mime = mime_type.split(";")[0].strip().lower()
        mapping = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/jpg": ".jpg",
            "image/webp": ".webp",
        }
        if mime in mapping:
            return mapping[mime]
    return ".png"


def _extension_for_audio(url: str | None = None, mime_type: str | None = None) -> str:
    if url:
        suffix = Path(urlparse(url).path).suffix.lower()
        if suffix in {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}:
            return suffix
    if mime_type:
        mime = mime_type.split(";")[0].strip().lower()
        mapping = {
            "audio/mpeg": ".mp3",
            "audio/mp3": ".mp3",
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/mp4": ".m4a",
            "audio/aac": ".aac",
            "audio/ogg": ".ogg",
            "audio/flac": ".flac",
        }
        if mime in mapping:
            return mapping[mime]
    return ".mp3"


def _mime_for_image(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "image/png"


def _mime_for_audio(path: Path) -> str:
    ext = path.suffix.lower()
    mapping = {
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".aac": "audio/aac",
    }
    if ext in mapping:
        return mapping[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "audio/mp4"


def _write_bytes_atomic(data: bytes, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        part_path.write_bytes(data)
        os.replace(part_path, dest_path)
    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise
    return dest_path


def _parse_cost_quote(extracted: dict[str, Any]) -> dict[str, Any]:
    structured = extracted.get("structured") or {}
    texts = extracted.get("texts") or []
    combined = "\n".join(texts).strip()

    credits_val: float | None = None
    nested = structured.get("cost")
    exact = nested.get("credits_exact") if isinstance(nested, dict) else None
    if type(exact) in (int, float) and math.isfinite(exact) and exact >= 0:
        credits_val = float(exact)
    elif isinstance(structured.get("credits"), (int, float)) and not isinstance(
        structured.get("credits"), bool
    ):
        credits_val = float(structured["credits"])
    elif combined:
        m = re.search(r":\s*([0-9]+(?:\.[0-9]+)?)\s+credits?", combined, re.I)
        if m:
            credits_val = float(m.group(1))

    quote_ref: str | None = structured.get("quote_ref")
    if not quote_ref and combined:
        m_q = re.search(r"(quote:[A-Za-z0-9_-]+)", combined)
        if m_q:
            quote_ref = m_q.group(1)

    return {
        "credits": credits_val,
        "quote_ref": quote_ref,
        "text": combined,
        "raw": extracted.get("raw", {}),
    }


def _resolve_project_path(
    project: Project,
    rel_or_abs: str | None,
    project_dir: Path | None = None,
) -> Path | None:
    """Resolve a project-relative path respecting custom `--projects-dir` roots."""
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    if project_dir is not None:
        return Path(project_dir) / p
    rp_params = inspect.signature(project.resolve_path).parameters
    if "project_dir" in rp_params:
        return project.resolve_path(rel_or_abs, project_dir=project_dir)
    return project.resolve_path(rel_or_abs)


def _effective_audio_and_lipsync(
    project: Project, scene: SceneSpec
) -> tuple[bool, bool]:
    """Single source of truth for inherited scene audio & lip-sync policy."""
    if hasattr(project, "effective_scene_audio"):
        want_ai_audio = bool(project.effective_scene_audio(scene))
    else:
        use_orig = bool(getattr(project, "use_original_audio", True))
        override = getattr(scene, "audio_enabled", None)
        want_ai_audio = bool(override) if override is not None else (not use_orig)

    if hasattr(project, "effective_lip_sync"):
        want_lip_sync = bool(project.effective_lip_sync(scene))
    else:
        want_lip_sync = bool(getattr(project, "use_original_audio", True)) and bool(
            scene.include_lip_sync_rule
        )
    return want_ai_audio, want_lip_sync


def _chunk_counts(total: int, max_batch: int) -> list[int]:
    """Split requested total quantity into exact legal per-call batch sizes."""
    step = max(1, int(max_batch))
    rem = max(1, int(total))
    chunks: list[int] = []
    while rem > 0:
        c = min(step, rem)
        chunks.append(c)
        rem -= c
    return chunks


# ---------------------------------------------------------------------------
# Main Client
# ---------------------------------------------------------------------------


class HiggsfieldMCPClient:
    """Async multi-studio client for Higgsfield MCP (https://mcp.higgsfield.ai/mcp)."""

    def __init__(
        self,
        endpoint: str | None = None,
        auth_token: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        timeout_s: float = 60.0,
        poll_interval_s: float = 4.0,
        max_poll_s: float = 900.0,
        log_cb: Callable[[str], None] | None = None,
        oauth_state_path: Path | None = None,
        env_path: Path | None = None,
        catalog_cache_path: Path | None = None,
    ) -> None:
        raw_endpoint = (
            endpoint
            if endpoint is not None
            else os.environ.get("HIGGSFIELD_MCP_URL") or HIGGSFIELD_MCP_URL
        )
        self.endpoint: str = _validate_mcp_endpoint(raw_endpoint)

        self.browser_auth: Any | None = None
        self._explicit_auth: bool = auth_token is not None
        self._auth_token: str | None = _clean_secret(
            auth_token if auth_token is not None else os.environ.get("HIGGSFIELD_MCP_TOKEN")
        )
        if self._auth_token and self._auth_token.lower().startswith("bearer "):
            self._auth_token = self._auth_token[7:].strip() or None

        self._api_key: str | None = _clean_secret(
            api_key if api_key is not None else os.environ.get("HIGGSFIELD_API_KEY")
        )
        self._api_secret: str | None = _clean_secret(
            api_secret if api_secret is not None else os.environ.get("HIGGSFIELD_API_SECRET")
        )
        self._extra_secrets: set[str] = set()

        repo_root = Path(__file__).resolve().parent
        self._oauth_state_path: Path = (
            Path(oauth_state_path)
            if oauth_state_path is not None
            else repo_root / ".higgsfield_oauth.json"
        )
        self._env_path: Path = (
            Path(env_path) if env_path is not None else repo_root / ".env"
        )
        self._catalog_cache_path: Path = (
            Path(catalog_cache_path)
            if catalog_cache_path is not None
            else repo_root / ".higgsfield_catalog_cache.json"
        )

        self.timeout_s: float = max(1.0, float(timeout_s))
        self.poll_interval_s: float = max(0.05, float(poll_interval_s))
        self.max_poll_s: float = max(1.0, float(max_poll_s))
        self._log_cb: Callable[[str], None] | None = log_cb

        self._exit_stack: AsyncExitStack | None = None
        self._session: Any = None
        self._connected: bool = False
        # Short-lived, one-use quote references. Never put these in project.json.
        self._remake_quotes: dict[str, str] = {}
        self._discovered_tools: list[ToolInfo] = []
        self._tools_by_name: dict[str, ToolInfo] = {}
        self._last_error: str | None = None
        self._transport_used: str | None = None
        self._last_http_status: int | None = None
        self._last_www_authenticate: str | None = None

        cached = self._load_catalog_cache(allow_stale=False)
        self._catalog: ModelCatalog = cached or build_fallback_catalog()

    def __repr__(self) -> str:
        return (
            f"HiggsfieldMCPClient(endpoint={self.endpoint!r}, "
            f"connected={self.is_connected}, tools={len(self._discovered_tools)}, "
            f"catalog={self._catalog.source})"
        )

    @property
    def is_connected(self) -> bool:
        return self._connected and self._session is not None

    @property
    def discovered_tools(self) -> list[ToolInfo]:
        return list(self._discovered_tools)

    @property
    def catalog(self) -> ModelCatalog:
        return self._catalog

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def has_tool(self, name: str) -> bool:
        return name in self._tools_by_name

    def get_tool(self, name: str) -> ToolInfo | None:
        return self._tools_by_name.get(name)

    def _redact(self, message: str) -> str:
        redacted = message
        secrets = [self._auth_token, self._api_key, self._api_secret, *self._extra_secrets]
        for secret in secrets:
            if secret and len(secret) >= 4:
                redacted = redacted.replace(secret, "[REDACTED]")
        return redacted

    def _log(self, message: str) -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(self._redact(message))
            except Exception:
                pass

    def auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        if self._api_secret:
            headers["X-API-Secret"] = self._api_secret
        return headers

    # ------------------------------------------------------------------
    # Dynamic Model Catalog Discovery & Safe Caching
    # ------------------------------------------------------------------

    def _load_catalog_cache(self, *, allow_stale: bool = False) -> ModelCatalog | None:
        if not self._catalog_cache_path.is_file():
            return None
        try:
            raw = json.loads(self._catalog_cache_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            fetched_ts = raw.get("fetched_at_ts")
            if not allow_stale and isinstance(fetched_ts, (int, float)):
                if (time.time() - float(fetched_ts)) > CATALOG_CACHE_TTL_S:
                    return None
            cat = ModelCatalog.model_validate(raw.get("catalog", raw))
            # Reject partial/broken caches where any primary category is empty
            if not (cat.video_models and cat.image_models and cat.audio_models):
                return None
            cat.source = "cache"
            return cat
        except Exception:
            return None

    def _save_catalog_cache(self, catalog: ModelCatalog) -> None:
        if not (catalog.video_models and catalog.image_models and catalog.audio_models):
            return
        try:
            payload = {
                "fetched_at_ts": time.time(),
                "catalog": catalog.model_dump(mode="json"),
            }
            _write_text_atomic_secure(
                json.dumps(payload, indent=2) + "\n",
                self._catalog_cache_path,
                mode=0o644,
            )
        except Exception as exc:
            self._log(f"[MCP] Warning: could not write catalog cache: {exc}")

    def _merge_fallback_metadata(self, live_spec: ModelSpec) -> ModelSpec:
        fb = build_fallback_catalog().get_model(
            live_spec.model_id, media_type=live_spec.media_type
        )
        if fb is not None:
            if not live_spec.styles and fb.styles:
                live_spec.styles = list(fb.styles)
            if not live_spec.description and fb.description:
                live_spec.description = fb.description
        return live_spec

    async def fetch_model_catalog(self, force_refresh: bool = False) -> ModelCatalog:
        """Discover all live video, image, and audio models via `models_explore`.

        Validates ALL three categories succeeded and are non-empty before overwriting
        `.higgsfield_catalog_cache.json` (never replaces a good cache with partial data).
        """
        if not force_refresh:
            cached = self._load_catalog_cache(allow_stale=False)
            if cached is not None:
                self._catalog = cached
                return self._catalog

        if not self.is_connected or not self.has_tool("models_explore"):
            stale = self._load_catalog_cache(allow_stale=True)
            if stale is not None:
                self._catalog = stale
            return self._catalog

        me_tool = self.get_tool("models_explore")
        me_props = (
            set((me_tool.input_schema.get("properties") or {}).keys())
            if me_tool
            else set()
        )
        page_arg = next(
            (k for k in ("after", "page_token", "cursor", "next_page_token") if k in me_props),
            "after",
        )

        by_type: dict[str, list[ModelSpec]] = {"video": [], "image": [], "audio": []}
        category_complete: dict[str, bool] = {"video": False, "image": False, "audio": False}

        try:
            for mtype in ("video", "image", "audio"):
                seen: set[str] = set()
                cursor_val: str | None = None
                completed_cleanly = False
                for _ in range(30):
                    args: dict[str, Any] = {"action": "list", "type": mtype}
                    if "limit" in me_props:
                        args["limit"] = 50
                    if cursor_val:
                        args[page_arg] = cursor_val
                    res = await self._call_tool("models_explore", args)
                    if res.get("is_error"):
                        completed_cleanly = False
                        break
                    sc = res.get("structured") or {}
                    items = sc.get("items") or []
                    for item in items:
                        if not isinstance(item, dict) or not item.get("id"):
                            continue
                        mid = str(item["id"])
                        if mid in seen:
                            continue
                        seen.add(mid)
                        spec = self._merge_fallback_metadata(
                            _model_spec_from_live_dict(item, mtype)  # type: ignore[arg-type]
                        )
                        by_type[mtype].append(spec)
                    has_more = bool(sc.get("has_more"))
                    next_tok = sc.get("next_page_token") or sc.get("next_cursor")
                    if not has_more or not next_tok or next_tok == cursor_val:
                        completed_cleanly = not has_more
                        break
                    cursor_val = str(next_tok)
                category_complete[mtype] = completed_cleanly and len(by_type[mtype]) > 0
        except Exception as exc:
            self._log(
                f"[MCP] Live catalog fetch failed ({exc}); preserving cached/fallback catalog."
            )
            stale = self._load_catalog_cache(allow_stale=True)
            if stale is not None:
                self._catalog = stale
            return self._catalog

        all_complete = all(category_complete.values())
        if all_complete:
            live_cat = ModelCatalog(
                video_models=by_type["video"],
                image_models=by_type["image"],
                audio_models=by_type["audio"],
                fetched_at=_utc_now_iso(),
                source="live",
            )
            self._catalog = live_cat
            self._save_catalog_cache(live_cat)
            self._log(
                f"[MCP] Model catalog hydrated live: {len(live_cat.video_models)} video, "
                f"{len(live_cat.image_models)} image, {len(live_cat.audio_models)} audio models."
            )
            return self._catalog

        # Partial failure: merge fallback/previous entries in memory, DO NOT overwrite disk cache!
        fb = self._load_catalog_cache(allow_stale=True) or build_fallback_catalog()
        self._catalog = ModelCatalog(
            video_models=by_type["video"] if category_complete["video"] else fb.video_models,
            image_models=by_type["image"] if category_complete["image"] else fb.image_models,
            audio_models=by_type["audio"] if category_complete["audio"] else fb.audio_models,
            fetched_at=fb.fetched_at,
            source=fb.source,
        )
        self._log(
            f"[MCP] Warning: partial live catalog fetch ({category_complete}); "
            "preserved previous cache and merged fallback categories."
        )
        return self._catalog

    async def fetch_model_details(
        self,
        model_id: str,
        media_type: Literal["video", "image", "audio", "3d"] | None = None,
    ) -> ModelSpec:
        """Inspect a specific model's live schema & FULL creative controls metadata."""
        existing = self._catalog.get_model(model_id, media_type=media_type)
        if not self.is_connected or not self.has_tool("models_explore"):
            if existing is not None:
                return existing
            raise HiggsfieldMCPError(
                f"Model {model_id!r} (type={media_type}) not in local catalog and MCP is offline."
            )

        get_args: dict[str, Any] = {"action": "get", "model_id": model_id}
        if media_type in ("video", "image", "audio", "3d"):
            get_args["type"] = media_type

        res = await self._call_tool("models_explore", get_args)
        sc = res.get("structured") or {}
        if res.get("is_error") or not sc.get("id"):
            if existing is not None:
                return existing
            raise HiggsfieldMCPError(
                f"models_explore(get, {model_id!r}, type={media_type}) returned no spec."
            )

        cc_raw = sc.get("creative_controls") or []
        control_keys = [
            str(c.get("key") if isinstance(c, dict) else c)
            for c in cc_raw
            if (isinstance(c, dict) and c.get("key")) or isinstance(c, str)
        ]
        curated_keys = [k for k in control_keys if k and k != "custom_style"]
        if curated_keys:
            try:
                ctrl_args = dict(get_args)
                ctrl_args["controls"] = curated_keys[:10]
                res2 = await self._call_tool("models_explore", ctrl_args)
                sc2 = res2.get("structured") or {}
                if sc2.get("id"):
                    sc = sc2
            except Exception as exc:
                self._log(
                    f"[MCP] Warning: could not fetch creative controls for {model_id}: {exc}"
                )

        mtype_raw = str(
            media_type
            or sc.get("output_type")
            or (existing.media_type if existing else "video")
        )
        mtype: Literal["video", "image", "audio", "3d"] = (
            mtype_raw if mtype_raw in ("video", "image", "audio", "3d") else "video"  # type: ignore[assignment]
        )
        spec = self._merge_fallback_metadata(_model_spec_from_live_dict(sc, mtype))
        spec.details_hydrated = True

        target_list = (
            self._catalog.video_models
            if spec.media_type == "video"
            else (
                self._catalog.image_models
                if spec.media_type == "image"
                else self._catalog.audio_models
            )
        )
        replaced = False
        for i, item in enumerate(target_list):
            if item.model_id == spec.model_id:
                target_list[i] = spec
                replaced = True
                break
        if not replaced:
            target_list.append(spec)
        return spec

    async def _resolve_model_spec(
        self, model_id: str, media_type: MediaKind
    ) -> ModelSpec:
        """Media-type-strict model lookup (never collides image `auto` with video `auto`)."""
        spec = self._catalog.get_model(model_id, media_type=media_type)
        if spec is not None:
            return spec
        if self.is_connected and self.has_tool("models_explore"):
            try:
                return await self.fetch_model_details(model_id, media_type=media_type)
            except Exception:
                pass
        return ModelSpec(
            model_id=model_id,
            display_name=model_id,
            media_type=media_type,
            aspect_ratios=["16:9", "9:16", "1:1"] if media_type != "audio" else [],
            supports_image_references=(media_type != "audio"),
            max_image_references=10 if media_type != "audio" else 0,
            media_roles=["image_references", "start_image"] if media_type != "audio" else [],
        )

    def _validate_spec_for_generic_call(
        self,
        spec: ModelSpec,
        *,
        creative_controls: dict[str, Any] | None = None,
    ) -> None:
        """Fail fast before spend if a model requires specialized params not supplied."""
        if spec.supported_in_generic_ui:
            return
        supplied = set((creative_controls or {}).keys())
        missing = [p for p in spec.required_extra_params if p not in supplied]
        if missing or spec.requires_source_video or spec.requires_source_audio or spec.requires_source_image:
            reason = spec.unsupported_reason or (
                f"Missing required model params: {', '.join(missing)}"
                if missing
                else "Requires specialized workflow inputs."
            )
            raise HiggsfieldMCPError(
                f"Model '{spec.model_id}' ({spec.display_name}) cannot run in generic "
                f"{spec.media_type} generation mode: {reason}"
            )

    # ------------------------------------------------------------------
    # OAuth 2.1 PKCE Auto-Refresh (.higgsfield_oauth.json + .env)
    # ------------------------------------------------------------------

    def _read_oauth_state(self) -> dict[str, Any] | None:
        if not self._oauth_state_path.is_file():
            return None
        try:
            data = json.loads(self._oauth_state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                tokens = data.get("tokens")
                if isinstance(tokens, dict):
                    for k in ("access_token", "refresh_token"):
                        val = _clean_secret(tokens.get(k))
                        if val:
                            self._extra_secrets.add(val)
                for k in ("access_token", "refresh_token"):
                    val = _clean_secret(data.get(k))
                    if val:
                        self._extra_secrets.add(val)
                return data
        except Exception:
            return None
        return None

    def _can_refresh_oauth(self) -> bool:
        if self._explicit_auth or not self._auth_token:
            return False
        state = self._read_oauth_state()
        if not state:
            return False
        tokens = state.get("tokens") if isinstance(state.get("tokens"), dict) else {}
        refresh_token = _clean_secret(
            tokens.get("refresh_token") or state.get("refresh_token")
        )
        token_endpoint = _clean_secret(state.get("token_endpoint"))
        client_info = state.get("client_info") if isinstance(state.get("client_info"), dict) else {}
        client_id = _clean_secret(client_info.get("client_id") or state.get("client_id"))
        return bool(refresh_token and token_endpoint and client_id)

    def _oauth_token_needs_refresh(self, skew_s: float = 120.0) -> bool:
        if not self._can_refresh_oauth():
            return False
        state = self._read_oauth_state() or {}
        expires_at = state.get("expires_at_ts")
        if isinstance(expires_at, (int, float)) and expires_at > 0:
            return time.time() >= (float(expires_at) - skew_s)
        return False

    async def refresh_oauth_token(self) -> bool:
        state = self._read_oauth_state()
        if not state:
            return False

        tokens = dict(state.get("tokens") or {}) if isinstance(state.get("tokens"), dict) else {}
        refresh_token = _clean_secret(
            tokens.get("refresh_token") or state.get("refresh_token")
        )
        token_endpoint = _clean_secret(state.get("token_endpoint"))
        client_info = state.get("client_info") if isinstance(state.get("client_info"), dict) else {}
        client_id = _clean_secret(client_info.get("client_id") or state.get("client_id"))
        client_secret = _clean_secret(client_info.get("client_secret"))
        if not (refresh_token and token_endpoint and client_id):
            return False

        form: dict[str, str] = {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": client_id,
        }
        if client_secret:
            form["client_secret"] = client_secret
            self._extra_secrets.add(client_secret)

        self._log("[MCP] Refreshing Higgsfield OAuth 2.1 access token...")
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(20.0), follow_redirects=False
            ) as client:
                resp = await client.post(
                    token_endpoint,
                    data=form,
                    headers={"Accept": "application/json"},
                )
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            self._log(f"[MCP] OAuth token refresh failed: {self._redact(str(exc))}")
            return False

        new_access = _clean_secret(body.get("access_token"))
        if not new_access:
            self._log("[MCP] OAuth token refresh response missing access_token.")
            return False

        new_refresh = _clean_secret(body.get("refresh_token")) or refresh_token
        expires_in = body.get("expires_in")
        now_ts = time.time()
        expires_at_ts = (
            now_ts + float(expires_in)
            if isinstance(expires_in, (int, float)) and expires_in > 0
            else now_ts + 3600.0
        )

        self._extra_secrets.add(new_access)
        self._extra_secrets.add(new_refresh)
        self._auth_token = new_access
        os.environ["HIGGSFIELD_MCP_TOKEN"] = new_access

        tokens["access_token"] = new_access
        tokens["refresh_token"] = new_refresh
        if expires_in is not None:
            tokens["expires_in"] = expires_in
        if body.get("token_type"):
            tokens["token_type"] = body["token_type"]
        if body.get("scope"):
            tokens["scope"] = body["scope"]

        state["tokens"] = tokens
        if "access_token" in state:
            state["access_token"] = new_access
        if "refresh_token" in state:
            state["refresh_token"] = new_refresh
        state["obtained_at"] = _utc_now_iso()
        state["obtained_at_ts"] = now_ts
        state["expires_at_ts"] = expires_at_ts

        try:
            _write_text_atomic_secure(
                json.dumps(state, indent=2) + "\n", self._oauth_state_path, mode=0o600
            )
            _update_env_token_atomic(
                self._env_path, "HIGGSFIELD_MCP_TOKEN", new_access
            )
        except Exception as exc:
            self._log(
                f"[MCP] Warning: refreshed token in memory, but failed to persist files: {exc}"
            )

        ttl_s = int(max(0.0, expires_at_ts - now_ts))
        self._log(f"[MCP] OAuth token refreshed cleanly (expires in ~{ttl_s}s).")
        return True

    # ------------------------------------------------------------------
    # Transport & Session Management
    # ------------------------------------------------------------------

    def _attach_response_hook(self, http_client: Any) -> None:
        hooks = getattr(http_client, "event_hooks", None)
        if not isinstance(hooks, dict):
            return

        async def _on_response(response: Any) -> None:
            status = getattr(response, "status_code", None)
            if isinstance(status, int):
                self._last_http_status = status
            resp_headers = getattr(response, "headers", None)
            if resp_headers is not None and hasattr(resp_headers, "get"):
                www_auth = resp_headers.get("www-authenticate")
                if www_auth:
                    self._last_www_authenticate = str(www_auth)

        resp_hooks = hooks.get("response")
        if isinstance(resp_hooks, list):
            resp_hooks.append(_on_response)
        else:
            hooks["response"] = [_on_response]

    def _resolve_http_status(
        self, exc: BaseException
    ) -> tuple[int | None, str | None]:
        status_code, www_auth = _extract_http_status(exc)
        if (
            status_code is None
            and self._last_http_status is not None
            and self._last_http_status >= 400
        ):
            status_code = self._last_http_status
            www_auth = www_auth or self._last_www_authenticate
        return status_code, www_auth

    async def _open_streamable_http_session(
        self, stack: AsyncExitStack, headers: dict[str, str]
    ) -> Any:
        from mcp import ClientSession
        from mcp.client import streamable_http as sh_mod

        read_timeout = max(300.0, self.timeout_s)
        sh_fn = getattr(sh_mod, "streamable_http_client", None)
        legacy_fn = getattr(sh_mod, "streamablehttp_client", None)
        factory_fn = getattr(sh_mod, "create_mcp_http_client", None)

        if sh_fn is not None and "http_client" in inspect.signature(sh_fn).parameters:
            sh_params = inspect.signature(sh_fn).parameters
            if factory_fn is not None:
                timeout_obj: Any = None
                try:
                    import httpx2  # type: ignore[import-not-found]

                    timeout_obj = httpx2.Timeout(self.timeout_s, read=read_timeout)
                except ImportError:
                    timeout_obj = httpx.Timeout(self.timeout_s, read=read_timeout)
                raw_client = factory_fn(headers=headers or None, timeout=timeout_obj, auth=self.browser_auth)
            else:
                raw_client = httpx.AsyncClient(
                    headers=headers or None,
                    timeout=httpx.Timeout(self.timeout_s, read=read_timeout),
                    follow_redirects=True,
                )
            self._attach_response_hook(raw_client)
            http_client = await stack.enter_async_context(raw_client)
            sh_kwargs: dict[str, Any] = {"http_client": http_client}
            if "max_sse_event_size" in sh_params:
                sh_kwargs["max_sse_event_size"] = MAX_SSE_EVENT_SIZE
            streams = await stack.enter_async_context(
                sh_fn(self.endpoint, **sh_kwargs)
            )
        elif legacy_fn is not None:
            params = inspect.signature(legacy_fn).parameters
            kwargs: dict[str, Any] = {}
            if "headers" in params and headers:
                kwargs["headers"] = headers
            if "timeout" in params:
                ann = str(params["timeout"].annotation)
                kwargs["timeout"] = (
                    timedelta(seconds=self.timeout_s)
                    if "timedelta" in ann
                    else self.timeout_s
                )
            if "sse_read_timeout" in params:
                ann = str(params["sse_read_timeout"].annotation)
                kwargs["sse_read_timeout"] = (
                    timedelta(seconds=read_timeout)
                    if "timedelta" in ann
                    else read_timeout
                )
            if "max_sse_event_size" in params:
                kwargs["max_sse_event_size"] = MAX_SSE_EVENT_SIZE
            streams = await stack.enter_async_context(
                legacy_fn(self.endpoint, **kwargs)
            )
        else:
            raise HiggsfieldMCPError(
                "Installed 'mcp' SDK does not expose streamable_http_client or streamablehttp_client."
            )

        read_stream, write_stream = streams[0], streams[1]
        session = await stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await asyncio.wait_for(session.initialize(), timeout=self.timeout_s)
        return session

    async def _open_sse_session(
        self, stack: AsyncExitStack, headers: dict[str, str]
    ) -> Any:
        from mcp import ClientSession
        from mcp.client.sse import sse_client

        params = inspect.signature(sse_client).parameters
        kwargs: dict[str, Any] = {}
        if "headers" in params and headers:
            kwargs["headers"] = headers
        if "timeout" in params:
            kwargs["timeout"] = self.timeout_s
        if "sse_read_timeout" in params:
            kwargs["sse_read_timeout"] = max(300.0, self.timeout_s)
        if "max_sse_event_size" in params:
            kwargs["max_sse_event_size"] = MAX_SSE_EVENT_SIZE

        streams = await stack.enter_async_context(sse_client(self.endpoint, **kwargs))
        read_stream, write_stream = streams[0], streams[1]
        session = await stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await asyncio.wait_for(session.initialize(), timeout=self.timeout_s)
        return session

    def _build_auth_error_message(
        self, status_code: int, www_auth: str | None = None
    ) -> str:
        if self.browser_auth is not None:
            return "Higgsfield sign-in expired or was declined. Click Connect to sign in again."
        hint = (
            f"Higgsfield MCP ({self.endpoint}) returned HTTP {status_code} Unauthorized. "
            f"mcp.higgsfield.ai/mcp uses OAuth 2.1 PKCE Bearer authentication via Clerk "
            f"({HIGGSFIELD_OAUTH_ISSUER}, scopes: openid email offline_access, "
            f"metadata: {HIGGSFIELD_OAUTH_METADATA_URL}). "
            "Set HIGGSFIELD_MCP_TOKEN=<bearer-access-token> in .env (or refresh via "
            ".higgsfield_oauth.json / OAuth PKCE sign-in)."
        )
        if www_auth:
            hint += f" [WWW-Authenticate: {www_auth}]"
        return hint

    async def connect(self, *, _allow_oauth_retry: bool = True) -> list[ToolInfo]:
        if self._exit_stack is not None or self._connected:
            await self.close()

        if _allow_oauth_retry and self._oauth_token_needs_refresh():
            await self.refresh_oauth_token()

        self._last_error = None
        self._discovered_tools = []
        self._tools_by_name = {}
        self._last_http_status = None
        self._last_www_authenticate = None
        headers = self.auth_headers()
        auth_mode = (
            "Bearer token"
            if self._auth_token
            else ("OAuth" if self.browser_auth else "API key headers" if self._api_key else "unauthenticated")
        )
        self._log(
            f"[MCP] Connecting to {self.endpoint} ({auth_mode}) via Streamable HTTP..."
        )

        stack = AsyncExitStack()
        session: Any = None
        transport_used = "streamable_http"

        try:
            session = await self._open_streamable_http_session(stack, headers)
        except Exception as exc:
            await self._safe_close_stack(stack)
            status_code, www_auth = self._resolve_http_status(exc)
            if status_code in (401, 403):
                if (
                    status_code == 401
                    and _allow_oauth_retry
                    and self._can_refresh_oauth()
                    and await self.refresh_oauth_token()
                ):
                    return await self.connect(_allow_oauth_retry=False)
                msg = self._build_auth_error_message(status_code, www_auth)
                self._last_error = msg
                self._log(f"[MCP] AUTH ERROR: {msg}")
                raise MCPAuthError(msg) from exc

            should_try_sse = status_code in (404, 405, 406, 415, 501) or any(
                kw in str(exc).lower()
                for kw in ("method not allowed", "not acceptable", "unsupported media", "streamable")
            )
            if should_try_sse:
                self._log(
                    f"[MCP] Streamable HTTP rejected (status={status_code}); "
                    "falling back to MCP SSE transport..."
                )
                self._last_http_status = None
                self._last_www_authenticate = None
                stack = AsyncExitStack()
                transport_used = "sse"
                try:
                    session = await self._open_sse_session(stack, headers)
                except Exception as sse_exc:
                    await self._safe_close_stack(stack)
                    sse_status, sse_www = self._resolve_http_status(sse_exc)
                    if sse_status in (401, 403):
                        if (
                            sse_status == 401
                            and _allow_oauth_retry
                            and self._can_refresh_oauth()
                            and await self.refresh_oauth_token()
                        ):
                            return await self.connect(_allow_oauth_retry=False)
                        msg = self._build_auth_error_message(sse_status, sse_www)
                        self._last_error = msg
                        self._log(f"[MCP] AUTH ERROR: {msg}")
                        raise MCPAuthError(msg) from sse_exc
                    msg = self._redact(
                        f"Failed to connect to Higgsfield MCP ({self.endpoint}) via "
                        f"Streamable HTTP and SSE: {sse_exc}"
                    )
                    self._last_error = msg
                    self._log(f"[MCP] ERROR: {msg}")
                    raise HiggsfieldMCPError(msg) from sse_exc
            else:
                msg = self._redact(
                    f"Failed to connect to Higgsfield MCP ({self.endpoint}): {exc}"
                )
                self._last_error = msg
                self._log(f"[MCP] ERROR: {msg}")
                raise HiggsfieldMCPError(msg) from exc

        try:
            tools_result = await asyncio.wait_for(
                session.list_tools(), timeout=self.timeout_s
            )
        except Exception as exc:
            await self._safe_close_stack(stack)
            status_code, www_auth = self._resolve_http_status(exc)
            if status_code in (401, 403):
                if (
                    status_code == 401
                    and _allow_oauth_retry
                    and self._can_refresh_oauth()
                    and await self.refresh_oauth_token()
                ):
                    return await self.connect(_allow_oauth_retry=False)
                msg = self._build_auth_error_message(status_code, www_auth)
                self._last_error = msg
                self._log(f"[MCP] AUTH ERROR: {msg}")
                raise MCPAuthError(msg) from exc
            msg = self._redact(f"MCP connected but list_tools() failed: {exc}")
            self._last_error = msg
            self._log(f"[MCP] ERROR: {msg}")
            raise HiggsfieldMCPError(msg) from exc

        raw_tools = getattr(tools_result, "tools", None)
        if raw_tools is None and isinstance(tools_result, list):
            raw_tools = tools_result
        raw_tools = raw_tools or []

        discovered: list[ToolInfo] = []
        for raw_tool in raw_tools:
            if isinstance(raw_tool, dict):
                t_name = str(raw_tool.get("name", ""))
                t_desc = str(raw_tool.get("description") or "")
                t_schema = raw_tool.get("inputSchema") or raw_tool.get("input_schema") or {}
            else:
                t_name = str(getattr(raw_tool, "name", ""))
                t_desc = str(getattr(raw_tool, "description", "") or "")
                t_schema = (
                    getattr(raw_tool, "inputSchema", None)
                    or getattr(raw_tool, "input_schema", None)
                    or {}
                )
            if not isinstance(t_schema, dict):
                t_schema = {}
            category = _classify_tool(t_name, t_desc, t_schema)
            discovered.append(
                ToolInfo(
                    name=t_name,
                    description=t_desc,
                    input_schema=t_schema,
                    category=category,
                )
            )

        self._exit_stack = stack
        self._session = session
        self._connected = True
        self._discovered_tools = discovered
        self._tools_by_name = {t.name: t for t in discovered}
        self._transport_used = transport_used

        if len(discovered) <= 25:
            for info in discovered:
                self._log(
                    f"[MCP] Tool discovered: {info.name} | category={info.category} | "
                    f"required={info.required_params()}"
                )
        else:
            key_tools = [
                t
                for t in discovered
                if t.name in _KEY_LIVE_TOOLS_FOR_LOG
                or t.category in ("anime_cast", "anime_studio", "job_status")
            ]
            for info in key_tools[:20]:
                self._log(
                    f"[MCP] Key tool: {info.name} | category={info.category} | "
                    f"required={info.required_params()}"
                )
            if len(key_tools) > 20:
                self._log(f"[MCP] ... and {len(key_tools) - 20} additional studio tools")

        counts = {
            cat: sum(1 for t in discovered if t.category == cat)
            for cat in ("anime_cast", "anime_studio", "job_status", "other")
        }
        self._log(
            f"[MCP] Connected via {transport_used}: {len(discovered)} tools "
            f"(anime_cast={counts['anime_cast']}, anime_studio={counts['anime_studio']}, "
            f"job_status={counts['job_status']}, other={counts['other']})"
        )
        return list(self._discovered_tools)

    async def _safe_close_stack(self, stack: AsyncExitStack) -> None:
        try:
            await stack.aclose()
        except (Exception, asyncio.CancelledError):
            pass

    async def close(self) -> None:
        stack = self._exit_stack
        self._remake_quotes.clear()
        self._exit_stack = None
        self._session = None
        self._connected = False
        if stack is not None:
            await self._safe_close_stack(stack)
            self._log("[MCP] Disconnected cleanly.")

    # ------------------------------------------------------------------
    # Tool Selection & Schema-Aware Argument Mapping
    # ------------------------------------------------------------------

    def select_tool(
        self, category: Literal["anime_cast", "anime_studio", "job_status"]
    ) -> ToolInfo:
        candidates = [t for t in self._discovered_tools if t.category == category]
        if not candidates:
            available = ", ".join(t.name for t in self._discovered_tools[:12]) or "none"
            raise MCPToolNotFoundError(
                f"No discovered Higgsfield MCP tool matched category {category!r}. "
                f"Discovered tools: [{available}]"
            )

        def _rank(tool: ToolInfo) -> tuple[int, str]:
            props = tool.input_schema.get("properties")
            prop_names = (
                {str(k).lower() for k in props.keys()} if isinstance(props, dict) else set()
            )
            score = _score_for_category(
                tool.name.lower(), (tool.description or "").lower(), prop_names, category
            )
            return (score, tool.name)

        return max(candidates, key=_rank)

    def _is_unified_nested_tool(self, tool: ToolInfo) -> bool:
        if tool.name in {"generate_image", "generate_video", "generate_audio"}:
            return True
        props = tool.input_schema.get("properties")
        if isinstance(props, dict) and "params" in props and "prompt" not in props:
            return True
        return False

    def build_tool_arguments(
        self, tool: ToolInfo, payload: dict[str, Any]
    ) -> dict[str, Any]:
        schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
        properties = schema.get("properties")
        if not isinstance(properties, dict) or not properties:
            return {k: v for k, v in payload.items() if v is not None}

        if "params" in properties and "params" in payload and isinstance(payload["params"], dict):
            out: dict[str, Any] = {"params": dict(payload["params"])}
            if "context" in properties and payload.get("context"):
                out["context"] = str(payload["context"])[:500]
            return out

        args: dict[str, Any] = {}
        allow_audio = bool(payload.get("allow_audio", False))
        enforce_muted = (not allow_audio) and (
            payload.get("audio") is False
            or payload.get("sound") is False
            or payload.get("mute") is True
            or tool.category == "anime_studio"
        )

        scalar_synonyms: list[tuple[frozenset[str], tuple[str, ...]]] = [
            (
                frozenset(
                    {
                        "prompt", "description", "text", "scene_prompt", "cast_prompt",
                        "script", "visual_prompt", "input_prompt", "instructions",
                    }
                ),
                ("prompt", "description", "text"),
            ),
            (
                frozenset(
                    {
                        "asset_type", "type", "category", "kind", "entity_type",
                        "cast_type", "role", "use_case",
                    }
                ),
                ("use_case", "asset_type", "type", "category"),
            ),
            (frozenset({"tag", "asset_tag", "handle", "cast_tag"}), ("tag", "name")),
            (frozenset({"name", "title", "character_name", "asset_name", "label"}), ("name", "tag")),
            (
                frozenset({"style", "style_preset", "art_style", "preset", "visual_style", "anime_style"}),
                ("style_preset", "style", "preset"),
            ),
            (
                frozenset(
                    {
                        "duration", "duration_s", "duration_seconds", "duration_sec",
                        "length", "length_seconds", "seconds",
                    }
                ),
                ("duration_s", "duration", "duration_seconds"),
            ),
            (
                frozenset({"resolution", "quality", "video_resolution", "output_resolution", "size"}),
                ("resolution", "quality"),
            ),
            (frozenset({"fps", "frame_rate", "framerate"}), ("fps", "frame_rate")),
            (frozenset({"tempo", "pacing", "pace", "speed"}), ("tempo", "pacing")),
            (frozenset({"genre", "mood", "tone", "direction"}), ("genre", "direction")),
            (
                frozenset({"job_id", "jobid", "id", "task_id", "request_id", "generation_id", "run_id", "operation_id"}),
                ("job_id", "jobId", "task_id", "request_id", "id"),
            ),
            (frozenset({"batch_size", "count", "variant_count", "num_images", "n"}), ("batch_size", "count", "variant_count")),
            (frozenset({"thinking_level", "thinking", "reasoning_effort"}), ("thinking_level",)),
            (frozenset({"scene_number", "scene_index", "scene_id"}), ("scene_number",)),
            (frozenset({"aspect_ratio", "aspect"}), ("aspect_ratio",)),
        ]

        cast_keys = frozenset(
            {
                "cast", "characters", "references", "assets", "cast_assets",
                "cast_refs", "character_refs", "reference_images", "reference_urls",
                "cast_ids", "asset_ids", "character_ids", "cast_tags", "tags",
            }
        )
        audio_enable_keys = frozenset(
            {
                "audio", "with_audio", "generate_audio", "enable_audio", "include_audio",
                "sound", "with_sound", "generate_sound", "dialogue", "music", "voice",
                "lip_sync", "lipsync",
            }
        )
        audio_mute_keys = frozenset(
            {"mute", "muted", "silent", "no_audio", "disable_audio", "audio_muted", "mute_audio"}
        )
        audio_mode_keys = frozenset({"audio_mode", "audio_setting", "sound_mode"})

        for prop_name, prop_schema_raw in properties.items():
            prop_schema = prop_schema_raw if isinstance(prop_schema_raw, dict) else {}
            prop_l = prop_name.lower()

            if enforce_muted and prop_l in audio_enable_keys:
                prop_type = prop_schema.get("type")
                if prop_type == "string" or isinstance(prop_schema.get("enum"), list):
                    args[prop_name] = _coerce_scalar("muted", prop_schema)
                else:
                    args[prop_name] = False
                continue

            if enforce_muted and prop_l in audio_mute_keys:
                prop_type = prop_schema.get("type")
                if prop_type == "string" or isinstance(prop_schema.get("enum"), list):
                    args[prop_name] = _coerce_scalar("muted", prop_schema)
                else:
                    args[prop_name] = True
                continue

            if enforce_muted and prop_l in audio_mode_keys:
                args[prop_name] = _coerce_scalar("muted", prop_schema)
                continue

            if prop_l in cast_keys:
                mapped_cast = self._format_cast_argument(prop_l, prop_schema, payload)
                if mapped_cast is not None:
                    args[prop_name] = mapped_cast
                continue

            if prop_name in payload and payload[prop_name] is not None:
                args[prop_name] = _coerce_scalar(payload[prop_name], prop_schema)
                continue

            matched_val: Any = None
            found = False
            for alias_set, source_keys in scalar_synonyms:
                if prop_l in alias_set:
                    for src_key in source_keys:
                        if src_key in payload and payload[src_key] is not None:
                            matched_val = payload[src_key]
                            found = True
                            break
                    break
            if found:
                args[prop_name] = _coerce_scalar(matched_val, prop_schema)

        missing_required = [
            req for req in tool.required_params() if req not in args or args[req] is None
        ]
        if missing_required:
            self._log(
                f"[MCP] Warning: tool {tool.name!r} has unpopulated required params: {missing_required}"
            )

        return args

    def _format_cast_argument(
        self,
        prop_l: str,
        prop_schema: dict[str, Any],
        payload: dict[str, Any],
    ) -> Any:
        cast_objs: list[dict[str, Any]] = list(payload.get("cast") or [])
        cast_tags: list[str] = list(payload.get("cast_tags") or [])
        cast_ids: list[str] = list(payload.get("cast_ids") or [])
        cast_urls: list[str] = list(payload.get("cast_urls") or [])

        if cast_objs:
            if not cast_tags:
                cast_tags = [str(c["tag"]) for c in cast_objs if c.get("tag")]
            if not cast_ids:
                cast_ids = [
                    str(c.get("mcp_asset_id") or c.get("id"))
                    for c in cast_objs
                    if c.get("mcp_asset_id") or c.get("id")
                ]
            if not cast_urls:
                cast_urls = [
                    str(c.get("remote_url") or c.get("url"))
                    for c in cast_objs
                    if c.get("remote_url") or c.get("url")
                ]

        if not (cast_objs or cast_tags or cast_ids or cast_urls):
            return None

        prop_type = prop_schema.get("type")
        items = prop_schema.get("items") if isinstance(prop_schema.get("items"), dict) else {}
        item_type = items.get("type")
        prop_desc = str(prop_schema.get("description") or "").lower()

        if prop_type == "string":
            return ", ".join(cast_tags or cast_ids or cast_urls)
        if "id" in prop_l:
            return cast_ids or cast_tags
        if "url" in prop_l or "image" in prop_l:
            return cast_urls or cast_tags
        if "tag" in prop_l:
            return cast_tags

        if item_type == "string":
            if "id" in prop_desc and cast_ids:
                return cast_ids
            if ("url" in prop_desc or "image" in prop_desc) and cast_urls:
                return cast_urls
            return cast_tags or cast_ids or cast_urls

        return cast_objs if cast_objs else cast_tags

    # ------------------------------------------------------------------
    # Low-Level Tool Execution + Read-Only Balance
    # ------------------------------------------------------------------

    async def _call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        _allow_oauth_retry: bool = True,
    ) -> dict[str, Any]:
        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )
        self._last_http_status = None
        self._last_www_authenticate = None
        try:
            raw_result = await asyncio.wait_for(
                self._session.call_tool(tool_name, arguments),
                timeout=max(self.timeout_s, 120.0),
            )
        except Exception as exc:
            status_code, www_auth = self._resolve_http_status(exc)
            if status_code in (401, 403):
                if (
                    status_code == 401
                    and _allow_oauth_retry
                    and self._can_refresh_oauth()
                    and await self.refresh_oauth_token()
                ):
                    await self.connect(_allow_oauth_retry=False)
                    return await self._call_tool(
                        tool_name, arguments, _allow_oauth_retry=False
                    )
                msg = self._build_auth_error_message(status_code, www_auth)
                self._last_error = msg
                raise MCPAuthError(msg) from exc
            msg = self._redact(f"MCP tool {tool_name!r} call failed: {exc}")
            self._last_error = msg
            raise HiggsfieldMCPError(msg) from exc

        return _extract_call_result(raw_result)

    async def get_balance(self) -> dict[str, Any]:
        if not self.is_connected or not self.has_tool("balance"):
            return {}
        extracted = await self._call_tool("balance", {})
        structured = extracted.get("structured") or {}
        texts = extracted.get("texts") or []
        combined_text = "\n".join(texts)

        credits_val: float | int | None = structured.get("credits")
        plan: str | None = (
            structured.get("subscription_plan_type") or structured.get("plan")
        )
        free_gens: Any = structured.get("free_gens", [])

        if credits_val is None and combined_text:
            m_cr = re.search(r"Credits\s*:\s*([0-9][0-9,]*(?:\.[0-9]+)?)", combined_text, re.I)
            if m_cr:
                num = float(m_cr.group(1).replace(",", ""))
                credits_val = int(num) if num.is_integer() else num
        if plan is None and combined_text:
            m_pl = re.search(r"Plan\s*:\s*([A-Za-z0-9_.-]+)", combined_text, re.I)
            if m_pl:
                plan = m_pl.group(1)

        out: dict[str, Any] = {
            "credits": credits_val,
            "subscription_plan_type": plan,
            "free_gens": free_gens if isinstance(free_gens, list) else [],
        }
        if combined_text:
            out["text"] = combined_text.strip()
        return out

    # ------------------------------------------------------------------
    # Unified ModelSpec-Driven Payload & Plan Builders (Quote == Execute!)
    # ------------------------------------------------------------------

    def _build_image_model_params(
        self,
        spec: ModelSpec,
        prompt: str,
        *,
        batch_size: int = 1,
        resolution: str | None = None,
        aspect_ratio: str | None = "16:9",
        thinking_level: str | None = None,
        use_case: str | None = None,
        style_id: str | None = None,
        ref_media_ids: list[str] | None = None,
        creative_controls: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": spec.model_id,
            "prompt": prompt,
        }
        if use_case and spec.model_id in {
            "auto",
            "nano_banana_3",
            "animation_studio_image",
            "animation_studio_location",
            "animation_studio_prop",
        }:
            params["use_case"] = use_case

        resolved_res = spec.resolve_resolution(resolution)
        if resolved_res:
            params["resolution"] = resolved_res

        resolved_ar = spec.resolve_aspect_ratio(aspect_ratio)
        if resolved_ar:
            params["aspect_ratio"] = resolved_ar

        if spec.thinking_levels and thinking_level:
            norm_th = _normalize_thinking_level(thinking_level)
            if norm_th in spec.thinking_levels:
                params["thinking_level"] = norm_th

        clamped_batch = max(1, min(spec.max_batch, int(batch_size)))
        if spec.max_batch > 1:
            params["batch_size"] = clamped_batch

        if "png" in spec.output_formats:
            params["output_format"] = "png"

        if spec.requires_style or (style_id and "style" in spec.supported_param_names):
            sid = style_id or (
                str(spec.styles[0]["id"]) if spec.styles else "retro90"
            )
            params["style"] = {"source": "higgsfield", "id": sid}

        if ref_media_ids:
            role = spec.primary_image_ref_role()
            if role:
                limit = spec.max_image_references or len(ref_media_ids)
                params["medias"] = [
                    {"value": mid, "role": role} for mid in ref_media_ids[:limit]
                ]

        final_prompt, final_params = _apply_creative_controls(
            spec, prompt, params, creative_controls
        )
        final_params["prompt"] = final_prompt
        return final_params

    def _build_video_model_params(
        self,
        spec: ModelSpec,
        prompt: str,
        *,
        duration_s: float | None = None,
        resolution: str | Resolution | None = "1080p",
        aspect_ratio: str | None = "16:9",
        fps: int | None = None,
        enable_audio: bool = True,
        style_preset: str | None = None,
        tempo: str | None = None,
        creative_controls: dict[str, Any] | None = None,
        ref_media_ids: list[str] | None = None,
        start_media_id: str | None = None,
        audio_media_id: str | None = None,
        prefer_draft: bool = False,
        assume_has_medias: bool = False,
    ) -> dict[str, Any]:
        working_prompt = prompt
        params: dict[str, Any] = {
            "model": spec.model_id,
            "prompt": working_prompt,
        }

        snapped_dur = spec.snap_duration(duration_s)
        if snapped_dur is not None:
            params["duration"] = snapped_dur

        resolved_res = spec.resolve_resolution(resolution, prefer_draft=prefer_draft)
        if resolved_res:
            params["resolution"] = resolved_res

        resolved_ar = spec.resolve_aspect_ratio(aspect_ratio)
        if resolved_ar:
            params["aspect_ratio"] = resolved_ar

        resolved_fps = spec.resolve_fps(fps)
        if resolved_fps is not None:
            params["fps"] = resolved_fps

        aud_pair = spec.format_audio_value(enable_audio)
        if aud_pair is not None:
            params[aud_pair[0]] = aud_pair[1]

        # Build medias array respecting mutual exclusion (start_image vs reference media)
        medias: list[dict[str, str]] = []
        used_start_image = False
        img_ref_count = 0
        if start_media_id and spec.supports_start_image:
            medias.append({"value": start_media_id, "role": "start_image"})
            used_start_image = True

        if ref_media_ids and not (used_start_image and spec.forbids_start_with_refs):
            role = spec.primary_image_ref_role()
            if role == "start_image":
                if not used_start_image:
                    medias.append({"value": ref_media_ids[0], "role": "start_image"})
                    used_start_image = True
            elif role:
                limit = spec.max_image_references or 10
                for mid in ref_media_ids[:limit]:
                    medias.append({"value": mid, "role": role})
                    img_ref_count += 1

        # Wan 3.0 / MAGI-2 / Happy Wan forbid combining start_image with reference media!
        if audio_media_id and spec.supports_audio_references:
            if not (used_start_image and spec.forbids_start_with_refs):
                medias.append({"value": audio_media_id, "role": "audio_references"})

        if medias:
            params["medias"] = medias

        # Kling 4.5 requires explicit <<<image_N>>> tokens in prompt for image_references!
        if (
            spec.model_id == "kling_4_5_preview"
            and img_ref_count > 0
            and "<<<image_" not in working_prompt
        ):
            tokens = " ".join(f"<<<image_{i}>>>" for i in range(1, img_ref_count + 1))
            working_prompt = f"{working_prompt.rstrip()}\nREFERENCE IMAGES: {tokens}"
            params["prompt"] = working_prompt

        # Select required generation mode automatically
        has_any_media = bool(medias) or assume_has_medias
        if spec.mode_options:
            if has_any_media:
                if "omni_reference" in spec.mode_options:
                    params["mode"] = "omni_reference"
                elif "reference-to-video" in spec.mode_options and (
                    img_ref_count > 0 or (assume_has_medias and not used_start_image)
                ):
                    params["mode"] = "reference-to-video"
                elif "image-to-video" in spec.mode_options:
                    params["mode"] = "image-to-video"
            elif "t2v" in spec.mode_options:
                params["mode"] = "t2v"
            elif "text-to-video" in spec.mode_options:
                params["mode"] = "text-to-video"

        if "style" in spec.supported_param_names and style_preset:
            params["style"] = {
                "source": "higgsfield",
                "id": _style_preset_to_higgsfield_id(style_preset, spec),
            }
        if "tempo" in spec.supported_param_names and tempo:
            params["tempo"] = str(tempo).strip().lower()

        final_prompt, final_params = _apply_creative_controls(
            spec, working_prompt, params, creative_controls
        )
        final_params["prompt"] = final_prompt
        return final_params

    def _build_audio_model_params(
        self,
        spec: ModelSpec,
        prompt: str,
        *,
        duration_s: float | None = None,
        voice_id: str | None = None,
        force_instrumental: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"model": spec.model_id}
        if "dialogue" in spec.supported_param_names:
            seg: dict[str, Any] = {"text": prompt}
            if voice_id:
                seg["voice_type"] = "preset"
                seg["voice_id"] = voice_id
            params["dialogue"] = [seg]
        else:
            params["prompt"] = prompt
            if voice_id and "voice_id" in spec.supported_param_names:
                if "voice_type" in spec.supported_param_names:
                    params["voice_type"] = "preset"
                params["voice_id"] = voice_id
            elif voice_id and "voice" in spec.supported_param_names:
                params["voice"] = voice_id

        if "duration" in spec.supported_param_names:
            snapped = spec.snap_duration(
                duration_s if duration_s is not None else spec.default_duration
            )
            if snapped is not None:
                params["duration"] = snapped
            else:
                fallback_dur = duration_s if duration_s is not None else 5.0
                params["duration"] = max(1, int(round(float(fallback_dur))))

        if force_instrumental and "force_instrumental" in spec.supported_param_names:
            params["force_instrumental"] = True
        return params

    async def _quote_image_plan(
        self,
        spec: ModelSpec,
        params_template: dict[str, Any],
        chunks: list[int],
    ) -> dict[str, Any]:
        """Quote an exact multi-chunk image GenerationPlan (never underquotes max_batch=1!)."""
        total_items = sum(chunks)
        if not self.is_connected or not self.has_tool("estimate_image_cost"):
            per_img = 0.75 if spec.model_id == "nano_banana_3" else 1.5
            est = round(per_img * total_items, 2)
            return {
                "credits": est,
                "per_call_credits": round(est / max(1, len(chunks)), 2),
                "quote_ref": None,
                "source": "fallback",
                "batch_calls": len(chunks),
                "total_items": total_items,
                "text": f"Estimated ~{est:.2f} credits ({total_items}x {spec.display_name}, {len(chunks)} call(s))",
            }

        # Deduplicate distinct chunk sizes so e.g. [1, 1, 1, 1] makes ONE read-only quote call and multiplies by 4!
        chunk_counts: dict[int, int] = {}
        for ch in chunks:
            chunk_counts[ch] = chunk_counts.get(ch, 0) + 1

        total_credits = 0.0
        last_quote: dict[str, Any] = {}
        for ch_size, repeat in chunk_counts.items():
            q_params = dict(params_template)
            if spec.max_batch > 1:
                q_params["batch_size"] = ch_size
            extracted = await self._call_tool(
                "estimate_image_cost", {"params": q_params}
            )
            q = _parse_cost_quote(extracted)
            last_quote = q
            if q.get("credits") is not None:
                total_credits += float(q["credits"]) * repeat
            else:
                per_img = 0.75 if spec.model_id == "nano_banana_3" else 1.5
                total_credits += per_img * ch_size * repeat

        return {
            "credits": round(total_credits, 2),
            "per_call_credits": round(total_credits / max(1, len(chunks)), 2),
            "quote_ref": last_quote.get("quote_ref") if len(chunks) == 1 else None,
            "source": "live",
            "batch_calls": len(chunks),
            "total_items": total_items,
            "text": last_quote.get("text", ""),
        }

    # ------------------------------------------------------------------
    # Read-Only Cost Estimation (Exact Parity with Execution)
    # ------------------------------------------------------------------

    async def estimate_quick_image_cost(
        self,
        prompt: str = "",
        model_id: str = LIVE_CAST_MODEL,
        resolution: str = "2k",
        aspect_ratio: str = "16:9",
        thinking_level: str | None = "high",
        variant_count: int = 4,
        ref_image_paths: list[Path] | None = None,
        style_id: str | None = None,
        creative_controls: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        spec = await self._resolve_model_spec(model_id, "image")
        count = max(1, min(8, int(variant_count)))
        chunks = _chunk_counts(count, spec.max_batch)
        params = self._build_image_model_params(
            spec,
            prompt.strip() or "Studio reference still",
            batch_size=chunks[0],
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            thinking_level=thinking_level,
            use_case="characters",
            style_id=style_id,
            creative_controls=creative_controls,
        )
        quote = await self._quote_image_plan(spec, params, chunks)
        quote["effective_resolution"] = params.get("resolution")
        quote["has_references"] = bool(ref_image_paths)
        return quote

    async def estimate_quick_video_cost(
        self,
        prompt: str = "",
        model_id: str = "cinematic_studio_video_4_0",
        duration_s: int | None = None,
        resolution: str = "1080p",
        aspect_ratio: str = "16:9",
        fps: int | None = None,
        enable_audio: bool = True,
        ref_image_paths: list[Path] | None = None,
        start_image_path: Path | None = None,
        creative_controls: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        spec = await self._resolve_model_spec(model_id, "video")
        eff_req_dur = duration_s if duration_s is not None else spec.default_duration
        has_refs = bool(start_image_path or ref_image_paths)
        params = self._build_video_model_params(
            spec,
            prompt.strip() or "Cinematic studio scene",
            duration_s=eff_req_dur,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            fps=fps,
            enable_audio=enable_audio,
            style_preset="1990s Retro Cel" if spec.model_id == "animation_studio_video" else None,
            creative_controls=creative_controls,
            prefer_draft=str(resolution).lower() == "480p",
            assume_has_medias=has_refs,
        )
        snapped = params.get("duration")

        if not self.is_connected or not self.has_tool("estimate_video_cost"):
            rate = 1.0 if str(params.get("resolution") or resolution).lower() == "480p" else 2.5
            fallback_secs = float(snapped) if snapped is not None else float(eff_req_dur or 5)
            est = round(fallback_secs * rate, 2)
            return {
                "credits": est,
                "quote_ref": None,
                "source": "fallback",
                "effective_duration": snapped,
                "effective_resolution": params.get("resolution"),
                "text": f"Estimated ~{est:.2f} credits ({spec.display_name})",
            }

        extracted = await self._call_tool("estimate_video_cost", {"params": params})
        quote = _parse_cost_quote(extracted)
        quote["source"] = "live"
        quote["effective_duration"] = snapped
        quote["effective_resolution"] = params.get("resolution")
        return quote

    async def estimate_quick_audio_cost(
        self,
        prompt: str = "",
        model_id: str = LIVE_AUDIO_MODEL,
        duration_s: float | None = None,
        voice_id: str | None = None,
        force_instrumental: bool = False,
    ) -> dict[str, Any]:
        spec = await self._resolve_model_spec(model_id, "audio")
        params = self._build_audio_model_params(
            spec,
            prompt.strip() or "Studio audio cue",
            duration_s=duration_s,
            voice_id=voice_id,
            force_instrumental=force_instrumental,
        )
        if not self.is_connected or not self.has_tool("estimate_audio_cost"):
            est = round(max(1.0, float(params.get("duration") or 5) * 0.25), 2)
            return {
                "credits": est,
                "quote_ref": None,
                "source": "fallback",
                "text": f"Estimated ~{est:.2f} credits ({spec.display_name})",
            }
        extracted = await self._call_tool("estimate_audio_cost", {"params": params})
        quote = _parse_cost_quote(extracted)
        quote["source"] = "live"
        return quote

    async def estimate_cast_cost(
        self,
        asset: CastAsset,
        style_preset: str,
        variant_count: int | None = None,
        resolution: str | None = None,
        thinking_level: str | None = None,
        image_model: str | None = None,
        aspect_ratio: str = "16:9",
        style_id: str | None = None,
        creative_controls: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Exact read-only cast quote accounting for multi-call batches when max_batch < count."""
        mid = image_model or getattr(asset, "image_model", None) or LIVE_CAST_MODEL
        spec = await self._resolve_model_spec(mid, "image")
        count = max(1, min(8, int(variant_count or asset.variant_count or DEFAULT_CAST_VARIANTS)))
        chunks = _chunk_counts(count, spec.max_batch)
        res = (resolution or asset.resolution or DEFAULT_CAST_RESOLUTION).strip().lower()
        thinking = _normalize_thinking_level(thinking_level or asset.thinking_level)
        use_case = ASSET_TYPE_TO_USE_CASE.get(asset.asset_type.value.lower(), "characters")
        params = self._build_image_model_params(
            spec,
            f"STYLE: {style_preset}. {asset.prompt.strip()}",
            batch_size=chunks[0],
            resolution=res,
            aspect_ratio=aspect_ratio,
            thinking_level=thinking,
            use_case=use_case,
            style_id=style_id or _style_preset_to_higgsfield_id(style_preset, spec),
            creative_controls=creative_controls,
        )
        return await self._quote_image_plan(spec, params, chunks)

    async def estimate_scene_cost(
        self,
        scene: SceneSpec,
        project: Project,
        resolution: Resolution,
        project_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Exact read-only scene quote matching `generate_scene` (including draft_job_id & refs)."""
        res = Resolution(resolution)
        mid = (
            getattr(scene, "video_model", None)
            or getattr(project, "video_model", None)
            or LIVE_VIDEO_MODEL
        )
        spec = await self._resolve_model_spec(mid, "video")
        if not self.is_connected or not self.has_tool("estimate_video_cost"):
            return {
                "credits": scene.estimate_credits(res),
                "quote_ref": None,
                "source": "fallback",
                "effective_duration": spec.snap_duration(scene.duration_s),
                "effective_resolution": spec.resolve_resolution(
                    res, prefer_draft=(res == Resolution.DRAFT_480P)
                ),
            }

        draft_jid = _clean_secret(scene.draft_job_id)
        draft_is_stale = bool(
            hasattr(scene, "is_draft_stale") and scene.is_draft_stale(project)
        )
        want_ai_audio, _ = _effective_audio_and_lipsync(project, scene)
        use_orig = bool(getattr(project, "use_original_audio", True))

        approved_by_tag = {
            a.tag.lower(): a
            for a in project.approved_cast()
            if a.is_approved and getattr(a, "is_active_ref", True)
        }
        matched_cast = [
            approved_by_tag[t.lower()]
            for t in scene.cast_tags
            if t.lower() in approved_by_tag
        ]

        bfp_params = inspect.signature(scene.build_full_prompt).parameters
        if "use_original_audio" in bfp_params:
            bfp_kwargs: dict[str, Any] = {"use_original_audio": use_orig}
            if "studio_profile" in bfp_params:
                bfp_kwargs["studio_profile"] = getattr(project, "studio_profile", None)
            full_prompt = scene.build_full_prompt(
                project.style_preset,
                matched_cast,
                **bfp_kwargs,
            )
        else:
            full_prompt = scene.build_full_prompt(project.style_preset, matched_cast)

        if use_orig and "muted / raw ambient only" not in full_prompt.lower():
            full_prompt = f"{full_prompt}\n{MUTED_AUDIO_DIRECTIVE}"

        if res == Resolution.FINAL_1080P and draft_jid and spec.supports_draft_job_id and not draft_is_stale:
            params = self._scene_final_params(spec.model_id, draft_jid, full_prompt, want_ai_audio)
            extracted = await self._call_tool("estimate_video_cost", {"params": params})
            quote = _parse_cost_quote(extracted)
            quote["source"] = "live"
            quote["is_draft_finalization"] = True
            return quote

        # Include already-known UUIDs (and detect local refs for accurate mode=omni_reference!)
        ref_uuids: list[str] = []
        has_local_refs = False
        for a in matched_cast:
            winner = a.selected_variant()
            cid = (winner.mcp_asset_id if winner else None) or a.mcp_asset_id
            if _is_uuid(cid):
                ref_uuids.append(str(cid))
            else:
                clocal = (winner.local_path if winner else None) or a.local_path
                rp = _resolve_project_path(project, clocal, project_dir=project_dir)
                if rp is not None and rp.is_file():
                    has_local_refs = True

        sf_path = _resolve_project_path(
            project, getattr(scene, "start_frame_path", None), project_dir=project_dir
        )
        as_path = _resolve_project_path(
            project, getattr(scene, "source_audio_slice_path", None), project_dir=project_dir
        )
        assume_medias = (
            has_local_refs
            or bool(sf_path and sf_path.is_file())
            or bool(use_orig and as_path and as_path.is_file() and spec.supports_audio_references)
        )

        params = self._build_video_model_params(
            spec,
            full_prompt,
            duration_s=scene.duration_s,
            resolution=res,
            aspect_ratio=getattr(project, "aspect_ratio", "16:9"),
            fps=project.fps,
            enable_audio=want_ai_audio,
            style_preset=project.style_preset,
            tempo=scene.tempo.value,
            creative_controls=getattr(project, "creative_controls", None),
            ref_media_ids=ref_uuids or None,
            prefer_draft=(res == Resolution.DRAFT_480P),
            assume_has_medias=assume_medias,
        )
        extracted = await self._call_tool("estimate_video_cost", {"params": params})
        quote = _parse_cost_quote(extracted)
        quote["source"] = "live"
        quote["effective_duration"] = params.get("duration")
        quote["effective_resolution"] = params.get("resolution")
        return quote

    # ------------------------------------------------------------------
    # Local media upload (strict HTTP 200 on PUT)
    # ------------------------------------------------------------------

    async def _upload_local_media(
        self,
        file_path: Path,
        media_type: Literal["image", "audio", "video"],
        content_type: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> str:
        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )
        file_path = Path(file_path)
        if not file_path.is_file():
            raise HiggsfieldMCPError(f"Reference {media_type} not found: {file_path}")
        size = file_path.stat().st_size
        if not size:
            raise HiggsfieldMCPError(
                f"Reference {media_type} is empty (0 bytes): {file_path}"
            )

        if not self.has_tool("media_upload") or not self.has_tool("media_confirm"):
            raise MCPToolNotFoundError(
                "Higgsfield MCP server does not expose media_upload / media_confirm tools."
            )

        msg = f"Uploading reference {media_type} {file_path.name} ({size / 1024:.1f} KiB)..."
        self._log(f"[MCP] {msg}")
        if progress_cb:
            progress_cb(msg)

        up_extracted = await self._call_tool(
            "media_upload",
            {
                "filename": file_path.name,
                "content_type": content_type,
                "method": "upload_url",
            },
        )
        if up_extracted.get("is_error"):
            err = " ".join(up_extracted.get("texts") or []) or "media_upload failed"
            raise HiggsfieldMCPError(f"media_upload failed for {file_path.name}: {err}")

        pairs = _walk_values(up_extracted.get("structured") or {})
        texts = up_extracted.get("texts") or []
        combined_text = "\n".join(texts)

        upload_url: str | None = None
        for key in ("upload_url", "uploadurl", "presigned_url", "put_url", "url"):
            for k, v in pairs:
                if k == key and isinstance(v, str) and v.startswith(("http://", "https://")):
                    upload_url = v
                    break
            if upload_url:
                break
        if not upload_url and combined_text:
            urls = _URL_RE.findall(combined_text)
            if urls:
                upload_url = urls[0].rstrip(".,;:)")

        media_id: str | None = None
        for key in ("media_id", "mediaid", "id"):
            for k, v in pairs:
                if k == key and isinstance(v, str) and v.strip():
                    media_id = v.strip()
                    break
            if media_id:
                break
        if not media_id and combined_text:
            m_mid = _MEDIA_ID_TEXT_RE.search(combined_text)
            if m_mid:
                media_id = m_mid.group(1)
            else:
                m_uuid = _UUID_SEARCH_RE.search(combined_text)
                if m_uuid:
                    media_id = m_uuid.group(1)

        if not upload_url or not media_id:
            raise HiggsfieldMCPError(
                f"media_upload did not return both upload_url and media_id for {file_path.name}."
            )

        timeout = httpx.Timeout(
            connect=15.0,
            read=max(self.timeout_s, 120.0),
            write=max(self.timeout_s, 120.0),
            pool=15.0,
        )

        async def chunks():
            with file_path.open("rb") as stream:
                while block := await asyncio.to_thread(stream.read, 1024 * 1024):
                    yield block

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                put_resp = await client.put(
                    upload_url,
                    content=chunks(),
                    headers={"Content-Type": content_type, "Content-Length": str(size)},
                )
                # Strict HTTP 200 per live media_confirm contract
                if put_resp.status_code != 200:
                    raise HiggsfieldMCPError(
                        f"Presigned PUT failed with HTTP {put_resp.status_code} "
                        f"(expected HTTP 200) for {file_path.name}"
                    )
        except HiggsfieldMCPError:
            raise
        except Exception as exc:
            raise HiggsfieldMCPError(
                self._redact(f"HTTP PUT failed uploading {file_path.name}: {exc}")
            ) from exc

        confirm_extracted = await self._call_tool(
            "media_confirm",
            {"type": media_type, "media_id": media_id},
        )
        confirmed = confirm_extracted.get("structured") or {}
        if confirm_extracted.get("is_error") or confirmed.get("error"):
            err = " ".join(confirm_extracted.get("texts") or []) or "media_confirm failed"
            raise HiggsfieldMCPError(f"media_confirm failed for {media_id}: {err}")

        self._log(
            f"[MCP] Confirmed {media_type} upload {file_path.name} -> media_id={media_id}"
        )
        return media_id

    async def upload_local_video(self, path: Path) -> str:
        return await self._upload_local_media(path, "video", "video/mp4")

    @staticmethod
    def _scene_final_params(model: str, draft_id: str, prompt: str, audio: bool) -> dict[str, Any]:
        if model == "seedance_2_5":
            return seedance_final_params(draft_id, prompt, generate_audio=audio)
        return {"model": model, "draft_job_id": draft_id}

    @staticmethod
    def _validate_remake(params: dict[str, Any]) -> None:
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise CreditSafetyError("The saved video prompt is empty. Check the draft before requesting a quote.")
        draft = (params.get("resolution") == "480p" and params.get("draft") is True
                 and params.get("mode") == "video_edit" and not params.get("draft_job_id")
                 and len(params.get("medias", [])) == 1
                 and params["medias"][0].get("role") == "video_references")
        job = params.get("draft_job_id")
        final = (params.get("resolution") == "1080p" and isinstance(job, str) and job.strip()
                 and not params.get("draft") and not params.get("medias"))
        if params.get("model") != "seedance_2_5" or params.get("generate_audio") is not False or not (draft or final):
            raise CreditSafetyError("A remake needs a 480p video edit or a saved draft for finalization.")

    async def estimate_remake(self, params: dict[str, Any]) -> float:
        self._validate_remake(params)
        key = json.dumps(params, sort_keys=True)
        self._remake_quotes.pop(key, None)
        result = await self._call_tool("estimate_video_cost", {"params": params})
        data = result.get("structured") or {}
        price = (data.get("cost") or {}).get("credits_exact")
        if (result.get("is_error") or data.get("error") or type(price) not in (float, int)
                or not math.isfinite(price) or price < 0):
            reason = data.get("error") or " ".join(result.get("texts", []))
            raise CreditSafetyError(f"No exact video edit quote. {reason}"[:280])
        ref = data.get("quote_ref")
        if isinstance(ref, str) and ref.strip():
            if len(self._remake_quotes) >= 64:
                self._remake_quotes.pop(next(iter(self._remake_quotes)))
            self._remake_quotes[key] = ref
        return price

    async def submit_remake(self, params: dict[str, Any]) -> str:
        """Only allow video edits at 480p and explicit finalization of existing drafts."""
        self._validate_remake(params)
        ref = self._remake_quotes.pop(json.dumps(params, sort_keys=True), None)
        result = await self._call_tool("generate_video", {"params": {"ref": ref} if ref else params})
        data = result.get("structured") or {}
        if result.get("is_error") or data.get("error"):
            raise RemakeFailed(str(data.get("error") or " ".join(result.get("texts", []))
                                   or "The service rejected the edit.")[:300])
        jobs = data.get("results") or data.get("jobs") or []
        job_id = data.get("job_id")
        if not job_id and jobs:
            job_id = jobs[0].get("job_id") or jobs[0].get("id")
        if not job_id:
            raise HiggsfieldMCPError("Higgsfield did not return a job ID. Check the submission before retrying.")
        return str(job_id)

    async def download_remake(self, job_id: str, dest: Path, progress: Callable[[str], None]) -> None:
        deadline = time.monotonic() + self.max_poll_s
        while time.monotonic() < deadline:
            result = await self._call_tool("jobs_wait", {
                "jobs": [{"index": 0, "job_id": job_id}], "timeout_seconds": 15,
            })
            data = result.get("structured") or {}
            job = next((j for j in data.get("jobs", []) if j.get("job_id") == job_id), None)
            if not job or result.get("is_error"):
                raise HiggsfieldMCPError(str(data.get("error") or "Could not check the job. Resume this render."))
            status = job.get("status")
            if status == "completed":
                if not job.get("result_url"):
                    raise HiggsfieldMCPError("No download link yet. Resume to retry.")
                await self.download_media(job["result_url"], dest, expected_kind="video")
                return
            if status in {"nsfw", "ip_detected", "rejected"}:
                raise RemakeDeclined(str(job.get("error") or "Higgsfield declined this clip."))
            if status in _TERMINAL_FAILURE_STATUSES and status != "lookup_failed":
                raise RemakeFailed(str(job.get("error") or f"Video edit {status}"))
            if status == "lookup_failed" and not job.get("retryable"):
                raise HiggsfieldMCPError(str(job.get("error") or "Could not look up this video edit."))
            progress(str(status or "Waiting").replace("_", " ").capitalize())
            await asyncio.sleep(max(0.5, min(15.0, float(data.get("poll_after_seconds") or 1))))
        raise HiggsfieldMCPError("Higgsfield is still working. Resume to check the saved job.")

    async def upload_local_image(
        self,
        image_path: Path,
        progress_cb: Callable[[str], None] | None = None,
    ) -> str:
        path = Path(image_path)
        return await self._upload_local_media(
            path, "image", _mime_for_image(path), progress_cb=progress_cb
        )

    async def upload_local_audio(
        self,
        audio_path: Path,
        progress_cb: Callable[[str], None] | None = None,
    ) -> str:
        path = Path(audio_path)
        return await self._upload_local_media(
            path, "audio", _mime_for_audio(path), progress_cb=progress_cb
        )

    # ------------------------------------------------------------------
    # Async Job Polling (supports jobId & job_id + poll_after_seconds)
    # ------------------------------------------------------------------

    async def poll_job(
        self,
        job_id: str,
        progress_cb: Callable[[str], None] | None = None,
        prefer_media: MediaKind = "video",
    ) -> dict[str, Any]:
        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )
        status_tool = self.select_tool("job_status")
        start = time.monotonic()
        attempt = 0

        while True:
            attempt += 1
            args = self.build_tool_arguments(
                status_tool, {"job_id": job_id, "jobId": job_id}
            )
            extracted = await self._call_tool(status_tool.name, args)
            fields = _extract_fields(extracted, prefer_media=prefer_media)
            status = fields["status"]
            elapsed = time.monotonic() - start

            if fields["error"]:
                msg = f"MCP job {job_id} failed: {fields['error']}"
                self._log(f"[MCP] {msg}")
                err = HiggsfieldMCPError(msg)
                err.credits = fields["credits"]  # type: ignore[attr-defined]
                raise err

            is_done = (status in _TERMINAL_SUCCESS_STATUSES) or (
                (fields["remote_url"] or fields["inline_media"])
                and status not in _IN_PROGRESS_STATUSES
            )
            if is_done:
                msg = f"Job {job_id} completed in {elapsed:.1f}s (status={status or 'ready'})"
                self._log(f"[MCP] {msg}")
                if progress_cb:
                    progress_cb(msg)
                return {
                    "job_id": job_id,
                    "status": status or "completed",
                    "remote_url": fields["remote_url"],
                    "remote_urls": fields["remote_urls"],
                    "mcp_asset_id": fields["mcp_asset_id"],
                    "credits": fields["credits"],
                    "inline_media": fields["inline_media"],
                    "inline_medias": fields["inline_medias"],
                    "records": fields["records"],
                    "raw": extracted["raw"],
                    "structured": extracted["structured"],
                }

            poll_hint = fields.get("poll_after_seconds")
            sleep_s = (
                max(0.1, min(float(poll_hint), 30.0))
                if poll_hint is not None
                else self.poll_interval_s
            )
            progress_msg = (
                f"Polling job {job_id} via {status_tool.name} "
                f"(attempt {attempt}, status={status or 'pending'}, {elapsed:.0f}s elapsed)"
            )
            self._log(f"[MCP] {progress_msg}")
            if progress_cb:
                progress_cb(progress_msg)

            if elapsed >= self.max_poll_s:
                raise HiggsfieldMCPError(
                    f"Timed out polling MCP job {job_id} after {self.max_poll_s:.0f}s "
                    f"(last status={status!r})."
                )

            remaining = max(0.05, self.max_poll_s - elapsed)
            await asyncio.sleep(min(sleep_s, remaining))

    # ------------------------------------------------------------------
    # Streaming Media Download (with MIME verification)
    # ------------------------------------------------------------------

    async def download_media(
        self,
        url: str,
        dest_path: Path,
        expected_kind: MediaKind | None = None,
    ) -> Path:
        """Stream-download remote media via httpx atomically (.part -> rename)."""
        parsed = urlparse(url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise HiggsfieldMCPError(f"Invalid media download URL: {url!r}")

        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest_path.with_suffix(dest_path.suffix + ".part")

        dl_headers: dict[str, str] = {}
        mcp_host = (urlparse(self.endpoint).hostname or "").lower()
        if (parsed.hostname or "").lower() == mcp_host:
            dl_headers = self.auth_headers()

        timeout = httpx.Timeout(
            connect=15.0,
            read=max(self.timeout_s, 120.0),
            write=30.0,
            pool=15.0,
        )
        total_bytes = 0
        try:
            async with httpx.AsyncClient(
                follow_redirects=True, timeout=timeout, headers=dl_headers or None
            ) as client:
                async with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    ctype = str(resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                    if expected_kind and ctype and ctype != "application/octet-stream":
                        if ctype.startswith("text/html") or ctype == "application/json":
                            raise HiggsfieldMCPError(
                                f"Expected {expected_kind} media from {url}, got {ctype!r}"
                            )
                        if expected_kind == "video" and ctype.startswith("image/"):
                            raise HiggsfieldMCPError(
                                f"Refused image ({ctype}) when downloading video clip from {url}"
                            )
                        if expected_kind == "image" and ctype.startswith("video/"):
                            raise HiggsfieldMCPError(
                                f"Refused video ({ctype}) when downloading image from {url}"
                            )
                    with part_path.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=65536):
                            if not chunk:
                                continue
                            total_bytes += len(chunk)
                            if total_bytes > MAX_DOWNLOAD_BYTES:
                                raise HiggsfieldMCPError(
                                    f"Aborted download exceeding {MAX_DOWNLOAD_BYTES} bytes: {url}"
                                )
                            fh.write(chunk)

            if total_bytes == 0:
                raise HiggsfieldMCPError(f"Downloaded empty 0-byte file from {url}")

            os.replace(part_path, dest_path)
            self._log(f"[MCP] Downloaded {total_bytes / 1024:.1f} KiB -> {dest_path}")
            return dest_path
        except HiggsfieldMCPError:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            raise
        except Exception as exc:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            raise HiggsfieldMCPError(
                self._redact(f"Failed to download media to {dest_path}: {exc}")
            ) from exc

    # ------------------------------------------------------------------
    # Shared Per-Job Image Batch Execution (Strict Record Pairing, No Double Credits)
    # ------------------------------------------------------------------

    async def _execute_unified_image_batches(
        self,
        tool: ToolInfo,
        spec: ModelSpec,
        prompt: str,
        *,
        label: str,
        count: int,
        resolution: str,
        aspect_ratio: str,
        thinking_level: str | None,
        use_case: str | None,
        style_id: str | None,
        ref_media_ids: list[str] | None,
        creative_controls: dict[str, Any] | None,
        progress_cb: Callable[[str], None] | None,
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        float | None,
        str | None,
        str | None,
        list[str],
    ]:
        self._validate_spec_for_generic_call(spec, creative_controls=creative_controls)

        collected_items: list[dict[str, Any]] = []
        raw_responses: list[dict[str, Any]] = []
        warnings: list[str] = []
        credits_by_job: dict[str, float] = {}
        fallback_batch_credits: list[float] = []
        first_job_id: str | None = None
        first_asset_id: str | None = None

        chunks = _chunk_counts(count, spec.max_batch)
        for chunk_idx, chunk in enumerate(chunks, start=1):
            params = self._build_image_model_params(
                spec,
                prompt,
                batch_size=chunk,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                thinking_level=thinking_level,
                use_case=use_case,
                style_id=style_id,
                ref_media_ids=ref_media_ids,
                creative_controls=creative_controls,
            )
            start_msg = (
                f"Generating {chunk}x {str(params.get('resolution', resolution)).upper()} "
                f"({spec.display_name}, call {chunk_idx}/{len(chunks)}) for {label}..."
            )
            self._log(f"[MCP] {start_msg}")
            if progress_cb:
                progress_cb(start_msg)

            extracted = await self._call_tool(
                tool.name,
                {
                    "params": params,
                    "context": "Generate studio image variants for visual production.",
                },
            )
            fields = _extract_fields(extracted, prefer_media="image")
            raw_entry: dict[str, Any] = dict(extracted["raw"])
            raw_responses.append(raw_entry)

            if fields["error"] and not fields["records"]:
                raise HiggsfieldMCPError(
                    f"Image generation failed for {label}: {fields['error']}"
                )

            if not first_job_id and fields["job_id"]:
                first_job_id = fields["job_id"]
            if not first_asset_id and fields["mcp_asset_id"]:
                first_asset_id = fields["mcp_asset_id"]

            # Preferred path: strict per-job records (prevents [A, fail B, C] shift bug!)
            records: list[dict[str, Any]] = fields.get("records") or []
            if records:
                pending_records: list[dict[str, Any]] = []
                for rec in records:
                    rjid = rec.get("job_id")
                    rst = rec.get("status")
                    if rjid and rec.get("credits") is not None:
                        credits_by_job[rjid] = float(rec["credits"])
                    if rst in _TERMINAL_FAILURE_STATUSES or rec.get("error"):
                        w = f"Variant job {rjid or '?'} failed: {rec.get('error') or rst}"
                        warnings.append(w)
                        self._log(f"[MCP] Warning: {w}")
                        continue
                    if rec.get("url") and rst not in _IN_PROGRESS_STATUSES:
                        collected_items.append(
                            {
                                "url": rec["url"],
                                "inline": None,
                                "asset_id": rec.get("asset_id") or rjid,
                                "job_id": rjid,
                            }
                        )
                    elif rjid:
                        pending_records.append(rec)

                if pending_records:
                    polled_results = await asyncio.gather(
                        *(
                            self.poll_job(
                                rec["job_id"],
                                progress_cb=progress_cb,
                                prefer_media="image",
                            )
                            for rec in pending_records
                        ),
                        return_exceptions=True,
                    )
                    for rec, polled in zip(pending_records, polled_results):
                        rjid = rec["job_id"]
                        if isinstance(polled, Exception):
                            w = f"Variant job {rjid} failed during polling: {polled}"
                            warnings.append(w)
                            self._log(f"[MCP] Warning: {w}")
                            err_credits = getattr(polled, "credits", None)
                            if err_credits is not None:
                                credits_by_job[rjid] = float(err_credits)
                            elif rjid in credits_by_job:
                                credits_by_job[rjid] = 0.0
                            continue
                        raw_entry.setdefault("poll_results", []).append(
                            polled.get("raw", polled)
                        )
                        if polled.get("credits") is not None:
                            # Overwrite per job_id so submit+poll never double-counts!
                            credits_by_job[rjid] = float(polled["credits"])
                        polled_urls = polled.get("remote_urls") or (
                            [polled["remote_url"]] if polled.get("remote_url") else []
                        )
                        polled_inlines = polled.get("inline_medias") or (
                            [polled["inline_media"]] if polled.get("inline_media") else []
                        )
                        aid = polled.get("mcp_asset_id") or rjid
                        if not first_asset_id and aid:
                            first_asset_id = aid
                        for u in polled_urls:
                            collected_items.append(
                                {"url": u, "inline": None, "asset_id": aid, "job_id": rjid}
                            )
                        for im in polled_inlines:
                            collected_items.append(
                                {"url": None, "inline": im, "asset_id": aid, "job_id": rjid}
                            )
            else:
                # Flat/legacy JSON unified fallback
                if fields["credits"] is not None:
                    if fields["job_id"]:
                        credits_by_job[fields["job_id"]] = float(fields["credits"])
                    else:
                        fallback_batch_credits.append(float(fields["credits"]))

                if (fields["remote_urls"] or fields["inline_medias"]) and (
                    fields["status"] not in _IN_PROGRESS_STATUSES
                ):
                    for u in fields["remote_urls"]:
                        collected_items.append(
                            {
                                "url": u,
                                "inline": None,
                                "asset_id": fields["mcp_asset_id"] or fields["job_id"],
                                "job_id": fields["job_id"],
                            }
                        )
                    for im in fields["inline_medias"]:
                        collected_items.append(
                            {
                                "url": None,
                                "inline": im,
                                "asset_id": fields["mcp_asset_id"] or fields["job_id"],
                                "job_id": fields["job_id"],
                            }
                        )
                elif fields["job_ids"]:
                    polled_results = await asyncio.gather(
                        *(
                            self.poll_job(
                                jid, progress_cb=progress_cb, prefer_media="image"
                            )
                            for jid in fields["job_ids"]
                        ),
                        return_exceptions=True,
                    )
                    for jid, polled in zip(fields["job_ids"], polled_results):
                        if isinstance(polled, Exception):
                            w = f"Variant job {jid} failed: {polled}"
                            warnings.append(w)
                            self._log(f"[MCP] Warning: {w}")
                            err_credits = getattr(polled, "credits", None)
                            if err_credits is not None:
                                credits_by_job[jid] = float(err_credits)
                            elif jid in credits_by_job:
                                credits_by_job[jid] = 0.0
                            continue
                        raw_entry.setdefault("poll_results", []).append(
                            polled.get("raw", polled)
                        )
                        if polled.get("credits") is not None:
                            credits_by_job[jid] = float(polled["credits"])
                        polled_urls = polled.get("remote_urls") or (
                            [polled["remote_url"]] if polled.get("remote_url") else []
                        )
                        polled_inlines = polled.get("inline_medias") or (
                            [polled["inline_media"]] if polled.get("inline_media") else []
                        )
                        aid = polled.get("mcp_asset_id") or jid
                        if not first_asset_id and aid:
                            first_asset_id = aid
                        for u in polled_urls:
                            collected_items.append(
                                {"url": u, "inline": None, "asset_id": aid, "job_id": jid}
                            )
                        for im in polled_inlines:
                            collected_items.append(
                                {"url": None, "inline": im, "asset_id": aid, "job_id": jid}
                            )

        # Reconcile total credits accurately (preserving explicit 0.0 free gens!)
        total_credits: float | None = None
        if credits_by_job or fallback_batch_credits:
            total_credits = round(
                sum(credits_by_job.values()) + sum(fallback_batch_credits), 4
            )

        return (
            collected_items,
            raw_responses,
            total_credits,
            first_job_id,
            first_asset_id,
            warnings,
        )

    async def _finalize_downloaded_variants(
        self,
        collected_items: list[dict[str, Any]],
        raw_responses: list[dict[str, Any]],
        *,
        tool_name: str,
        label: str,
        slug: str,
        count: int,
        output_dir: Path,
        variants_dir: Path,
        source_ref_path: Path | None,
        warnings: list[str],
        progress_cb: Callable[[str], None] | None,
    ) -> tuple[list[CastVariant], Path | None]:
        variants: list[CastVariant] = []
        variant_paths_for_grid: list[tuple[int, Path]] = []
        created_ts = _utc_now_iso()

        for idx, item in enumerate(collected_items[:count], start=1):
            local_vpath: Path | None = None
            vurl: str | None = item.get("url")
            im = item.get("inline")
            if im and im.get("data_b64"):
                ext = _extension_for_image(mime_type=im.get("mime_type"))
                dest = variants_dir / f"{slug}_v{idx}{ext}"
                raw_bytes = base64.b64decode(im["data_b64"])
                local_vpath = _write_bytes_atomic(raw_bytes, dest)
            elif vurl:
                ext = _extension_for_image(url=vurl)
                dest = variants_dir / f"{slug}_v{idx}{ext}"
                if progress_cb:
                    progress_cb(
                        f"Downloading {label} variant V{idx}/{min(len(collected_items), count)}..."
                    )
                local_vpath = await self.download_media(
                    vurl, dest, expected_kind="image"
                )

            if local_vpath is not None:
                variant_paths_for_grid.append((idx, local_vpath))

            variants.append(
                CastVariant(
                    index=idx,
                    local_path=str(local_vpath) if local_vpath else None,
                    remote_url=vurl,
                    mcp_asset_id=item.get("asset_id"),
                    job_id=item.get("job_id"),
                    created_at=created_ts,
                )
            )

        valid_variants = [
            v
            for v in variants
            if v.local_path
            and Path(v.local_path).is_file()
            and Path(v.local_path).stat().st_size > 0
        ]
        if not valid_variants:
            diag = self._redact(json.dumps(raw_responses, default=str)[:450])
            warn_txt = f" Errors: {'; '.join(warnings)}" if warnings else ""
            raise HiggsfieldMCPError(
                f"Image tool '{tool_name}' returned 0 downloadable variant images "
                f"for {label}.{warn_txt} Raw response summary: {diag}"
            )

        if len(valid_variants) < count and warnings:
            partial_msg = (
                f"Partial batch for {label}: downloaded {len(valid_variants)}/{count} variants "
                f"({len(warnings)} failed)."
            )
            warnings.append(partial_msg)
            self._log(f"[MCP] Warning: {partial_msg}")

        contact_sheet_path: Path | None = None
        if variant_paths_for_grid:
            try:
                from media import build_variant_contact_sheet

                grid_dest = output_dir / f"{slug}_grid.png"
                has_ref = bool(source_ref_path and source_ref_path.is_file())
                contact_sheet_path = await build_variant_contact_sheet(
                    variant_paths=variant_paths_for_grid,
                    output_path=grid_dest,
                    source_ref_path=source_ref_path if has_ref else None,
                    log_cb=self._log,
                )
            except Exception as grid_exc:
                self._log(f"[MCP] Contact sheet skipped for {label}: {grid_exc}")

        return variants, contact_sheet_path

    # ------------------------------------------------------------------
    # Multi-Studio Cast / Character / Environment Generation
    # ------------------------------------------------------------------

    async def generate_cast_asset(
        self,
        asset: CastAsset,
        style_preset: str,
        output_dir: Path,
        source_ref_path: Path | None = None,
        variant_count: int | None = None,
        resolution: str | None = None,
        thinking_level: str | None = None,
        image_model: str | None = None,
        aspect_ratio: str = "16:9",
        style_id: str | None = None,
        creative_controls: dict[str, Any] | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )

        tool = self.select_tool("anime_cast")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        variants_dir = output_dir / "variants"
        variants_dir.mkdir(parents=True, exist_ok=True)

        count = max(1, min(8, int(variant_count or asset.variant_count or DEFAULT_CAST_VARIANTS)))
        res = (resolution or asset.resolution or DEFAULT_CAST_RESOLUTION).strip().lower()
        thinking = _normalize_thinking_level(thinking_level or asset.thinking_level)
        chosen_model = (
            image_model
            or getattr(asset, "image_model", None)
            or LIVE_CAST_MODEL
        )
        spec: ModelSpec | None = None
        if self._is_unified_nested_tool(tool):
            spec = await self._resolve_model_spec(chosen_model, "image")
            self._validate_spec_for_generic_call(
                spec, creative_controls=creative_controls
            )

        ref_path = Path(source_ref_path) if source_ref_path is not None else None
        has_ref_file = bool(ref_path and ref_path.is_file())

        source_ref_media_id: str | None = _clean_secret(asset.source_ref_media_id)
        if (
            not source_ref_media_id
            and has_ref_file
            and ref_path is not None
            and self.has_tool("media_upload")
            and self.has_tool("media_confirm")
        ):
            source_ref_media_id = await self.upload_local_image(
                ref_path, progress_cb=progress_cb
            )

        if source_ref_media_id or has_ref_file:
            ref_guidance = (
                f"REFERENCE ADAPTATION: Faithfully adapt the attached reference still frame "
                f"into authentic {style_preset} visual art, preserving likeness, "
                f"silhouette, wardrobe/materials, lighting mood, and key visual details."
            )
        else:
            ref_guidance = f"ART DIRECTION: Authentic {style_preset} studio character/asset design sheet."

        full_prompt = (
            f"STYLE: {style_preset}\n"
            f"ASSET: {asset.tag} ({asset.asset_type.value})\n"
            f"{ref_guidance}\n"
            f"{asset.prompt.strip()}"
        )

        warnings: list[str] = []
        if self._is_unified_nested_tool(tool) and spec is not None:
            use_case = ASSET_TYPE_TO_USE_CASE.get(
                asset.asset_type.value.lower(), "characters"
            )
            eff_style_id = style_id or _style_preset_to_higgsfield_id(style_preset, spec)
            (
                collected_items,
                raw_responses,
                total_credits,
                first_job_id,
                first_asset_id,
                warnings,
            ) = await self._execute_unified_image_batches(
                tool,
                spec,
                full_prompt,
                label=asset.tag,
                count=count,
                resolution=res,
                aspect_ratio=aspect_ratio,
                thinking_level=thinking,
                use_case=use_case,
                style_id=eff_style_id,
                ref_media_ids=[source_ref_media_id] if source_ref_media_id else None,
                creative_controls=creative_controls,
                progress_cb=progress_cb,
            )
        else:
            payload: dict[str, Any] = {
                "prompt": full_prompt,
                "asset_type": asset.asset_type.value,
                "type": asset.asset_type.value,
                "tag": asset.tag,
                "name": asset.tag.lstrip("@"),
                "style_preset": style_preset,
                "style": style_preset,
                "variant_count": count,
                "batch_size": count,
                "resolution": res,
                "thinking_level": thinking,
            }
            if source_ref_media_id:
                payload["source_ref_media_id"] = source_ref_media_id
            args = self.build_tool_arguments(tool, payload)

            start_msg = (
                f"Generating cast asset {asset.tag} ({asset.asset_type.value}) "
                f"via MCP tool '{tool.name}' (~{asset.estimate_generation_credits():.2f} cr)..."
            )
            self._log(f"[MCP] {start_msg}")
            if progress_cb:
                progress_cb(start_msg)

            extracted = await self._call_tool(tool.name, args)
            fields = _extract_fields(extracted, prefer_media="image")
            raw_entry = dict(extracted["raw"])
            raw_responses = [raw_entry]

            if fields["error"]:
                raise HiggsfieldMCPError(
                    f"Anime Cast generation failed for {asset.tag}: {fields['error']}"
                )

            first_job_id = fields["job_id"]
            first_asset_id = fields["mcp_asset_id"]
            total_credits = float(fields["credits"]) if fields["credits"] is not None else None

            remote_urls = list(fields["remote_urls"])
            inline_medias = list(fields["inline_medias"])
            if first_job_id and not remote_urls and not inline_medias:
                polled = await self.poll_job(
                    first_job_id, progress_cb=progress_cb, prefer_media="image"
                )
                raw_entry["poll_result"] = polled.get("raw", polled)
                remote_urls = list(
                    polled.get("remote_urls")
                    or ([polled["remote_url"]] if polled.get("remote_url") else [])
                )
                inline_medias = list(
                    polled.get("inline_medias")
                    or ([polled["inline_media"]] if polled.get("inline_media") else [])
                )
                first_asset_id = polled.get("mcp_asset_id") or first_asset_id
                if polled.get("credits") is not None:
                    total_credits = float(polled["credits"])

            collected_items = [
                {"url": u, "inline": None, "asset_id": first_asset_id, "job_id": first_job_id}
                for u in remote_urls
            ] + [
                {"url": None, "inline": im, "asset_id": first_asset_id, "job_id": first_job_id}
                for im in inline_medias
            ]

        # Collision-safe file stem if models.py exposes asset_file_stem, else slugify
        try:
            from models import asset_file_stem

            file_stem = asset_file_stem(asset)
        except Exception:
            file_stem = slugify(asset.tag)

        variants, contact_sheet_path = await self._finalize_downloaded_variants(
            collected_items,
            raw_responses,
            tool_name=tool.name,
            label=asset.tag,
            slug=file_stem,
            count=count,
            output_dir=output_dir,
            variants_dir=variants_dir,
            source_ref_path=ref_path if has_ref_file else None,
            warnings=warnings,
            progress_cb=progress_cb,
        )

        first_variant = variants[0] if variants else None
        est_credits = (
            total_credits
            if total_credits is not None
            else asset.estimate_generation_credits()
        )
        raw_out: dict[str, Any] = (
            raw_responses[0]
            if len(raw_responses) == 1
            else {"batches": raw_responses}
        )

        return GenerationResult(
            tool_name=tool.name,
            job_id=first_variant.job_id if first_variant and first_variant.job_id else first_job_id,
            local_path=first_variant.local_path if first_variant else None,
            remote_url=first_variant.remote_url if first_variant else None,
            mcp_asset_id=(
                first_variant.mcp_asset_id
                if first_variant and first_variant.mcp_asset_id
                else first_asset_id
            ),
            credits_estimated=round(float(est_credits), 2),
            variants=variants,
            contact_sheet_path=str(contact_sheet_path) if contact_sheet_path else None,
            source_ref_media_id=source_ref_media_id,
            warnings=warnings,
            raw_response=raw_out,
        )

    # ------------------------------------------------------------------
    # Multi-Studio Scene Generation (ModelSpec-Driven + Inherited Audio)
    # ------------------------------------------------------------------

    async def generate_scene(
        self,
        scene: SceneSpec,
        project: Project,
        resolution: Resolution,
        output_dir: Path,
        project_dir: Path | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        res = Resolution(resolution)

        # Defense-in-depth credit safety check BEFORE any network/MCP call
        if res == Resolution.FINAL_1080P and not scene.approved_for_final:
            draft_cost = scene.estimate_credits(Resolution.DRAFT_480P)
            final_cost = scene.estimate_credits(Resolution.FINAL_1080P)
            raise CreditSafetyError(
                f"Credit safety blocked 1080p Final render for Scene {scene.scene_number}: "
                "scene.approved_for_final is False. Render and approve a 480p draft first "
                f"(480p draft: {draft_cost:.2f} cr vs 1080p final: {final_cost:.2f} cr)."
            )

        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )

        tool = self.select_tool("anime_studio")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        approved_by_tag: dict[str, CastAsset] = {
            asset.tag.lower(): asset
            for asset in project.approved_cast()
            if asset.is_approved and getattr(asset, "is_active_ref", True)
        }
        matched_approved_cast: list[CastAsset] = []
        skipped_tags: list[str] = []
        for tag in scene.cast_tags:
            found_asset = approved_by_tag.get(tag.lower())
            if found_asset is not None:
                matched_approved_cast.append(found_asset)
            else:
                skipped_tags.append(tag)

        if skipped_tags:
            self._log(
                f"[MCP] Scene {scene.scene_number}: excluded unapproved/inactive cast tags "
                f"{skipped_tags} (passing {len(matched_approved_cast)} approved cast refs)."
            )

        use_original_audio = bool(getattr(project, "use_original_audio", True))
        want_ai_audio, _ = _effective_audio_and_lipsync(project, scene)

        bfp_params = inspect.signature(scene.build_full_prompt).parameters
        if "use_original_audio" in bfp_params:
            bfp_kwargs: dict[str, Any] = {"use_original_audio": use_original_audio}
            if "studio_profile" in bfp_params:
                bfp_kwargs["studio_profile"] = getattr(project, "studio_profile", None)
            full_prompt = scene.build_full_prompt(
                project.style_preset, matched_approved_cast, **bfp_kwargs
            )
        else:
            full_prompt = scene.build_full_prompt(
                project.style_preset, matched_approved_cast
            )

        if use_original_audio and "muted / raw ambient only" not in full_prompt.lower():
            full_prompt = f"{full_prompt}\n{MUTED_AUDIO_DIRECTIVE}"

        est_credits = scene.estimate_credits(res)

        if self._is_unified_nested_tool(tool):
            model_id = (
                getattr(scene, "video_model", None)
                or getattr(project, "video_model", None)
                or LIVE_VIDEO_MODEL
            )
            spec = await self._resolve_model_spec(model_id, "video")
            proj_cc = getattr(project, "creative_controls", None)
            self._validate_spec_for_generic_call(spec, creative_controls=proj_cc)

            draft_jid = _clean_secret(scene.draft_job_id)
            draft_is_stale = bool(
                hasattr(scene, "is_draft_stale") and scene.is_draft_stale(project)
            )
            if draft_jid and draft_is_stale and res == Resolution.FINAL_1080P:
                self._log(
                    f"[MCP] Scene {scene.scene_number}: draft_job_id={draft_jid} is stale "
                    "(scene inputs changed since draft); rendering fresh 1080p clip."
                )
            if (
                res == Resolution.FINAL_1080P
                and draft_jid
                and spec.supports_draft_job_id
                and not draft_is_stale
            ):
                params = self._scene_final_params(spec.model_id, draft_jid, full_prompt, want_ai_audio)
                start_msg = (
                    f"Finalizing Scene {scene.scene_number:02d} (draft -> 1080p) via "
                    f"'{tool.name}' (model={spec.model_id}, draft_job_id={draft_jid}, "
                    f"~{est_credits:.2f} cr)..."
                )
            else:
                start_media_id: str | None = None
                start_frame_raw = getattr(scene, "start_frame_path", None)
                if start_frame_raw and spec.supports_start_image:
                    resolved_sf = _resolve_project_path(
                        project, start_frame_raw, project_dir=project_dir
                    )
                    if (
                        resolved_sf is not None
                        and resolved_sf.is_file()
                        and self.has_tool("media_upload")
                        and self.has_tool("media_confirm")
                    ):
                        start_media_id = await self.upload_local_image(
                            resolved_sf, progress_cb=progress_cb
                        )

                max_refs = spec.max_image_references or 10
                ref_media_ids: list[str] = []
                shot = _resolve_project_path(
                    project, getattr(scene, "source_frame_path", None), project_dir=project_dir
                )
                follow_shot = bool(
                    shot is not None
                    and shot.is_file()
                    and spec.supports_image_references
                    and not start_media_id
                    and self.has_tool("media_upload")
                    and self.has_tool("media_confirm")
                )
                if follow_shot:
                    max_refs = max(0, max_refs - 1)
                if not (start_media_id and spec.forbids_start_with_refs):
                    for asset in matched_approved_cast[:max_refs]:
                        winner = asset.selected_variant()
                        cand_id = (
                            (winner.mcp_asset_id if winner else None)
                            or asset.mcp_asset_id
                        )
                        if _is_uuid(cand_id):
                            ref_media_ids.append(str(cand_id))
                            continue
                        cand_local = (
                            (winner.local_path if winner else None)
                            or asset.local_path
                        )
                        resolved_local = _resolve_project_path(
                            project, cand_local, project_dir=project_dir
                        )
                        if (
                            resolved_local is not None
                            and resolved_local.is_file()
                            and self.has_tool("media_upload")
                            and self.has_tool("media_confirm")
                        ):
                            uploaded_uuid = await self.upload_local_image(
                                resolved_local, progress_cb=progress_cb
                            )
                            ref_media_ids.append(uploaded_uuid)
                elif matched_approved_cast:
                    self._log(
                        f"[MCP] Scene {scene.scene_number}: {spec.model_id} forbids combining "
                        "start_image with reference media; keeping start_image only."
                    )

                if follow_shot:
                    ref_media_ids.append(
                        await self.upload_local_image(shot, progress_cb=progress_cb)
                    )
                    full_prompt = (
                        f"{full_prompt}\nThe last reference image is a frame of the original shot. "
                        "Match its framing, camera angle, poses, setting and lighting, redrawn "
                        f"entirely as {project.style_preset}."
                    )

                audio_media_id: str | None = None
                audio_slice_raw = getattr(scene, "source_audio_slice_path", None)
                if (
                    use_original_audio
                    and audio_slice_raw
                    and spec.supports_audio_references
                    and not (start_media_id and spec.forbids_start_with_refs)
                    and self.has_tool("media_upload")
                    and self.has_tool("media_confirm")
                ):
                    resolved_as = _resolve_project_path(
                        project, audio_slice_raw, project_dir=project_dir
                    )
                    if resolved_as is not None and resolved_as.is_file():
                        audio_media_id = await self.upload_local_audio(
                            resolved_as, progress_cb=progress_cb
                        )

                params = self._build_video_model_params(
                    spec,
                    full_prompt,
                    duration_s=scene.duration_s,
                    resolution=res,
                    aspect_ratio=getattr(project, "aspect_ratio", "16:9"),
                    fps=project.fps,
                    enable_audio=want_ai_audio,
                    style_preset=project.style_preset,
                    tempo=scene.tempo.value,
                    creative_controls=proj_cc,
                    ref_media_ids=ref_media_ids,
                    start_media_id=start_media_id,
                    audio_media_id=audio_media_id,
                    prefer_draft=(res == Resolution.DRAFT_480P),
                )

                start_msg = (
                    f"Generating Scene {scene.scene_number:02d} ({scene.window_label()}, "
                    f"{params.get('duration', scene.duration_s)}s @ "
                    f"{params.get('resolution', res.value)}, audio={want_ai_audio}) "
                    f"via '{tool.name}' (model={spec.model_id}, "
                    f"{len(ref_media_ids)} approved refs, ~{est_credits:.2f} cr)..."
                )

            call_args: dict[str, Any] = {
                "params": params,
                "context": "Render scene video clip for multi-studio production storyboard.",
            }
        else:
            cast_serialized: list[dict[str, Any]] = []
            for asset in matched_approved_cast:
                winner = asset.selected_variant()
                aid = (winner.mcp_asset_id if winner else None) or asset.mcp_asset_id
                aurl = (winner.remote_url if winner else None) or asset.remote_url
                entry: dict[str, Any] = {
                    "tag": asset.tag,
                    "name": asset.tag.lstrip("@"),
                    "asset_type": asset.asset_type.value,
                    "prompt": asset.prompt,
                }
                if aid:
                    entry["id"] = aid
                    entry["mcp_asset_id"] = aid
                if aurl:
                    entry["url"] = aurl
                    entry["remote_url"] = aurl
                cast_serialized.append(entry)

            payload: dict[str, Any] = {
                "prompt": full_prompt,
                "style_preset": project.style_preset,
                "style": project.style_preset,
                "duration_s": scene.duration_s,
                "duration": scene.duration_s,
                "resolution": res.value,
                "fps": project.fps,
                "tempo": scene.tempo.value,
                "genre": scene.genre.value,
                "scene_number": scene.scene_number,
                "cast": cast_serialized,
                "cast_tags": [a.tag for a in matched_approved_cast],
                "cast_ids": [c["mcp_asset_id"] for c in cast_serialized if c.get("mcp_asset_id")],
                "cast_urls": [c["remote_url"] for c in cast_serialized if c.get("remote_url")],
                "audio": want_ai_audio,
                "sound": want_ai_audio,
                "mute": not want_ai_audio,
                "allow_audio": want_ai_audio,
                "aspect_ratio": getattr(project, "aspect_ratio", "16:9"),
            }
            call_args = self.build_tool_arguments(tool, payload)
            start_msg = (
                f"Generating Scene {scene.scene_number:02d} ({scene.window_label()}, "
                f"{scene.duration_s:.1f}s @ {res.value}) via MCP tool '{tool.name}' "
                f"(~{est_credits:.2f} cr, {len(matched_approved_cast)} approved cast refs)..."
            )

        self._log(f"[MCP] {start_msg}")
        if progress_cb:
            progress_cb(start_msg)

        extracted = await self._call_tool(tool.name, call_args)
        fields = _extract_fields(extracted, prefer_media="video")
        raw_response: dict[str, Any] = dict(extracted["raw"])

        if fields["error"]:
            raise HiggsfieldMCPError(
                f"Video generation failed for Scene {scene.scene_number}: {fields['error']}"
            )

        job_id: str | None = fields["job_id"]
        remote_url: str | None = fields["remote_url"]
        mcp_asset_id: str | None = fields["mcp_asset_id"]
        inline_media: dict[str, Any] | None = fields["inline_media"]
        actual_credits: float | None = (
            float(fields["credits"]) if fields["credits"] is not None else None
        )

        if job_id and (
            (not remote_url and not inline_media)
            or fields["status"] in _IN_PROGRESS_STATUSES
        ):
            polled = await self.poll_job(
                job_id, progress_cb=progress_cb, prefer_media="video"
            )
            raw_response["poll_result"] = polled.get("raw", polled)
            remote_url = polled.get("remote_url") or remote_url
            mcp_asset_id = polled.get("mcp_asset_id") or mcp_asset_id
            inline_media = polled.get("inline_media") or inline_media
            if polled.get("credits") is not None:
                actual_credits = float(polled["credits"])

        local_path: Path | None = None
        target_file = output_dir / f"scene_{scene.scene_number:02d}_{res.value}.mp4"
        if inline_media and _inline_matches_kind(inline_media, "video"):
            raw_bytes = base64.b64decode(inline_media["data_b64"])
            local_path = _write_bytes_atomic(raw_bytes, target_file)
        elif remote_url:
            if progress_cb:
                progress_cb(
                    f"Downloading Scene {scene.scene_number:02d} ({res.value}) clip..."
                )
            local_path = await self.download_media(
                remote_url, target_file, expected_kind="video"
            )

        if local_path is None or not local_path.is_file() or local_path.stat().st_size == 0:
            diag = self._redact(json.dumps(raw_response, default=str)[:450])
            raise HiggsfieldMCPError(
                f"Video tool '{tool.name}' returned no downloadable video clip "
                f"for Scene {scene.scene_number}. Raw response summary: {diag}"
            )

        final_credits = actual_credits if actual_credits is not None else est_credits
        return GenerationResult(
            tool_name=tool.name,
            job_id=job_id,
            local_path=str(local_path),
            remote_url=remote_url,
            mcp_asset_id=mcp_asset_id,
            credits_estimated=round(float(final_credits), 2),
            raw_response=raw_response,
        )

    # ------------------------------------------------------------------
    # Direct Ad-Hoc Quick Studio Lab Methods (Image, Video, Audio)
    # ------------------------------------------------------------------

    async def generate_quick_image(
        self,
        prompt: str,
        output_dir: Path,
        model_id: str = LIVE_CAST_MODEL,
        resolution: str = "2k",
        aspect_ratio: str = "16:9",
        thinking_level: str | None = "high",
        variant_count: int = 4,
        ref_image_paths: list[Path] | None = None,
        style_id: str | None = None,
        creative_controls: dict[str, Any] | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )
        tool = self.select_tool("anime_cast")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        variants_dir = output_dir / "variants"
        variants_dir.mkdir(parents=True, exist_ok=True)

        spec = await self._resolve_model_spec(model_id, "image")
        if self._is_unified_nested_tool(tool):
            self._validate_spec_for_generic_call(spec, creative_controls=creative_controls)

        count = max(1, min(8, int(variant_count)))
        ref_paths = [Path(p) for p in (ref_image_paths or []) if Path(p).is_file()]
        ref_media_ids: list[str] = []
        if ref_paths and self.has_tool("media_upload") and self.has_tool("media_confirm"):
            limit = spec.max_image_references or len(ref_paths)
            for rp in ref_paths[:limit]:
                ref_media_ids.append(
                    await self.upload_local_image(rp, progress_cb=progress_cb)
                )

        stamp = f"{slugify(model_id)}_{int(time.time())}"
        warnings: list[str] = []

        if self._is_unified_nested_tool(tool):
            (
                collected_items,
                raw_responses,
                total_credits,
                first_job_id,
                first_asset_id,
                warnings,
            ) = await self._execute_unified_image_batches(
                tool,
                spec,
                prompt.strip(),
                label=f"Quick Image ({spec.display_name})",
                count=count,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                thinking_level=thinking_level,
                use_case=None,
                style_id=style_id,
                ref_media_ids=ref_media_ids or None,
                creative_controls=creative_controls,
                progress_cb=progress_cb,
            )
        else:
            args = self.build_tool_arguments(
                tool,
                {
                    "prompt": prompt.strip(),
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "batch_size": count,
                    "thinking_level": thinking_level,
                },
            )
            extracted = await self._call_tool(tool.name, args)
            fields = _extract_fields(extracted, prefer_media="image")
            raw_responses = [dict(extracted["raw"])]
            if fields["error"]:
                raise HiggsfieldMCPError(f"Quick image failed: {fields['error']}")
            first_job_id = fields["job_id"]
            first_asset_id = fields["mcp_asset_id"]
            total_credits = fields["credits"]
            urls = list(fields["remote_urls"])
            inlines = list(fields["inline_medias"])
            if first_job_id and not urls and not inlines:
                polled = await self.poll_job(
                    first_job_id, progress_cb=progress_cb, prefer_media="image"
                )
                urls = list(
                    polled.get("remote_urls")
                    or ([polled["remote_url"]] if polled.get("remote_url") else [])
                )
                inlines = list(
                    polled.get("inline_medias")
                    or ([polled["inline_media"]] if polled.get("inline_media") else [])
                )
                if polled.get("credits") is not None:
                    total_credits = float(polled["credits"])
            collected_items = [
                {"url": u, "inline": None, "asset_id": first_asset_id, "job_id": first_job_id}
                for u in urls
            ] + [
                {"url": None, "inline": im, "asset_id": first_asset_id, "job_id": first_job_id}
                for im in inlines
            ]

        variants, contact_sheet_path = await self._finalize_downloaded_variants(
            collected_items,
            raw_responses,
            tool_name=tool.name,
            label=f"Quick Image ({spec.display_name})",
            slug=stamp,
            count=count,
            output_dir=output_dir,
            variants_dir=variants_dir,
            source_ref_path=ref_paths[0] if ref_paths else None,
            warnings=warnings,
            progress_cb=progress_cb,
        )

        first_variant = variants[0]
        return GenerationResult(
            tool_name=tool.name,
            job_id=first_variant.job_id or first_job_id,
            local_path=first_variant.local_path,
            remote_url=first_variant.remote_url,
            mcp_asset_id=first_variant.mcp_asset_id or first_asset_id,
            credits_estimated=round(float(total_credits if total_credits is not None else 0.0), 2),
            variants=variants,
            contact_sheet_path=str(contact_sheet_path) if contact_sheet_path else None,
            source_ref_media_id=ref_media_ids[0] if ref_media_ids else None,
            warnings=warnings,
            raw_response=raw_responses[0] if len(raw_responses) == 1 else {"batches": raw_responses},
        )

    async def generate_quick_video(
        self,
        prompt: str,
        output_dir: Path,
        model_id: str = "cinematic_studio_video_4_0",
        duration_s: int | None = None,
        resolution: str = "1080p",
        aspect_ratio: str = "16:9",
        fps: int | None = None,
        enable_audio: bool = True,
        ref_image_paths: list[Path] | None = None,
        start_image_path: Path | None = None,
        creative_controls: dict[str, Any] | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )
        tool = self.select_tool("anime_studio")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        spec = await self._resolve_model_spec(model_id, "video")
        if self._is_unified_nested_tool(tool):
            self._validate_spec_for_generic_call(spec, creative_controls=creative_controls)

        ref_media_ids: list[str] = []
        start_media_id: str | None = None

        if self.has_tool("media_upload") and self.has_tool("media_confirm"):
            if start_image_path and Path(start_image_path).is_file():
                start_media_id = await self.upload_local_image(
                    Path(start_image_path), progress_cb=progress_cb
                )
            if not (start_media_id and spec.forbids_start_with_refs):
                limit = spec.max_image_references or 10
                for rp in (ref_image_paths or [])[:limit]:
                    if Path(rp).is_file():
                        ref_media_ids.append(
                            await self.upload_local_image(Path(rp), progress_cb=progress_cb)
                        )
            elif ref_image_paths:
                self._log(
                    f"[MCP] Quick Video ({spec.model_id}): model forbids combining "
                    "start_image with reference media; keeping start_image only."
                )

        eff_dur = duration_s if duration_s is not None else spec.default_duration

        if self._is_unified_nested_tool(tool):
            params = self._build_video_model_params(
                spec,
                prompt.strip(),
                duration_s=eff_dur,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                fps=fps,
                enable_audio=enable_audio,
                creative_controls=creative_controls,
                ref_media_ids=ref_media_ids or None,
                start_media_id=start_media_id,
                prefer_draft=str(resolution).lower() == "480p",
            )
            call_args: dict[str, Any] = {
                "params": params,
                "context": "Generate ad-hoc studio video clip in Quick Studio Lab.",
            }
        else:
            call_args = self.build_tool_arguments(
                tool,
                {
                    "prompt": prompt.strip(),
                    "duration_s": eff_dur,
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "fps": fps,
                    "audio": enable_audio,
                    "sound": enable_audio,
                    "mute": not enable_audio,
                    "allow_audio": enable_audio,
                },
            )

        dur_label = f"{eff_dur}s" if eff_dur is not None else "auto-dur"
        start_msg = (
            f"Generating Quick Video ({spec.display_name}, {dur_label} @ {resolution}, "
            f"audio={enable_audio}) via '{tool.name}'..."
        )
        self._log(f"[MCP] {start_msg}")
        if progress_cb:
            progress_cb(start_msg)

        extracted = await self._call_tool(tool.name, call_args)
        fields = _extract_fields(extracted, prefer_media="video")
        raw_response = dict(extracted["raw"])

        if fields["error"]:
            raise HiggsfieldMCPError(f"Quick video failed: {fields['error']}")

        job_id = fields["job_id"]
        remote_url = fields["remote_url"]
        mcp_asset_id = fields["mcp_asset_id"]
        inline_media = fields["inline_media"]
        actual_credits: float | None = (
            float(fields["credits"]) if fields["credits"] is not None else None
        )

        if job_id and (
            (not remote_url and not inline_media)
            or fields["status"] in _IN_PROGRESS_STATUSES
        ):
            polled = await self.poll_job(
                job_id, progress_cb=progress_cb, prefer_media="video"
            )
            raw_response["poll_result"] = polled.get("raw", polled)
            remote_url = polled.get("remote_url") or remote_url
            mcp_asset_id = polled.get("mcp_asset_id") or mcp_asset_id
            inline_media = polled.get("inline_media") or inline_media
            if polled.get("credits") is not None:
                actual_credits = float(polled["credits"])

        stamp = f"{slugify(model_id)}_{int(time.time())}"
        target_file = output_dir / f"{stamp}.mp4"
        local_path: Path | None = None
        if inline_media and _inline_matches_kind(inline_media, "video"):
            local_path = _write_bytes_atomic(
                base64.b64decode(inline_media["data_b64"]), target_file
            )
        elif remote_url:
            if progress_cb:
                progress_cb(f"Downloading Quick Video ({spec.display_name})...")
            local_path = await self.download_media(
                remote_url, target_file, expected_kind="video"
            )

        if local_path is None or not local_path.is_file() or local_path.stat().st_size == 0:
            diag = self._redact(json.dumps(raw_response, default=str)[:450])
            raise HiggsfieldMCPError(
                f"Quick video tool '{tool.name}' returned no downloadable clip. "
                f"Raw response summary: {diag}"
            )

        return GenerationResult(
            tool_name=tool.name,
            job_id=job_id,
            local_path=str(local_path),
            remote_url=remote_url,
            mcp_asset_id=mcp_asset_id,
            credits_estimated=round(float(actual_credits if actual_credits is not None else 0.0), 2),
            raw_response=raw_response,
        )

    async def generate_quick_audio(
        self,
        prompt: str,
        output_dir: Path,
        model_id: str = LIVE_AUDIO_MODEL,
        duration_s: float | None = None,
        voice_id: str | None = None,
        force_instrumental: bool = False,
        progress_cb: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        """Ad-hoc audio/voice/music/SFX generation via live `generate_audio` MCP tool."""
        if not self.is_connected or self._session is None:
            raise MCPNotConnectedError(
                "Higgsfield MCP client is not connected. Call connect() first."
            )
        if not self.has_tool("generate_audio"):
            raise MCPToolNotFoundError(
                "Higgsfield MCP server does not expose `generate_audio`."
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        spec = await self._resolve_model_spec(model_id, "audio")
        self._validate_spec_for_generic_call(spec)

        params = self._build_audio_model_params(
            spec,
            prompt.strip(),
            duration_s=duration_s,
            voice_id=voice_id,
            force_instrumental=force_instrumental,
        )
        start_msg = f"Generating Quick Audio ({spec.display_name}) via 'generate_audio'..."
        self._log(f"[MCP] {start_msg}")
        if progress_cb:
            progress_cb(start_msg)

        extracted = await self._call_tool(
            "generate_audio",
            {
                "params": params,
                "context": "Generate ad-hoc studio audio, voice, music, or SFX.",
            },
        )
        fields = _extract_fields(extracted, prefer_media="audio")
        raw_response = dict(extracted["raw"])

        if fields["error"]:
            raise HiggsfieldMCPError(f"Quick audio failed: {fields['error']}")

        job_id = fields["job_id"]
        remote_url = fields["remote_url"]
        mcp_asset_id = fields["mcp_asset_id"]
        inline_media = fields["inline_media"]
        actual_credits: float | None = (
            float(fields["credits"]) if fields["credits"] is not None else None
        )

        if job_id and (
            (not remote_url and not inline_media)
            or fields["status"] in _IN_PROGRESS_STATUSES
        ):
            polled = await self.poll_job(
                job_id, progress_cb=progress_cb, prefer_media="audio"
            )
            raw_response["poll_result"] = polled.get("raw", polled)
            remote_url = polled.get("remote_url") or remote_url
            mcp_asset_id = polled.get("mcp_asset_id") or mcp_asset_id
            inline_media = polled.get("inline_media") or inline_media
            if polled.get("credits") is not None:
                actual_credits = float(polled["credits"])

        stamp = f"{slugify(model_id)}_{int(time.time())}"
        local_path: Path | None = None
        if inline_media and _inline_matches_kind(inline_media, "audio"):
            ext = _extension_for_audio(mime_type=inline_media.get("mime_type"))
            local_path = _write_bytes_atomic(
                base64.b64decode(inline_media["data_b64"]),
                output_dir / f"{stamp}{ext}",
            )
        elif remote_url:
            ext = _extension_for_audio(url=remote_url)
            if progress_cb:
                progress_cb(f"Downloading Quick Audio ({spec.display_name})...")
            local_path = await self.download_media(
                remote_url, output_dir / f"{stamp}{ext}", expected_kind="audio"
            )

        if local_path is None or not local_path.is_file() or local_path.stat().st_size == 0:
            diag = self._redact(json.dumps(raw_response, default=str)[:450])
            raise HiggsfieldMCPError(
                f"Audio tool 'generate_audio' returned no downloadable audio file. "
                f"Raw response summary: {diag}"
            )

        return GenerationResult(
            tool_name="generate_audio",
            job_id=job_id,
            local_path=str(local_path),
            remote_url=remote_url,
            mcp_asset_id=mcp_asset_id,
            credits_estimated=round(float(actual_credits if actual_credits is not None else 0.0), 2),
            raw_response=raw_response,
        )
