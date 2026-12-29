"""Multi-Studio storyboard & idea builder with Gemini 2.5 Flash, cut-aligned timing, and non-destructive merge."""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from models import (
    AssetType,
    CastAsset,
    DEFAULT_CAST_RESOLUTION,
    DEFAULT_CAST_THINKING,
    DEFAULT_CAST_VARIANTS,
    MAX_SCENE_DURATION_S,
    MAX_TARGET_DURATION_S,
    Project,
    ProjectMode,
    STUDIO_PROFILE_DEFAULTS,
    STYLE_PRESETS,
    SceneGenre,
    SceneSpec,
    SceneTempo,
    StudioProfile,
    slugify,
)

DEFAULT_FALLBACK_DURATION_S: float = 180.0
DEFAULT_TARGET_CHUNK_S: float = 35.0
DEFAULT_CUT_ALIGNED_MAX_SCENE_S: float = 15.0
DEFAULT_MIN_SCENE_DURATION_S: float = 3.0
STALE_TIMELINE_FINGERPRINT: str = "__stale_timeline_changed__"
GEMINI_STORYBOARD_MODEL: str = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# Internal structured output schemas for Gemini
# ---------------------------------------------------------------------------


class _GeminiCastItem(BaseModel):
    tag: str
    asset_type: AssetType
    prompt: str
    source_ref_timestamp_s: float | None = Field(default=None, ge=0.0)


class _GeminiSceneItem(BaseModel):
    scene_number: int = Field(ge=1)
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    tempo: SceneTempo = SceneTempo.STEADY
    genre: SceneGenre = SceneGenre.THRILLER
    prompt: str
    cast_tags: list[str] = Field(default_factory=list)


class _GeminiStoryboardPayload(BaseModel):
    cast: list[_GeminiCastItem] = Field(default_factory=list)
    scenes: list[_GeminiSceneItem] = Field(default_factory=list)


class _GeminiIdeaItem(BaseModel):
    title: str
    logline: str
    idea_prompt: str
    style_preset: str = ""


class _GeminiIdeasPayload(BaseModel):
    ideas: list[_GeminiIdeaItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Offline creative idea bank (multi-studio)
# ---------------------------------------------------------------------------

_OFFLINE_IDEA_BANK: dict[str, list[dict[str, str]]] = {
    StudioProfile.CINEMA_STUDIO.value: [
        {
            "title": "Last Train Through Kyoto Fog",
            "logline": "A sleep-deprived courier swaps briefcases aboard a midnight sleeper as rain blurs neon reflections across 35mm anamorphic glass.",
            "idea_prompt": "Atmospheric 35mm neo-noir thriller set aboard a rain-streaked sleeper train cutting through Kyoto mountain fog: a weary courier notices an identical steel case across the aisle, triggering a silent cat-and-mouse standoff down narrow mahogany corridors as station lights strobe past the windows.",
            "style_preset": "Cinematic 35mm Film",
        },
        {
            "title": "Salt Flats Ignition",
            "logline": "At dawn on Bonneville's mirror-wet salt flats, an engineer fires up a hand-built turbine racer for one final speed record.",
            "idea_prompt": "Sweeping 35mm filmic drama on glassy flooded desert salt flats at golden hour: crisp cockpit close-ups, trembling pressure gauges, roaring turbine ignition, low tracking camera skimming centimeters above reflective salt water as the silver prototype accelerates into horizon haze.",
            "style_preset": "Cinematic 35mm Film",
        },
        {
            "title": "The Lighthouse Frequency",
            "logline": "During a North Atlantic gale, a coastal radio operator decodes a broadcast transmitting from her own tower fifty years earlier.",
            "idea_prompt": "Moody coastal thriller on jagged wet basalt cliffs under storm lightning: warm tungsten bulb glow inside a cramped brass-and-vacuum-tube lighthouse radio room, crackling oscilloscope waves, frantic notebook sketches, and an eerie figure appearing outside the storm-lashed glass.",
            "style_preset": "Neo-Noir Thriller",
        },
        {
            "title": "Glasshouse Heist",
            "logline": "Two art restorers pull off a silent daytime swap inside a sunlit botanical museum packed with visitors.",
            "idea_prompt": "Sleek heist short film inside a towering Victorian glass conservatory bathed in diffused sunlight: handheld precision framing, synchronized watches, subtle hand signals across lush fern alcoves, a breath-holding lock bypass, and a calm walk into busy rain-slick city traffic.",
            "style_preset": "Photorealistic Live-Action",
        },
    ],
    StudioProfile.ANIME_STUDIO.value: [
        {
            "title": "Orbital Salvage Unit 09",
            "logline": "Two rookie EVA mechanics chase a runaway fusion core tumbling through a sunlit ring of shattered satellites.",
            "idea_prompt": "1990s Retro Cel anime space action: crisp ink linework, battered thruster packs, zero-gravity tether swings between spinning solar arrays, glowing warning CRTs inside helmet HUDs, and a last-second magnetic grapple above Earth's curved blue horizon.",
            "style_preset": "1990s Retro Cel",
        },
        {
            "title": "Rain Over Shinjuku Arcade",
            "logline": "A midnight street-racing mechanic tests an illegally tuned hoverbike through neon-soaked elevated expressways.",
            "idea_prompt": "Cyberpunk OVA anime showcase with hand-drawn speed lines, reflected kanji puddles, roaring turbine spool-up in a cluttered underground garage, and a razor-close drift beneath monorail arches as pursuit drones sweep searchlights through the mist.",
            "style_preset": "Cyberpunk OVA",
        },
        {
            "title": "Windmill Valley Messenger",
            "logline": "A young glider courier races an incoming summer squall to deliver a sealed brass compass before dusk.",
            "idea_prompt": "Hand-Painted Storybook anime adventure across towering cumulus clouds and terraced emerald valleys: hand-painted gouache skies, fluttering linen wings, spinning wooden windmills, warm nostalgic sunset light, and a triumphant landing beside a cliffside bell tower.",
            "style_preset": "Hand-Painted Storybook",
        },
        {
            "title": "Blade of the Quiet Shrine",
            "logline": "In an autumn bamboo grove at twilight, two rival swordsmiths settle a decade-old wager in a single decisive exchange.",
            "idea_prompt": "High-contrast Modern TV Anime action duel among drifting crimson maple leaves: razor-sharp sakuga impact frames, slow-motion rainwater droplets suspended in midair, steel ringing against steel, and calm aftermath as temple lanterns flicker awake.",
            "style_preset": "Action",
        },
    ],
    StudioProfile.SEEDANCE_OMNI.value: [
        {
            "title": "Europa Sub-Ice Descent",
            "logline": "A deep-ocean probe breaches Jupiter's ice crust and illuminates a bioluminescent trench pulsing with rhythmic signals.",
            "idea_prompt": "Sci-Fi Blockbuster sequence with full natural sound design: ice drill vibrations, creaking titanium pressure hull plunging into pitch-black abyssal water, floodlights revealing towering hydrothermal spires and synchronized glowing alien currents.",
            "style_preset": "Sci-Fi Blockbuster",
        },
        {
            "title": "Chrono-Market 2099",
            "logline": "A street photographer captures a split-second glitch where an entire floating night market freezes except one stranger.",
            "idea_prompt": "High-energy sci-fi short across multi-tier holographic street stalls: steam rising from noodle carts, drones weaving overhead, sudden time-freeze ripple across rain droplets, and a breathless foot chase over wet rooftop billboards.",
            "style_preset": "Sci-Fi Blockbuster",
        },
        {
            "title": "Solar Sail Regatta",
            "logline": "Pilot rivals unfurl kilometer-wide gold foil sails to slingshot around a blazing corona.",
            "idea_prompt": "Monumental orbital spectacle with sweeping camera arcs: shimmering gold solar sails unfurling against violet nebula dust, tense helmet comms inside minimalist glass cockpits, and blinding plasma flares skimming the hull.",
            "style_preset": "Sci-Fi Blockbuster",
        },
        {
            "title": "Echoes in the Brutalist Vault",
            "logline": "An acoustic archaeologist triggers a dormant subterranean monolith that reshapes an entire concrete cavern with sound.",
            "idea_prompt": "Tactile sci-fi thriller inside colossal monolithic concrete halls: resonant bass pulses rippling shallow floor pools, dust levitating off carved stone geometry, and shifting architectural light shafts.",
            "style_preset": "Neo-Noir Thriller",
        },
    ],
    StudioProfile.KLING_STUDIO.value: [
        {
            "title": "Alpine Ridge Extraction",
            "logline": "A mountain rescue pilot threads a twin-rotor helicopter through swirling whiteout snow to reach stranded climbers.",
            "idea_prompt": "Photorealistic live-action rescue thriller across razor-sharp snow peaks: violent rotor wash whipping powder across the lens, tense cockpit instrument callouts, steady winch descent down a vertical granite face, and dramatic lift-off out of the canyon.",
            "style_preset": "Photorealistic Live-Action",
        },
        {
            "title": "The Watchmaker's Automaton",
            "logline": "Inside a candlelit Geneva workshop, a centuries-old brass clockwork bird stirs to life on its own.",
            "idea_prompt": "Macro photorealistic live-action short: interlocking golden escapement gears, warm amber lamp glare, dust motes swirling in shafted window light, delicate engraved feathers flexing as the mechanical bird takes flight across the wooden workbench.",
            "style_preset": "Cinematic 35mm Film",
        },
        {
            "title": "Midnight Ramen Counter",
            "logline": "After a stormy shift, two strangers share quiet conversation over steaming bowls in a six-seat Tokyo alley shop.",
            "idea_prompt": "Intimate observational live-action drama: condensation running down sliding glass doors, ladle pouring rich broth into ceramic bowls, gentle steam illuminated by warm hanging paper lanterns, natural ambient rain and quiet street footsteps.",
            "style_preset": "Documentary Natural",
        },
        {
            "title": "Desert Rally Stage 7",
            "logline": "A dust-caked rally navigator reads pace notes at 160 km/h across hairpin red-rock canyon switchbacks.",
            "idea_prompt": "Kinetic live-action motorsport action: roaring turbo gravel spray, tight roll-cage cockpit POV, golden canyon sun slicing through roostertails of crimson dust, dramatic slow-motion crest jump and controlled drift finish.",
            "style_preset": "Photorealistic Live-Action",
        },
    ],
    StudioProfile.FLUX_STUDIO.value: [
        {
            "title": "Obsidian Chronograph Reveal",
            "logline": "Liquid mercury beads coalesce in zero gravity to sculpt a matte-titanium mechanical watch in dramatic studio light.",
            "idea_prompt": "Ultra-crisp Commercial Studio product film: dark obsidian cyclorama, rim-lit droplets flowing seamlessly over brushed titanium bezels, sapphire crystal refraction, ticking macro sweep-second hand, and clean minimalist hero reveal.",
            "style_preset": "Commercial Studio",
        },
        {
            "title": "Espresso Alchemy",
            "logline": "High-speed macro choreography follows roasted beans, golden crema bloom, and swirling velvet milk in sunlit minimalism.",
            "idea_prompt": "Sleek Commercial Studio visual showcase: crisp overhead geometry, warm architectural shadows on travertine stone, rich tiger-striped espresso extraction in slow motion, tactile ceramic textures, and inviting steam curls.",
            "style_preset": "Commercial Studio",
        },
        {
            "title": "Kinetic Sneaker Blueprint",
            "logline": "Woven carbon threads stitch themselves in midair into a neon-accented running shoe pounding wet city asphalt.",
            "idea_prompt": "Dynamic Commercial Studio brand spot transitioning from sterile white studio macro weaving into moody twilight urban sprint footfalls, splashing puddles and crisp rim highlights.",
            "style_preset": "Commercial Studio",
        },
        {
            "title": "Nordic Cabin Architecture",
            "logline": "From frosty sunrise to aurora nightfall, a cantilevered cedar-and-glass fjord cabin breathes with the shifting Arctic light.",
            "idea_prompt": "Architectural Commercial Studio timelapse short: crisp timber grain, panoramic reflection of icy fjord waters, fireplace ember glow awakening indoors as emerald northern lights drift above snowy pines.",
            "style_preset": "Documentary Natural",
        },
    ],
    StudioProfile.WAN_STUDIO.value: [
        {
            "title": "Harbor Mist Informant",
            "logline": "Beneath sodium fog lamps at a deserted container terminal, an undercover detective intercepts a coded ledger.",
            "idea_prompt": "Gritty Neo-Noir Thriller along rain-slick industrial docks: towering crane silhouettes in thick sea mist, flashing tugboat beacons, tense footsteps echoing between rusted steel containers, and an abrupt escape into rolling harbor fog.",
            "style_preset": "Neo-Noir Thriller",
        },
        {
            "title": "Paper Lantern Parade",
            "logline": "A lost child follows a floating trail of glowing origami cranes through a bustling riverside festival.",
            "idea_prompt": "Poetic 3D Stylized Feature short glowing with thousands of warm river lanterns: reflections shimmering across dark water, whimsical floating paper cranes guiding past lively stalls, culminating in a joyful reunion on an arched stone bridge.",
            "style_preset": "3D Stylized Feature",
        },
        {
            "title": "Rooftop Pigeon Keeper",
            "logline": "Above a dense sunset metropolis, an elderly keeper releases a flock that paints sweeping ribbons across amber clouds.",
            "idea_prompt": "Lyrical Documentary Natural portrait: wooden rooftop coop silhouetted against warm golden skyline haze, rhythmic wingbeats bursting skyward, graceful aerial choreography circling brick water towers.",
            "style_preset": "Documentary Natural",
        },
        {
            "title": "Velvet Jazz Basement",
            "logline": "A trumpeter steps up to a vintage ribbon mic in a smoky subterranean club and turns a quiet Tuesday electric.",
            "idea_prompt": "Richly lit Neo-Noir music vignette: amber spotlight glinting off tarnished brass, upright bass fingers dancing in shallow depth-of-field, subtle crowd silhouettes nodding in rhythm.",
            "style_preset": "Cinematic 35mm Film",
        },
    ],
    StudioProfile.VEO_STUDIO.value: [
        {
            "title": "Matchstick to Wildfire",
            "logline": "An intense series of crisp 6–8 second visual vignettes tracing a single spark from a quiet cabin hearth to soaring embers.",
            "idea_prompt": "Tight, high-impact photorealistic vignettes built for crisp 6-to-8-second beats: close-up strike of a wooden match, crackling pine hearth reflections in watchful eyes, chimney sparks rising into a starry alpine night.",
            "style_preset": "Photorealistic Live-Action",
        },
        {
            "title": "Tidepool Microcosm",
            "logline": "Crystal-clear coastal macro vignettes capture anemones, darting shore crabs, and surging Pacific surf at golden hour.",
            "idea_prompt": "Crisp Documentary Natural micro-story in 6-to-8-second shots: emerald sunlit tidepool caustics, delicate sea anemones swaying, crashing turquoise spray in slow motion, and gull silhouettes gliding across sunset surf.",
            "style_preset": "Documentary Natural",
        },
        {
            "title": "Origami Fox Awakening",
            "logline": "On a rainy windowsill, a folded crimson paper fox springs to life and explores a miniature desk city of stacked books.",
            "idea_prompt": "Charming 3D Stylized Feature vignettes: crisp paper creases animating smoothly under warm desk-lamp light, playful leaps across hardcover bridges, rain tapping steadily on the windowpane outside.",
            "style_preset": "3D Stylized Feature",
        },
        {
            "title": "Neon Subway Rush",
            "logline": "Punchy rhythmic 6-second cuts follow a skateboarder racing a downtown express train from platform to sunlit street.",
            "idea_prompt": "Energetic photorealistic urban sequence: tiled subway tunnels, whooshing silver train doors, tight low-angle wheel grind up concrete stairs, bursting out into dazzling afternoon boulevard light.",
            "style_preset": "Photorealistic Live-Action",
        },
    ],
}


def _generate_ideas_with_gemini_sync(
    topic: str,
    studio_profile: str,
    target_duration_s: float,
    count: int,
) -> list[dict[str, Any]]:
    from google import genai  # type: ignore[import-untyped]
    from google.genai import types  # type: ignore[import-untyped]

    profile_cfg = STUDIO_PROFILE_DEFAULTS.get(
        studio_profile, STUDIO_PROFILE_DEFAULTS[StudioProfile.CINEMA_STUDIO.value]
    )
    client = genai.Client()

    topic_line = (
        f"- User Topic / Inspiration: {topic.strip()}\n"
        if topic.strip()
        else "- User Topic / Inspiration: Surprise me with diverse, cinematic, visually unforgettable concepts.\n"
    )
    prompt = (
        "You are a creative showrunner pitching original short-film and visual concepts "
        "for a multi-studio AI video production suite.\n"
        f"{topic_line}"
        f"- Studio Profile: {profile_cfg['label']} ({studio_profile}, default video model: {profile_cfg['video_model']})\n"
        f"- Target Runtime: {target_duration_s:.1f} seconds\n"
        f"- Allowed Style Presets: {', '.join(STYLE_PRESETS)}\n"
        f"- Requested Count: {count} distinct ideas\n\n"
        "For each idea, return a punchy title, a 1-sentence logline, a rich visual "
        "idea_prompt (2-3 sentences of cinematography, characters, setting, and sound mood), "
        "and a style_preset picked from the allowed list."
    )

    response = client.models.generate_content(
        model=GEMINI_STORYBOARD_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_GeminiIdeasPayload,
            temperature=0.8,
        ),
    )

    parsed: Any = getattr(response, "parsed", None)
    if parsed is None:
        raw_text = getattr(response, "text", None) or ""
        if not raw_text.strip():
            raise ValueError("Gemini returned an empty ideas response")
        payload = _GeminiIdeasPayload.model_validate_json(raw_text)
    elif isinstance(parsed, _GeminiIdeasPayload):
        payload = parsed
    else:
        payload = _GeminiIdeasPayload.model_validate(parsed)

    results: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for item in payload.ideas[:count]:
        title = item.title.strip()
        if not title:
            continue
        base_slug = slugify(title)
        unique_slug = base_slug
        suffix = 2
        while unique_slug in seen_slugs:
            unique_slug = f"{base_slug[:58]}-{suffix}"
            suffix += 1
        seen_slugs.add(unique_slug)

        preset = item.style_preset.strip()
        if preset not in STYLE_PRESETS:
            preset = str(profile_cfg["default_style"])

        results.append(
            {
                "title": title,
                "slug": unique_slug,
                "logline": item.logline.strip() or title,
                "idea_prompt": item.idea_prompt.strip() or item.logline.strip() or title,
                "studio_profile": studio_profile,
                "style_preset": preset,
                "target_duration_s": round(target_duration_s, 1),
                "fps": int(profile_cfg["default_fps"]),
            }
        )

    if not results:
        raise ValueError("Gemini returned zero valid ideas")
    return results


def _build_offline_ideas(
    topic: str,
    studio_profile: str,
    target_duration_s: float,
    count: int,
) -> list[dict[str, Any]]:
    profile_cfg = STUDIO_PROFILE_DEFAULTS.get(
        studio_profile, STUDIO_PROFILE_DEFAULTS[StudioProfile.CINEMA_STUDIO.value]
    )
    bank = _OFFLINE_IDEA_BANK.get(
        studio_profile, _OFFLINE_IDEA_BANK[StudioProfile.CINEMA_STUDIO.value]
    )
    clean_topic = topic.strip()

    pool: list[dict[str, str]] = list(bank)
    if len(pool) < count:
        for key, items in _OFFLINE_IDEA_BANK.items():
            if key != studio_profile:
                pool.extend(items)

    ideas: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()

    if clean_topic:
        topic_title = clean_topic.strip().rstrip(".!?")
        topic_short = topic_title[:42].strip()
        angles = [
            (
                f"{topic_short}: Opening Reckoning",
                f"A tense character-driven short centered on {topic_title}, building from quiet atmosphere to an unforgettable visual climax.",
                f"{profile_cfg['default_style']} short film exploring {topic_title}: intimate character framing, tactile lighting, deliberate pacing that escalates into a vivid central confrontation with rich ambient sound and natural dialogue.",
            ),
            (
                f"{topic_short} — Midnight Run",
                f"A high-momentum kinetic sequence reimagining {topic_title} through sweeping tracking shots and stark nocturnal lighting.",
                f"Dynamic {profile_cfg['default_style']} visual showcase inspired by {topic_title}: sweeping camera movement, reflective rain-slick surfaces, sharp silhouette beats, and pulse-pounding kinetic motion.",
            ),
            (
                f"Inside {topic_short}",
                f"An intimate observational study uncovering the hidden human craft and fragile stakes behind {topic_title}.",
                f"Intimate close-focus story delving into {topic_title}: macro tactile textures, natural daylight shifting across expressive faces, quiet tension, and an emotionally resonant final wide shot.",
            ),
            (
                f"{topic_short}: Horizon Shift",
                f"A sweeping atmospheric odyssey taking {topic_title} to monumental scale across dramatic light and sound.",
                f"Grand-scale {profile_cfg['default_style']} vision of {topic_title}: monumental wide establishing shots, dramatic weather and color shifts, unforgettable hero silhouette, and haunting atmospheric finish.",
            ),
        ]
        for idx in range(count):
            title_t, logline_t, prompt_t = angles[idx % len(angles)]
            if idx >= len(angles):
                title_t = f"{title_t} #{idx + 1}"
            base_slug = slugify(title_t)
            unique_slug = base_slug
            n = 2
            while unique_slug in seen_slugs:
                unique_slug = f"{base_slug[:58]}-{n}"
                n += 1
            seen_slugs.add(unique_slug)
            ideas.append(
                {
                    "title": title_t,
                    "slug": unique_slug,
                    "logline": logline_t,
                    "idea_prompt": prompt_t,
                    "studio_profile": studio_profile,
                    "style_preset": str(profile_cfg["default_style"]),
                    "target_duration_s": round(target_duration_s, 1),
                    "fps": int(profile_cfg["default_fps"]),
                }
            )
        return ideas

    for item in pool[:count]:
        title = item["title"]
        base_slug = slugify(title)
        unique_slug = base_slug
        n = 2
        while unique_slug in seen_slugs:
            unique_slug = f"{base_slug[:58]}-{n}"
            n += 1
        seen_slugs.add(unique_slug)
        ideas.append(
            {
                "title": title,
                "slug": unique_slug,
                "logline": item["logline"],
                "idea_prompt": item["idea_prompt"],
                "studio_profile": studio_profile,
                "style_preset": item["style_preset"],
                "target_duration_s": round(target_duration_s, 1),
                "fps": int(profile_cfg["default_fps"]),
            }
        )
    return ideas


async def generate_video_ideas(
    topic: str = "",
    studio_profile: str = "cinema_studio",
    target_duration_s: float = 60.0,
    count: int = 4,
    log_cb: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Generate creative original video project pitches via Gemini 2.5 Flash or offline bank."""

    def _log(msg: str) -> None:
        if log_cb is not None:
            log_cb(msg)

    norm_profile = (studio_profile or StudioProfile.CINEMA_STUDIO.value).strip().lower()
    if norm_profile not in STUDIO_PROFILE_DEFAULTS:
        norm_profile = StudioProfile.CINEMA_STUDIO.value
    clamped_dur = round(min(MAX_TARGET_DURATION_S, max(3.0, float(target_duration_s))), 1)
    clamped_count = max(1, min(12, int(count)))

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            _log(
                f"Generating {clamped_count} {norm_profile} ideas via {GEMINI_STORYBOARD_MODEL}..."
            )
            ideas = await asyncio.to_thread(
                _generate_ideas_with_gemini_sync,
                topic,
                norm_profile,
                clamped_dur,
                clamped_count,
            )
            _log(f"Generated {len(ideas)} video ideas via Gemini.")
            return ideas
        except ImportError:
            _log("google-genai not installed; using offline creative idea bank.")
        except Exception as exc:
            _log(f"Gemini idea generation failed ({exc}); using offline creative idea bank.")
    else:
        _log("GEMINI_API_KEY not set; using offline multi-studio idea bank.")

    return _build_offline_ideas(topic, norm_profile, clamped_dur, clamped_count)


# ---------------------------------------------------------------------------
# Duration planning, discrete option packing & cut-aligned splitting
# ---------------------------------------------------------------------------


def _split_ms_evenly(total_ms: int, max_chunk_ms: int) -> list[int]:
    """Split total_ms into contiguous positive chunks each <= max_chunk_ms."""
    if total_ms <= 0:
        raise ValueError("total_ms must be > 0")
    count = max(1, math.ceil(total_ms / max_chunk_ms))
    base, rem = divmod(total_ms, count)
    return [base + (1 if i < rem else 0) for i in range(count)]


def _decompose_discrete_durations_ms(
    target_ms: int, duration_options: list[int], max_chunk_ms: int
) -> list[int]:
    """Decompose target_ms using discrete duration_options (seconds) with minimal scenes."""
    valid_opts = sorted(
        {
            int(opt)
            for opt in duration_options
            if opt > 0 and int(opt) * 1000 <= max_chunk_ms
        }
    )
    if not valid_opts:
        return _split_ms_evenly(target_ms, max_chunk_ms)

    cap_ms = min(max_chunk_ms, valid_opts[-1] * 1000)

    if target_ms % 1000 == 0:
        target_int = target_ms // 1000
        if target_int <= 3600:
            dp: list[tuple[int, int] | None] = [None] * (target_int + 1)
            dp[0] = (0, 0)
            for s in range(1, target_int + 1):
                best: tuple[int, int] | None = None
                for opt in reversed(valid_opts):
                    if s >= opt and dp[s - opt] is not None:
                        cand_cnt = dp[s - opt][0] + 1  # type: ignore[index]
                        if best is None or cand_cnt < best[0]:
                            best = (cand_cnt, opt)
                dp[s] = best
            if dp[target_int] is not None:
                chunks_s: list[int] = []
                cur = target_int
                while cur > 0:
                    opt = dp[cur][1]  # type: ignore[index]
                    chunks_s.append(opt)
                    cur -= opt
                chunks_s.sort(reverse=True)
                return [c * 1000 for c in chunks_s]

    if target_ms <= cap_ms:
        return [target_ms]

    chunks_ms: list[int] = []
    remaining = target_ms
    min_opt_ms = valid_opts[0] * 1000
    largest_ms = valid_opts[-1] * 1000
    while remaining > cap_ms:
        picked = largest_ms
        if remaining - largest_ms < min_opt_ms:
            for opt in reversed(valid_opts):
                opt_ms = opt * 1000
                if remaining - opt_ms >= min_opt_ms:
                    picked = opt_ms
                    break
            else:
                chunks_ms.extend(_split_ms_evenly(remaining, cap_ms))
                remaining = 0
                break
        chunks_ms.append(picked)
        remaining -= picked
    if remaining > 0:
        chunks_ms.append(remaining)
    return chunks_ms


def _plan_legal_durations_ms(
    target_ms: int,
    min_chunk_ms: int,
    max_chunk_ms: int,
    duration_options: list[int] | None = None,
) -> list[int]:
    """Plan model-legal contiguous scene durations summing to exact target_ms.

    - When ``duration_options`` is set (e.g. Veo ``[4, 6, 8]``), packs exact discrete options.
    - When ``target_ms`` is an exact integer number of seconds, plans exact integer-second
      chunks in ``[min_s, max_s]`` (zero fractional `.5s` drift on Original Ideas!).
    - When ``target_ms`` is fractional, keeps prefix scenes exact integer seconds in
      ``[min_s, max_s]`` and places the sub-second remainder cleanly on the final scene.
    """
    if target_ms <= 0:
        raise ValueError("target_ms must be > 0")

    if duration_options:
        return _decompose_discrete_durations_ms(target_ms, duration_options, max_chunk_ms)

    max_s = max(1, int(math.floor(max_chunk_ms / 1000.0)))
    min_s = max(1, min(max_s, int(math.ceil(max(1000, min_chunk_ms) / 1000.0))))

    if target_ms % 1000 == 0:
        target_s = target_ms // 1000
        if target_s <= max_s:
            return [target_ms]
        pref_s = min(max_s, max(min_s, int(round(DEFAULT_TARGET_CHUNK_S))))
        count = max(1, math.ceil(target_s / pref_s))
        while math.ceil(target_s / count) > max_s:
            count += 1
        # Avoid shrinking below min_s if fewer scenes still satisfy <= max_s
        while count > 1 and (target_s // count) < min_s and math.ceil(target_s / (count - 1)) <= max_s:
            count -= 1
        base, rem = divmod(target_s, count)
        return [(base + (1 if i < rem else 0)) * 1000 for i in range(count)]

    # Fractional target (e.g. probed video 112.500s or 234.754s)
    if target_ms <= max_chunk_ms:
        return [target_ms]

    preferred_ms = min(max_chunk_ms, max(min_chunk_ms, int(round(DEFAULT_TARGET_CHUNK_S * 1000))))
    count = max(2, math.ceil(target_ms / max(1000, preferred_ms)))
    while math.ceil(target_ms / count) > max_chunk_ms:
        count += 1

    # Make the first (count - 1) chunks clean integer seconds so only the final scene carries sub-second precision
    avg_s = target_ms / 1000.0 / count
    prefix_s = max(min_s, min(max_s, int(round(avg_s))))
    while prefix_s > min_s and (target_ms - prefix_s * 1000 * (count - 1)) < min_chunk_ms:
        prefix_s -= 1
    while prefix_s < max_s and (target_ms - prefix_s * 1000 * (count - 1)) > max_chunk_ms:
        prefix_s += 1

    rem_ms = target_ms - prefix_s * 1000 * (count - 1)
    if 0 < rem_ms <= max_chunk_ms:
        return [prefix_s * 1000] * (count - 1) + [rem_ms]

    # Fallback even split (guarantees exact sum and <= max_chunk_ms)
    return _split_ms_evenly(target_ms, max_chunk_ms)


def _clone_scene(
    template: SceneSpec,
    *,
    scene_number: int,
    start_ms: int,
    end_ms: int,
    prompt_suffix: str = "",
) -> SceneSpec:
    start_s = round(start_ms / 1000.0, 3)
    end_s = round(end_ms / 1000.0, 3)
    duration_s = round((end_ms - start_ms) / 1000.0, 3)
    prompt = template.prompt.strip()
    if prompt_suffix and not prompt.endswith(prompt_suffix):
        prompt = f"{prompt} {prompt_suffix}".strip()
    return template.model_copy(
        update={
            "scene_number": scene_number,
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": duration_s,
            "prompt": prompt,
        }
    )


def _extract_timeline_boundaries_ms(
    timeline: Any,
    target_ms: int,
    max_chunk_ms: int,
    min_chunk_ms: int = 3000,
) -> list[tuple[int, int]]:
    """Extract contiguous (start_ms, end_ms) windows aligned to timeline cuts/silences.

    Uses a single authoritative ``target_ms`` endpoint and merges any undersized
    trailing sliver (< ``min_chunk_ms``) cleanly into the preceding window so
    overhang slivers (e.g. 0.246s) are never generated.
    """
    if target_ms <= 0:
        raise ValueError("target_ms must be > 0")
    effective_min_ms = min(min_chunk_ms, max(1000, target_ms // 2), max_chunk_ms)

    raw_boundaries: list[Any] = []
    raw_cuts: list[float] = []
    raw_silences: list[tuple[float, float]] = []

    if isinstance(timeline, dict):
        raw_boundaries = list(timeline.get("suggested_boundaries") or [])
        raw_cuts = [float(x) for x in (timeline.get("visual_cuts") or [])]
        raw_silences = [
            (float(s[0]), float(s[1]))
            for s in (timeline.get("silences") or [])
            if isinstance(s, (list, tuple)) and len(s) >= 2
        ]
    else:
        raw_boundaries = list(getattr(timeline, "suggested_boundaries", None) or [])
        raw_cuts = [float(x) for x in (getattr(timeline, "visual_cuts", None) or [])]
        raw_silences = [
            (float(s[0]), float(s[1]))
            for s in (getattr(timeline, "silences", None) or [])
            if isinstance(s, (list, tuple)) and len(s) >= 2
        ]

    silence_mids_ms = sorted(
        int(round(((a + b) / 2.0) * 1000))
        for a, b in raw_silences
        if 0.0 < ((a + b) / 2.0) * 1000 < target_ms
    )
    cut_pts_ms = sorted(
        int(round(c * 1000)) for c in raw_cuts if 0 < int(round(c * 1000)) < target_ms
    )

    def _subdivide_window(start_ms: int, end_ms: int) -> list[tuple[int, int]]:
        dur = end_ms - start_ms
        if dur <= max_chunk_ms:
            return [(start_ms, end_ms)]
        ideal = start_ms + (dur // 2)
        lo = start_ms + min(effective_min_ms, dur // 3)
        hi = end_ms - min(effective_min_ms, dur // 3)
        candidates = [p for p in silence_mids_ms if lo <= p <= hi]
        if not candidates:
            candidates = [p for p in cut_pts_ms if lo <= p <= hi]
        if candidates:
            split_pt = min(candidates, key=lambda p: abs(p - ideal))
            return _subdivide_window(start_ms, split_pt) + _subdivide_window(
                split_pt, end_ms
            )
        parts = _split_ms_evenly(dur, max_chunk_ms)
        out: list[tuple[int, int]] = []
        cur = start_ms
        for p in parts:
            out.append((cur, cur + p))
            cur += p
        return out

    windows: list[tuple[int, int]] = []

    if raw_boundaries:
        split_pts: list[int] = [0]
        for pair in raw_boundaries:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            end_ms = int(round(float(pair[1]) * 1000))
            # Never keep a split point that would leave an undersized tail sliver
            if split_pts[-1] < end_ms < target_ms and (target_ms - end_ms) >= effective_min_ms:
                split_pts.append(end_ms)
        split_pts.append(target_ms)
        for a, b in zip(split_pts[:-1], split_pts[1:]):
            if b > a:
                windows.extend(_subdivide_window(a, b))
    else:
        cur = 0
        while cur < target_ms:
            remaining = target_ms - cur
            if remaining <= max_chunk_ms:
                windows.append((cur, target_ms))
                break
            lo = cur + min(effective_min_ms, max_chunk_ms // 2)
            hi = min(target_ms - effective_min_ms, cur + max_chunk_ms)
            if hi < lo:
                rem_chunks = max(2, math.ceil(remaining / max_chunk_ms))
                chosen = cur + (remaining // rem_chunks)
            else:
                target_pt = cur + int(max_chunk_ms * 0.8)
                sil_cands = [p for p in silence_mids_ms if lo <= p <= hi]
                if sil_cands:
                    chosen = min(sil_cands, key=lambda p: abs(p - target_pt))
                else:
                    cut_cands = [p for p in cut_pts_ms if lo <= p <= hi]
                    if cut_cands:
                        chosen = min(cut_cands, key=lambda p: abs(p - target_pt))
                    else:
                        rem_chunks = max(2, math.ceil(remaining / max_chunk_ms))
                        chosen = cur + (remaining // rem_chunks)
            windows.append((cur, chosen))
            cur = chosen

    # Post-pass: merge any undersized trailing sliver (< effective_min_ms) into the preceding window
    while len(windows) >= 2 and (windows[-1][1] - windows[-1][0]) < effective_min_ms:
        prev_start, _ = windows[-2]
        _, tail_end = windows[-1]
        merged_dur = tail_end - prev_start
        windows = windows[:-2]
        if merged_dur <= max_chunk_ms:
            windows.append((prev_start, tail_end))
        else:
            windows.extend(_subdivide_window(prev_start, tail_end))
            break

    return windows


def _clamp_timestamp(ts: float, target_duration_s: float) -> float:
    upper = max(0.0, round(target_duration_s - 0.1, 2))
    return round(min(max(0.0, float(ts)), upper), 2)


def _assign_cast_defaults(
    cast: list[CastAsset],
    scenes: list[SceneSpec],
    target_duration_s: float,
    include_environments: bool = False,
) -> list[CastAsset]:
    """Ensure every CastAsset has 4x 2K high-thinking defaults, ref rules, and sensible timestamps."""
    if not cast:
        return cast

    first_scene_by_tag: dict[str, SceneSpec] = {}
    for scene in scenes:
        for tag in scene.cast_tags:
            key = tag.lower()
            if key not in first_scene_by_tag:
                first_scene_by_tag[key] = scene

    scene_groups: dict[int, list[int]] = {}
    for idx, asset in enumerate(cast):
        if asset.source_ref_timestamp_s is not None:
            continue
        matched = first_scene_by_tag.get(asset.tag.lower())
        if matched is not None:
            scene_groups.setdefault(matched.scene_number, []).append(idx)

    updated: list[CastAsset] = []
    count = len(cast)
    for idx, asset in enumerate(cast):
        ts = asset.source_ref_timestamp_s
        if ts is None:
            matched = first_scene_by_tag.get(asset.tag.lower())
            if matched is not None:
                group = scene_groups.get(matched.scene_number, [idx])
                pos = group.index(idx)
                frac = (pos + 1) / (len(group) + 1)
                ts = matched.start_s + matched.duration_s * frac
            else:
                ts = ((idx + 0.5) / count) * target_duration_s
        clamped_ts = _clamp_timestamp(ts, target_duration_s)
        is_char = asset.asset_type == AssetType.CHARACTER
        include_flag = True if is_char else bool(include_environments)
        updated.append(
            asset.model_copy(
                update={
                    "source_ref_timestamp_s": clamped_ts,
                    "variant_count": DEFAULT_CAST_VARIANTS,
                    "resolution": DEFAULT_CAST_RESOLUTION,
                    "thinking_level": DEFAULT_CAST_THINKING,
                    "include_in_refs": include_flag,
                }
            )
        )
    return updated


def _build_fallback_cast(
    project: Project,
    target_duration_s: float = DEFAULT_FALLBACK_DURATION_S,
    include_environments: bool | None = None,
) -> list[CastAsset]:
    want_envs = (
        bool(project.include_environments)
        if include_environments is None
        else bool(include_environments)
    )
    subject = project.title.strip() or project.slug
    idea_ctx = (
        f" — {project.idea_prompt.strip()[:140]}" if project.idea_prompt.strip() else ""
    )
    style = project.style_preset or "Cinematic 35mm Film"
    profile = project.studio_profile or StudioProfile.CINEMA_STUDIO.value
    is_anime = profile == StudioProfile.ANIME_STUDIO.value
    medium = "anime character turnaround" if is_anime else "cinematic character reference sheet"
    env_medium = "anime establishing environment background" if is_anime else "cinematic location plate"
    prop_medium = "anime hero prop sheet" if is_anime else "photoreal hero prop reference"

    raw_specs: list[tuple[str, AssetType, str, bool]] = [
        (
            "@Lead",
            AssetType.CHARACTER,
            (
                f"{style} {medium} of the central protagonist for {subject}{idea_ctx}; "
                "distinct silhouette, expressive presence, consistent wardrobe and lighting "
                "across every scene."
            ),
            True,
        ),
        (
            "@Companion",
            AssetType.CHARACTER,
            (
                f"{style} {medium} of the key secondary character for {subject}{idea_ctx}; "
                "contrasting visual silhouette, detailed costume design, consistent proportions."
            ),
            True,
        ),
        (
            "@MainLocation",
            AssetType.LOCATION,
            (
                f"{style} {env_medium} for {subject}{idea_ctx}; "
                "dramatic atmosphere, rich spatial depth, cohesive color palette."
            ),
            want_envs,
        ),
        (
            "@KeyProp",
            AssetType.PROP,
            (
                f"{style} {prop_medium} representing the pivotal object in {subject}{idea_ctx}; "
                "crisp surface detailing and clear readable silhouette."
            ),
            want_envs,
        ),
    ]
    count = len(raw_specs)
    return [
        CastAsset(
            tag=tag,
            asset_type=asset_type,
            prompt=prompt,
            source_ref_timestamp_s=_clamp_timestamp(
                ((idx + 0.5) / count) * target_duration_s, target_duration_s
            ),
            variant_count=DEFAULT_CAST_VARIANTS,
            resolution=DEFAULT_CAST_RESOLUTION,
            thinking_level=DEFAULT_CAST_THINKING,
            include_in_refs=inc,
        )
        for idx, (tag, asset_type, prompt, inc) in enumerate(raw_specs)
    ]


def _build_fallback_scenes(
    target_duration_s: float,
    project: Project | None = None,
    cast_tags: list[str] | None = None,
    max_scene_duration_s: float = MAX_SCENE_DURATION_S,
    min_scene_duration_s: float = DEFAULT_MIN_SCENE_DURATION_S,
    duration_options: list[int] | None = None,
    windows_ms: list[tuple[int, int]] | None = None,
) -> list[SceneSpec]:
    target_ms = int(round(float(target_duration_s) * 1000))
    if target_ms <= 0:
        raise ValueError("target_duration_s must be > 0")

    max_ms = int(round(min(MAX_SCENE_DURATION_S, float(max_scene_duration_s)) * 1000))
    min_ms = int(round(max(1.0, min(float(min_scene_duration_s), float(max_scene_duration_s))) * 1000))
    use_orig_audio = bool(project.use_original_audio) if project is not None else True

    if windows_ms:
        resolved_windows = windows_ms
    else:
        chunks = _plan_legal_durations_ms(
            target_ms,
            min_chunk_ms=min_ms,
            max_chunk_ms=max_ms,
            duration_options=duration_options,
        )
        resolved_windows = []
        cursor = 0
        for dur in chunks:
            resolved_windows.append((cursor, cursor + dur))
            cursor += dur

    tags = cast_tags or ["@Lead", "@Companion"]
    subject = (
        (project.title.strip() or project.slug)
        if project is not None
        else "the sequence"
    )
    idea_snippet = (
        f" ({project.idea_prompt.strip()[:120]})"
        if project is not None and project.idea_prompt.strip()
        else ""
    )
    style = (project.style_preset or "Cinematic 35mm Film") if project is not None else "1990s Retro Cel"
    profile = (
        project.studio_profile
        if project is not None and project.studio_profile
        else StudioProfile.ANIME_STUDIO.value
    )
    profile_label = STUDIO_PROFILE_DEFAULTS.get(profile, {}).get("label", profile)

    if use_orig_audio:
        beats: list[tuple[SceneTempo, SceneGenre, str]] = [
            (
                SceneTempo.STEADY,
                SceneGenre.DRAMA,
                "Establishing wide shot introducing the environment and key figures in silhouette",
            ),
            (
                SceneTempo.SLOW,
                SceneGenre.THRILLER,
                "Rising tension framed through over-the-shoulder angles and environmental cues",
            ),
            (
                SceneTempo.FAST,
                SceneGenre.ACTION,
                "Escalating kinetic movement with sweeping camera tracks and sharp motion",
            ),
            (
                SceneTempo.RAPID,
                SceneGenre.THRILLER,
                "Peak dramatic confrontation with stark lighting shifts and rapid cuts",
            ),
            (
                SceneTempo.STEADY,
                SceneGenre.DRAMA,
                "Aftermath and visual resolution framed in wide atmospheric compositions",
            ),
        ]
    else:
        beats = [
            (
                SceneTempo.STEADY,
                SceneGenre.DRAMA,
                "Opening establishing beat introducing characters, setting, and natural ambient atmosphere",
            ),
            (
                SceneTempo.SLOW,
                SceneGenre.THRILLER,
                "Intimate character exchange and mounting tension with crisp natural dialogue and ambient sound",
            ),
            (
                SceneTempo.FAST,
                SceneGenre.ACTION,
                "Dynamic kinetic escalation with fluid camera movement and immersive sound design",
            ),
            (
                SceneTempo.RAPID,
                SceneGenre.THRILLER,
                "High-stakes dramatic climax with expressive close-ups and vivid lighting contrast",
            ),
            (
                SceneTempo.STEADY,
                SceneGenre.DRAMA,
                "Resonant visual resolution lingering on character expression and atmospheric soundscape",
            ),
        ]

    total_scenes = len(resolved_windows)
    scenes: list[SceneSpec] = []
    for idx, (start_ms, end_ms) in enumerate(resolved_windows, start=1):
        beat_idx = min(
            len(beats) - 1,
            int((idx - 1) * len(beats) / max(1, total_scenes)),
        )
        tempo, genre, beat_desc = beats[beat_idx]
        dur_ms = end_ms - start_ms
        scenes.append(
            SceneSpec(
                scene_number=idx,
                start_s=round(start_ms / 1000.0, 3),
                end_s=round(end_ms / 1000.0, 3),
                duration_s=round(dur_ms / 1000.0, 3),
                tempo=tempo,
                genre=genre,
                prompt=(
                    f"{style} ({profile_label}) sequence for {subject}{idea_snippet} — "
                    f"Beat {idx}/{total_scenes}: {beat_desc}, featuring {', '.join(tags)}."
                ),
                cast_tags=list(tags),
                include_lip_sync_rule=True,
                audio_enabled=None,
            )
        )
    return scenes


def rebalance_scene_durations(
    scenes: list[SceneSpec],
    target_duration_s: float,
    max_scene_duration_s: float = MAX_SCENE_DURATION_S,
    min_scene_duration_s: float | None = None,
    duration_options: list[int] | None = None,
) -> list[SceneSpec]:
    """Return contiguous SceneSpecs summing to round(target_duration_s, 3) respecting legal model caps."""
    target_ms = int(round(float(target_duration_s) * 1000))
    if target_ms <= 0:
        raise ValueError(f"target_duration_s must be > 0, got {target_duration_s}")

    effective_max_s = min(MAX_SCENE_DURATION_S, max(1.0, float(max_scene_duration_s)))
    if duration_options:
        pos_opts = [int(o) for o in duration_options if o > 0]
        if pos_opts:
            effective_max_s = min(effective_max_s, float(max(pos_opts)))
    max_ms = int(round(effective_max_s * 1000))
    effective_min_s = (
        max(1.0, min(effective_max_s, float(min_scene_duration_s)))
        if min_scene_duration_s is not None
        else DEFAULT_MIN_SCENE_DURATION_S
    )
    min_ms = int(round(min(effective_min_s, effective_max_s) * 1000))

    if not scenes:
        return _build_fallback_scenes(
            target_ms / 1000.0,
            max_scene_duration_s=effective_max_s,
            min_scene_duration_s=effective_min_s,
            duration_options=duration_options,
        )

    def _map_chunks_onto_scenes(chunks_ms: list[int]) -> list[SceneSpec]:
        total_orig_ms = sum(max(1, int(round(s.duration_s * 1000))) for s in scenes)
        orig_spans: list[tuple[int, int, SceneSpec]] = []
        acc = 0
        for s in scenes:
            d = max(1, int(round(s.duration_s * 1000)))
            orig_spans.append((acc, acc + d, s))
            acc += d

        mapped: list[SceneSpec] = []
        seen_template: dict[int, int] = {}
        cursor_ms = 0
        for idx, dur_ms in enumerate(chunks_ms, start=1):
            mid_ratio = (cursor_ms + dur_ms / 2.0) / max(1, target_ms)
            orig_pos = mid_ratio * total_orig_ms
            template = scenes[-1]
            for a, b, s in orig_spans:
                if a <= orig_pos <= b:
                    template = s
                    break
            use_count = seen_template.get(template.scene_number, 0)
            seen_template[template.scene_number] = use_count + 1
            suffix = "(continuation)" if use_count > 0 else ""
            mapped.append(
                _clone_scene(
                    template,
                    scene_number=idx,
                    start_ms=cursor_ms,
                    end_ms=cursor_ms + dur_ms,
                    prompt_suffix=suffix,
                )
            )
            cursor_ms += dur_ms
        return mapped

    # Discrete duration options mode (e.g., Veo 3.1 [4, 6, 8])
    if duration_options:
        chunks_ms = _decompose_discrete_durations_ms(target_ms, duration_options, max_ms)
        return _map_chunks_onto_scenes(chunks_ms)

    # Explicit integer model-range planning when min_scene_duration_s is enforced on an integer target
    if min_scene_duration_s is not None and target_ms % 1000 == 0:
        cur_ms = [max(1, int(round(s.duration_s * 1000))) for s in scenes]
        already_legal = (
            sum(cur_ms) == target_ms
            and all(min_ms <= d <= max_ms and d % 1000 == 0 for d in cur_ms)
        )
        if not already_legal:
            chunks_ms = _plan_legal_durations_ms(
                target_ms, min_chunk_ms=min_ms, max_chunk_ms=max_ms
            )
            return _map_chunks_onto_scenes(chunks_ms)

    cur_durations_ms = [
        max(1, int(round(scene.duration_s * 1000))) for scene in scenes
    ]
    total_ms = sum(cur_durations_ms)
    prefix_ms = sum(cur_durations_ms[:-1])

    # Strategy 1: Preserve all prefix scenes when adjusting only the final scene is clean.
    min_tail_ms = max(1000, min_ms if min_scene_duration_s is not None else 1000) if len(scenes) > 1 else 1
    if all(d <= max_ms for d in cur_durations_ms[:-1]) and (
        target_ms - prefix_ms >= min_tail_ms
    ):
        tail_ms = target_ms - prefix_ms
        result: list[SceneSpec] = []
        cursor_ms = 0
        for idx, (scene, dur_ms) in enumerate(
            zip(scenes[:-1], cur_durations_ms[:-1]), start=1
        ):
            result.append(
                _clone_scene(
                    scene,
                    scene_number=idx,
                    start_ms=cursor_ms,
                    end_ms=cursor_ms + dur_ms,
                )
            )
            cursor_ms += dur_ms

        last_scene = scenes[-1]
        if tail_ms <= max_ms:
            result.append(
                _clone_scene(
                    last_scene,
                    scene_number=len(result) + 1,
                    start_ms=cursor_ms,
                    end_ms=target_ms,
                )
            )
        else:
            split_chunks = _plan_legal_durations_ms(
                tail_ms, min_chunk_ms=min_ms, max_chunk_ms=max_ms
            )
            for part_idx, part_ms in enumerate(split_chunks):
                suffix = "(continuation)" if part_idx > 0 else ""
                result.append(
                    _clone_scene(
                        last_scene,
                        scene_number=len(result) + 1,
                        start_ms=cursor_ms,
                        end_ms=cursor_ms + part_ms,
                        prompt_suffix=suffix,
                    )
                )
                cursor_ms += part_ms
        return result

    # Strategy 2: Proportional scaling across all scenes, splitting any chunk > max_ms.
    scale = target_ms / total_ms
    scaled_pairs: list[tuple[SceneSpec, int]] = []
    allocated = 0
    for idx, (scene, dur_ms) in enumerate(zip(scenes, cur_durations_ms)):
        if idx == len(scenes) - 1:
            new_ms = target_ms - allocated
        else:
            remaining_scenes = len(scenes) - idx - 1
            raw_ms = max(1, int(round(dur_ms * scale)))
            max_allowed = max(1, target_ms - allocated - remaining_scenes)
            new_ms = min(raw_ms, max_allowed)
        allocated += new_ms
        scaled_pairs.append((scene, new_ms))

    if any(ms <= 0 for _, ms in scaled_pairs):
        active = [(s, ms) for s, ms in scaled_pairs if ms > 0]
        if not active:
            return _build_fallback_scenes(
                target_ms / 1000.0,
                max_scene_duration_s=effective_max_s,
                min_scene_duration_s=effective_min_s,
            )
        diff = target_ms - sum(ms for _, ms in active)
        last_s, last_ms = active[-1]
        active[-1] = (last_s, last_ms + diff)
        scaled_pairs = active

    expanded: list[SceneSpec] = []
    cursor_ms = 0
    for scene, dur_ms in scaled_pairs:
        if dur_ms <= max_ms:
            expanded.append(
                _clone_scene(
                    scene,
                    scene_number=len(expanded) + 1,
                    start_ms=cursor_ms,
                    end_ms=cursor_ms + dur_ms,
                )
            )
            cursor_ms += dur_ms
        else:
            for part_idx, part_ms in enumerate(_split_ms_evenly(dur_ms, max_ms)):
                suffix = "(continuation)" if part_idx > 0 else ""
                expanded.append(
                    _clone_scene(
                        scene,
                        scene_number=len(expanded) + 1,
                        start_ms=cursor_ms,
                        end_ms=cursor_ms + part_ms,
                        prompt_suffix=suffix,
                    )
                )
                cursor_ms += part_ms

    return expanded


def _map_scenes_to_windows(
    source_scenes: list[SceneSpec],
    windows_ms: list[tuple[int, int]],
) -> list[SceneSpec]:
    """Map story beats from source_scenes onto exact cut/silence-aligned windows_ms."""
    if not source_scenes or not windows_ms:
        return source_scenes

    total_orig_ms = sum(max(1, int(round(s.duration_s * 1000))) for s in source_scenes)
    total_target_ms = windows_ms[-1][1] - windows_ms[0][0]
    orig_spans: list[tuple[int, int, SceneSpec]] = []
    acc = 0
    for s in source_scenes:
        d = max(1, int(round(s.duration_s * 1000)))
        orig_spans.append((acc, acc + d, s))
        acc += d

    mapped: list[SceneSpec] = []
    seen_template: dict[int, int] = {}
    for idx, (start_ms, end_ms) in enumerate(windows_ms, start=1):
        mid_ratio = ((start_ms + end_ms) / 2.0) / max(1, total_target_ms)
        orig_pos = mid_ratio * total_orig_ms
        template = source_scenes[-1]
        for a, b, s in orig_spans:
            if a <= orig_pos <= b:
                template = s
                break
        use_count = seen_template.get(template.scene_number, 0)
        seen_template[template.scene_number] = use_count + 1
        suffix = f"(beat {use_count + 1})" if use_count > 0 else ""
        cloned = _clone_scene(
            template,
            scene_number=idx,
            start_ms=start_ms,
            end_ms=end_ms,
            prompt_suffix=suffix,
        )
        mapped.append(
            cloned.model_copy(
                update={
                    "include_lip_sync_rule": True,
                    "audio_enabled": None,
                }
            )
        )
    return mapped


# ---------------------------------------------------------------------------
# Non-destructive merge helper (preserves custom edits & paid renders)
# ---------------------------------------------------------------------------


def _scene_has_paid_work(scene: SceneSpec) -> bool:
    return bool(
        scene.draft_480p_path
        or scene.final_1080p_path
        or scene.draft_job_id
        or scene.last_job_id
    )


def merge_storyboard_preserve_work(
    existing_cast: list[CastAsset],
    existing_scenes: list[SceneSpec],
    new_cast: list[CastAsset],
    new_scenes: list[SceneSpec],
) -> tuple[list[CastAsset], list[SceneSpec], dict[str, Any]]:
    """Merge a candidate storyboard into existing work without silently discarding edits or paid renders.

    - Preserves all existing cast assets (including unmatched custom characters, edited prompts,
      generated variants, selections, approvals, and opt-in flags) while adding genuinely new tags.
    - Maps new scenes onto existing scenes by timeline overlap:
      * Exact-window matches preserve prompts, overrides, approvals, and paid clip links cleanly.
      * Shifted-window matches preserve overrides and paid clip links, marking them explicitly stale
        (``draft_fingerprint`` / ``final_fingerprint`` = ``STALE_TIMELINE_FINGERPRINT``,
        ``approved_for_final = False``) so stale drafts are never silently reused or orphaned.
      * Each existing scene's paid clip links are attached to at most one best-overlapping new scene;
        any remaining paid existing scenes are reported in ``diff["orphaned_paid_scenes"]``.
    """
    # 1. Cast merge
    existing_by_tag: dict[str, CastAsset] = {
        asset.tag.lower(): asset for asset in existing_cast
    }
    matched_existing_tags: set[str] = set()
    merged_cast: list[CastAsset] = []
    preserved_cast: list[str] = []
    added_cast: list[str] = []
    kept_custom_cast: list[str] = []

    for candidate in new_cast:
        key = candidate.tag.lower()
        prev = existing_by_tag.get(key)
        if prev is not None:
            matched_existing_tags.add(key)
            # Keep all existing edits, variants, approvals & settings; only backfill missing ref timestamp
            updated_prev = prev
            if (
                prev.source_ref_timestamp_s is None
                and candidate.source_ref_timestamp_s is not None
            ):
                updated_prev = prev.model_copy(
                    update={"source_ref_timestamp_s": candidate.source_ref_timestamp_s}
                )
            merged_cast.append(updated_prev)
            preserved_cast.append(updated_prev.tag)
        else:
            merged_cast.append(candidate)
            added_cast.append(candidate.tag)

    for prev in existing_cast:
        key = prev.tag.lower()
        if key not in matched_existing_tags:
            merged_cast.append(prev)
            kept_custom_cast.append(prev.tag)

    # 2. Scene merge by maximum temporal overlap
    # Pre-assign each existing scene's paid links to the single new scene with highest overlap
    best_new_idx_for_existing: dict[int, tuple[int, float]] = {}
    best_existing_idx_for_new: dict[int, tuple[int, float]] = {}

    for new_idx, ns in enumerate(new_scenes):
        for old_idx, es in enumerate(existing_scenes):
            overlap = max(0.0, min(es.end_s, ns.end_s) - max(es.start_s, ns.start_s))
            if overlap <= 0.0:
                continue
            prev_best_new = best_new_idx_for_existing.get(old_idx)
            if prev_best_new is None or overlap > prev_best_new[1]:
                best_new_idx_for_existing[old_idx] = (new_idx, overlap)
            prev_best_old = best_existing_idx_for_new.get(new_idx)
            if prev_best_old is None or overlap > prev_best_old[1]:
                best_existing_idx_for_new[new_idx] = (old_idx, overlap)

    claimed_paid_old_indices: set[int] = set()
    merged_scenes: list[SceneSpec] = []
    preserved_scenes: list[int] = []
    added_scenes: list[int] = []
    stale_paid_scenes: list[dict[str, Any]] = []

    for new_idx, ns in enumerate(new_scenes):
        match = best_existing_idx_for_new.get(new_idx)
        if match is None:
            merged_scenes.append(ns.model_copy(update={"scene_number": new_idx + 1}))
            added_scenes.append(new_idx + 1)
            continue

        old_idx, _ = match
        es = existing_scenes[old_idx]
        same_window = (
            abs(es.start_s - ns.start_s) <= 0.05
            and abs(es.end_s - ns.end_s) <= 0.05
        )
        is_primary_owner = (
            best_new_idx_for_existing.get(old_idx, (-1, 0.0))[0] == new_idx
        )
        has_paid = _scene_has_paid_work(es)

        if same_window and is_primary_owner:
            # Exact window preserved: keep user prompt, cast tags, overrides, approvals & paid clips intact
            if has_paid:
                claimed_paid_old_indices.add(old_idx)
            merged_scenes.append(
                es.model_copy(
                    update={
                        "scene_number": new_idx + 1,
                        "start_s": ns.start_s,
                        "end_s": ns.end_s,
                        "duration_s": ns.duration_s,
                    }
                )
            )
            preserved_scenes.append(new_idx + 1)
            continue

        # Shifted window or split beat: carry user overrides cleanly; carry paid links only on primary owner and mark stale
        updates: dict[str, Any] = {
            "scene_number": new_idx + 1,
            "video_model": es.video_model if es.video_model is not None else ns.video_model,
            "audio_enabled": es.audio_enabled if es.audio_enabled is not None else ns.audio_enabled,
            "include_lip_sync_rule": es.include_lip_sync_rule,
        }
        if is_primary_owner and es.start_frame_path:
            updates["start_frame_path"] = es.start_frame_path

        if has_paid and is_primary_owner:
            claimed_paid_old_indices.add(old_idx)
            updates.update(
                {
                    "draft_480p_path": es.draft_480p_path,
                    "final_1080p_path": es.final_1080p_path,
                    "draft_job_id": es.draft_job_id,
                    "last_job_id": es.last_job_id,
                    "status": es.status,
                    "approved_for_final": False,
                    "draft_fingerprint": (
                        STALE_TIMELINE_FINGERPRINT
                        if (es.draft_480p_path or es.draft_job_id)
                        else es.draft_fingerprint
                    ),
                    "final_fingerprint": (
                        STALE_TIMELINE_FINGERPRINT
                        if es.final_1080p_path
                        else es.final_fingerprint
                    ),
                }
            )
            stale_paid_scenes.append(
                {
                    "old_scene_number": es.scene_number,
                    "new_scene_number": new_idx + 1,
                    "old_window": es.window_label(),
                    "new_window": ns.window_label(),
                    "draft_480p_path": es.draft_480p_path,
                    "final_1080p_path": es.final_1080p_path,
                }
            )
        merged_scenes.append(ns.model_copy(update=updates))
        if not has_paid or not is_primary_owner:
            added_scenes.append(new_idx + 1)

    orphaned_paid_scenes: list[dict[str, Any]] = []
    for old_idx, es in enumerate(existing_scenes):
        if _scene_has_paid_work(es) and old_idx not in claimed_paid_old_indices:
            orphaned_paid_scenes.append(
                {
                    "old_scene_number": es.scene_number,
                    "old_window": es.window_label(),
                    "draft_480p_path": es.draft_480p_path,
                    "final_1080p_path": es.final_1080p_path,
                    "draft_job_id": es.draft_job_id,
                }
            )

    summary_parts = [
        f"Cast: {len(preserved_cast)} preserved, {len(kept_custom_cast)} custom kept, {len(added_cast)} added",
        f"Scenes: {len(existing_scenes)} -> {len(merged_scenes)} ({len(preserved_scenes)} unchanged, {len(stale_paid_scenes)} paid marked stale, {len(orphaned_paid_scenes)} paid unmapped)",
    ]
    diff: dict[str, Any] = {
        "existing_cast_count": len(existing_cast),
        "merged_cast_count": len(merged_cast),
        "preserved_cast": preserved_cast,
        "kept_custom_cast": kept_custom_cast,
        "added_cast": added_cast,
        "existing_scene_count": len(existing_scenes),
        "merged_scene_count": len(merged_scenes),
        "preserved_scenes": preserved_scenes,
        "added_scenes": added_scenes,
        "stale_paid_scenes": stale_paid_scenes,
        "orphaned_paid_scenes": orphaned_paid_scenes,
        "has_paid_impact": bool(stale_paid_scenes or orphaned_paid_scenes),
        "summary": " | ".join(summary_parts),
    }
    return merged_cast, merged_scenes, diff


# ---------------------------------------------------------------------------
# Optional Gemini 2.5 Flash storyboard generation
# ---------------------------------------------------------------------------


def _generate_with_gemini_sync(
    project: Project,
    target_duration_s: float,
    source_video_path: Path | None,
    *,
    effective_min_s: float,
    effective_max_s: float,
    duration_options: list[int] | None,
    include_environments: bool,
    windows_ms: list[tuple[int, int]] | None,
) -> tuple[list[CastAsset], list[SceneSpec]]:
    from google import genai  # type: ignore[import-untyped]
    from google.genai import types  # type: ignore[import-untyped]

    client = genai.Client()
    use_orig_audio = bool(project.use_original_audio)
    profile_key = project.studio_profile or StudioProfile.CINEMA_STUDIO.value
    profile_label = STUDIO_PROFILE_DEFAULTS.get(profile_key, {}).get("label", profile_key)

    if project.mode == ProjectMode.ORIGINAL_IDEA:
        source_context = (
            f"- Creation Mode: Original Idea (no source video)\n"
            f"- Idea Prompt: {project.idea_prompt or project.title or project.slug}\n"
        )
    else:
        video_hint = (
            f"Local source video file: {source_video_path.name}"
            if source_video_path is not None
            else "Source video not yet downloaded locally."
        )
        source_context = (
            f"- Creation Mode: {project.mode.value if project.mode else 'video_adaptation'}\n"
            f"- Source Reference: {project.source_url_or_path}\n"
            f"- {video_hint}\n"
        )

    if use_orig_audio:
        audio_rule = (
            "Frame scenes using reflective surfaces, over-the-shoulder shots, silhouettes, "
            "or wide compositions (avoid close-up frontal lip-sync); assume muted/ambient-only audio "
            "because the original audio track will be synced on export."
        )
    else:
        audio_rule = (
            "Write for native AI audio generation: allow natural spoken dialogue, expressive "
            "acting, ambient soundscapes, and dramatic sound effects."
        )

    env_rule = (
        "Define 2-4 required Characters PLUS 1-3 Locations/Props with rich visual prompts."
        if include_environments
        else "Focus primarily on 2-4 required Characters (with optional 1-2 Location/Prop entries if helpful)."
    )

    duration_hint = (
        f"Prefer discrete scene lengths from {duration_options}s."
        if duration_options
        else f"Every single scene MUST be an integer duration between {effective_min_s:.0f}s and {effective_max_s:.0f}s."
    )

    window_hint = ""
    if windows_ms:
        formatted = ", ".join(
            f"S{i}: {a / 1000.0:.2f}-{b / 1000.0:.2f}s"
            for i, (a, b) in enumerate(windows_ms, start=1)
        )
        window_hint = (
            f"\n6. Align scenes strictly to these cut/silence-locked windows: {formatted}\n"
        )

    prompt = (
        "You are a film & visual storyboard director creating a production-ready cast sheet "
        "and timed scene breakdown.\n"
        f"- Project Title: {project.title or project.slug}\n"
        f"- Studio Profile: {profile_label} (video model: {project.video_model})\n"
        f"- Visual Style Preset: {project.style_preset}\n"
        f"- Aspect Ratio: {project.aspect_ratio} | Target FPS: {project.fps}\n"
        f"{source_context}"
        f"- Exact Target Total Duration: {target_duration_s:.3f} seconds\n\n"
        "Strict requirements:\n"
        f"1. {env_rule} Use short @Tag names (e.g. @Lead, @Rival) and optional source_ref_timestamp_s.\n"
        "2. Break the full runtime into contiguous scenes starting at 0.0 and ending at "
        f"EXACTLY {target_duration_s:.3f} seconds.\n"
        f"3. {duration_hint}\n"
        f"4. {audio_rule}\n"
        "5. Reference relevant cast @Tags in each scene's cast_tags list."
        f"{window_hint}"
    )

    response = client.models.generate_content(
        model=GEMINI_STORYBOARD_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_GeminiStoryboardPayload,
            temperature=0.4,
        ),
    )

    parsed: Any = getattr(response, "parsed", None)
    if parsed is None:
        raw_text = getattr(response, "text", None) or ""
        if not raw_text.strip():
            raise ValueError("Gemini returned an empty storyboard response")
        payload = _GeminiStoryboardPayload.model_validate_json(raw_text)
    elif isinstance(parsed, _GeminiStoryboardPayload):
        payload = parsed
    else:
        payload = _GeminiStoryboardPayload.model_validate(parsed)

    cast: list[CastAsset] = []
    seen_tags: set[str] = set()
    for item in payload.cast:
        is_char = item.asset_type == AssetType.CHARACTER
        asset = CastAsset(
            tag=item.tag,
            asset_type=item.asset_type,
            prompt=item.prompt.strip(),
            source_ref_timestamp_s=item.source_ref_timestamp_s,
            variant_count=DEFAULT_CAST_VARIANTS,
            resolution=DEFAULT_CAST_RESOLUTION,
            thinking_level=DEFAULT_CAST_THINKING,
            include_in_refs=True if is_char else bool(include_environments),
        )
        if asset.tag not in seen_tags:
            seen_tags.add(asset.tag)
            cast.append(asset)

    if not cast:
        cast = _build_fallback_cast(
            project,
            target_duration_s=target_duration_s,
            include_environments=include_environments,
        )
        seen_tags = {asset.tag for asset in cast}

    raw_scenes: list[SceneSpec] = []
    cap_ms = int(round(effective_max_s * 1000))
    for item in payload.scenes:
        duration = round(item.end_s - item.start_s, 3)
        if duration <= 0:
            continue
        chunks_ms = _split_ms_evenly(int(round(duration * 1000)), cap_ms)
        filtered_tags = [
            tag if tag.startswith("@") else f"@{tag.lstrip('@')}"
            for tag in item.cast_tags
            if tag.strip().lstrip("@")
        ]
        known_tags = [t for t in filtered_tags if t in seen_tags] or filtered_tags
        local_start = item.start_s
        for part_idx, part_ms in enumerate(chunks_ms):
            part_dur = round(part_ms / 1000.0, 3)
            local_end = round(local_start + part_dur, 3)
            suffix = " (continuation)" if part_idx > 0 else ""
            raw_scenes.append(
                SceneSpec(
                    scene_number=len(raw_scenes) + 1,
                    start_s=round(local_start, 3),
                    end_s=local_end,
                    duration_s=part_dur,
                    tempo=item.tempo,
                    genre=item.genre,
                    prompt=f"{item.prompt.strip()}{suffix}",
                    cast_tags=known_tags,
                    include_lip_sync_rule=True,
                    audio_enabled=None,
                )
            )
            local_start = local_end

    if not raw_scenes:
        raise ValueError("Gemini produced no valid scenes")

    if windows_ms:
        balanced_scenes = _map_scenes_to_windows(raw_scenes, windows_ms)
    else:
        balanced_scenes = rebalance_scene_durations(
            raw_scenes,
            target_duration_s,
            max_scene_duration_s=effective_max_s,
            min_scene_duration_s=effective_min_s,
            duration_options=duration_options,
        )
    cast = _assign_cast_defaults(
        cast,
        balanced_scenes,
        target_duration_s,
        include_environments=include_environments,
    )
    return cast, balanced_scenes


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def _timeline_duration_s(timeline: Any) -> float | None:
    if timeline is None:
        return None
    raw = (
        timeline.get("duration_s")
        if isinstance(timeline, dict)
        else getattr(timeline, "duration_s", None)
    )
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return round(val, 3) if val > 0 else None


async def build_storyboard(
    project: Project,
    source_video_path: Path | None = None,
    timeline: Any | None = None,
    max_scene_duration_s: float | None = None,
    min_scene_duration_s: float | None = None,
    duration_options: list[int] | None = None,
    include_environments: bool | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[list[CastAsset], list[SceneSpec]]:
    """Build CastAssets and timed SceneSpecs for Original Idea, YouTube, or Local projects."""

    def _log(message: str) -> None:
        if log_cb is not None:
            log_cb(message)

    use_orig_audio = bool(project.use_original_audio)
    want_envs = (
        bool(project.include_environments)
        if include_environments is None
        else bool(include_environments)
    )

    profile_key = project.studio_profile or StudioProfile.CINEMA_STUDIO.value
    profile_cfg = STUDIO_PROFILE_DEFAULTS.get(
        profile_key, STUDIO_PROFILE_DEFAULTS[StudioProfile.CINEMA_STUDIO.value]
    )
    profile_max_s = float(profile_cfg.get("max_scene_duration_s", MAX_SCENE_DURATION_S))
    profile_min_s = float(profile_cfg.get("min_scene_duration_s", DEFAULT_MIN_SCENE_DURATION_S))
    effective_options = (
        list(duration_options)
        if duration_options is not None
        else (
            list(profile_cfg["duration_options"])
            if "duration_options" in profile_cfg
            else None
        )
    )

    if max_scene_duration_s is not None:
        effective_max_s = min(MAX_SCENE_DURATION_S, max(3.0, float(max_scene_duration_s)))
    elif timeline is not None and use_orig_audio:
        effective_max_s = min(DEFAULT_CUT_ALIGNED_MAX_SCENE_S, profile_max_s)
    else:
        effective_max_s = min(MAX_SCENE_DURATION_S, profile_max_s)

    if effective_options:
        valid_opts = [int(o) for o in effective_options if o > 0]
        if valid_opts:
            effective_max_s = min(effective_max_s, float(max(valid_opts)))

    effective_min_s = (
        max(1.0, min(effective_max_s, float(min_scene_duration_s)))
        if min_scene_duration_s is not None
        else min(effective_max_s, profile_min_s)
    )

    # Single authoritative endpoint when timeline is provided in original-audio mode
    tl_dur = _timeline_duration_s(timeline) if (timeline is not None and use_orig_audio) else None

    # 2. Target duration for custom / Original Idea / Local / YouTube projects
    if tl_dur is not None:
        target_duration_s = tl_dur
    elif project.source_duration_s is not None and project.source_duration_s > 0:
        target_duration_s = round(float(project.source_duration_s), 3)
    elif project.target_duration_s is not None and project.target_duration_s > 0:
        target_duration_s = round(float(project.target_duration_s), 3)
    else:
        target_duration_s = DEFAULT_FALLBACK_DURATION_S

    # Cut/silence-aligned windows when timeline provided in original-audio mode
    windows_ms: list[tuple[int, int]] | None = None
    if timeline is not None and use_orig_audio:
        target_ms = int(round(target_duration_s * 1000))
        max_ms = int(round(effective_max_s * 1000))
        min_ms = int(round(effective_min_s * 1000))
        windows_ms = _extract_timeline_boundaries_ms(
            timeline, target_ms, max_ms, min_chunk_ms=min_ms
        )
        _log(
            f"Derived {len(windows_ms)} cut/silence-aligned scene windows "
            f"(max {effective_max_s:.1f}s, authoritative total {target_duration_s:.3f}s)."
        )

    # 3. Optional Gemini 2.5 Flash auto-storyboarder
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            _log(
                f"Generating {profile_key} storyboard with {GEMINI_STORYBOARD_MODEL} "
                f"for {target_duration_s:.1f}s..."
            )
            cast, scenes = await asyncio.to_thread(
                _generate_with_gemini_sync,
                project,
                target_duration_s,
                source_video_path,
                effective_min_s=effective_min_s,
                effective_max_s=effective_max_s,
                duration_options=effective_options,
                include_environments=want_envs,
                windows_ms=windows_ms,
            )
            _log(
                f"Gemini generated {len(cast)} cast assets and {len(scenes)} scenes "
                f"({sum(s.duration_s for s in scenes):.3f}s total)."
            )
            return cast, scenes
        except ImportError:
            _log(
                "google-genai package is not installed; using deterministic storyboard fallback."
            )
        except Exception as exc:
            _log(
                f"Gemini storyboard generation failed ({exc}); "
                "using deterministic storyboard fallback."
            )
    else:
        _log(
            "GEMINI_API_KEY not set; using deterministic storyboard splitter fallback."
        )

    # 4. Deterministic fallback
    cast = _build_fallback_cast(
        project,
        target_duration_s=target_duration_s,
        include_environments=want_envs,
    )
    active_tags = [asset.tag for asset in cast if asset.is_active_ref]
    scenes = _build_fallback_scenes(
        target_duration_s=target_duration_s,
        project=project,
        cast_tags=active_tags,
        max_scene_duration_s=effective_max_s,
        min_scene_duration_s=effective_min_s,
        duration_options=effective_options,
        windows_ms=windows_ms,
    )
    if not windows_ms:
        scenes = rebalance_scene_durations(
            scenes,
            target_duration_s,
            max_scene_duration_s=effective_max_s,
            min_scene_duration_s=effective_min_s,
            duration_options=effective_options,
        )
    cast = _assign_cast_defaults(
        cast,
        scenes,
        target_duration_s,
        include_environments=want_envs,
    )
    _log(
        f"Created deterministic fallback storyboard: {len(cast)} cast assets "
        f"({len(active_tags)} active refs), {len(scenes)} scenes summing to "
        f"{sum(s.duration_s for s in scenes):.3f}s."
    )
    return cast, scenes
