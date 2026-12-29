"""Background worker for Blood Studio.

Reads one JSON command per line on stdin and writes one JSON event per line on stdout:
  {"t":"state", ...}    everything the window shows
  {"t":"toast", tone, text}
  {"t":"ask", id, title, lines, yes, danger}   answered with {"cmd":"answer","id":..,"yes":..}
"""

from __future__ import annotations

import asyncio
import bisect
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# Only read the app's own explicitly configured files. Never search parent directories.
load_dotenv(ROOT / ".env", override=False)
AUTH_DIR = Path(os.environ.get("BLOOD_STUDIO_AUTH") or Path.home() / ".config" / "blood-studio").expanduser()
if not AUTH_DIR.is_absolute():
    AUTH_DIR = ROOT / AUTH_DIR
load_dotenv(AUTH_DIR / ".env", override=False)

import continuity  # noqa: E402
import media  # noqa: E402
import remake  # noqa: E402
import signin  # noqa: E402
import remake_timing as timing  # noqa: E402
import video_cast  # noqa: E402
from mcp_client import HiggsfieldMCPClient, build_fallback_catalog  # noqa: E402
from models import (  # noqa: E402
    ALLOWED_FPS,
    ASPECT_RATIOS,
    MAX_SCENE_DURATION_S,
    STUDIO_PROFILE_DEFAULTS,
    STYLE_PRESETS,
    AssetStatus,
    AssetType,
    CastAsset,
    CastVariant,
    ContinuityNote,
    Project,
    ProjectMode,
    Remake,
    Resolution,
    SceneSpec,
    SceneStatus,
    ensure_project_dirs,
    format_timestamp,
    list_projects,
    load_project,
    project_dir_for,
    save_project,
    slugify,
)
from storyboarder import (  # noqa: E402
    _scene_has_paid_work,
    build_storyboard,
    generate_video_ideas,
    merge_storyboard_preserve_work,
)

KINDS = [k.value for k in AssetType]
UNDO_LIMIT = 50
# The storyboard writer can't see the footage, so a remake's scenes say this and the picture does the rest.
FOLLOW = "The original shot, redrawn: the same subjects, action, camera movement and timing."
BLANK = "Describe what happens in this scene."  # Also in app/state.blood.


class Problem(Exception):
    """Something the user can fix. Shown as is."""


def clean_tag(raw: str) -> str:
    body = re.sub(r"[^A-Za-z0-9_]", "", raw.strip().lstrip("@"))
    if not body:
        raise Problem("Give this a name using letters or numbers.")
    return "@" + body


def youtube_url(raw: str) -> str:
    """The plain address of one YouTube video, or a Problem."""
    link = raw.strip()
    parts = urlsplit(link if "://" in link else f"https://{link}")
    host = (parts.hostname or "").lower()
    found = ""
    if host == "youtu.be":
        found = parts.path.strip("/")
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        bits = parts.path.strip("/").split("/")
        found = parse_qs(parts.query).get("v", [""])[0] if bits[0] == "watch" else bits[1] if bits[0] == "shorts" and len(bits) > 1 else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", found):
        raise Problem("Paste a link to one YouTube video.")
    return f"https://www.youtube.com/watch?v={found}"


async def read_video_info(url: str) -> dict:
    """What YouTube says about a video. Downloads nothing."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "yt_dlp", "--no-playlist", "--skip-download", "--dump-single-json", "--", url,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    out, err = await proc.communicate()
    if proc.returncode:
        last = (err.decode(errors="replace").strip().splitlines() or ["no answer"])[-1]
        raise Problem(f"YouTube would not show that video: {last}"[:250])
    return json.loads(out)


async def check_youtube_video(url: str) -> dict:
    info = await read_video_info(url)
    if info.get("is_live"):
        raise Problem("Choose a recorded video instead of a live stream.")
    if not 3 <= float(info.get("duration") or 0) <= 3600:
        raise Problem("The video must be from 3 seconds to an hour long.")
    return info


def strip_tag(text: str, tag: str) -> str:
    """Take a cast tag out of a prompt, with the comma that joined it."""
    t = re.escape(tag) + r"(?![A-Za-z0-9_])"
    text = re.sub(rf"{t}\s*,\s*", "", text, flags=re.I)
    text = re.sub(rf"\s*,?\s*{t}", "", text, flags=re.I)
    return text


class Studio:
    def __init__(self, projects: Path, cache: Path, emit: Callable[[dict], None], client: Any = None):
        self.dir = projects
        self.cache = cache
        self.emit = emit
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.client = client or HiggsfieldMCPClient(
            log_cb=lambda m: self.log(str(m)),
            oauth_state_path=AUTH_DIR / ".higgsfield_oauth.json",
            env_path=AUTH_DIR / ".env",
            catalog_cache_path=cache / ".higgsfield_catalog_cache.json",
        )
        self.catalog = getattr(self.client, "catalog", None) or build_fallback_catalog()
        self.projects: dict[str, Project] = {p.slug: p for p in list_projects(self.dir)}
        self.slug = next(iter(self.projects), "")
        self.busy: dict[str, str] = {}
        self.credits = ""
        self.connecting = False
        self.undo: list[tuple[str, Callable[[], None]]] = []
        self.asks: dict[str, asyncio.Future] = {}
        self.ask_id = 0
        self.status = ""
        self.seen = 0  # Commands taken so far, so the window knows which of its edits a state includes.
        self.ideas: list[dict] = []
        self.frames = asyncio.Lock()  # One still at a time, so two jobs never write the same one.
        self.thumbs_wanted: set[tuple[str, int]] = set()
        self.tasks: set[asyncio.Task] = set()
        self.review = remake.Review(self.cache)
        self.previewing: Path | None = None
        self.prop_scans: dict[str, asyncio.Task] = {}
        self.prop_reader = asyncio.Lock()

    # ---- output -------------------------------------------------------
    def log(self, text: str) -> None:
        self.status = " ".join(text.split())[:200]
        self.emit({"t": "status", "text": self.status})

    def toast(self, text: str, tone: str = "ok") -> None:
        self.emit({"t": "toast", "tone": tone, "text": text})

    async def ask(self, title: str, lines: list[str], yes: str, danger: bool = False) -> bool:
        self.ask_id += 1
        key = str(self.ask_id)
        fut = asyncio.get_running_loop().create_future()
        self.asks[key] = fut
        self.emit({"t": "ask", "id": key, "title": title, "lines": lines, "yes": yes, "danger": danger})
        try:
            return bool(await fut)
        finally:
            self.asks.pop(key, None)

    # ---- helpers ------------------------------------------------------
    @property
    def p(self) -> Project:
        if self.slug not in self.projects:
            raise Problem("Create a project first.")
        return self.projects[self.slug]

    def root(self, p: Project) -> Path:
        return project_dir_for(p.slug, self.dir)

    def file(self, p: Project, rel: str | None) -> Path | None:
        if not rel:
            return None
        path = Path(rel) if Path(rel).is_absolute() else self.root(p) / rel
        return path if path.is_file() and path.stat().st_size > 0 else None

    def rel(self, p: Project, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.root(p).resolve()))
        except ValueError:
            return str(path)

    def save(self, p: Project) -> None:
        save_project(p, self.dir)

    def cast(self, p: Project, cid: str) -> CastAsset:
        for a in p.cast:
            if a.asset_id == cid:
                return a
        raise Problem("That cast member is no longer in the project.")

    def scene(self, p: Project, n: int) -> SceneSpec:
        for s in p.scenes:
            if s.scene_number == n:
                return s
        raise Problem("That scene is no longer in the project.")

    def is_busy(self, p: Project, what: str = "") -> bool:
        return any(k.startswith(f"{p.slug}:{what}") for k in self.busy)

    def need_idle(self, p: Project, what: str = "") -> None:
        if self.is_busy(p, what):
            raise Problem("Wait for the running job on this to finish.")

    def push_undo(self, label: str, fn: Callable[[], None]) -> None:
        self.undo.append((label, fn))
        del self.undo[:-UNDO_LIMIT]

    @staticmethod
    def retime(p: Project) -> None:
        """Scenes always run back to back, numbered from 1."""
        at = 0.0
        for i, s in enumerate(p.scenes, 1):
            s.scene_number = i
            s.start_s = round(at, 3)
            s.end_s = round(at + s.duration_s, 3)
            at = s.end_s

    def spec(self, model: str, kind: str) -> Any:
        spec = self.catalog.get_model(model, media_type=kind)
        if spec is not None and not getattr(spec, "supported_in_generic_ui", True):
            raise Problem(f"{spec.display_name} needs special inputs. Pick another model.")
        return spec

    # ---- thumbnails ---------------------------------------------------
    def thumb(self, src: Path | None, size: int, at: float = 0.1) -> dict:
        """Raw RGBA pixels the window can upload directly. Made in the background."""
        none = {"path": "", "w": 0, "h": 0}
        if src is None:
            return none
        st = src.stat()
        key = hashlib.sha1(f"{src}|{st.st_mtime_ns}|{st.st_size}|{size}|{at:.2f}".encode()).hexdigest()[:20]
        for hit in self.cache.glob(f"{key}-*.rgba"):
            w, h = hit.stem.split("-")[1].split("x")
            return {"path": str(hit), "w": int(w), "h": int(h)}
        if (key, size) not in self.thumbs_wanted:
            self.thumbs_wanted.add((key, size))
            self.spawn(self._make_thumb(src, key, size, at))
        return none

    async def _make_thumb(self, src: Path, key: str, size: int, at: float) -> None:
        def pixels(path: Path) -> None:
            from PIL import Image

            with Image.open(path) as im:
                im = im.convert("RGBA")
                im.thumbnail((size, size))
                tmp = self.cache / f".{key}.tmp"
                tmp.write_bytes(im.tobytes())
                os.replace(tmp, self.cache / f"{key}-{im.width}x{im.height}.rgba")

        try:
            # Let a closing worker cancel queued previews before starting a subprocess.
            await asyncio.sleep(0)
            if src.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
                frame = self.cache / f"{key}.png"
                await media.extract_reference_frame(source_video=src, timestamp_s=at, output_path=frame)
                await asyncio.to_thread(pixels, frame)
                frame.unlink(missing_ok=True)
            else:
                await asyncio.to_thread(pixels, src)
            self.publish()
        except Exception as exc:  # A missing preview is not worth interrupting anyone.
            self.log(f"No preview for {src.name}: {exc}")

    def _shot_time(self, p: Project, s: SceneSpec) -> float | None:
        """The middle of the original shot a scene remakes, if there is one."""
        at = (s.start_s + s.end_s) / 2
        return round(at, 2) if self.file(p, p.source_video_path) and at < (p.source_duration_s or 0) else None

    def _shot_key(self, p: Project, s: SceneSpec) -> str:
        """Names a scene's piece of the source. The name is part of what makes a render out of date, so
        it changes only with the source or the scene's place in it."""
        src = self.file(p, p.source_video_path)
        return f"{src.stat().st_mtime_ns:x}-{round(s.start_s * 1000)}-{round(s.duration_s * 1000)}" if src else ""

    async def _shot_frame(self, p: Project, s: SceneSpec) -> Path | None:
        """A still of the original shot a scene remakes, if there is one."""
        at = self._shot_time(p, s)
        if at is None:
            return None
        frame = self.root(p) / "work" / "shots" / f"{self._shot_key(p, s)}.png"
        async with self.frames:
            if not frame.is_file():
                await media.extract_reference_frame(source_video=self.file(p, p.source_video_path), timestamp_s=at, output_path=frame)
        return frame

    # ---- state --------------------------------------------------------
    def publish(self) -> None:
        def options(kind: str, chosen: list[str]) -> list[dict]:
            specs = getattr(self.catalog, f"generic_{kind}_models")()
            top = {m.model_id for m in getattr(self.catalog, f"featured_{kind}_models")()}
            specs = sorted(specs, key=lambda m: (m.model_id not in top, m.display_name.lower()))
            out, seen = [], set()
            for m in specs:
                if m.model_id not in seen:
                    seen.add(m.model_id)
                    out.append({"id": m.model_id, "label": m.display_name})
            return out + [{"id": c, "label": f"{c} (saved)"} for c in chosen if c and c not in seen]

        p = self.projects.get(self.slug)
        ordered = sorted(self.projects.values(), key=lambda x: (x.title or x.slug).lower())
        self.emit(
            {
                "t": "state",
                "connected": bool(self.client.is_connected),
                "connecting": self.connecting,
                "credits": self.credits,
                "undo": self.undo[-1][0] if self.undo else "",
                "seen": self.seen,
                "working": bool(self.busy or self.tasks or self.connecting),
                "running": len(self.busy),
                "slug": self.slug,
                "projects": [
                    {"slug": x.slug, "title": x.title or x.slug, "info": f"{len(x.cast)} cast, {len(x.scenes)} scenes"}
                    for x in ordered
                ],
                "studios": [
                    {"id": k, "label": v["label"], "style": v["default_style"], "video": v["video_model"], "image": v["image_model"]}
                    for k, v in STUDIO_PROFILE_DEFAULTS.items()
                ],
                "styles": STYLE_PRESETS
                + ([p.style_preset] if p and p.style_preset and p.style_preset not in STYLE_PRESETS else []),
                "aspects": ASPECT_RATIOS,
                "fps": [str(x) for x in ALLOWED_FPS],
                "kinds": KINDS,
                "video_models": options("video", [p.video_model or ""] if p else []),
                "image_models": options("image", [p.image_model] if p else []),
                "ideas": self.ideas,
                "project": self._project(p) if p else None,
            }
        )

    def _project(self, p: Project) -> dict:
        def busy(what: str) -> str:
            return self.busy.get(f"{p.slug}:{what}", "")

        cast = []
        for a in p.cast:
            pic = self.file(p, a.local_path)
            ref = self.file(p, a.source_ref_path) if not pic else None
            cast.append(
                {
                    "id": a.asset_id,
                    "tag": a.tag,
                    "kind": a.asset_type.value,
                    "prompt": a.prompt,
                    "approved": a.is_approved,
                    "used": a.is_active_ref,
                    "busy": busy(f"cast:{a.asset_id}"),
                    "error": a.error or "",
                    "count": a.variant_count,
                    "picked": a.selected_variant_index or 0,
                    "scenes": sum(1 for s in p.scenes if a.tag.lower() in [t.lower() for t in s.cast_tags]),
                    "thumb": self.thumb(pic or ref, 720),
                    "reference": format_timestamp(a.source_ref_timestamp_s or 0) if ref else "",
                    "variants": [
                        {"index": v.index, "thumb": self.thumb(self.file(p, v.local_path), 240)} for v in a.variants
                    ],
                }
            )
        scenes = []
        for s in p.scenes:
            draft, final = self.file(p, s.draft_480p_path), self.file(p, s.final_1080p_path)
            shot = self._shot_time(p, s)
            original = final is None and draft is None and shot is not None
            scenes.append(
                {
                    "n": s.scene_number,
                    "window": s.window_label(),
                    "seconds": f"{s.duration_s:g}",
                    "prompt": s.prompt,
                    "cast": list(s.cast_tags),
                    "draft": bool(draft),
                    "final": bool(final),
                    "stale": bool(
                        (draft and s.is_draft_stale(p))
                        or (final and s.is_final_stale(p))
                        # Moved, so it no longer shows the shot that is heard at this point.
                        or ((draft or final) and shot is not None and s.source_frame_path and Path(s.source_frame_path).stem != self._shot_key(p, s))
                    ),
                    "approved": s.approved_for_final,
                    "busy": busy(f"scene:{s.scene_number}"),
                    "error": s.error or "",
                    "original": original,
                    "thumb": self.thumb(self.file(p, p.source_video_path), 720, shot) if original else self.thumb(final or draft, 720),
                }
            )
        rendered = sum(1 for s in scenes if s["draft"] or s["final"])
        return {
            "slug": p.slug,
            "title": p.title,
            "idea": p.idea_prompt,
            "source": p.source_url_or_path,
            "credit": p.source_credit,
            "ingested": bool(p.source_video_path),
            "length": f"{p.source_duration_s or p.target_duration_s or 60.0:g}",
            "studio": p.studio_profile or "",
            "style": p.style_preset or "",
            "aspect": p.aspect_ratio,
            "fps": str(p.fps),
            "video_model": p.video_model or "",
            "image_model": p.image_model,
            "clip_audio": bool(p.use_original_audio),
            "total": f"{p.total_scene_duration_s():g}",
            "spent": f"{p.credits_spent:g}",
            "rendered": rendered,
            "output": str(self.file(p, p.final_output_path) or ""),
            "busy": busy("remake") or busy("scan") or busy("storyboard") or busy("ingest") or busy("export"),
            "remake": self._remake_view(p),
            "outdated": p.storyboard_outdated and bool(p.scenes),
            "cast": cast,
            "scenes": scenes,
        }

    # ---- running commands ---------------------------------------------
    def spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def handle(self, msg: dict) -> None:
        cmd = str(msg.get("cmd", ""))
        self.seen += 1
        fn = getattr(self, f"do_{cmd}", None)
        try:
            if fn is None:
                raise Problem(f"Unknown command: {cmd}")
            result = fn(**{k: v for k, v in msg.items() if k != "cmd"})
            if asyncio.iscoroutine(result):
                await result
        except Problem as exc:
            self.toast(str(exc), "warn")
        except Exception as exc:
            self.toast(f"{type(exc).__name__}: {exc}"[:300], "error")
        self.publish()

    def job(self, p: Project, what: str, label: str) -> "_Job":
        return _Job(self, f"{p.slug}:{what}", label)

    def do_answer(self, id: str, yes: bool) -> None:
        fut = self.asks.get(id)
        if fut and not fut.done():
            fut.set_result(yes)

    def do_undo(self) -> None:
        if not self.undo:
            raise Problem("Nothing to undo.")
        label, fn = self.undo.pop()
        fn()
        self.toast(f"Undid: {label}")

    async def do_connect(self, interactive: bool = True) -> None:
        if self.connecting:
            return
        self.connecting = True
        self.publish()
        try:
            if (
                isinstance(self.client, HiggsfieldMCPClient)
                and self.client.endpoint == signin.HIGGSFIELD_MCP_URL
                and not self.client.auth_headers()
            ):
                if interactive:
                    self.toast("Finish signing in to Higgsfield in your browser.")
                try:
                    self.client.browser_auth = await signin.session(AUTH_DIR, interactive=interactive)
                except Exception:
                    # An OAuth failure may include private callback data. Keep it out of the UI.
                    self.toast("Sign-in did not finish. Click Connect to try again.", "error")
                    return
                if self.client.browser_auth is None:
                    return
            await self.client.connect()
            self.catalog = await self.client.fetch_model_catalog()
            await self._balance()
        except Exception as exc:
            self.toast(f"Not connected to Higgsfield: {exc}"[:300], "error")
        finally:
            self.connecting = False

    async def _balance(self) -> None:
        try:
            got = (await self.client.get_balance()).get("credits")
            self.credits = "" if got is None else f"{got:g}"
        except Exception:
            self.credits = ""

    # ---- projects -----------------------------------------------------
    async def do_select(self, slug: str) -> None:
        if slug in self.projects:
            self.slug = slug
            p = self.projects[slug]
            if not self.is_busy(p):
                await self._scan_cast(p)

    def do_create(self, title: str, idea: str = "", studio: str = "anime_studio", style: str = "", length: str = "30") -> None:
        title = title.strip()
        if not title:
            raise Problem("Give the project a title.")
        base = slugify(title)
        slug, n = base, 2
        while project_dir_for(slug, self.dir).exists():
            slug, n = f"{base}-{n}", n + 1
        cfg = STUDIO_PROFILE_DEFAULTS[studio]
        p = Project(
            slug=slug, title=title, idea_prompt=idea.strip(), mode=ProjectMode.ORIGINAL_IDEA,
            target_duration_s=self._seconds(length, 3, 3600), studio_profile=studio,
            style_preset=style or cfg["default_style"], video_model=cfg["video_model"],
            image_model=cfg["image_model"], fps=cfg["default_fps"], use_original_audio=False,
        )  # fmt: skip
        ensure_project_dirs(slug, self.dir)
        self.save(p)
        self.projects[slug] = p
        self.slug = slug
        self.toast(f"Created {title}")

    @staticmethod
    def _seconds(raw: str, low: float, high: float) -> float:
        try:
            value = float(raw)
        except ValueError:
            value = float("nan")
        if not low <= value <= high:
            raise Problem(f"Length must be a number from {low:g} to {high:g} seconds.")
        return value

    def do_settings(self, slug: str, **new: str) -> None:
        """Saves the fields that are given. Everything downstream reads them from the project."""
        p = self.projects[slug]
        self.need_idle(p)
        old = p.model_copy(deep=True)
        draft = p.model_copy(deep=True)
        names = {
            "title": "title", "idea": "idea_prompt", "studio": "studio_profile", "style": "style_preset",
            "aspect": "aspect_ratio", "video_model": "video_model", "image_model": "image_model",
        }  # fmt: skip
        for key, value in new.items():
            if key in names:
                setattr(draft, names[key], value.strip())
            elif key == "fps":
                draft.fps = int(value)
            elif key == "length":
                draft.target_duration_s = self._seconds(value, 3, 3600)
            elif key == "clip_audio":
                draft.use_original_audio = bool(value) and bool(draft.source_url_or_path)
            elif key == "source":
                self._set_source(draft, value.strip())
            else:
                raise Problem(f"Unknown setting: {key}")
        if not draft.title:
            raise Problem("Give the project a title.")
        if draft.studio_profile != old.studio_profile and "video_model" not in new:
            cfg = STUDIO_PROFILE_DEFAULTS[draft.studio_profile]
            draft.video_model, draft.image_model = cfg["video_model"], cfg["image_model"]
        if draft.video_model != old.video_model:
            draft.creative_controls = {}  # They belong to the old model.
        if draft.style_preset != old.style_preset and old.style_preset:
            for item in [*draft.cast, *draft.scenes]:
                item.prompt = item.prompt.replace(old.style_preset, draft.style_preset or "")
        watched = ("idea_prompt", "source_url_or_path", "studio_profile", "style_preset", "target_duration_s")
        if draft.scenes and any(getattr(draft, k) != getattr(old, k) for k in watched):
            draft.storyboard_outdated = True
        self.save(draft)
        # In place: undo steps and running work hold these same objects.
        for key in Project.model_fields:
            if key not in ("cast", "scenes"):
                setattr(p, key, getattr(draft, key))
        for mine, theirs in zip([*p.cast, *p.scenes], [*draft.cast, *draft.scenes]):
            for key in type(mine).model_fields:
                setattr(mine, key, getattr(theirs, key))

        def back() -> None:
            now = self.projects[slug]
            self.need_idle(now)
            for key in Project.model_fields:
                if key not in ("cast", "scenes", "remakes", "continuity", "credits_spent", "updated_at"):
                    setattr(now, key, getattr(old, key))
            if draft.style_preset != old.style_preset and draft.style_preset:
                for item in [*now.cast, *now.scenes]:
                    item.prompt = item.prompt.replace(draft.style_preset, old.style_preset or "")
            self.save(now)

        self.push_undo("settings change", back)

    def _set_source(self, p: Project, value: str) -> None:
        if value == p.source_url_or_path:
            return
        if value.startswith(("http://", "https://")):
            raise Problem("Paste the YouTube link in Settings and click Use link.")
        if value:
            path = Path(value).expanduser()
            if not path.is_file():
                raise Problem(f"No file at {value}")
            value = str(path)
        if value == p.source_url_or_path:
            return
        self._replace_source(p, value)

    def _replace_source(self, p: Project, value: str) -> None:
        p.source_url_or_path = value
        p.source_credit = ""
        p.cast_scanned = False
        p.mode = ProjectMode.LOCAL_VIDEO if value else ProjectMode.ORIGINAL_IDEA
        p.source_video_path = p.original_audio_path = p.source_duration_s = p.source_fps = None
        if not value:
            p.use_original_audio = False
        for a in p.cast:
            a.source_ref_path = a.source_ref_media_id = a.source_ref_timestamp_s = None
            a.source_appearances_s = []
        for s in p.scenes:
            s.source_audio_slice_path = None
        # Moved aside, so that nothing falls back to the old footage.
        root = self.root(p)
        old = [root / "work/source.mp4", root / "work/original_audio.m4a", root / "cast/source_refs"]
        old = [x for x in old if x.exists()]
        if old:
            keep = root / "work" / "previous_source" / str(time.time_ns())
            keep.mkdir(parents=True)
            for x in old:
                shutil.move(str(x), str(keep / x.name))

    async def do_delete_project(self, slug: str) -> None:
        p = self.projects[slug]
        self.need_idle(p)
        lines = [f"{len(p.cast)} cast and {len(p.scenes)} scenes.", "Its files move to projects/_trash, so you can still get them back."]
        if not await self.ask(f"Delete {p.title}?", lines, "Delete", danger=True):
            return
        self.need_idle(p)
        trash = self.dir / "_trash" / f"{slug}-{time.time_ns()}"
        trash.parent.mkdir(exist_ok=True)
        shutil.move(str(self.root(p)), str(trash))
        del self.projects[slug]
        if self.slug == slug:
            self.slug = next(iter(self.projects), "")

        def back() -> None:
            if project_dir_for(slug, self.dir).exists():
                raise Problem(f"A project named {slug} exists now. The old one is in {trash}")
            shutil.move(str(trash), str(project_dir_for(slug, self.dir)))
            self.projects[slug] = load_project(slug, self.dir)
            self.slug = slug

        self.push_undo(f"delete {p.title}", back)
        self.toast(f"Deleted {p.title}")

    # ---- cast ---------------------------------------------------------
    def do_add_cast(self, tag: str, kind: str, prompt: str) -> None:
        p = self.p
        tag = clean_tag(tag)
        self._free_tag(p, tag)
        if not prompt.strip():
            raise Problem("Describe what this should look like.")
        a = CastAsset(
            tag=tag, asset_type=AssetType(kind), prompt=prompt.strip(), include_in_refs=True,
            asset_id=f"c{time.time_ns():x}", image_model=None,
        )  # fmt: skip
        p.cast.append(a)
        p.removed_tags = [t for t in p.removed_tags if t.lower() != tag.lower()]
        self.save(p)
        slug = p.slug

        def back() -> None:
            now = self.projects[slug]
            self.need_idle(now, f"cast:{a.asset_id}")
            now.cast = [x for x in now.cast if x.asset_id != a.asset_id]
            self.save(now)

        self.push_undo(f"add {tag}", back)

    @staticmethod
    def _free_tag(p: Project, tag: str, but: str = "") -> None:
        if any(a.tag.lower() == tag.lower() and a.asset_id != but for a in p.cast):
            raise Problem(f"{tag} already exists in this project.")

    def do_save_cast(self, id: str, tag: str, kind: str, prompt: str, count: int) -> None:
        p = self.p
        a = self.cast(p, id)
        self.need_idle(p, f"cast:{id}")
        tag = clean_tag(tag)
        self._free_tag(p, tag, id)
        if not prompt.strip():
            raise Problem("Describe what this should look like.")
        old = (a.tag, a.asset_type, a.prompt, a.variant_count, a.include_in_refs)
        self._write_cast(p, a, (tag, AssetType(kind), prompt.strip(), max(1, min(8, count)), a.include_in_refs))
        slug = p.slug

        def back() -> None:
            now = self.projects[slug]
            self.need_idle(now, f"cast:{id}")
            self._write_cast(now, self.cast(now, id), old)

        self.push_undo(f"edit {tag}", back)

    def _write_cast(self, p: Project, a: CastAsset, v: tuple) -> None:
        before = a.tag
        a.tag, a.asset_type, a.prompt, a.variant_count, a.include_in_refs = v
        if a.is_required_character:
            a.include_in_refs = True
        if before != a.tag:  # A rename follows through to every scene.
            pat = re.compile(re.escape(before) + r"(?![A-Za-z0-9_])", re.I)
            for s in p.scenes:
                s.cast_tags = [a.tag if t.lower() == before.lower() else t for t in s.cast_tags]
                s.prompt = pat.sub(a.tag, s.prompt)
        self.save(p)

    def do_delete_cast(self, id: str) -> None:
        p = self.p
        a = self.cast(p, id)
        self.need_idle(p, f"cast:{id}")
        self.need_idle(p, "storyboard")
        at = p.cast.index(a)
        touched = [(s, list(s.cast_tags), s.prompt) for s in p.scenes if a.tag.lower() in [t.lower() for t in s.cast_tags]]
        for s, _, _ in touched:
            s.cast_tags = [t for t in s.cast_tags if t.lower() != a.tag.lower()]
            s.prompt = strip_tag(s.prompt, a.tag) or s.prompt
        after = {id_(s): s.prompt for s, _, _ in touched}
        p.cast.remove(a)
        p.removed_tags.append(a.tag)
        self.save(p)
        slug = p.slug

        def back() -> None:
            now = self.projects[slug]
            self._free_tag(now, a.tag)
            now.cast.insert(min(at, len(now.cast)), a)
            now.removed_tags = [t for t in now.removed_tags if t.lower() != a.tag.lower()]
            for s, tags, prompt in touched:
                if any(s is x for x in now.scenes):
                    s.cast_tags = tags
                    if s.prompt == after[id_(s)]:  # Keep anything written since.
                        s.prompt = prompt
            self.save(now)

        self.push_undo(f"delete {a.tag}", back)
        self.toast(f"Deleted {a.tag}")

    def do_use_cast(self, id: str) -> None:
        p = self.p
        a = self.cast(p, id)
        if a.is_required_character:
            raise Problem("Characters are always used. Delete it, or change its type.")
        a.include_in_refs = not a.include_in_refs
        self.save(p)

    def do_approve_cast(self, id: str) -> None:
        p = self.p
        a = self.cast(p, id)
        self.need_idle(p, f"cast:{id}")
        if not self.file(p, a.local_path):
            raise Problem("Generate an image first.")
        a.status = AssetStatus.GENERATED if a.is_approved else AssetStatus.APPROVED
        self.save(p)

    def do_pick(self, id: str, index: int) -> None:
        p = self.p
        self.cast(p, id).select_variant(index)
        self.save(p)

    def do_delete_variant(self, id: str, index: int) -> None:
        p = self.p
        a = self.cast(p, id)
        self.need_idle(p, f"cast:{id}")
        old = a.model_copy(deep=True)
        a.variants = [v for v in a.variants if v.index != index]
        if a.variants:
            if a.selected_variant_index == index:
                a.select_variant(a.variants[0].index)
        else:
            a.selected_variant_index = a.local_path = a.remote_url = a.mcp_asset_id = None
            a.status = AssetStatus.PENDING
        self.save(p)
        slug = p.slug

        def back() -> None:
            now = self.projects[slug]
            cur = self.cast(now, id)
            for k in ("variants", "selected_variant_index", "local_path", "remote_url", "mcp_asset_id", "status"):
                setattr(cur, k, getattr(old, k))
            self.save(now)

        self.push_undo(f"delete an image of {a.tag}", back)

    def _need_connection(self) -> None:
        if not self.client.is_connected:
            raise Problem("Connect to Higgsfield first.")

    async def do_generate_cast(self, ids: list[str]) -> None:
        """One id, or none for everything that has no image yet."""
        self._need_connection()
        p = self.p
        wanted = [self.cast(p, i) for i in ids] or [
            a for a in p.cast if a.is_active_ref and not a.variants and not self.is_busy(p, f"cast:{a.asset_id}")
        ]
        if not wanted:
            raise Problem("Every cast member already has an image.")
        for a in wanted:
            self.need_idle(p, f"cast:{a.asset_id}")
            self.spec(a.image_model or p.image_model, "image")
        jobs = [self.job(p, f"cast:{a.asset_id}", "Pricing") for a in wanted]
        try:
            total, exact = 0.0, True
            for a in wanted:
                q = await self.client.estimate_cast_cost(**self._cast_args(p, a), variant_count=a.variant_count)
                total += float(q.get("credits", a.estimate_generation_credits()))
                exact = exact and q.get("source") == "live"
            images = sum(a.variant_count for a in wanted)
            if not await self.ask(
                f"Generate {images} image{'s' if images != 1 else ''}?",
                [", ".join(a.tag for a in wanted), self._cost(total, exact)]
                + (["The new images replace the ones shown now."] if any(a.variants for a in wanted) else []),
                "Generate",
            ):
                return
            for j in jobs:
                j.label("Generating")
            await asyncio.gather(*(self._gen_one(p, a) for a in wanted))
            await self._balance()
        finally:
            for j in jobs:
                j.end()

    def _cost(self, credits: float, exact: bool) -> str:
        have = f" You have {self.credits}." if self.credits else ""
        return f"Costs {'' if exact else 'about '}{credits:g} credits.{have}"

    def _cast_args(self, p: Project, a: CastAsset) -> dict:
        return dict(
            asset=a, style_preset=p.style_preset, image_model=a.image_model or p.image_model,
            aspect_ratio=p.aspect_ratio, creative_controls=p.creative_controls or None,
        )  # fmt: skip

    async def _gen_one(self, p: Project, a: CastAsset) -> None:
        # A folder per run: a new image can never overwrite one that undo might bring back.
        out = self.root(p) / "cast" / f"{a.asset_id}-{time.time_ns():x}"
        try:
            # A selected portrait is more useful than the middle of a shot with multiple characters.
            seen = self.file(p, a.source_ref_path)
            if not seen:
                first = next((s for s in p.scenes if a.tag.lower() in [t.lower() for t in s.cast_tags]), None)
                seen = await self._shot_frame(p, first) if first else None
            res = await self.client.generate_cast_asset(
                **self._cast_args(p, a), output_dir=out, source_ref_path=seen,
                progress_cb=lambda m: self.log(f"{a.tag}: {m}"),
            )  # fmt: skip
            found = [v for v in res.variants or [] if v.local_path and Path(v.local_path).is_file()]
            if not found and res.local_path and Path(res.local_path).is_file():
                found = [CastVariant(index=1, local_path=res.local_path, remote_url=res.remote_url, mcp_asset_id=res.mcp_asset_id, job_id=res.job_id)]
            if not found:
                raise RuntimeError("Higgsfield returned no image")
            a.variants = [v.model_copy(update={"local_path": self.rel(p, Path(v.local_path))}) for v in found]
            a.select_variant(a.variants[0].index)
            a.status, a.error = AssetStatus.GENERATED, None
            spent = res.credits_estimated if res.credits_estimated is not None else a.estimate_generation_credits()
            p.credits_spent = round(p.credits_spent + float(spent), 2)
            self.toast(f"{a.tag} is ready")
        except Exception as exc:
            a.error = str(exc)[:300]
            if not a.variants:
                a.status = AssetStatus.FAILED
            self.toast(f"{a.tag} failed: {exc}"[:300], "error")
        self.save(p)
        self.publish()

    # ---- scenes -------------------------------------------------------
    def _scenes_undo(self, p: Project, label: str) -> None:
        """Remembers which scenes there were and in what order. Work finished since is kept."""
        order = [(s, s.duration_s, s.prompt, list(s.cast_tags)) for s in p.scenes]
        slug = p.slug

        def back() -> None:
            now = self.projects[slug]
            self.need_idle(now, "scene:")
            for s, secs, prompt, tags in order:
                have = {a.tag.lower() for a in now.cast}
                s.duration_s, s.prompt, s.cast_tags = secs, prompt, [t for t in tags if t.lower() in have]
            now.scenes = [s for s, *_ in order]
            self.retime(now)
            self.save(now)

        self.push_undo(label, back)

    def _edit_scenes(self) -> Project:
        p = self.p
        self.need_idle(p, "scene:")
        self.need_idle(p, "storyboard")
        self.need_idle(p, "export")
        return p

    def do_add_scene(self, after: int) -> None:
        p = self._edit_scenes()
        self._scenes_undo(p, "add scene")
        s = SceneSpec(scene_number=1, start_s=0, end_s=5, prompt=BLANK)
        p.scenes.insert(max(0, min(after, len(p.scenes))), s)
        self.retime(p)
        self.save(p)

    def do_save_scene(self, n: int, prompt: str, seconds: str, cast: list[str]) -> None:
        p = self._edit_scenes()
        s = self.scene(p, n)
        if not prompt.strip():
            raise Problem("Describe what happens in this scene.")
        secs = round(self._seconds(seconds, 1, MAX_SCENE_DURATION_S), 3)
        self._scenes_undo(p, f"edit scene {n}")
        s.prompt, s.duration_s, s.cast_tags = prompt.strip(), secs, list(cast)
        self.retime(p)
        self.save(p)

    def do_delete_scene(self, n: int) -> None:
        p = self._edit_scenes()
        s = self.scene(p, n)
        self._scenes_undo(p, f"delete scene {n}")
        p.scenes.remove(s)
        self.retime(p)
        self.save(p)
        self.toast(f"Deleted scene {n}")

    def do_move_scene(self, n: int, by: int) -> None:
        p = self._edit_scenes()
        s = self.scene(p, n)
        at = p.scenes.index(s)
        to = at + by
        if not 0 <= to < len(p.scenes):
            return
        self._scenes_undo(p, f"move scene {n}")
        p.scenes.insert(to, p.scenes.pop(at))
        self.retime(p)
        self.save(p)

    def do_approve_scene(self, n: int) -> None:
        p = self.p
        s = self.scene(p, n)
        if not s.approved_for_final and not self.file(p, s.draft_480p_path):
            raise Problem("Render a draft and watch it first.")
        s.approved_for_final = not s.approved_for_final
        self.save(p)

    async def do_render(self, n: int, final: bool) -> None:
        self._need_connection()
        p = self.p
        s = self.scene(p, n)
        self.need_idle(p, f"scene:{n}")
        self.need_idle(p, "storyboard")
        if s.prompt == BLANK:
            raise Problem("Describe what happens in this scene first.")
        if final and not s.approved_for_final:
            raise Problem("Approve the draft before paying for the final.")
        spec = self.spec(s.video_model or p.video_model or "", "video")
        res = Resolution.FINAL_1080P if final else Resolution.DRAFT_480P
        job = self.job(p, f"scene:{n}", "Pricing")
        try:
            q = await self.client.estimate_scene_cost(s, p, res, project_dir=self.root(p))
            cost = float(q.get("credits", s.estimate_credits(res)))
            have = {a.tag.lower() for a in p.approved_cast()}
            missing = [t for t in s.cast_tags if t.lower() not in have]
            lines = [f"{s.duration_s:g} seconds with {p.video_model}", self._cost(cost, q.get("source") == "live")]
            if self._shot_time(p, s) is not None:
                if spec and spec.supports_image_references:
                    lines.append("Follows one source frame. Use Remake for full video motion."
                                 if p.mode == ProjectMode.YOUTUBE_REMAKE else "Follows a frame of the original shot.")
                else:
                    lines.append("This model can't look at the original shot, so only the timing will match.")
            if missing:
                lines.append(f"Not approved yet, so their images won't be used: {', '.join(missing)}")
            if not await self.ask(f"Render scene {n} as a {'final' if final else 'draft'}?", lines, "Render"):
                return
            job.label("Rendering")
            await self._render(p, s, res)
            await self._balance()
        finally:
            job.end()

    async def _render(self, p: Project, s: SceneSpec, res: Resolution) -> None:
        final = res == Resolution.FINAL_1080P
        out = self.root(p) / "scenes" / ("finals" if final else "drafts") / f"{time.time_ns():x}"
        try:
            spec = self.catalog.get_model(s.video_model or p.video_model or "", media_type="video")
            audio = self.file(p, p.original_audio_path)
            if p.use_original_audio and audio and spec and spec.supports_audio_references:
                cut = await media.extract_scene_audio_slice(audio, s.start_s, s.duration_s, self.root(p) / "work" / "shots" / f"{self._shot_key(p, s)}.m4a", audio_offset_ms=p.audio_offset_ms)
                s.source_audio_slice_path = self.rel(p, cut)
            frame = await self._shot_frame(p, s)
            s.source_frame_path = self.rel(p, frame) if frame else None
            mark = s.input_fingerprint(p)
            got = await self.client.generate_scene(
                scene=s, project=p, resolution=res, output_dir=out, project_dir=self.root(p),
                progress_cb=lambda m: self.log(f"Scene {s.scene_number}: {m}"),
            )  # fmt: skip
            if not got.local_path or not Path(got.local_path).is_file():
                raise RuntimeError("Higgsfield returned no video")
            path = self.rel(p, Path(got.local_path))
            if final:
                s.final_1080p_path, s.final_fingerprint, s.status = path, mark, SceneStatus.FINAL_READY
            else:
                s.draft_480p_path, s.draft_fingerprint, s.status = path, mark, SceneStatus.DRAFT_READY
                s.draft_job_id = got.job_id or None
                s.final_1080p_path = s.final_fingerprint = None
                s.approved_for_final = False
            s.last_job_id, s.error = got.job_id, None
            spent = got.credits_estimated if got.credits_estimated is not None else s.estimate_credits(res)
            p.credits_spent = round(p.credits_spent + float(spent), 2)
            self.toast(f"Scene {s.scene_number} is ready")
        except Exception as exc:
            s.error = str(exc)[:300]
            self.toast(f"Scene {s.scene_number} failed: {exc}"[:300], "error")
        self.save(p)

    # ---- storyboard, footage, export -----------------------------------
    @staticmethod
    def _tag_appearances(cast: list[CastAsset], scenes: list[SceneSpec]) -> None:
        for scene in scenes:
            if _scene_has_paid_work(scene):
                continue
            present = {tag.lower() for tag in scene.cast_tags}
            for a in cast:
                if a.tag.lower() not in present and any(scene.start_s <= t < scene.end_s for t in a.source_appearances_s):
                    scene.cast_tags.append(a.tag)

    async def _scan_cast(self, p: Project) -> None:
        """Run once per YouTube source, including remakes saved before automatic casting."""
        if p.mode != ProjectMode.YOUTUBE_REMAKE or p.cast_scanned or self.is_busy(p, "scan"):
            return
        source = self.file(p, p.source_video_path)
        if not source or not p.source_duration_s:
            return
        with self.job(p, "scan", "Finding cast") as job:
            try:
                found = await video_cast.detect_cast(source, p.source_duration_s, self.log)
                for i, a in enumerate(found):
                    a.asset_id = f"c{time.time_ns():x}{i}"
                if found:
                    job.label("Saving cast frames")
                    await media.extract_cast_reference_frames(p.model_copy(update={"cast": found}), self.root(p))
            except Exception as exc:
                self.toast(f"Could not find cast automatically. {exc}"[:300], "warn")
                return
            # Recheck current edits after awaiting the scan. A manual character keeps its name,
            # description, images and approvals. An explicit deletion always wins.
            existing = {a.tag.lower(): a for a in p.cast}
            removed = {tag.lower() for tag in p.removed_tags}
            added = 0
            for a in found:
                if a.tag.lower() in removed:
                    continue
                previous = existing.get(a.tag.lower())
                if previous is None:
                    p.cast.append(a)
                    added += 1
                elif previous.asset_type == AssetType.CHARACTER:
                    previous.source_appearances_s = a.source_appearances_s
                    if not previous.source_ref_path:
                        previous.source_ref_path = a.source_ref_path
                        previous.source_ref_timestamp_s = a.source_ref_timestamp_s
            if not p.storyboard_outdated:
                self._tag_appearances(p.cast, p.scenes)
            p.cast_scanned = True
            self.save(p)
            if added:
                self.toast(f"Added {added} {'character' if added == 1 else 'characters'} from the video")
            elif not found:
                self.toast("No clear characters found. You can add cast manually.")

    async def do_storyboard(self) -> None:
        p = self.p
        self.need_idle(p)
        if not p.idea_prompt.strip() and not p.source_url_or_path:
            raise Problem("Write the idea in Settings first.")
        with self.job(p, "storyboard", "Writing the storyboard"):
            await self._scan_cast(p)
            spec = self.catalog.get_model(p.video_model or "", media_type="video")
            cfg = STUDIO_PROFILE_DEFAULTS.get(p.studio_profile or "", {})
            top = float((spec and spec.duration_max) or cfg.get("max_scene_duration_s", 30.0))
            low = float((spec and spec.duration_min) or cfg.get("min_scene_duration_s", 4.0))
            src = self.file(p, p.source_video_path)
            timeline = None
            if p.use_original_audio and src:
                timeline = await media.analyze_source_timeline(
                    src, self.file(p, p.original_audio_path), max_scene_s=min(15.0, top), min_scene_s=low,
                    audio_offset_ms=p.audio_offset_ms, log_cb=self.log,
                )  # fmt: skip
            cast, scenes = await build_storyboard(
                p, source_video_path=src, timeline=timeline, max_scene_duration_s=top, min_scene_duration_s=low,
                duration_options=list(spec.duration_options) if spec and spec.duration_options else cfg.get("duration_options"),
                include_environments=True, log_cb=self.log,
            )  # fmt: skip
            if src:
                # Keep the cuts, but none of the made-up cast and action: they would fight the footage.
                extra = "" if p.idea_prompt.startswith("A shot-for-shot remake of ") else p.idea_prompt.strip()
                cast = []
                for s in scenes:
                    s.prompt, s.cast_tags = f"{FOLLOW} {extra}".strip(), []
                if p.mode == ProjectMode.YOUTUBE_REMAKE:
                    self._tag_appearances(p.cast, scenes)
            gone = {t.lower() for t in p.removed_tags}
            for s in scenes:
                for t in [t for t in s.cast_tags if t.lower() in gone]:
                    s.prompt = strip_tag(s.prompt, t) or s.prompt
                s.cast_tags = [t for t in s.cast_tags if t.lower() not in gone]
            cast = [a for a in cast if a.tag.lower() not in gone]
            for i, a in enumerate(cast):
                a.asset_id = f"c{time.time_ns():x}{i}"
            keep = [s for s in p.scenes if _scene_has_paid_work(s)]
            new_cast, new_scenes, diff = merge_storyboard_preserve_work(p.cast, keep, cast, scenes)
            if p.scenes:
                lines = [f"{len(p.scenes) - len(keep)} scenes without a render will be rewritten, including your edits."]
                if keep:
                    lines.append(f"{len(keep)} rendered scenes are kept where they still fit the new timing.")
                lost = diff.get("orphaned_paid_scenes") or []
                if lost:
                    lines.append(f"{len(lost)} rendered scenes no longer fit and will leave the storyboard.")
                lines.append("You can undo this.")
                if not await self.ask("Rewrite the storyboard?", lines, "Rewrite", danger=bool(lost)):
                    return
            old = (list(p.cast), list(p.scenes), p.storyboard_outdated)
            p.cast, p.scenes, p.storyboard_outdated = new_cast, new_scenes, False
            self.retime(p)
            self.save(p)
            slug = p.slug

            def back() -> None:
                now = self.projects[slug]
                self.need_idle(now)
                now.cast, now.scenes, now.storyboard_outdated = old
                self.retime(now)
                self.save(now)

            self.push_undo("rewrite storyboard", back)
            self.toast(f"Storyboard ready: {len(p.scenes)} scenes")

    @staticmethod
    async def _choose_movie(prompt: str) -> str:
        script = f'POSIX path of (choose file with prompt "{prompt}" of type {{"public.movie"}})'
        proc = await asyncio.create_subprocess_exec(
            "/usr/bin/osascript", "-e", script, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        out, _ = await proc.communicate()
        return out.decode().strip()

    async def do_choose_source(self) -> None:
        p = self.p
        path = await self._choose_movie("Choose your footage")
        if path:  # Empty when the user cancels.
            self.do_settings(p.slug, source=path)
            await self.do_ingest(p.slug)

    async def do_fetch_link(self, url: str) -> None:
        p = self.p
        self.need_idle(p)
        url = youtube_url(url)
        with self.job(p, "ingest", "Checking the video") as job:
            info = await check_youtube_video(url)
            title = info.get("title") or url
            who = str(info.get("uploader") or info.get("channel") or "unknown")
            if not await self.ask(
                f'Remake "{title}"?',
                [
                    f"Uploaded by {who}, {float(info['duration']):g} seconds.",
                    "Studio finds characters in the video on this Mac and adds them to Cast.",
                    "Export saves the source credit in CREDITS.txt next to your film.",
                ],
                "Use it",
            ):
                return
            if url != p.source_url_or_path:
                self._replace_source(p, url)
            p.mode = ProjectMode.YOUTUBE_REMAKE
            p.use_original_audio = True
            credit = f'"{title}" by {who}, {url}.'
            if info.get("license"):
                credit += f" {info['license']}."
            p.source_credit = f"{credit} Remade with changes."
            if not p.idea_prompt.strip():
                p.idea_prompt = f'A shot-for-shot remake of "{title}".'
            p.storyboard_outdated = bool(p.scenes)
            self.save(p)
            job.label("Reading the footage")
            await self._ingest(p)

    async def do_ingest(self, slug: str = "") -> None:
        p = self.projects[slug] if slug else self.p
        self.need_idle(p)
        if not p.source_url_or_path:
            raise Problem("Choose a video file in Settings first.")
        with self.job(p, "ingest", "Reading the footage"):
            if p.source_url_or_path.startswith(("http://", "https://")):
                await check_youtube_video(youtube_url(p.source_url_or_path))
            await self._ingest(p)

    async def _ingest(self, p: Project) -> None:
        root = ensure_project_dirs(p.slug, self.dir)
        video, audio, probe = await media.ingest_source(p.source_url_or_path, root, log_cb=self.log)
        p.source_video_path = self.rel(p, video)
        p.original_audio_path = self.rel(p, audio) if audio else None
        p.source_duration_s = round(probe.duration_s, 3)
        p.source_fps = round(probe.fps, 3) if probe.fps else None
        p.storyboard_outdated = bool(p.scenes)
        self.save(p)
        if p.use_original_audio and not audio:
            p.use_original_audio = False
            self.save(p)
            self.toast("That video has no sound, so there is none to keep.", "warn")
        self.toast(f"Footage ready: {p.source_duration_s:g} seconds")
        await self._scan_cast(p)

    # ---- whole-footage remake ----------------------------------------
    def _check_props(self, root: Path, take: Remake) -> asyncio.Task | None:
        """Check the picture the user sees. A corrected, traced or replaced cut gets its own review."""
        movie = remake.output(root, take, comparison=True)
        if not movie.is_file():
            return None
        stat = movie.stat()
        key = hashlib.sha256(f"v1|{movie}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()[:24]
        if key not in self.prop_scans:
            task = self.spawn(self._read_props(movie, take.frames, self.cache / f"props-{key}.json"))
            self.prop_scans[key] = task
            task.add_done_callback(lambda t: self.publish() if not t.cancelled() and t.result() else None)
        return self.prop_scans[key]

    async def _read_props(self, movie: Path, frames: int, cache: Path) -> list[tuple[int, int]]:
        async with self.prop_reader:
            # Give a closing window a chance to cancel before starting the decoder.
            await asyncio.sleep(0)
            try:
                if cache.is_file():
                    body = cache.read_text(encoding="utf-8")
                else:
                    cmd = [sys.executable, "-B", str(ROOT / "engine" / "prop_review.py"), str(movie), str(frames)]
                    # A background review can be cancelled while the app is quitting. Always
                    # reap the decoder before closing its output, even if the event loop stops.
                    with tempfile.TemporaryFile() as output:
                        with subprocess.Popen(cmd, stdout=output, stderr=subprocess.DEVNULL) as reader:
                            try:
                                if await asyncio.to_thread(reader.wait):
                                    raise media.MediaError("Could not read the entire comparison.")
                            finally:
                                if reader.poll() is None:
                                    reader.kill()
                        output.seek(0)
                        body = output.read().decode("utf-8")
                spans = [(a, b) for a, b in json.loads(body) if 0 <= a < b <= frames]
                if not cache.is_file():
                    cache.write_text(body, encoding="utf-8")
                return spans
            except Exception as exc:
                # This advisory check can never invalidate a verified export.
                self.log(f"Could not check props in {movie.name}. {exc}")
                return []

    @staticmethod
    def _preview_time(p: Project) -> float:
        return next((a.source_ref_timestamp_s for a in p.cast if a.source_ref_timestamp_s is not None),
                    (p.source_duration_s or 1) * 0.35)

    def _remake_view(self, p: Project) -> dict:
        source = self.file(p, p.source_video_path)
        if p.mode != ProjectMode.YOUTUBE_REMAKE or not source:
            return {}
        root = self.root(p)
        takes = remake.current(p, source)
        ready = [r for r in takes if remake.available(root, r)]
        pending = next((r for r in takes if not r.complete), None)
        info = {
            "enabled": True,
            "style": p.style_preset,
            "fps": f"{p.source_fps:g} fps" if p.source_fps else "Source timing",
            "draft": any(r.resolution == Resolution.DRAFT_480P for r in ready),
            "final": any(r.resolution == Resolution.FINAL_1080P for r in ready),
            "pending": pending.resolution.value if pending else "",
            "error": pending.error if pending else "",
        }
        if (pending and pending.resolution == Resolution.FINAL_1080P and "422" in pending.error
                and "string_too_short" in pending.error and '"prompt"' in pending.error):
            info["error"] = "Higgsfield rejected the previous 1080p request because the prompt was empty. The next quote uses the saved draft prompt."
        repair = pending or (ready[0] if ready else None)
        focus = None
        if repair:
            index = remake.repair_section(root, repair)
            if index is not None:
                part = repair.parts[index]
                focus = part
                info["repair_key"] = f"{repair.uid}/{index}"
                info["repair_frames"] = f"frames {part.start + 1}–{part.stop} ({part.stop - part.start} frames)"
                info["repair_trace"] = not repair.complete and not part.animation_id
                if part.animation_id:
                    info["repair_note"] = "The saved animation file is missing. Choose a replacement clip."
                elif pending and part.submitted and not part.job_id:
                    info["repair_note"] = "No receipt came back. Studio paused to avoid a second charge."
                elif pending:
                    info["repair_note"] = "Render paused. Higgsfield returned no animation for this section."
                else:
                    info["repair_note"] = "This section uses a filter on the original footage. Add an animated clip to replace it."
        if focus is None and ready:
            focus = next((part for part in ready[0].parts if part.animation_id), None)
        at = self._preview_time(p)
        if focus and p.source_fps:
            # Open on the section that needs attention, or the one the user just repaired.
            at = (focus.start + (focus.stop - focus.start) * 0.6) / p.source_fps
        if ready:
            take = ready[0]
            film = remake.output(root, take)
            info.update(quality=take.resolution.value, frames=take.frames, audio=take.audio)
            scan = self._check_props(root, take)
            if scan and scan.done() and not scan.cancelled() and scan.result():
                spans = scan.result()
                at_frame = self.review.frame if self.review.film == film else 0
                a, b = next(((a, b) for a, b in spans if b > at_frame), spans[0])
                info.update(prop_warning=f"Possible extra prop on frames {a + 1}–{b}",
                            prop_frame=(a + b) // 2 + 1)
            if take.corrections:
                # Prefer the current correction, otherwise offer a jump to the newest one.
                active = next((c for c in take.corrections if self.review.film == film
                               and c.start <= self.review.frame < c.stop), None)
                item = active or take.corrections[-1]
                info.update(correction=f"Frames {item.start + 1}–{item.stop}",
                            correction_frame=item.start + (item.stop - item.start) // 4 + 1,
                            on_correction=bool(active))
            local = [part for part in take.parts if part.local and not part.animation_id]
            if local:
                info["local"] = "Filtered source · " + ", ".join(
                    f"frames {part.start + 1}–{part.stop}" for part in local
                )
            if take.traced:
                info["local"] = ("Filtered source on every shot" if set(take.traced) == remake.editable_shots(take)
                                 else "Filtered source on selected shots")
            info["animation"] = "  ·  ".join(
                f"{part.animation_name or 'Imported animation'} on frames {part.start + 1}–{part.stop}"
                for part in take.parts if part.animation_id and any(
                    part.start <= s < part.stop and s not in take.traced for s in take.boundaries[:-1])
            )
            if self.review.film == film and self.review.pair:
                info.update(self.review.pair)
                frame = info["frame"] - 1
                i = bisect.bisect_right(take.boundaries, frame) - 1
                editable = remake.editable_shots(take)
                info.update(custom=bool(take.traced), all_local=not (editable - set(take.traced)))
                if 0 <= i < len(take.boundaries) - 1:
                    start = take.boundaries[i]
                    part = next(part for part in take.parts if part.start <= start < part.stop)
                    if start in take.traced or (part.local and not part.animation_id):
                        info["method"] = "Filtered source"
                    elif part.animation_id:
                        info["method"] = part.animation_name or "Imported animation"
                    else:
                        info["method"] = "Higgsfield Seedance 2.5"
                    info.update(shot=i + 1, shots=len(take.boundaries) - 1, editable=start in editable,
                                traced=start in take.traced, shot_name=f"Shot {i + 1} of {len(take.boundaries) - 1}")
                    if info.get("on_correction") and start not in take.traced:
                        info["method"] += " + correction"
                    if not pending and start in editable:
                        cue = next((c for c in p.continuity if c.source_key == take.source_key
                                    and start <= c.start < take.boundaries[i + 1]), None)
                        info.update(shot_key=f"{take.uid}/{start}", direction=cue.text if cue else "")
                else:
                    info.update(shot=len(take.boundaries), shots=len(take.boundaries) - 1,
                                shot_name="Ending", method="Black ending")
            elif self.previewing != film:
                self.previewing = film
                frame = info.get("correction_frame") if not focus or not focus.needs_animation else None
                if self.review.film and self.review.film.parent == film.parent:
                    frame = None  # Preserve the playhead across trace and restore.
                self.spawn(self._load_preview(source, film, at, take.frames, frame))
        else:
            info["left"] = self.thumb(source, 840, at)
        return info

    async def _load_preview(self, source: Path, film: Path, at: float, frames: int, frame: int | None = None) -> None:
        try:
            position = (frame - 1) / max(1, frames - 1) if frame else None
            await self.review.show(source, film, at, frames, position=position)
            self.publish()
        except Exception as exc:
            self.log(f"Couldn't show paired frames. {exc}")

    async def do_scrub(self, delta: int = 0, seconds: float = 0, position: float | None = None, shot: int = 0) -> None:
        p = self.p
        source = self.file(p, p.source_video_path)
        if not source:
            return
        root = self.root(p)
        take = next((r for r in remake.current(p, source) if remake.available(root, r)), None)
        if take:
            if shot and 1 <= shot < len(take.boundaries):
                position = take.boundaries[shot - 1] / max(1, take.frames - 1)
            await self.review.show(source, remake.output(root, take), self._preview_time(p), take.frames,
                                   delta, seconds, position)

    async def do_motion(self, what: str, shot: int = 0) -> None:
        p = self.p
        self.need_idle(p)
        source = self.file(p, p.source_video_path)
        root = self.root(p)
        take = next((r for r in remake.current(p, source) if remake.available(root, r)), None) if source else None
        if not take:
            raise Problem("Finish a remake first.")
        if what == "all":
            selected = remake.editable_shots(take)
        elif what == "restore":
            selected = set()
        elif what == "shot" and 1 <= shot < len(take.boundaries):
            selected = set(take.traced) ^ {take.boundaries[shot - 1]}
        else:
            raise Problem("Choose a shot first.")
        with self.job(p, "remake", "Preparing source motion") as job:
            await remake.switch_motion(root, source, take, selected, self.file(p, p.original_audio_path), job.label)
            self.save(p)
        self.toast("Saved the new cut" if selected else "Restored the original render")

    async def do_repair(self, key: str, trace: bool = False) -> None:
        """Fill one section without submitting a new paid edit or changing the previous export."""
        p = self.p
        self.need_idle(p)
        root = self.root(p)
        source = self.file(p, p.source_video_path)
        if not source or p.mode != ProjectMode.YOUTUBE_REMAKE:
            raise Problem("Read the source footage first.")
        takes = remake.current(p, source)
        current = next((r for r in takes if not r.complete), None)
        if not current:
            current = next((r for r in takes if remake.available(root, r)), None)
        index = remake.repair_section(root, current) if current else None
        if index is None or key != f"{current.uid}/{index}":
            raise Problem("The section changed. Check the current frame range.")
        take = current.model_copy(deep=True)
        part = take.parts[index]
        frames = f"frames {part.start + 1}–{part.stop}"
        with self.job(p, "remake", "Checking the saved section") as job:
            clock = await asyncio.to_thread(timing.scan, source)
            if trace:
                if current.complete or part.animation_id:
                    raise Problem("Choose an animated clip for this section.")
                if not await self.ask("Use a filter on the original footage?", [
                    f"Studio will apply a light cel filter to {frames}.",
                    "This section will still look like live action. You can replace it with animation later.",
                ], "Use source filter"):
                    return
                part.trace_approved = True
            else:
                duration = clock.time(part.stop) - clock.time(part.start)
                path = await self._choose_movie(f"Choose animation for {frames} ({duration:.3f} seconds)")
                if not path:
                    return
                clip = Path(path)
                if clip.samefile(source) or (await asyncio.to_thread(remake.source_key, clip)) == take.source_key:
                    raise Problem("Choose an animated clip. This file is the original source.")
                job.label("Matching the animated clip")
                await remake.add_animation(root, clock, part, clip)
                if part.animation_id != current.parts[index].animation_id:
                    # A replacement performance can move differently, even on the same timeline.
                    take.corrections = [c for c in take.corrections if c.stop <= part.start or c.start >= part.stop]
            # Don't resume unsubmitted work here. The user can review the remaining quote first.
            done = current.complete or (remake.repair_section(root, take) is None and all(
                section.local or (section.charged and remake.raw(root, take, i).is_file())
                for i, section in enumerate(take.parts)))
            if done:
                await remake.assemble(p, root, source, clock, take, job.label)
            p.remakes[p.remakes.index(current)] = take
            self.save(p)
        if done:
            self.toast("Saved a filtered cut" if trace else "Animation added · comparison updated")
        else:
            self.toast("Section saved · resume the remaining edits when ready")

    def _review_shot(self, key: str) -> tuple[Path, list[Remake], int, int]:
        p = self.p
        self.need_idle(p)
        source = self.file(p, p.source_video_path)
        root = self.root(p)
        takes = remake.current(p, source) if source else []
        if any(not r.complete for r in takes):
            raise Problem("Finish the pending render first.")
        ready = [r for r in takes if remake.available(root, r)]
        if not ready or self.review.film != remake.output(root, ready[0]):
            raise Problem("Open the current remake first.")
        take = ready[0]
        i = bisect.bisect_right(take.boundaries, self.review.frame) - 1
        if not 0 <= i < len(take.boundaries) - 1:
            raise Problem("Choose a shot first.")
        start, stop = take.boundaries[i:i + 2]
        if key != f"{take.uid}/{start}" or start not in remake.editable_shots(take):
            raise Problem("The selected shot changed. Check the frame and try again.")
        return source, ready, start, stop

    def do_direction(self, key: str, text: str) -> None:
        """A note guides new draft jobs. It cannot change the inputs on an existing receipt."""
        p = self.p
        _, ready, start, stop = self._review_shot(key)
        source_key = ready[0].source_key
        text = " ".join(text.split())
        if len(text) > 300:
            raise Problem("Keep the action note to 300 characters or fewer.")
        previous = p.continuity
        old = next((c for c in previous if c.source_key == source_key and start <= c.start < stop), None)
        notes = [c for c in previous if c != old]
        if text:
            notes.append(ContinuityNote(source_key=source_key, start=old.start if old else start,
                                        stop=old.stop if old else stop, text=text))
        self.save(p.model_copy(update={"continuity": notes}))
        p.continuity = notes

        def undo():
            self.need_idle(p)
            p.continuity = previous
            self.save(p)

        self.push_undo("action note", undo)
        self.toast("Saved for the next draft" if text else "Action note removed")

    async def do_correct(self, key: str, frame: int, remove: bool = False) -> None:
        """Apply a local correction to the displayed take and its matching draft or final, together."""
        p = self.p
        source, ready, start, stop = self._review_shot(key)
        root, take = self.root(p), ready[0]
        index = frame - 1
        if index != self.review.frame or not start <= index < stop:
            raise Problem("The playhead moved. Check the starting frame and try again.")
        if start in take.traced and not remove:
            raise Problem("Restore this shot before adding a correction.")
        with self.job(p, "remake", "Checking correction") as job, tempfile.TemporaryDirectory(dir=root) as temp:
            if remove:
                item = next((c for c in take.corrections if c.start <= index < c.stop), None)
                if not item:
                    raise Problem("Choose a frame with a correction.")
            else:
                filename = await self._choose_movie(f"Choose a transparent movie starting at frame {frame}")
                if not filename:
                    return
                probe = await media.probe_media(remake.output(root, take))
                item = await asyncio.to_thread(continuity.import_clip, Path(temp), Path(filename),
                                               index, stop, probe.width, probe.height)
            mate = next((r for r in ready if r.resolution != take.resolution), None)
            targets = [take]
            if mate and remake.linked(take, mate, item) and (not remove or item in mate.corrections):
                targets.append(mate)
            updated = {r.uid: remake.corrected(r, item, remove) for r in targets}
            sizes = "480p and 1080p" if len(targets) == 2 else take.resolution.value
            action = "Remove" if remove else "Apply"
            if not await self.ask(f"{action} correction on frames {item.start + 1}–{item.stop}?", [
                f"Update {sizes} locally, including side-by-side playback. No credits needed.",
                "Studio keeps earlier exports, source timing and the existing soundtrack.",
            ], action):
                return
            if not remove:
                dest = continuity.path(root, item.clip_id)
                dest.parent.mkdir(parents=True, exist_ok=True)
                continuity.path(Path(temp), item.clip_id).replace(dest)
            clock = await asyncio.to_thread(timing.scan, source)
            for candidate in updated.values():
                if (remake.available(root, candidate) and remake.output(root, candidate, comparison=True).is_file()):
                    continue
                await remake.assemble(p, root, source, clock, candidate,
                                      lambda label: job.label(f"{candidate.resolution.value} · {label}"))
            # Commit both resolutions together. On failure the project still points to both old cuts.
            records = [updated.get(r.uid, r) for r in p.remakes]
            self.save(p.model_copy(update={"remakes": records}))
            p.remakes = records
        self.toast(f"{sizes} updated · original exports kept")

    async def do_remake(self, final: bool = False) -> None:
        p = self.p
        self.need_idle(p)
        root = self.root(p)
        source = self.file(p, p.source_video_path)
        if p.mode != ProjectMode.YOUTUBE_REMAKE or not source:
            raise Problem("Read the YouTube footage in Settings first.")
        if p.use_original_audio and not self.file(p, p.original_audio_path):
            raise Problem("The original soundtrack is missing. Read the footage again.")
        if p.use_original_audio and p.audio_offset_ms:
            raise Problem("Set the audio offset to zero to match the source.")
        takes = remake.current(p, source)
        res = Resolution.FINAL_1080P if final else Resolution.DRAFT_480P
        pending = next((r for r in takes if not r.complete), None)
        if pending and pending.resolution != res:
            raise Problem(f"Finish the saved {pending.resolution.value} render first.")
        if pending and remake.repair_section(root, pending) is not None:
            raise Problem("Resolve the missing animation before resuming.")
        if final and not any(r.resolution == Resolution.DRAFT_480P and remake.available(root, r) for r in takes):
            raise Problem("Review a 480p draft in this style before paying for 1080p.")
        with self.job(p, "remake", "Reading frame times") as job:
            clock = await asyncio.to_thread(timing.scan, source)
            if pending and any(part.submitted and not part.job_id and not part.local for part in pending.parts):
                for part in pending.parts:
                    if part.submitted and not part.job_id:
                        part.local = True
                self.save(p)
                self.toast("A submission lost its receipt. Studio paused to avoid a second charge.", "warn")
                return
            if not pending or pending.error or any(not part.job_id and not part.local for part in pending.parts):
                self._need_connection()
                take = await remake.quote(self.client, p, source, clock, res, job.label, pending)
                if take.corrections:
                    await asyncio.to_thread(continuity.track, root, take)
                todo = [part for part in take.parts if not part.job_id and not part.local]
                price = sum(part.price for part in todo)
                saved = sum(bool(part.animation_id) for part in take.parts)
                filters = sum(part.trace_approved for part in take.parts)
                item = "draft to finalize" if len(todo) == 1 else "drafts to finalize"
                if not final:
                    item = "new video edit" if len(todo) == 1 else "new video edits"
                lines = [
                    f"Higgsfield Seedance 2.5 · {take.style} · {res.value}",
                    f"{clock.count:,} frames · {len(todo)} {item}. "
                    + ("Studio will copy the original audio." if take.audio else "The result will be silent."),
                    self._cost(price, True) if todo else "No new charges.",
                ]
                if saved:
                    action = "Scales" if final else "Reuses"
                    lines.append(f"{action} {saved} saved animated section{'s' if saved > 1 else ''} locally for free.")
                if take.corrections:
                    lines.append("Studio will apply the matching draft corrections locally.")
                elif not final and any(part.direction for part in todo):
                    lines.append("The draft includes your saved action notes for the relevant shots.")
                if final and todo and not pending:
                    draft = next(r for r in takes if r.resolution == Resolution.DRAFT_480P and r.complete)
                    check = self._check_props(root, draft)
                    if check and (spans := await check):
                        a, b = spans[0]
                        lines.append(f"Possible extra prop on draft frames {a + 1}–{b}. "
                                     "It may carry into 1080p. Cancel to review the shot first.")
                if filters:
                    lines.append(f"Filtered source on {filters} section{'s' if filters > 1 else ''}.")
                if remake.missing(take) is not None:
                    lines.append("Add the missing animation before starting the remaining edits.")
                if todo:
                    lines.append("If Higgsfield declines a section, Studio will pause and keep completed edits.")
                if not await self.ask(f"Render {p.title} at {res.value}?", lines, "Render"):
                    return
                if pending:
                    p.remakes[p.remakes.index(pending)] = take
                else:
                    p.remakes.append(take)
            else:
                take = pending
                if any(not part.local and not remake.raw(root, take, i).is_file() for i, part in enumerate(take.parts)):
                    self._need_connection()
            try:
                await remake.render(self.client, p, root, source, clock, take, self.save, job.label)
            finally:
                if self.client.is_connected:
                    await self._balance()
        if not take.complete:
            self.toast("Remake paused · a section needs animation", "warn")
        else:
            self.toast(f"{res.value} remake ready · {clock.count:,} frames verified")

    async def do_export(self) -> None:
        p = self.p
        self.need_idle(p)
        if not p.scenes:
            raise Problem("There are no scenes yet.")
        missing = [s.scene_number for s in p.scenes if not (self.file(p, s.final_1080p_path) or self.file(p, s.draft_480p_path))]
        if missing:
            raise Problem(f"Render these scenes first: {', '.join(map(str, missing))}")
        with self.job(p, "export", "Exporting"):
            out, _ = await media.stitch_and_export(p, self.root(p), use_original_audio=bool(p.use_original_audio), log_cb=self.log)
            p.final_output_path = self.rel(p, out)
            if p.source_credit:
                (out.parent / "CREDITS.txt").write_text(p.source_credit + "\n", encoding="utf-8")
            self.save(p)
        self.toast("Your film is ready")

    async def do_open(self, what: str, n: int = 0, id: str = "") -> None:
        p = self.p
        if what == "scene":
            s = self.scene(p, n)
            path = self.file(p, s.final_1080p_path) or self.file(p, s.draft_480p_path)
        elif what == "cast":
            a = self.cast(p, id)
            path = self.file(p, a.local_path) or self.file(p, a.source_ref_path)
        elif what == "output":
            path = self.file(p, p.final_output_path)
        elif what in ("source", "draft", "final", "compare", "remake_folder"):
            path = self.file(p, p.source_video_path)
            if path and what != "source":
                root = self.root(p)
                takes = [r for r in remake.current(p, path) if remake.available(root, r)]
                if what in ("draft", "final"):
                    resolution = Resolution.DRAFT_480P if what == "draft" else Resolution.FINAL_1080P
                    takes = [r for r in takes if r.resolution == resolution]
                if not takes:
                    raise Problem("Finish a video remake first.")
                film = remake.output(root, takes[0])
                if what == "compare":
                    comparison = remake.output(root, takes[0], comparison=True)
                    if not comparison.is_file():
                        self.need_idle(p)
                        with self.job(p, "remake", "Building comparison"):
                            await timing.compare(path, film, comparison, await asyncio.to_thread(timing.scan, path))
                    path = comparison
                else:
                    path = film.parent if what == "remake_folder" else film
        else:
            path = self.root(p)
        if path is None:
            raise Problem("There is nothing to open yet.")
        await media.open_in_os_viewer(path)

    async def do_ideas(self, topic: str, studio: str) -> None:
        got = await generate_video_ideas(topic=topic, studio_profile=studio, target_duration_s=30, count=4, log_cb=self.log)
        self.ideas = [
            {"title": str(x.get("title", "")), "idea": str(x.get("idea_prompt", "")), "style": str(x.get("style_preset", ""))}
            for x in got
        ]


id_ = id  # `id` is a parameter name in the commands above.


class _Job:
    def __init__(self, studio: Studio, key: str, label: str):
        self.studio, self.key = studio, key
        self.label(label)

    def label(self, text: str) -> None:
        self.studio.busy[self.key] = text
        self.studio.publish()

    def end(self) -> None:
        self.studio.busy.pop(self.key, None)

    def __enter__(self) -> "_Job":
        return self

    def __exit__(self, *_: Any) -> None:
        self.end()


async def main() -> None:
    # Libraries may print. Only events belong on the real stdout.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)

    def emit(event: dict) -> None:
        out.write(json.dumps(event, ensure_ascii=False) + "\n")
        out.flush()

    projects = Path(os.environ.get("BLOOD_STUDIO_PROJECTS", ROOT / "projects"))
    studio = Studio(projects, Path(os.environ.get("BLOOD_STUDIO_CACHE", ROOT / "cache")), emit)
    studio.publish()
    if studio.slug:
        studio.spawn(studio.do_select(studio.slug)).add_done_callback(lambda _: studio.publish())
    if "--offline" not in sys.argv:
        studio.spawn(studio.handle({"cmd": "connect", "interactive": False}))
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        if line.strip():
            studio.spawn(studio.handle(json.loads(line)))
    await studio.client.close()


if __name__ == "__main__":
    asyncio.run(main())
