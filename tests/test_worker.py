import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))
os.environ.pop("GEMINI_API_KEY", None)
import worker  # noqa: E402
from mcp_client import build_fallback_catalog  # noqa: E402
from models import CastVariant, load_project  # noqa: E402

os.environ.pop("GEMINI_API_KEY", None)


class FakeClient:
    is_connected = True
    catalog = build_fallback_catalog()

    async def get_balance(self):
        return {"credits": 100}

    async def estimate_cast_cost(self, **k):
        return {"credits": 3, "source": "live"}

    async def estimate_scene_cost(self, *a, **k):
        return {"credits": 7, "source": "live"}

    async def generate_cast_asset(self, asset, output_dir, **k):
        from PIL import Image

        output_dir.mkdir(parents=True)
        vs = []
        for i in range(1, asset.variant_count + 1):
            f = output_dir / f"v{i}.png"
            Image.new("RGB", (64, 36), (i * 40, 0, 0)).save(f)
            vs.append(CastVariant(index=i, local_path=str(f)))
        return SimpleNamespace(variants=vs, local_path=None, credits_estimated=3)

    async def generate_scene(self, scene, output_dir, **k):
        output_dir.mkdir(parents=True, exist_ok=True)
        f = output_dir / f"scene_{scene.scene_number:02d}.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=24:duration={scene.duration_s}",
             "-f", "lavfi", "-i", f"sine=duration={scene.duration_s}", "-pix_fmt", "yuv420p", "-shortest", str(f)], check=True)  # fmt: skip
        return SimpleNamespace(local_path=str(f), job_id="j", credits_estimated=7)


class Rig:
    def __init__(self, tmp):
        self.events = []
        self.yes = True
        self.s = worker.Studio(tmp / "projects", tmp / "cache", self.on, FakeClient())

    def on(self, e):
        self.events.append(e)
        if e["t"] == "ask":
            asyncio.get_running_loop().call_soon(self.s.do_answer, e["id"], self.yes)

    async def __call__(self, cmd, **k):
        self.events.clear()
        await self.s.handle({"cmd": cmd, **k})
        return [e["text"] for e in self.events if e["t"] == "toast"]

    def disk(self):
        return load_project(self.s.slug, self.s.dir)


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


async def start(rig, length="20"):
    await rig("create", title="Harbor Lights", idea="A night ferry pilot follows a green lamp", length=length)
    await rig("storyboard")


def test_delete_cast_reaches_scenes_sticks_and_undoes(rig):
    async def go():
        await start(rig)
        p = rig.s.p
        a = p.cast[1]
        names = [x.tag for x in p.cast]
        prompts = [s.prompt for s in p.scenes]
        assert any(a.tag in s.cast_tags for s in p.scenes)
        await rig("delete_cast", id=a.asset_id)
        d = rig.disk()
        assert a.tag not in [x.tag for x in d.cast]
        assert all(a.tag not in s.cast_tags and a.tag not in s.prompt for s in d.scenes)
        await rig("undo")
        d = rig.disk()
        assert [x.tag for x in d.cast] == names and [s.prompt for s in d.scenes] == prompts
        # A rebuilt storyboard must not bring a deleted member back.
        await rig("delete_cast", id=a.asset_id)
        await rig("storyboard")
        d = rig.disk()
        assert a.tag not in [x.tag for x in d.cast]
        assert all(a.tag not in s.prompt for s in d.scenes)
        await rig("undo")
        await rig("undo")
        assert a.tag in [x.tag for x in rig.disk().cast]

    asyncio.run(go())


def test_everything_can_be_deleted(rig):
    async def go():
        await start(rig)
        for a in list(rig.s.p.cast):
            await rig("delete_cast", id=a.asset_id)
        while rig.s.p.scenes:
            await rig("delete_scene", n=1)
        d = rig.disk()
        assert d.cast == [] and d.scenes == []
        await rig("delete_project", slug=rig.s.slug)
        assert rig.s.projects == {} and rig.events[-1]["project"] is None
        await rig("undo")
        assert rig.s.p.title == "Harbor Lights"

    asyncio.run(go())


def test_add_rename_and_reject(rig):
    async def go():
        await start(rig, "60")
        await rig("add_cast", tag="Mara", kind="Character", prompt="a ferry pilot")
        a = rig.s.p.cast[-1]
        assert (await rig("add_cast", tag="@mara", kind="Prop", prompt="x"))[0].endswith("already exists in this project.")
        assert await rig("add_cast", tag="  ", kind="Prop", prompt="x")
        s = rig.s.p.scenes[0]
        await rig("save_scene", n=1, prompt="@Mara steers past @Marathon", seconds="6", cast=["@Mara"])
        await rig("save_cast", id=a.asset_id, tag="Ines", kind="Character", prompt="a ferry pilot", count=2)
        d = rig.disk()
        assert d.scenes[0].prompt == "@Ines steers past @Marathon" and d.scenes[0].cast_tags == ["@Ines"]
        assert s.duration_s == 6 and d.scenes[1].start_s == 6
        await rig("undo")
        assert rig.disk().scenes[0].cast_tags == ["@Mara"]

    asyncio.run(go())


def test_scene_order_and_timing(rig):
    async def go():
        await start(rig, "60")
        await rig("add_scene", after=1)
        n = len(rig.s.p.scenes)
        assert "Describe" in (await rig("render", n=2, final=False))[0]
        await rig("save_scene", n=2, prompt="middle", seconds="5", cast=[])
        await rig("move_scene", n=2, by=-1)
        d = rig.disk()
        assert d.scenes[0].prompt == "middle" and [s.scene_number for s in d.scenes] == list(range(1, n + 1))
        for a, b in zip(d.scenes, d.scenes[1:]):
            assert a.end_s == b.start_s
        assert await rig("save_scene", n=1, prompt="x", seconds="nan", cast=[])
        assert await rig("save_scene", n=1, prompt="x", seconds="900", cast=[])
        assert rig.disk().scenes[0].prompt == "middle"

    asyncio.run(go())


def test_generate_pick_and_delete_images(rig):
    async def go():
        await start(rig)
        a = rig.s.p.cast[0]
        rig.yes = False
        await rig("generate_cast", ids=[a.asset_id])
        assert not a.variants and not rig.s.busy
        rig.yes = True
        await rig("generate_cast", ids=[a.asset_id])
        first = a.local_path
        assert len(a.variants) == a.variant_count and rig.s.p.credits_spent == 3
        await rig("pick", id=a.asset_id, index=2)
        await rig("approve_cast", id=a.asset_id)
        await rig("delete_variant", id=a.asset_id, index=2)
        assert rig.disk().cast[0].selected_variant_index == 1
        await rig("undo")
        assert rig.disk().cast[0].selected_variant_index == 2
        await rig("generate_cast", ids=[a.asset_id])
        assert a.local_path != first and rig.s.file(rig.s.p, first)  # nothing overwritten
        while rig.s.tasks:
            await asyncio.gather(*rig.s.tasks)
        rig.s.publish()
        t = rig.events[-1]["project"]["cast"][0]["thumb"]
        assert Path(t["path"]).stat().st_size == t["w"] * t["h"] * 4

    asyncio.run(go())


def test_undo_reaches_back_past_a_settings_change(rig):
    async def go():
        await start(rig, "60")
        a = rig.s.p.cast[0]
        await rig("delete_cast", id=a.asset_id)
        await rig("settings", slug=rig.s.slug, fps="12")
        await rig("undo")
        await rig("undo")
        d = rig.disk()
        assert d.cast[0].tag == a.tag and a.tag in d.scenes[0].cast_tags and a.tag in d.scenes[0].prompt

    asyncio.run(go())


def test_busy_items_cannot_be_deleted(rig):
    async def go():
        await start(rig)
        p = rig.s.p
        a = p.cast[0]
        rig.s.busy[f"{p.slug}:cast:{a.asset_id}"] = "Generating"
        rig.s.busy[f"{p.slug}:scene:1"] = "Rendering"
        for c in (("delete_cast", {"id": a.asset_id}), ("delete_scene", {"n": 1}), ("delete_project", {"slug": p.slug}), ("settings", {"slug": p.slug, "fps": "12"})):
            assert await rig(c[0], **c[1])
        assert a in p.cast and p.fps != 12

    asyncio.run(go())


def test_render_approve_export(rig):
    async def go():
        await start(rig, "6")
        n = len(rig.s.p.scenes)
        assert await rig("export")
        for i in range(1, n + 1):
            assert "Approve" in (await rig("render", n=i, final=True))[0]
            await rig("render", n=i, final=False)
        assert rig.s.p.scenes[0].draft_480p_path and rig.s.p.credits_spent == 7 * n
        await rig("settings", slug=rig.s.slug, aspect="1:1")
        assert rig.events[-1]["project"]["scenes"][0]["stale"]
        await rig("undo")
        assert not rig.events[-1]["project"]["scenes"][0]["stale"]
        assert await rig("export") == ["Your film is ready"]
        assert Path(rig.events[-1]["project"]["output"]).is_file()

    asyncio.run(go())


def test_settings_save_reload_undo_and_footage(rig, tmp_path):
    async def go():
        await start(rig)
        slug = rig.s.slug
        await rig("settings", slug=slug, title="New", style="Documentary Natural", fps="12", length="40", video_model="kling3_0")
        d = rig.disk()
        assert (d.title, d.style_preset, d.fps, d.target_duration_s, d.video_model) == ("New", "Documentary Natural", 12, 40, "kling3_0")
        assert d.storyboard_outdated and "1990s Retro Cel" not in d.scenes[0].prompt
        await rig("undo")
        d = rig.disk()
        assert d.title == "Harbor Lights" and d.fps == 24 and "1990s Retro Cel" in d.scenes[0].prompt
        assert await rig("settings", slug=slug, source="https://example.com/v")
        assert await rig("settings", slug=slug, source="/nope.mp4")
        clip = tmp_path / "mine.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=5", "-pix_fmt", "yuv420p", str(clip)], check=True)
        await rig("settings", slug=slug, source=str(clip))
        await rig("ingest")
        assert rig.disk().source_duration_s == pytest.approx(5, abs=0.1)
        await rig("settings", slug=slug, source="")
        d = rig.disk()
        assert d.source_video_path is None and not (rig.s.root(d) / "work/source.mp4").exists()

    asyncio.run(go())


def test_links_must_be_one_youtube_video():
    good = "https://www.youtube.com/watch?v=UFlTpBX_c28"
    for raw in ("youtu.be/UFlTpBX_c28?t=3", "https://m.youtube.com/watch?list=x&v=UFlTpBX_c28", "https://www.youtube.com/shorts/UFlTpBX_c28"):
        assert worker.youtube_url(raw) == good
    for raw in ("", "https://example.com/watch?v=UFlTpBX_c28", "https://youtube.com.evil.io/watch?v=UFlTpBX_c28", "https://www.youtube.com/playlist?list=UFlTpBX_c28", "file:///etc/passwd", "--exec=x"):
        with pytest.raises(worker.Problem):
            worker.youtube_url(raw)


def pcm(path):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True).stdout  # fmt: skip
    import array

    return array.array("h", out)


@pytest.mark.parametrize(
    "metadata", [{}, {"license": None}, {"license": "Standard YouTube License"}, {"license": "Creative Commons"}]
)
def test_youtube_import_and_reread_accept_any_licence(rig, monkeypatch, metadata):
    url = "https://www.youtube.com/watch?v=UFlTpBX_c28"
    checked, fetched = [], []

    async def fake_info(source):
        checked.append(source)
        return {"title": "Lake", "uploader": "Ana", "duration": 9, **metadata}

    async def fake_ingest(source, root, **kwargs):
        fetched.append(source)
        return root / "work/source.mp4", root / "work/original_audio.m4a", SimpleNamespace(duration_s=9, fps=24)

    monkeypatch.setattr(worker, "read_video_info", fake_info)
    monkeypatch.setattr(worker.media, "ingest_source", fake_ingest)

    async def go():
        await rig("create", title="Remake", length="30")
        assert await rig("fetch_link", url="youtu.be/UFlTpBX_c28") == ["Footage ready: 9 seconds"]
        assert checked == fetched == [url]
        credit = rig.disk().source_credit
        assert "Ana" in credit and url in credit and "None" not in credit
        if metadata.get("license"):
            assert metadata["license"] in credit
        assert await rig("ingest") == ["Footage ready: 9 seconds"]
        assert checked == fetched == [url, url]

    asyncio.run(go())


@pytest.mark.parametrize("info, reason", [
    ({"duration": 2}, "3 seconds"),
    ({"duration": 3601}, "an hour"),
    ({"duration": 9, "is_live": True}, "live stream"),
])
def test_youtube_rejects_live_and_out_of_range_videos(rig, monkeypatch, info, reason):
    async def fake_info(url):
        return info

    monkeypatch.setattr(worker, "read_video_info", fake_info)

    async def go():
        await rig("create", title="Remake", length="30")
        rig.yes = False
        assert reason in (await rig("fetch_link", url="youtu.be/UFlTpBX_c28"))[0]
        assert not any(e["t"] == "ask" for e in rig.events)
        assert not rig.disk().source_url_or_path

    asyncio.run(go())


def test_remake_finds_cast_and_keeps_exact_audio(rig, tmp_path, monkeypatch):
    clip = tmp_path / "lake.mp4"
    # A rising tone, so any shift or replacement shows.
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=9", "-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*(200*t+40*t*t))':d=9:s=48000", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(clip)], check=True)  # fmt: skip

    async def fake_info(url):
        return {"title": "Lake", "uploader": "Ana", "duration": 9}

    real = worker.media.ingest_source
    fetched = []
    scans = []

    async def detect(source, duration, progress):
        scans.append(source)
        return [worker.CastAsset(
            tag="@Driver", asset_type="Character", prompt="A driver in a red coat",
            source_ref_timestamp_s=1.5, source_appearances_s=[1.5, 2.5],
        )]

    async def fake_ingest(source, *a, **k):
        fetched.append(source)
        return await real(str(clip), *a, **k)

    monkeypatch.setattr(worker, "read_video_info", fake_info)
    monkeypatch.setattr(worker.media, "ingest_source", fake_ingest)
    monkeypatch.setattr(worker.video_cast, "detect_cast", detect)
    url = "https://youtu.be/UFlTpBX_c28"

    async def go():
        await rig("create", title="Remake", length="30")
        assert await rig("settings", slug=rig.s.slug, source="https://www.youtube.com/watch?v=UFlTpBX_c28")
        assert not fetched and not rig.s.p.source_url_or_path
        rig.yes = False
        await rig("fetch_link", url=url)
        assert any(e["t"] == "ask" for e in rig.events)
        assert not fetched and not scans and not rig.s.p.source_url_or_path
        rig.yes = True
        await rig("fetch_link", url=url)
        assert len(fetched) == 1 and rig.s.p.use_original_audio and "Ana" in rig.s.p.source_credit
        d = rig.disk()
        assert d.cast_scanned and [a.tag for a in d.cast] == ["@Driver"] and d.credits_spent == 0
        ref = rig.s.file(d, d.cast[0].source_ref_path)
        assert ref and d.cast[0].source_ref_timestamp_s == 1.5
        assert rig.events[-1]["project"]["cast"][0]["reference"] and not d.cast[0].variants
        await rig("storyboard")
        p = rig.s.p
        assert p.total_scene_duration_s() == pytest.approx(9, abs=0.05)
        assert len(scans) == 1 and scans[0].is_file()
        assert p.scenes[0].cast_tags == ["@Driver"] and all(s.prompt == worker.FOLLOW for s in p.scenes)
        refs = []
        draw = FakeClient.generate_cast_asset

        async def look(self, **k):
            refs.append(k["source_ref_path"])
            return await draw(self, **k)

        monkeypatch.setattr(FakeClient, "generate_cast_asset", look)
        await rig("generate_cast", ids=[p.cast[0].asset_id])
        assert refs == [ref] and not rig.events[-1]["project"]["cast"][0]["reference"]
        assert all(s["original"] for s in rig.events[-1]["project"]["scenes"])
        for s in list(p.scenes):
            await rig("render", n=s.scene_number, final=False)
            assert rig.s.file(p, s.source_frame_path)
        assert not any(s["original"] or s["stale"] for s in rig.events[-1]["project"]["scenes"])
        # A final builds on its approved draft, so the draft must still count as current.
        seen = []
        make = FakeClient.generate_scene

        async def watch(self, scene, project, **k):
            seen.append(scene.is_draft_stale(project))
            return await make(self, scene=scene, project=project, **k)

        monkeypatch.setattr(FakeClient, "generate_scene", watch)
        await rig("approve_scene", n=1)
        await rig("render", n=1, final=True)
        assert seen == [False] and not rig.events[-1]["project"]["scenes"][0]["stale"]
        if len(p.scenes) > 1:
            await rig("move_scene", n=1, by=1)
            assert rig.events[-1]["project"]["scenes"][0]["stale"]
            await rig("undo")
            assert not rig.events[-1]["project"]["scenes"][0]["stale"]
        assert await rig("export") == ["Your film is ready"]
        out = rig.s.file(p, p.final_output_path)
        assert "Ana" in (out.parent / "CREDITS.txt").read_text()
        a, b = pcm(clip), pcm(out)
        n = min(len(a), len(b))
        assert n > 8000 * 8.8
        dot = sum(x * y for x, y in zip(a, b)) / (sum(x * x for x in a[:n]) * sum(y * y for y in b[:n])) ** 0.5
        assert dot > 0.99

    asyncio.run(go())


def test_original_shot_reaches_the_video_model(tmp_path, monkeypatch):
    """The real client, up to the point where it would call Higgsfield."""
    from mcp_client import HiggsfieldMCPClient
    from models import Project, Resolution, SceneSpec

    class Stop(Exception):
        pass

    frame = tmp_path / "shot.png"
    frame.write_bytes(b"x")
    c = HiggsfieldMCPClient(oauth_state_path=tmp_path / "o.json", env_path=tmp_path / ".env")
    monkeypatch.setattr(HiggsfieldMCPClient, "is_connected", property(lambda s: True))
    c._session = object()
    sent = {}

    async def upload(path, **k):
        sent["path"] = path
        return "11111111-1111-1111-1111-111111111111"

    async def spec(model, kind):
        return build_fallback_catalog().get_model(model, media_type=kind)

    def build(spec, prompt, **k):
        sent.update(prompt=prompt, **k)
        raise Stop

    for name, fn in dict(upload_local_image=upload, _resolve_model_spec=spec, _build_video_model_params=build, has_tool=lambda n: True, select_tool=lambda n: SimpleNamespace(name="generate_video"), _is_unified_nested_tool=lambda t: True, _validate_spec_for_generic_call=lambda *a, **k: None).items():  # fmt: skip
        monkeypatch.setattr(c, name, fn)
    p = Project(slug="a", title="A", target_duration_s=5, style_preset="1990s Retro Cel", video_model="seedance_2_0")
    s = SceneSpec(scene_number=1, start_s=0, end_s=5, prompt="x", source_frame_path=str(frame))
    if build_fallback_catalog().get_model(p.video_model, media_type="video") is None:
        p.video_model = next(m.model_id for m in build_fallback_catalog().generic_video_models() if m.supports_image_references)
    with pytest.raises(Stop):
        asyncio.run(c.generate_scene(s, p, Resolution.DRAFT_480P, tmp_path, project_dir=tmp_path))
    assert sent["path"] == frame and len(sent["ref_media_ids"]) == 1 and "original shot" in sent["prompt"]


def test_seedance_scene_final_quote_and_request_have_the_same_prompt(tmp_path, monkeypatch):
    from mcp_client import HiggsfieldMCPClient
    from models import Project, Resolution, SceneSpec

    class Stop(Exception):
        pass

    c = HiggsfieldMCPClient(oauth_state_path=tmp_path / "o.json", env_path=tmp_path / ".env")
    c._session = object()
    c._connected = True
    calls = []
    async def call(name, payload):
        calls.append((name, payload["params"]))
        if name == "estimate_video_cost":
            return {"structured": {"cost": {"credits_exact": 42.5}}}
        raise Stop
    async def spec(model, kind):
        return build_fallback_catalog().get_model(model, media_type=kind)
    monkeypatch.setattr(c, "_call_tool", call)
    monkeypatch.setattr(c, "_resolve_model_spec", spec)
    monkeypatch.setattr(c, "has_tool", lambda n: True)
    monkeypatch.setattr(c, "select_tool", lambda n: SimpleNamespace(name="generate_video"))
    monkeypatch.setattr(c, "_is_unified_nested_tool", lambda t: True)
    p = Project(slug="a", style_preset="1990s Retro Cel", video_model="seedance_2_5", use_original_audio=True)
    s = SceneSpec(scene_number=1, start_s=0, end_s=5, prompt="Follow the car.", draft_job_id="draft-job",
                  approved_for_final=True)
    quote = asyncio.run(c.estimate_scene_cost(s, p, Resolution.FINAL_1080P))
    assert quote["credits"] == 42.5 and quote["is_draft_finalization"]
    with pytest.raises(Stop):
        asyncio.run(c.generate_scene(s, p, Resolution.FINAL_1080P, tmp_path))
    assert calls[0][0] == "estimate_video_cost" and calls[1][0] == "generate_video"
    assert calls[0][1] == calls[1][1]
    assert "Follow the car." in calls[0][1]["prompt"] and calls[0][1]["draft_job_id"] == "draft-job"
    assert calls[0][1]["generate_audio"] is False


def test_remake_scans_existing_project_once_and_preserves_edits(rig, monkeypatch):
    scans = []

    async def detect(source, duration, progress):
        scans.append(source)
        return [
            worker.CastAsset(tag=tag, asset_type="Character", prompt="From video",
                             source_ref_timestamp_s=times[0], source_appearances_s=times)
            for tag, times in [("@Driver", [1, 10, 21]), ("@Guest", [10, 16]), ("@Extra", [11])]
        ]

    async def references(project, root):
        for a in project.cast:
            a.source_ref_path = f"cast/source_refs/{a.asset_id}.png"

    monkeypatch.setattr(worker.video_cast, "detect_cast", detect)
    monkeypatch.setattr(worker.media, "extract_cast_reference_frames", references)
    monkeypatch.setattr(rig.s, "thumb", lambda *args: {})
    monkeypatch.setenv("GEMINI_API_KEY", "")

    async def go():
        await rig("create", title="Existing", length="30")
        await rig("add_cast", tag="driver", kind="Character", prompt="Hand-edited description")
        await rig("add_cast", tag="Car", kind="Prop", prompt="Custom prop")
        p = rig.s.p
        p.mode = worker.ProjectMode.YOUTUBE_REMAKE
        p.source_url_or_path = "https://www.youtube.com/watch?v=UFlTpBX_c28"
        p.source_video_path = "work/source.mp4"
        p.source_duration_s = 30
        (rig.s.root(p) / p.source_video_path).write_bytes(b"local footage")
        p.removed_tags = ["@Extra"]
        p.scenes = [
            worker.SceneSpec(scene_number=i+1, start_s=i*10, end_s=(i+1)*10, prompt="My scene")
            for i in range(3)
        ]
        p.scenes[0].cast_tags = ["@Car"]
        p.scenes[2].draft_job_id = "paid"
        await rig("select", slug=p.slug)
        assert [a.tag for a in p.cast] == ["@driver", "@Car", "@Guest"]
        assert p.cast[0].prompt == "Hand-edited description"
        assert [s.cast_tags for s in p.scenes] == [["@Car", "@driver"], ["@driver", "@Guest"], []]
        assert all(s.prompt == "My scene" for s in p.scenes)
        assert rig.disk().cast_scanned
        await rig("save_cast", id=p.cast[-1].asset_id, tag="Rider", kind="Character", prompt="My rider", count=1)
        await rig("delete_cast", id=p.cast[0].asset_id)
        await rig("select", slug=p.slug)
        assert (await rig("storyboard"))[-1].startswith("Storyboard ready")
        assert len(scans) == 1 and [a.tag for a in p.cast] == ["@Car", "@Rider"]
        assert any("@Rider" in s.cast_tags for s in p.scenes)
        assert all("@driver" not in s.cast_tags and "@Guest" not in s.cast_tags for s in p.scenes)
        await rig("settings", slug=p.slug, source="")
        assert not p.cast_scanned and not any(a.source_appearances_s or a.source_ref_path for a in p.cast)
        await rig("select", slug=p.slug)
        assert len(scans) == 1

    asyncio.run(go())


def test_empty_cast_is_valid_and_scan_failure_can_retry(rig, monkeypatch):
    attempts = []

    async def detect(source, duration, progress):
        attempts.append(source)
        if len(attempts) == 1:
            raise RuntimeError("Offline model unavailable")
        return []

    monkeypatch.setattr(worker.video_cast, "detect_cast", detect)

    async def go():
        await rig("create", title="Empty", length="10")
        p = rig.s.p
        p.source_video_path = "work/source.mp4"
        p.source_duration_s = 10
        (rig.s.root(p) / p.source_video_path).write_bytes(b"video")
        p.mode = worker.ProjectMode.LOCAL_VIDEO
        await rig("select", slug=p.slug)
        assert not attempts
        p.mode = worker.ProjectMode.YOUTUBE_REMAKE
        assert "Offline model unavailable" in (await rig("select", slug=p.slug))[0]
        assert not p.cast_scanned and p.source_video_path and not rig.s.busy
        await rig("select", slug=p.slug)
        await rig("select", slug=p.slug)
        assert len(attempts) == 2 and rig.disk().cast_scanned and not p.cast

    asyncio.run(go())
