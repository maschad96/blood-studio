"""Whole-video tests use local fixtures. No external calls, sign-in or credits."""

import asyncio
import hashlib
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))
os.environ.pop("GEMINI_API_KEY", None)
import media  # noqa: E402
import remake  # noqa: E402
import remake_timing as timing  # noqa: E402
import worker  # noqa: E402
from mcp_client import CreditSafetyError, HiggsfieldMCPClient, RemakeDeclined, RemakeFailed  # noqa: E402
from models import SceneSpec, load_project  # noqa: E402


def movie(path, *, rate="30000/1001", seconds=4, vfr=False, silent=False, tail=0):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=160x90:rate={rate}:duration={seconds}"]
    if not silent:
        cmd += ["-f", "lavfi", "-i", f"sine=duration={seconds + tail + 0.07}:sample_rate=44100"]
    if vfr:
        cmd += ["-vf", "select='not(eq(mod(n,7),3))'", "-fps_mode", "passthrough"]
    elif tail:
        cmd += ["-vf", f"tpad=stop_duration={tail}:color=black"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-bf", "0", str(path)], check=True)
    return path


def audio_hash(path):
    # Both packet timing and bytes matter. Checking decoded duration alone misses re-encoding.
    with av.open(str(path)) as src:
        return [(p.pts * p.time_base, hashlib.sha256(bytes(p)).digest())
                for p in src.demux(src.streams.audio[0]) if p.pts is not None]


@pytest.mark.parametrize("variable,tail", [(False, 1), (True, 0)])
def test_whole_timeline_audio_and_review(tmp_path, variable, tail):
    async def run():
        src = movie(tmp_path / "source.mp4", vfr=variable, tail=tail)
        audio = await media.extract_original_audio(src, tmp_path / "track.m4a")
        original = timing.scan(src)
        if variable:
            assert len(set(np.diff(original.ticks))) > 1
        if tail:
            assert original.visible_end == 120 and original.count == 150
        raw = await timing.prepare(src, original, 0, original.visible_end, tmp_path / "take.mp4")
        out, both = tmp_path / "film.mp4", tmp_path / "both.mp4"
        await timing.finish(original, [(0, original.visible_end, raw)], audio, out)
        await timing.compare(src, out, both, original)
        for file in (out, both):
            made = timing.scan(file)
            assert original.count == made.count
            assert original.rate == made.rate
            assert np.array_equal(original.ticks, made.ticks)
            assert audio_hash(src) == audio_hash(file)
            if tail:
                assert not made.views[120:].any()
        review = remake.Review(tmp_path)
        await review.show(src, out, 0, original.count, position=1)
        assert review.pair["frame"] == original.count
        assert review.pair["time"] == f"{original.time(original.count - 1):.3f} s"
        await review.show(src, out, 0, original.count, delta=-1)
        assert review.pair["frame"] == original.count - 1
        if not variable:
            await review.show(src, out, 0, original.count, position=0)
            await review.show(src, out, 0, original.count, seconds=1)
            assert review.pair["frame"] == 31
            await review.show(src, out, 0, original.count, seconds=-1)
            assert review.pair["frame"] == 1
        for key in ("left", "right"):
            thumb = review.pair[key]
            assert Path(thumb["path"]).stat().st_size == thumb["w"] * thumb["h"] * 4
    asyncio.run(run())


def synthetic(frames=1127, rate=Fraction(30000, 1001)):
    return timing.Timeline(Fraction(1, rate.numerator), np.arange(frames + 1) * rate.denominator,
                           np.full((frames, 2, 2), 90, dtype=np.uint8), 16, 16)


def test_packet_padding_does_not_move_late_cuts():
    clock, padded = synthetic(), synthetic(1136)
    padded.views[-1] = 0
    assert np.array_equal(timing.frame_map(clock, 0, 1127, padded), np.arange(1127) + 4)


def test_long_video_divides_at_actual_cuts_with_no_gaps():
    clock = synthetic(1127)
    clock.views[420:804] += 40
    assert timing.sections(clock) == [(0, 420), (420, 804), (804, 1127)]
    for frames in (88, 90, 420, 421, 422, 845, 1128, 2420, 2748, 30000):
        c = synthetic(frames, Fraction(30))
        if frames < 90:
            with pytest.raises(media.MediaError):
                timing.sections(c)
            continue
        ranges = timing.sections(c)
        assert [i for a, b in ranges for i in range(a, b)] == list(range(frames))
        assert all(4 <= timing.input_count(b - a) / 24 < 18 for a, b in ranges)


def test_silent_source_and_non_keyframe_split(tmp_path):
    async def run():
        src = movie(tmp_path / "silent.mp4", silent=True, seconds=8)
        clock = timing.scan(src)
        for start, end in [(0, clock.count), (101, 211)]:
            trimmed = await timing.prepare(src, clock, start, end, tmp_path / "input.mp4")
            assert not (await media.probe_media(trimmed)).has_audio
            cut = timing.scan(trimmed)
            assert cut.count == timing.input_count(end - start) and cut.rate == 24
            assert np.abs(cut.views[4:4 + end - start].astype(float) - clock.views[start:end]).mean() < 1
        out = tmp_path / "out.mp4"
        await timing.finish(clock, [(0, clock.count, src)], None, out)
        assert not (await media.probe_media(out)).has_audio
    asyncio.run(run())


class Fake:
    is_connected = True

    def __init__(self):
        self.uploads = []
        self.calls = []
        self.jobs = []
        self.quoted = []
        self.fail = ""

    async def get_balance(self):
        return {"credits": 200}

    async def upload_local_video(self, path):
        saved = self.tmp / f"upload-{len(self.uploads)}.mp4"
        shutil.copyfile(path, saved)
        self.uploads.append(saved)
        return "confirmed"

    async def estimate_remake(self, params):
        self.quoted.append(params)
        return 42 if self.fail == "reprice" and len(self.quoted) > 1 else 40.75

    async def submit_remake(self, params):
        assert params == self.quoted[-1]
        self.calls.append(params)
        if self.fail == "submission":
            raise TimeoutError("Lost response")
        if self.fail == "rejected":
            raise RemakeFailed("Price changed")
        return "job"

    async def download_remake(self, job, path, progress):
        self.jobs.append(job)
        if self.fail == "declined":
            raise RemakeDeclined("Declined")
        if self.fail == "download":
            raise TimeoutError("Disconnected")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.uploads[0], path)


def studio(tmp, client, questions, approve=True):
    def event(e):
        if e["t"] == "ask":
            questions.append(e)
            asyncio.get_running_loop().call_soon(s.do_answer, e["id"], approve)
    client.tmp = tmp
    s = worker.Studio(tmp / "projects", tmp / "cache", event, client)
    if not s.slug:
        s.do_create("Demo")
        p = s.p
        p.mode = worker.ProjectMode.YOUTUBE_REMAKE
        p.source_url_or_path = "https://www.youtube.com/watch?v=abcdefghijk"
        p.source_credit = "Source credit"
        p.source_video_path = "work/source.mp4"
        p.source_duration_s = 4.07
        p.source_fps = 29.97
        p.cast_scanned = True
        p.scenes = [SceneSpec(scene_number=1, prompt="Existing scene", start_s=0, end_s=4, draft_job_id="keep")]
        movie(s.root(p) / p.source_video_path)
        s.save(p)
    return s


async def settle(s):
    while s.tasks:
        await asyncio.gather(*list(s.tasks))


def test_no_charge_until_confirmed_and_no_scene_changes(tmp_path):
    async def run():
        client, asks = Fake(), []
        s = studio(tmp_path, client, asks, approve=False)
        with pytest.raises(worker.Problem, match="480p"):
            await s.do_remake(final=True)
        await s.do_remake()
        assert len(asks) == 1
        assert "40.75" in str(asks) and "1990s Retro Cel" in str(asks) and "480p" in str(asks)
        assert not s.busy and not client.calls and not s.p.remakes
        await settle(s)
        s = studio(tmp_path, client, asks)
        s.do_settings(s.slug, title="Rename")
        before = s.p.scenes[0].model_dump()
        await s.do_remake()
        await settle(s)
        s.do_undo()
        saved = load_project(s.slug, s.dir)
        assert saved.scenes[0].model_dump() == before and saved.title == "Demo"
        assert saved.credits_spent == 40.75
        take = saved.remakes[0]
        assert take.complete and take.parts[0].job_id == "job"
        assert take.params(take.parts[0]) == {
            "model": "seedance_2_5", "mode": "video_edit", "resolution": "480p", "draft": True,
            "generate_audio": False, "prompt": remake.edit_prompt("1990s Retro Cel"),
            "medias": [{"role": "video_references", "value": "confirmed"}],
        }
        folder = remake.output(s.root(saved), take).parent
        assert (folder / "CREDITS.txt").read_text().strip() == saved.source_credit
        assert (folder / "compare-480p.mp4").is_file()
        assert not (await media.probe_media(folder / "remake-480p.mp4")).has_audio
        view = s._project(s.p)["remake"]
        assert view["draft"] and view["frames"] == 120
        await s.do_scrub(position=0)
        assert s._project(s.p)["remake"]["frame"] == 1
        await s.do_scrub(delta=1)
        assert s._project(s.p)["remake"]["frame"] == 2
        await s.do_remake(final=True)
        await settle(s)
        assert len(client.uploads) == 2  # Cancelled quote + accepted draft. Final reuses the draft media.
        assert client.calls[-1]["resolution"] == "1080p" and len(asks) == 3
        assert client.calls[-1]["draft_job_id"] == "job" and "medias" not in client.calls[-1]
        assert client.calls[-1]["prompt"] == take.prompt
        assert client.calls[-1]["generate_audio"] is False
        assert len(s.p.remakes) == 2 and s.p.credits_spent == 81.5
        s.do_settings(s.slug, style="Modern TV Anime")
        assert not s._project(s.p)["remake"]["draft"]
        await settle(s)
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["submission", "download", "rejected", "declined", "reprice"])
def test_interrupted_render_recovers_without_duplicate_payment(tmp_path, failure):
    async def run():
        client, asks = Fake(), []
        client.fail = failure
        s = studio(tmp_path, client, asks)
        if failure == "declined":
            await s.do_remake()
        else:
            with pytest.raises((TimeoutError, RemakeFailed)):
                await s.do_remake()
            await settle(s)
            assert not s.busy
            previous = load_project(s.slug, s.dir).remakes[0]
            assert previous.parts[0].submitted == (failure in ("submission", "download"))
            assert bool(previous.parts[0].job_id) == (failure == "download")
            if failure == "reprice":
                assert not client.calls
            client.fail = ""
            s = studio(tmp_path, client, asks)
            await s.do_remake()
        await settle(s)
        local = failure in ("declined", "submission")
        if local:
            # There is no implicit source filter, even across a restart.
            assert not s.p.remakes[0].complete and not remake.output(s.root(s.p), s.p.remakes[0]).exists()
            s = studio(tmp_path, client, asks)
            view = s._remake_view(s.p)
            assert view["repair_trace"] and "1–120" in view["repair_frames"] and not view["draft"]
            with pytest.raises(worker.Problem, match="missing animation"):
                await s.do_remake()
            await s.do_repair(view["repair_key"], trace=True)
            await settle(s)
            assert "live action" in str(asks[-1])
            assert s._remake_view(s.p)["local"] == "Filtered source · frames 1–120"
        assert len(asks) == (1 if failure == "download" else 2)
        assert len(client.calls) == (2 if failure == "rejected" else 1)
        assert client.calls[0] == client.calls[-1]
        assert len(s.p.remakes) == 1 and s.p.remakes[0].complete
        assert s.p.remakes[0].parts[0].local == local
        assert s.p.credits_spent == (0 if local else 40.75)
    asyncio.run(run())


def test_declined_section_accepts_offline_animation_and_keeps_project_audio(tmp_path, monkeypatch):
    async def run():
        client, asks = Fake(), []
        client.fail = "declined"
        s = studio(tmp_path, client, asks)
        root = s.root(s.p)
        src = root / s.p.source_video_path
        s.p.use_original_audio = True
        s.p.original_audio_path = "work/track.m4a"
        await media.extract_original_audio(src, root / s.p.original_audio_path)
        s.save(s.p)
        await s.do_remake()
        await settle(s)
        client.is_connected = False
        s = studio(tmp_path, client, asks)
        key = s._remake_view(s.p)["repair_key"]
        path = ""
        async def choose(prompt):
            assert "1–120" in prompt and "4.004" in prompt
            return str(path)
        monkeypatch.setattr(s, "_choose_movie", choose)
        await s.do_repair(key)
        assert not s.p.remakes[0].complete
        path = src
        with pytest.raises(worker.Problem, match="original source"):
            await s.do_repair(key)
        path = movie(tmp_path / "short.mp4", seconds=1)
        with pytest.raises(media.MediaError, match="120 frames"):
            await s.do_repair(key)
        assert not load_project(s.slug, s.dir).remakes[0].complete
        path = movie(tmp_path / "different cadence.mp4", rate="24")
        await s.do_repair(key)
        await settle(s)
        take = s.p.remakes[0]
        part = take.parts[0]
        assert take.complete and part.local and part.animation_id and not part.trace_approved
        assert not (await media.probe_media(remake.animation(root, part))).has_audio
        assert s.p.credits_spent == 0 and len(client.calls) == len(asks) == 1
        film = remake.output(root, take)
        assert audio_hash(film) == audio_hash(src) == audio_hash(remake.output(root, take, comparison=True))
        assert np.array_equal(timing.scan(film).ticks, timing.scan(src).ticks)
        assert not remake.raw(root, take, 0).exists()
        await s.do_scrub(position=0.25)
        assert s._remake_view(s.p)["method"] == "Imported animation"
        with pytest.raises(worker.Problem, match="section changed"):
            await s.do_repair(key)
        await s.handle({"cmd": "motion", "what": "shot", "shot": 1})
        await settle(s)
        assert s._remake_view(s.p)["method"] == "Filtered source"
        assert remake.output(root, take) != film and film.is_file()
        await s.handle({"cmd": "motion", "what": "restore"})
        await settle(s)
        assert s._remake_view(s.p)["method"] == "Imported animation"
        assert remake.output(root, take) == film
        for res in (worker.Resolution.DRAFT_480P, worker.Resolution.FINAL_1080P):
            new = await remake.quote(client, s.p, src, timing.scan(src), res, lambda _: None)
            assert new.parts[0].animation_id == part.animation_id and new.parts[0].local
            assert not new.parts[0].draft_job_id and remake.missing(new) is None
        assert len(client.calls) == 1 and len(client.uploads) == 1
    asyncio.run(run())


def test_exact_price_and_real_response_shape(monkeypatch):
    async def run():
        c = HiggsfieldMCPClient()
        responses = [
            {"cost": {"credits": 41}}, {"cost": {"credits_exact": float("nan")}},
            {"cost": {"credits_exact": 40.75}}, {"results": [{"id": "the-job", "status": "pending"}]},
        ]
        calls = []
        async def call(name, args):
            calls.append((name, args))
            return {"structured": responses.pop(0)}
        monkeypatch.setattr(c, "_call_tool", call)
        params = {"model": "seedance_2_5", "resolution": "480p", "mode": "video_edit",
                  "medias": [{"role": "video_references", "value": "confirmed"}],
                  "draft": True, "generate_audio": False, "prompt": "Ink the supplied footage."}
        for _ in range(2):
            with pytest.raises(CreditSafetyError):
                await c.estimate_remake(params)
        assert await c.estimate_remake(params) == 40.75
        for bad in ({"resolution": "1080p"}, {"draft": False}, {"generate_audio": True}, {"medias": []}):
            with pytest.raises(CreditSafetyError):
                await c.submit_remake({**params, **bad})
        assert await c.submit_remake(params) == "the-job"
        assert calls[-1] == ("generate_video", {"params": params})
    asyncio.run(run())


def test_1080p_request_requires_prompt_and_uses_last_exact_quote(monkeypatch):
    async def run():
        client = HiggsfieldMCPClient()
        calls = []
        async def call(name, args):
            calls.append((name, args))
            if name == "estimate_video_cost":
                return {"structured": {"cost": {"credits_exact": 328}, "quote_ref": f"quote:{len(calls)}"}}
            return {"structured": {"results": [{"id": "final-job"}]}}
        monkeypatch.setattr(client, "_call_tool", call)
        params = {"model": "seedance_2_5", "resolution": "1080p", "draft_job_id": "draft",
                  "generate_audio": False, "prompt": "Keep the city blue."}
        for bad in ({"prompt": ""}, {"prompt": None}, {"prompt": "   "}, {"draft_job_id": " "},
                    {"generate_audio": True}, {"draft": True}, {"medias": [{"value": "other"}]}):
            for request in (client.estimate_remake, client.submit_remake):
                with pytest.raises(CreditSafetyError):
                    await request({**params, **bad})
        assert not calls
        assert await client.estimate_remake(params) == 328
        await client.estimate_remake({**params, "draft_job_id": "different"})
        assert await client.estimate_remake(params) == 328
        assert await client.submit_remake(params) == "final-job"
        assert calls[0] == calls[2] == ("estimate_video_cost", {"params": params})
        assert calls[-1] == ("generate_video", {"params": {"ref": "quote:3"}})
    asyncio.run(run())


def test_retry_1080p_uses_original_draft_prompt_and_receipt(tmp_path):
    async def run():
        client, asks = Fake(), []
        s = studio(tmp_path, client, asks)
        await s.do_remake()
        await settle(s)
        draft = s.p.remakes[0]
        draft.prompt = "Keep the blue lighting and original skyline."
        src = s.root(s.p) / s.p.source_video_path
        pending = await remake.quote(client, s.p, src, timing.scan(src), worker.Resolution.FINAL_1080P,
                                     lambda _: None)
        assert pending.prompt == draft.prompt
        pending.error = 'seedance_2_5 backend request failed (422) [{"type":"string_too_short","loc":["prompt"]}]'
        pending.prompt = "Newer default prompt"
        newer = draft.model_copy(deep=True)
        newer.parts[0].job_id = "different-receipt"
        newer.prompt = "Different draft."
        s.p.remakes.extend([newer, pending])
        s.save(s.p)
        s = studio(tmp_path, client, asks, approve=False)
        assert "saved draft prompt" in s._remake_view(s.p)["error"]
        await s.do_remake(final=True)
        await settle(s)
        assert len(client.calls) == 1 and len(client.uploads) == 1
        assert s.p.credits_spent == 40.75 and s.p.remakes[-1].error
        expected = {"model": "seedance_2_5", "resolution": "1080p", "generate_audio": False,
                    "draft_job_id": "job", "prompt": draft.prompt}
        assert client.quoted[-1] == expected
        s = studio(tmp_path, client, asks)
        await s.do_remake(final=True)
        await settle(s)
        assert len(client.calls) == 2 and client.calls[-1] == client.quoted[-1] == expected
        assert len(client.uploads) == 1 and s.p.credits_spent == 81.5
        final = load_project(s.slug, s.dir).remakes[-1]
        assert final.uid == pending.uid and final.complete and not final.error and final.prompt == draft.prompt
    asyncio.run(run())


def test_cut_offsets_and_fade_recovery():
    c = synthetic(165)
    c.views[51:108] = 210
    g = synthetic(timing.input_count(165))
    g.views[56:111] = 210  # One frame late coming in, one early going out.
    mapped = timing.frame_map(c, 0, c.count, g)
    assert np.all(np.diff(mapped) >= 0)
    assert np.array_equal(c.views, g.views[mapped])
    assert timing.shot_boundaries(c, [(0, c.count)]) == [0, 51, 108, 165]
    c.views[-10:] = np.linspace(81, 0, 10).astype(np.uint8)[:, None, None]
    gain = timing.fade_envelope(c.views, g.views[mapped])
    assert gain[-1] == 0 < gain[-5] < 1 and gain[-11] == 1
    same = timing.fade_envelope(c.views, c.views)
    assert np.allclose(same[:-1], 1)


def test_trace_and_restore_offline_keeps_paid_file(tmp_path):
    async def run():
        client, questions = Fake(), []
        s = studio(tmp_path, client, questions)
        await s.do_remake()
        await settle(s)
        original = s.p.remakes[0]
        paid = remake.output(s.root(s.p), original)
        before = paid.read_bytes()
        await s.do_scrub(position=0.5)
        frame = s.review.frame
        client.is_connected = False
        await s.do_motion("shot", shot=1)
        await settle(s)
        assert s.review.frame == frame
        chosen = load_project(s.slug, s.dir).remakes[0]
        alt = remake.output(s.root(s.p), chosen)
        assert chosen.traced == [0] and alt != paid and alt.is_file()
        assert timing.scan(alt).count == original.frames
        assert remake.output(s.root(s.p), chosen, comparison=True).is_file()
        await s.do_motion("restore")
        await settle(s)
        assert not load_project(s.slug, s.dir).remakes[0].traced
        assert paid.read_bytes() == before and alt.is_file()
        assert len(client.calls) == len(questions) == 1
    asyncio.run(run())


def test_mcp_wait_uses_the_correct_job_and_only_verified_price(monkeypatch, tmp_path):
    async def run():
        c = HiggsfieldMCPClient()
        replies = [
            [{"job_id": "other", "status": "completed", "result_url": "wrong"},
             {"job_id": "wanted", "status": "completed", "result_url": "right"}],
            [{"job_id": "wanted", "status": "nsfw", "error": "Declined"}],
        ]
        downloads = []
        async def call(name, args):
            assert name == "jobs_wait" and args["jobs"] == [{"index": 0, "job_id": "wanted"}]
            return {"structured": {"jobs": replies.pop(0)}}
        async def download(url, dest, expected_kind):
            downloads.append((url, dest, expected_kind))
        monkeypatch.setattr(c, "_call_tool", call)
        monkeypatch.setattr(c, "download_media", download)
        out = tmp_path / "movie.mp4"
        await c.download_remake("wanted", out, lambda _: None)
        with pytest.raises(RemakeDeclined):
            await c.download_remake("wanted", out, lambda _: None)
        assert downloads == [("right", out, "video")]
    asyncio.run(run())


def test_two_part_resume_prices_every_clip_before_payment_and_keeps_first_result(tmp_path):
    class TwoPartClient(Fake):
        async def upload_local_video(self, path):
            await super().upload_local_video(path)
            return str(len(self.uploads))

        async def submit_remake(self, params):
            assert len(self.uploads) == 2
            assert not self.calls or self.jobs == ["1"]
            assert {q["medias"][0]["value"] for q in self.quoted} == {"1", "2"}
            self.calls.append(params)
            return params["medias"][0]["value"]

        async def download_remake(self, job, path, progress):
            self.jobs.append(job)
            if job == "2" and self.jobs.count("2") == 1:
                raise TimeoutError("Connection lost")
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.uploads[int(job) - 1], path)

    async def run():
        client, asks = TwoPartClient(), []
        s = studio(tmp_path, client, asks)
        movie(s.root(s.p) / s.p.source_video_path, rate="24", seconds=20)
        s.p.source_duration_s = 20.07
        s.save(s.p)
        with pytest.raises(TimeoutError):
            await s.do_remake()
        await settle(s)
        assert s.p.credits_spent == 40.75 and "81.5" in str(asks)
        saved = load_project(s.slug, s.dir).remakes[0]
        assert [part.job_id for part in saved.parts] == ["1", "2"]
        assert not saved.complete and not s.busy
        s = studio(tmp_path, client, asks)
        await s.do_remake()
        await settle(s)
        assert client.jobs == ["1", "2", "2"] and len(client.calls) == 2
        assert len(asks) == 1 and s.p.credits_spent == 81.5
        output = remake.output(s.root(s.p), s.p.remakes[0])
        assert timing.scan(output).count == 480 and s.p.remakes[0].complete
    asyncio.run(run())


def test_decline_pauses_remaining_spend_and_resume_keeps_earlier_jobs(tmp_path, monkeypatch):
    class ThreePartClient(Fake):
        async def upload_local_video(self, path):
            await super().upload_local_video(path)
            return str(len(self.uploads))

        async def submit_remake(self, params):
            self.calls.append(params)
            return params["medias"][0]["value"]

        async def download_remake(self, job, path, progress):
            self.jobs.append(job)
            if job == "2":
                raise RemakeDeclined("Declined")
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.uploads[int(job) - 1], path)

    async def run():
        client, asks = ThreePartClient(), []
        s = studio(tmp_path, client, asks)
        root = s.root(s.p)
        movie(root / s.p.source_video_path, rate="24", seconds=37)
        s.p.source_duration_s, s.p.source_fps = 37, 24
        s.save(s.p)
        await s.do_remake()
        await settle(s)
        take = s.p.remakes[0]
        assert len(take.parts) == 3 and not take.complete
        assert client.jobs == ["1", "2"] and s.p.credits_spent == 40.75
        assert not remake.raw(root, take, 1).exists() and not take.parts[2].submitted
        before = remake.raw(root, take, 0).read_bytes()
        part = take.parts[1]
        clip = movie(tmp_path / "animation.mp4", rate="24", seconds=(part.stop - part.start) / 24)
        async def choose(_):
            return str(clip)
        s = studio(tmp_path, client, asks)
        monkeypatch.setattr(s, "_choose_movie", choose)
        await s.do_repair(s._remake_view(s.p)["repair_key"])
        assert not s.p.remakes[0].complete and len(client.calls) == 2
        await s.do_remake()
        await settle(s)
        assert len(client.calls) == 3 and client.jobs == ["1", "2", "3"]
        assert len(asks) == 2 and "40.75" in str(asks[-1])
        assert s.p.credits_spent == 81.5 and s.p.remakes[0].complete
        assert before == remake.raw(root, take, 0).read_bytes()
        await s.do_scrub(position=part.start / (take.frames - 1))
        assert s._remake_view(s.p)["method"] == "Imported animation"
        await s.do_scrub(position=part.stop / (take.frames - 1))
        assert s._remake_view(s.p)["method"] == "Higgsfield Seedance 2.5"
        assert not s._remake_view(s.p).get("local")
        assert not s._remake_view(s.p).get("repair_key")
    asyncio.run(run())


def test_old_filtered_cut_can_be_repaired_without_overwriting_it(tmp_path, monkeypatch):
    async def run():
        client, asks = Fake(), []
        client.fail = "declined"
        s = studio(tmp_path, client, asks)
        await s.do_remake()
        key = s._remake_view(s.p)["repair_key"]
        await s.do_repair(key, trace=True)
        await settle(s)
        take = s.p.remakes[0]
        root = s.root(s.p)
        original, pair = remake.output(root, take), remake.output(root, take, comparison=True)
        old = original.read_bytes(), pair.read_bytes()
        take.parts[0].trace_approved = False  # Older projects did not record a filter choice.
        s.save(s.p)
        client.is_connected = False
        s = studio(tmp_path, client, asks)
        assert not s._remake_view(s.p)["repair_trace"]
        clip = movie(tmp_path / "clip.mp4", silent=True)
        async def choose(_):
            return str(clip)
        monkeypatch.setattr(s, "_choose_movie", choose)
        await s.do_repair(key)
        await settle(s)
        revised = s.p.remakes[0]
        assert remake.output(root, revised).parent != original.parent
        assert remake.output(root, revised, comparison=True).is_file()
        assert (original.read_bytes(), pair.read_bytes()) == old
        assert len(client.calls) == 1 and not s._remake_view(s.p).get("repair_key")
        remake.animation(root, revised.parts[0]).unlink()
        assert "missing" in s._remake_view(s.p)["repair_note"]
        assert remake.available(root, revised)
    asyncio.run(run())


def transparent_movie(path, frames=6, *, width=320, height=180, alpha=255, opaque=False):
    """Each frame moves the correction; it must never be retimed according to the MOV frame rate."""
    with av.open(str(path), "w") as out:
        v = out.add_stream("qtrle", rate=12)
        codec = v.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "argb"
        for i in range(frames):
            a = np.zeros((height, width, 4), np.uint8)
            x = 20 + i * 8
            a[32:98, x:x + 48] = [253, 6, 242, alpha]
            if opaque:
                a[:, :, 3] = 255
            f = av.VideoFrame.from_ndarray(a, format="rgba")
            for packet in v.encode(f):
                out.mux(packet)
        for packet in v.encode():
            out.mux(packet)
    return path


def test_continuity_rebuilds_both_linked_takes_offline_and_removes_without_loss(tmp_path, monkeypatch):
    async def run():
        client, asks = Fake(), []
        s = studio(tmp_path, client, asks)
        root = s.root(s.p)
        src = root / s.p.source_video_path
        s.p.use_original_audio = True
        s.p.original_audio_path = "work/track.m4a"
        await media.extract_original_audio(src, root / s.p.original_audio_path)
        s.save(s.p)
        await s.do_remake()
        await settle(s)
        await s.do_remake(final=True)
        await settle(s)
        client.is_connected = False
        p = s.p
        old = {remake.output(root, r, comparison=c): remake.output(root, r, comparison=c).read_bytes()
               for r in p.remakes for c in (True, False)}
        layer = transparent_movie(tmp_path / "fix.mov")

        async def choose(prompt):
            assert "frame 21" in prompt
            return str(layer)
        monkeypatch.setattr(s, "_choose_movie", choose)
        await s.do_scrub(position=20 / 119)
        key = s._remake_view(p)["shot_key"]
        with pytest.raises(worker.Problem, match="playhead"):
            await s.do_correct(key, 22)
        with pytest.raises(worker.Problem, match="shot changed"):
            await s.do_correct("stale", 21)
        await s.do_correct(key, 21)
        await settle(s)
        assert "480p and 1080p" in str(asks[-1]) and "21–26" in asks[-1]["title"]
        assert len(client.calls) == 2 and p.credits_spent == 81.5
        first, second = load_project(s.slug, s.dir).remakes
        assert first.corrections == second.corrections and first.corrections[0].start == 20
        assert first.corrections[0].stop == 26
        layer.unlink()  # Project contains its own copy.
        for take in (first, second):
            film = remake.output(root, take)
            assert film not in old and "corrected-" in str(film)
            assert audio_hash(src) == audio_hash(film) == audio_hash(remake.output(root, take, comparison=True))
            with av.open(str(film)) as f:
                clip = [frame.to_ndarray(format="rgb24") for frame in f.decode(video=0)]
            assert len(clip) == 120
            for i in range(6):
                r, g, b = clip[20 + i][30, 17 + i * 4]
                assert r > 200 and g < 30 and b > 200
            assert clip[19][30, 17, 2] < 120 and clip[26][30, 37, 2] < 120
        s = studio(tmp_path, client, asks)
        s._remake_view(s.p)
        await settle(s)
        info = s._remake_view(s.p)
        assert info["on_correction"] and info["correction"] == "Frames 21–26"
        assert info["frame"] == 22 and "correction" in info["method"]
        await s.do_motion("shot", 1)
        s.publish()
        await settle(s)
        info = s._remake_view(s.p)
        assert info["method"] == "Filtered source"
        await s.do_motion("restore")
        s.publish()
        await settle(s)
        await s.do_correct(key, s.review.frame + 1, remove=True)
        await settle(s)
        assert not any(r.corrections for r in s.p.remakes)
        assert all(path.read_bytes() == saved for path, saved in old.items())
        assert len(client.calls) == 2 and s.p.credits_spent == 81.5

    asyncio.run(run())


def test_continuity_notes_apply_to_new_drafts_and_exact_receipts_only(tmp_path, monkeypatch):
    async def run():
        client, asks = Fake(), []
        s = studio(tmp_path, client, asks)
        await s.do_remake()
        await settle(s)
        p, root = s.p, s.root(s.p)
        await s.do_scrub(position=0)
        key = s._remake_view(p)["shot_key"]
        s.do_direction(key, "One match lights the single candle.")
        assert p.continuity[0].source_key == p.remakes[0].source_key
        note = p.continuity[0]
        assert remake._direction(p, note.source_key, note.stop, note.stop + 40) == ""
        assert remake._direction(p, "different source", note.start, note.stop) == ""
        assert "0.17–5.17s" in remake._direction(p, note.source_key, 0, 120)
        first_prompt = client.calls[0]["prompt"]
        assert "Never duplicate" in first_prompt
        layer = transparent_movie(tmp_path / "fix.mov")

        async def choose(_):
            return str(layer)
        monkeypatch.setattr(s, "_choose_movie", choose)
        await s.do_correct(key, 1)
        await settle(s)
        draft = p.remakes[0]
        await s.do_remake(final=True)
        await settle(s)
        final = p.remakes[-1]
        assert client.calls[-1]["prompt"] == first_prompt
        assert draft.corrections and final.corrections == draft.corrections
        assert "matching draft corrections" in str(asks[-1])
        other = final.model_copy(deep=True)
        other.parts[0].draft_job_id = "unrelated"
        assert not remake.linked(other, draft, draft.corrections[0])
        await s.do_remake()
        s.publish()
        await settle(s)
        fresh = p.remakes[-1]
        assert not fresh.corrections and note.text in client.calls[-1]["prompt"]
        approved = client.calls[-1]["prompt"]
        assert "0.17–5.17s" in approved
        s.do_direction(s._remake_view(p)["shot_key"], "A different direction.")
        await s.do_remake(final=True)
        await settle(s)
        assert client.calls[-1]["prompt"] == approved and not p.remakes[-1].corrections
        assert remake.output(root, draft).is_file()
    asyncio.run(run())


def test_invalid_or_missing_corrections(tmp_path):
    import continuity
    from models import FrameCorrection, Remake, RemakePart

    def add(movie):
        return continuity.import_clip(tmp_path, movie, 8, 14, 160, 90)
    with pytest.raises(media.MediaError, match="transparency"):
        add(movie(tmp_path / "opaque.mp4"))
    with pytest.raises(media.MediaError, match="transparent"):
        add(transparent_movie(tmp_path / "solid.mov", opaque=True))
    with pytest.raises(media.MediaError, match="no visible"):
        add(transparent_movie(tmp_path / "empty.mov", alpha=0))
    with pytest.raises(media.MediaError, match="aspect"):
        add(transparent_movie(tmp_path / "wrong.mov", height=320))
    with pytest.raises(media.MediaError, match="end of this shot"):
        add(transparent_movie(tmp_path / "long.mov", frames=7))
    fix = add(transparent_movie(tmp_path / "valid.mov"))
    cut = Remake(source_key="k", style="s", prompt="p", resolution="480p", frames=20, audio=False,
                 parts=[RemakePart(start=0, stop=18, price=0)], corrections=[fix])
    with pytest.raises(media.MediaError, match="overlap"):
        remake.corrected(cut, fix, False)
    with pytest.raises(ValueError):
        FrameCorrection(start=5, stop=8, clip_id="../outside")
    path = continuity.path(tmp_path, fix.clip_id)
    path.write_bytes(b"wrong")
    with pytest.raises(media.MediaError, match="changed correction"):
        continuity.track(tmp_path, cut)


def test_composite_respects_fractional_alpha_and_repeated_frames():
    import continuity

    base = np.full((90, 160, 3), 40, np.uint8)
    frame = av.VideoFrame.from_ndarray(base, format="rgb24").reformat(format="yuv420p")
    original = frame.to_ndarray().copy()
    drawing = np.zeros((90, 160, 4), dtype=np.uint8)
    drawing[11:33, 15:35] = [240, 240, 240, 128]
    result = continuity.composite(frame, av.VideoFrame.from_ndarray(drawing, format="rgba"))
    assert np.array_equal(original, frame.to_ndarray())
    assert np.array_equal(result.to_ndarray()[:10], original[:10])
    assert np.array_equal(result.to_ndarray()[34:90], original[34:90])
    assert abs(int(result.to_ndarray(format="rgb24")[12, 17, 0]) - 140) < 4


def moving_marks(path, mode, count=120):
    """A bright stroke splits into two on the right during frames 8 through 19."""
    with av.open(str(path), "w") as out:
        v = out.add_stream("libx264", rate=30)
        codec = v.codec_context
        codec.width, codec.height, codec.pix_fmt = 640, 180, "yuv420p"
        codec.options = {"crf": "12", "bf": "0"}
        for i in range(count):
            im = np.full((180, 640, 3), 16, np.uint8)
            for x in (0, 320):
                im[80:83, x + 60:x + 80] = 230
                if (8 <= i < 20 and (x or mode == "in_source") and
                        (mode != "flash" or i < 11)):
                    pos = 84 + x + (0 if mode == "still" else 3 * (i - 8))
                    im[80:83, pos:pos + 20] = 230
            for packet in v.encode(av.VideoFrame.from_ndarray(im, format="rgb24")):
                out.mux(packet)
        for packet in v.encode():
            out.mux(packet)
    return path


def test_preflight_warns_before_upgrading_a_possible_duplicate_and_checks_each_cut(tmp_path):
    async def run():
        client, asks = Fake(), []
        s = studio(tmp_path, client, asks)
        await s.do_remake()
        await settle(s)
        root = s.root(s.p)
        draft = s.p.remakes[0]
        pair = remake.output(root, draft, comparison=True)
        for mode in ("still", "flash", "in_source", "extra"):
            moving_marks(pair, mode)
            task = s._check_props(root, draft)
            flags = await task
            assert s._check_props(root, draft) is task
            assert flags == ([(8, 20)] if mode == "extra" else [])
        await settle(s)
        info = s._remake_view(s.p)
        assert "9–20" in info["prop_warning"] and info["prop_frame"] == 15
        s = studio(tmp_path, client, asks, approve=False)
        await s.do_remake(final=True)
        await settle(s)
        assert "draft frames 9–20" in str(asks[-1])
        assert len(client.calls) == 1 and s.p.credits_spent == 40.75
        moving_marks(pair, "still")
        await s._check_props(root, draft)
        assert "prop_warning" not in s._remake_view(s.p)
        await settle(s)

    asyncio.run(run())


def test_closing_window_reaps_active_prop_decoder(tmp_path, monkeypatch):
    async def run():
        s = worker.Studio(tmp_path / "projects", tmp_path / "cache", lambda _: None, Fake())
        started, readers = asyncio.Event(), []
        real = subprocess.Popen

        def decoder(cmd, **kwargs):
            assert cmd[2].endswith("prop_review.py")
            proc = real([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
            readers.append(proc)
            started.set()
            return proc

        monkeypatch.setattr(worker.subprocess, "Popen", decoder)
        cache = tmp_path / "result.json"
        task = s.spawn(s._read_props(tmp_path / "compare.mp4", 120, cache))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert readers[0].poll() is not None and not cache.exists()

    asyncio.run(run())


def test_correction_cancel_and_second_export_failure_preserve_project(tmp_path, monkeypatch):
    async def run():
        client, asks = Fake(), []
        s = studio(tmp_path, client, asks)
        await s.do_remake()
        await s.do_remake(final=True)
        await settle(s)
        root = s.root(s.p)
        manifest = root / "project.json"
        previous = manifest.read_bytes()
        client.is_connected = False
        layer = transparent_movie(tmp_path / "fix.mov")

        async def choose(_):
            return str(layer)

        async def cancel(*_):
            return False

        await s.do_scrub(position=20 / 119)
        key = s._remake_view(s.p)["shot_key"]
        monkeypatch.setattr(s, "_choose_movie", choose)
        with monkeypatch.context() as m:
            m.setattr(s, "ask", cancel)
            await s.do_correct(key, 21)
        assert manifest.read_bytes() == previous and not (root / "work/remakes/corrections").exists()
        real = remake.assemble
        calls = []

        async def fail_second(p, root, source, clock, take, progress):
            calls.append(take.uid)
            if len(calls) == 2:
                raise media.MediaError("Cannot write")
            await real(p, root, source, clock, take, progress)

        monkeypatch.setattr(remake, "assemble", fail_second)
        with pytest.raises(media.MediaError, match="Cannot write"):
            await s.do_correct(key, 21)
        await settle(s)
        assert len(calls) == 2 and not s.busy
        assert manifest.read_bytes() == previous
        assert not any(r.corrections for r in s.p.remakes)
        assert len(client.calls) == 2 and s.p.credits_spent == 81.5

    asyncio.run(run())
