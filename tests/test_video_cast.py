import asyncio
import base64
import io
import json
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))
import video_cast  # noqa: E402


def test_sample_video_and_merge_across_sheets(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=6",
        "-pix_fmt", "yuv420p", str(source),
    ], check=True)
    monkeypatch.setattr(video_cast, "SHEET_SIZE", 3)
    requests = []

    def reply(request):
        body = json.loads(request.content)
        requests.append(body)
        with Image.open(io.BytesIO(base64.b64decode(body["images"][0]))) as sheet:
            assert sheet.width >= 272 and sheet.height > 153
        first = len(requests) == 1
        character = {"tag": "Red Coat" if first else "@redCoat", "description": "Red coat.",
                     "visible_frames": [0, 1, 3, 3, 99], "best_frame": 3}
        invalid = {"tag": "Ghost", "description": "Not seen", "visible_frames": [-1, 20], "best_frame": 20}
        groups = [{"frame": 2, "tags": ["@RedCoat", "Guest"]}] if first else []
        result = {"group_shots": groups, "characters": [character, invalid]}
        return httpx.Response(200, json={"response": json.dumps(result)})

    @asynccontextmanager
    async def model():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply), base_url="http://localhost") as client:
            yield client

    monkeypatch.setattr(video_cast, "_local_model", model)
    cast = asyncio.run(video_cast.detect_cast(source, 6, lambda _: None))
    assert len(requests) == 2 and "@RedCoat" in requests[1]["prompt"]
    assert [a.tag for a in cast] == ["@RedCoat"]
    assert cast[0].source_appearances_s == [0.5, 1.5, 2.5, 3.5, 5.5]
    assert cast[0].source_ref_timestamp_s == 2.5
