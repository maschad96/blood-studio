# Blood Studio guide

[Quick start](../README.md#quick-start) · [Remake a clip](../README.md#remake-a-clip) · [Timing and repairs](#matching-a-youtube-video) · [Development](#development)

**Remake** follows the moving footage of an imported YouTube video. **Scenes** turns an idea, local video or YouTube import into a storyboard you can direct one shot at a time. You can try both on one YouTube project. Studio keeps their outputs separate.

## Setup

The [launcher](../studio) sets up a Python 3.13 environment with [uv](https://docs.astral.sh/uv/), installs the [engine dependencies](../engine/requirements.txt) and builds the native app with [Blood 0.0.23](https://github.com/anomalyco/blood/releases/tag/v0.0.23). Run it from the checkout on an Apple silicon Mac. Install FFmpeg for media processing and Deno for YouTube support.

- **Explore locally.** Run `./studio --offline` to skip the initial Higgsfield connection. Try **New → Suggest ideas** or write a premise and choose **Scenes → Write a storyboard**. The flag only skips the startup connection. Intentional online actions such as importing a URL, using configured Gemini features or clicking **Connect** can still use the network.
- **Connect.** Click **Connect** in the lower-left corner to sign in with your own Higgsfield account. Return to the app after browser approval. The next launch can reuse your local session. If approval times out, retry **Connect**. Close a second sign-in window or other app using loopback port `53729` first.
- **Find characters locally.** Install [Ollama](https://ollama.com/), start it once and run `ollama pull qwen3.5:9b`. Studio starts its own local server for the scan. Reopen a project to retry a missed scan.
- **Optional writing help.** With `GEMINI_API_KEY` configured, Studio can send writing requests to Gemini. Without it, the local idea bank and storyboard splitter work out of the box.

### Projects and privacy

By default, the window saves projects under `projects/` and previews under `cache/`. Deleted projects move to `projects/_trash/`. Keep the whole project directory when moving a film between checkouts.

| Variable | Default | Purpose |
| --- | --- | --- |
| `BLOOD_STUDIO_PROJECTS` | `./projects` | Project folders, inputs, prompts and exports |
| `BLOOD_STUDIO_CACHE` | `./cache` | Previews and model catalog |
| `BLOOD_STUDIO_AUTH` | `~/.config/blood-studio` | Private sign-in directory |

The engine reads the process environment, then `.env` in the checkout and `.env` in the sign-in directory. Earlier values win. You can supply an existing `HIGGSFIELD_MCP_TOKEN` instead of signing in through the browser. Leave it unset for browser sign-in.

Keep the sign-in directory private. The MCP SDK saves tokens in a local SQLite database under `session/` without application-level encryption. Quit Studio and remove that local session folder to forget a browser login on this Mac. The [public OAuth client metadata](client-metadata.json) contains the app identity and callback address. It contains no account credentials.

Projects may include source material, local paths, job identifiers and private prompts. Check your staged diff before submitting patches. Leave projects, caches, credentials, signed URLs and provider responses out of issues and pull requests.

### Shortcuts

| Key | Action |
| --- | --- |
| ⌘N | Create a project |
| ⌘S | Save edits immediately. Moving on also saves changes. |
| ⌘Z | Undo |
| ⌘⌫ | Delete the selected cast member or scene |

## Remaking a video

In **Settings**, paste a YouTube link and click **Use link**, then **Use it**. Choose a recorded
YouTube video from 3 seconds to 1 hour long that you have permission to use. Studio shows the video
details before downloading. It keeps the original YouTube audio by default and writes the source
credit to `CREDITS.txt` next to the exported film.

![Audio switch enabled and the Open Remake button under Settings.](media/audio.png)

With the local model available, Studio samples the video and adds the main characters to **Cast**. Each card
shows a source frame and an editable visual description. The storyboard uses the times each character
appears to tag scenes. Check the tags for brief appearances and wide shots, which the model can miss.
You can rename or delete characters, edit their descriptions, or add cast manually. **Generate** uses
the selected source frame as a reference and still asks before spending credits.

Cast detection runs locally with Ollama and the `qwen3.5:9b` vision model. It samples roughly one frame per second, up to 480 frames across the whole video.
Older YouTube projects are scanned when opened. Results are saved, so reopening or rewriting does
not repeat a successful scan. If the model is unavailable, the footage stays usable. Reopen the
project to retry. Local files still use manual casting.

### Matching a YouTube video

An imported YouTube project opens on **Remake**. To revisit it, use **Open Remake** in Settings
or select the Remake tab. Set the style and **Keep the exact original audio** in Settings.

1. **Quote 480p draft** prepares silent clips, sends them to Higgsfield and gets the combined
   price for Seedance 2.5 video edits. Canceling the quote leaves the previous render alone.
   Only **Render** starts paid work. Studio checks the price of each part before submitting it.
2. Studio reads the presentation time of every decoded source frame. It divides long clips near
   cuts, puts every picture into the model's 24 fps input with extra frames at both ends, then
   removes the padding and aligns the result to the original timeline. It checks nearby cuts,
   corrects missing fades and restores solid black at the end. The model can still change a
   gesture, face, background or lettering. Some returned frames may be repeated or skipped.
3. **Play side by side** shows the original on the left and the remake on the right. Both use
   the same playhead. Scrub, step one frame or jump between shots to check the action.
4. Studio pauses if Higgsfield declines a section or a submission loses its receipt. The missing
   frame range appears above the controls. **Add animation…** accepts a movie of that section
   with the same frame count or duration. Studio matches its timing and discards the clip's audio.
   **Resume** requests a new quote if more edits are needed. Completed sections stay on disk.
5. **Use source filter…** and **Trace this shot** lightly shade the original footage. It can still
   look like live action. **Trace all** uses this filter throughout the film. The preview labels
   these frames **Filtered source**. **Restore render** undoes review traces. **Add animation…**
   can also replace filtered sections in older projects. These changes save separate cuts locally.
6. **Quote 1080p** uses the completed draft jobs and their saved prompt. Studio scales imported
   animation locally and identifies it in the quote. If an earlier request failed with an empty
   prompt, **Get new quote** recovers the prompt from the matching draft. You can review the
   new total before selecting **Render**.

The original audio option copies the project's imported track once and checks the packet data and
timestamps. Its natural ending is preserved, even if it outlasts the picture. Turning it off produces
a silent remake. **Show files** opens the finished MP4s and source credit under
`projects/<slug>/output/remakes/<take>/`. Keep the project’s `work/remakes/` to reassemble or trace shots without rerendering.

### Keeping props consistent in Remake

Studio asks Seedance to preserve each object's count, holder and function as hands move and
objects touch. It also checks the side-by-side movie locally for a specific sign of duplication.
If two similar narrow, bright shapes move apart where the original shows one, **Review** jumps
to the suspect frames. The draft warning also appears before you approve a 1080p render.
This check can miss objects or mistake highlights for props. It never changes the film automatically.

Open **Continuity** under the shot controls to fix an issue. In the demo, the model drew a second cigarette where the lighter should be. The correction covers frames 602–649.

![The Continuity panel with a shot note for the lighter and a correction spanning frames 602 through 649.](media/continuity.png)

- For a **new draft**, write a short action note for this shot and choose **Save note**. For example,
  “The mechanic holds one wrench and turns the bolt with it.” Studio sends the note only with
  the relevant video section, timed to that section's upload. Existing jobs retain their original
  prompts. Finalizing a draft repeats the exact prompt used for each job.
- For an **existing render**, put the playhead on the first affected frame. Choose **Add correction…**
  and select a full-frame movie with transparency, such as ProRes 4444 with alpha. Use the same
  aspect ratio as the film. The first drawing lands on the selected frame, followed by one drawing
  per source frame, regardless of movie frame rate. Keep it inside one shot. Studio ignores its sound.
- Review the range and resolutions before applying. Studio saves a lossless layer under
  `work/remakes/corrections/` and rebuilds the matching draft, final and comparisons locally. A final
  based on that draft also inherits the correction. A new performance gets the action note only.
  Tracing hides the layer on that shot. Restore the render to show it again. To undo a correction,
  visit one of its frames and choose **Remove correction…**. Previous exports stay on disk.

### Editing individual scenes

For a local video, open **Settings → Choose a file…** and select your footage. For an original project, enter a premise in **New project**. Choose **Scenes → Write a storyboard** to get your first shot list, or use **Add a scene** to start manually.

![Scenes view with four timed shots, an editable action prompt and controls to render or approve a draft.](media/scenes.png)

Use **Scenes** to change prompts, cast assignments or timing. This workflow uses a still from each
source shot as a reference when supported. The scene video model, shape and frame rate apply here.
Try **Render draft**, watch the preview, then **Approve draft** to unlock **Render final**.
**Export film** assembles the storyboard. Remake uses the footage directly and keeps its own outputs
separate, so you can try either approach without replacing the other.

## Development

Launch once to install dependencies. Then run the following commands from the repository root.

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood check app
blood lint app
blood test app
blood build app.main -o ./build/blood-studio
.venv/bin/python -m pytest -q tests
```

The tests use local media fixtures, simulated provider responses and a loopback OAuth callback. They require no paid renders. For an isolated capture with an empty project list, use a temporary directory.

```sh
demo=$(mktemp -d)
BLOOD_STUDIO_PROJECTS="$demo/projects" BLOOD_STUDIO_CACHE="$demo/cache" \
  BLOOD_STUDIO_AUTH="$demo/auth" ./studio --offline --steps new --shot 10 \
  --headless-render "$demo/window.png"
open "$demo/window.png"
```

See [the window entry point](../app/main.blood) for more actions. The Blood window and [Python worker](../engine/worker.py) exchange newline-delimited JSON over local pipes. The worker owns projects, model requests and the export timeline.
