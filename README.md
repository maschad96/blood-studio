<p align="center">
  <img src="docs/media/wordmark.png" width="370" alt="Blood Studio">
</p>

<p align="center">
  <strong>Make a film from a sentence. Or remake one, shot for shot.</strong><br>
  A native macOS movie studio built with <a href="https://blood-lang.org/">Blood</a> and <a href="https://higgsfield.ai/">Higgsfield</a>.
</p>

<p align="center">
  <a href="https://github.com/maschad96/blood-studio/releases/download/launch/Blood-Studio-X.mp4"><img src="docs/media/blood-studio.gif" width="864" alt="Blood Studio turns the Charlie Sheen Parliament meme into ’90s anime, from the YouTube link and cast cards to a moving side-by-side comparison. Click to download the full film."></a>
</p>

<p align="center">
  <a href="https://github.com/maschad96/blood-studio/releases/download/launch/Blood-Studio-X.mp4"><strong>↓ Full film with sound</strong> · 1080p MP4</a>
  &nbsp; · &nbsp; <a href="#quick-start">Quick start</a>
  &nbsp; · &nbsp; <a href="#remake-a-clip">Walkthrough</a>
  &nbsp; · &nbsp; <a href="docs/guide.md">Studio guide</a>
</p>

**1,296 frames. One playhead.** We took the Parliament ad, redrew it in **1990s Retro Cel** and kept the original soundtrack. Frame 717 catches the turn of his head in both versions. When the model drew a second cigarette instead of a lighter, we fixed 48 frames without rerendering the film.

## Quick start

On an **Apple silicon Mac** with [Homebrew](https://brew.sh/), install the tools and launch Studio. Already have [Blood 0.0.23](https://github.com/anomalyco/blood/releases/tag/v0.0.23)? Skip the installer line.

```sh
brew install uv ffmpeg deno
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/v0.0.23/tools/install/install.sh | sh -s -- --version 0.0.23
git clone https://github.com/maschad96/blood-studio.git
cd blood-studio
./studio
```

The first launch creates a Python 3.13 environment, prepares the video engine and compiles the native window. Run `./studio` again to reopen it. You can explore the editor and write a storyboard without an account.

Want Studio to find characters automatically? Install [Ollama](https://ollama.com/) and run `ollama pull qwen3.5:9b` before importing your first clip.

For rendering, click **Connect** at the bottom left and sign in to Higgsfield in your browser. Generation uses your own credits. Studio shows the price before you render.

## Remake a clip

### 1. Pick the look

Click **New** or press **⌘N**. Give the project a title, choose **Anime Studio** and **1990s Retro Cel**, then click **Create project**. You can leave the story blank for a remake.

<p align="center">
  <img src="docs/media/new-project.png" width="610" alt="New project dialog with Parliament as the title, Anime Studio and 1990s Retro Cel selected, and the Create project button.">
</p>

### 2. Bring in the footage

Open **Settings**, paste a YouTube URL and click **Use link**. Check the title, uploader and duration, then choose **Use it**. Only use footage you have permission to adapt and share. Leave **Keep the exact original audio** on to carry the imported track into the export.

<p align="center">
  <img src="docs/media/import.png" width="740" alt="Remake a video section of Settings with the YouTube URL field and Use link button.">
</p>

### 3. Meet the cast

With the local model installed, Studio samples frames on your Mac. If you installed it after importing, reopen the project to scan. Open **Cast** to rename characters or adjust their descriptions for the storyboard. You can skip this step for a whole-video remake.

<p align="center">
  <img src="docs/media/cast.png" width="550" alt="Cast tab with two character cards for the man in a suit and the woman under the red umbrella.">
</p>

### 4. Price the draft

In **Remake**, choose **Quote 480p draft**. This uploads silent video sections to Higgsfield for pricing. Check the total and click **Render** to start paid work.

<p align="center">
  <img src="docs/media/draft.png" width="760" alt="Remake panel showing the draft quote and Play original buttons, plus the prompt to connect before requesting a price.">
</p>

### 5. Check the cut

Click **Play side by side**. Scrub both views together or use **−1 frame** and **+1 frame** to inspect a gesture. Studio aligns the result to the source frame times. The model can still change faces, motion and lettering.

<p align="center">
  <img src="docs/media/review.png" width="910" alt="Frame 717 at 23.891 seconds. The original is on the left and its 1080p anime remake is on the right, above a shared timeline and frame-step controls.">
</p>

Use [**Continuity**](docs/guide.md#keeping-props-consistent-in-remake) to give a shot an action note or apply a local correction. When the draft looks right, click **Quote 1080p**, approve the final render, then **Show files** for the film, comparison and `CREDITS.txt`.

## Start from an idea

Write a premise in **New project** and choose **Scenes → Write a storyboard**. Edit the cast, prompts and shot lengths. Render a draft of each scene, approve your favorites and click **Export film**. You can also start a storyboard from a local video.

[Explore the scene editor](docs/guide.md#editing-individual-scenes) · [Set up local models and sign-in](docs/guide.md#setup) · [Build and run the tests](docs/guide.md#development)

## Under the hood

| Component | What it does |
| --- | --- |
| [Native editor](app/) | Blood draws the window, handles text editing and steers the review player. |
| [Render engine](engine/) | Python talks to Higgsfield over MCP. PyAV and FFmpeg handle timing, audio and assembly. |
| [Timing](engine/remake_timing.py) | The original frame timestamps drive the cut, even when the generator runs at a different rate. |
| [Continuity](engine/continuity.py) | Shot notes and transparent correction layers travel from the draft to the final. |

---

**Blood type .MP4** &nbsp; 🩸 &nbsp; [MIT-licensed source](LICENSE) · [Blood](https://blood-lang.org/) · [Original Parliament upload by Wat Hat](https://www.youtube.com/watch?v=ypKD0MieAI4)

The demo adapts the original ad into anime. Demo media, branding and third-party marks are outside the source license.
