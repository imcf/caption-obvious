# Caption Obvious

<img src="docs/logo.svg" width="180" alt="Caption Obvious logo: a parakeet in a captain's hat and headphones above a waveform and [BIRD NOISES] subtitle">

A browser-based tool to transcribe audio and video files and to correct
the subtitles while the video plays. It runs
[WhisperX](https://github.com/m-bain/whisperX) (Whisper models with
word-level timestamps) and NVIDIA's
[Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
behind a [Gradio](https://www.gradio.app/) interface, and adds a
subtitle editor page with a waveform, keyboard shortcuts, quality checks
and per-line re-transcription.

It is a Python package (`caption_obvious`) that runs from a
[pixi](https://pixi.sh) environment, so Python, PyTorch (CUDA 12.8),
NeMo and ffmpeg are installed for you. The transcription interface
started as a fork of
[whisper-gui](https://github.com/Pikurrot/whisper-gui) (MIT, see
`LICENSE`).

## Requirements

- One of:
  - Linux x86-64
  - Windows 10/11 x64
  - macOS on Apple Silicon (M1 or later)
- [pixi](https://pixi.sh/latest/#installation). On Linux and macOS:

  ```bash
  curl -fsSL https://pixi.sh/install.sh | sh
  ```

  On Windows (PowerShell):

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"
  ```

- An NVIDIA GPU with a recent driver is strongly recommended on Linux and
  Windows. Everything runs on CPU too, but much more slowly.
- Disk space: about 11 GB for the environment, plus about 3 GB for the
  default models (more for larger Whisper models).
- Optional, for speaker detection: a free Hugging Face account. See
  [Speaker detection](#speaker-detection).

## Starting the app

From the repository root:

```bash
pixi run start
```

The first run installs the environment, which takes a while. When
`Running on local URL: http://127.0.0.1:7860` appears, open that address
in a browser. Add `--autolaunch` to open it automatically:

```bash
pixi run start --autolaunch
```

Other tasks:

| Command          | What it does                                        |
| ---------------- | --------------------------------------------------- |
| `pixi run share` | Also creates a public Gradio link (local paths off) |
| `pixi run test`  | Runs the subtitle, memory-fallback and feature checks |
| `pixi shell`     | Opens a shell where `caption-obvious` is available  |

### Headless CLI

To transcribe files or folders from a script or terminal without launching the browser UI:

```bash
pixi run caption-obvious transcribe recording.mp4 -f srt,vtt --diarize --apply-glossary
pixi run caption-obvious transcribe ./lectures/ -o ./subs --translate --mux
```

Run `pixi run caption-obvious transcribe --help` for all options (`--model`, `--language`, `--create-project`, `--burn`, `--style`, etc.).

### Docker

With Docker and the NVIDIA Container Toolkit installed:

```bash
docker compose up --build
```

Then open `http://localhost:7860`. Outputs, configs and model caches persist in mounted volumes (see `compose.yaml`).

### Speaker detection

The editor's *Detect speakers* uses pyannote's free but gated model,
so it needs a Hugging Face token once:

1. Sign in on [huggingface.co](https://huggingface.co) and accept the
   terms of
   [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Create a token of type *Read* at
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Paste it in the app's **Settings** tab and click *Save and check*.

The token is stored where the Hugging Face tools keep it
(`~/.cache/huggingface/token`), so `hf auth login` works too, and so
does an `HF_TOKEN` environment variable.

### Platform notes

| Platform | GPU                    | Parakeet          |
| -------- | ---------------------- | ----------------- |
| Linux    | NVIDIA (CUDA 12.8)     | Yes               |
| Windows  | NVIDIA (CUDA 12.8)     | No, use WSL       |
| macOS    | PyTorch MPS / optional MLX | Yes (MPS)     |

- **macOS**: PyTorch word alignment and Parakeet can use Apple Silicon Metal (MPS). `faster-whisper` runs on the CPU (where `small`/`base` with `int8` are fast), or installs of `mlx-whisper` are detected automatically for Metal-accelerated Whisper. On a Mac, *Option* replaces *Alt* and *Cmd* replaces *Ctrl* in the editor shortcuts.
- **Windows**: NVIDIA NeMo, which Parakeet needs, does not support
  native Windows, so Parakeet is hidden there. Everything else works.
  To use Parakeet, run the app in WSL (Ubuntu) and follow the Linux
  steps.
- Linux is tested end to end. The macOS and Windows environments
  resolve and install the right builds, but have not yet been run on
  real machines.

### Models

Models are not part of the package. At startup the app downloads, in the
background, the ones it needs by default: Whisper `base`, Parakeet TDT
0.6B v3 and the English word-alignment model. The interface is usable
right away; models already downloaded are only checked. Anything else
(other Whisper sizes, other languages' alignment models) downloads the
first time it is used.

Choose what to fetch at startup with `--download`, or turn it off:

```bash
pixi run start --download large-v3,nvidia/parakeet-tdt-0.6b-v3,align:en,align:fr
pixi run start --download none
```

Models are stored in `~/.cache/caption-obvious/models`
(`%USERPROFILE%\.cache\caption-obvious\models` on Windows), and Parakeet
in the standard Hugging Face cache (`~/.cache/huggingface`). Set
`CAPTION_OBVIOUS_MODELS` to use another folder, e.g. a shared disk.

### Data

The app keeps its own data in the folder it is started from:
`outputs/` (transcriptions and editor projects) and `configs/`
(settings and the glossary). The pixi tasks always start it from the
repository root.

The **Settings** tab manages the glossary (names and terms with their
correct spelling, used as hint words and learned from your corrections):

- *Import* merges terms from a file: JSON, or a table (CSV, TSV) with
  the heard and the correct spelling in its first two columns, e.g.
  exported from a spreadsheet. *Download as CSV* gives the glossary back
  in that form.
- *Glossary file* chooses where it is kept. Put it on a shared drive or
  synced folder, and everyone who uses the same file shares the terms
  and corrections; a new file starts with your current terms. Leave it
  empty for this folder's own glossary.

For a scripted setup, the environment variable `CAPTION_OBVIOUS_GLOSSARY`
sets the file too and takes precedence.

## Using it

1. In **Transcribe**, drop one or more audio or video files, or open
   *Or use files or a folder on this computer* and enter paths (one per
   line; a folder means every audio and video file in it).
2. Pick a **model** from the one menu: Whisper sizes, Parakeet v3, models
   you have used before, or any Hugging Face Whisper id typed in. The
   default is chosen for your hardware (large-v3 turbo on a GPU with
   6 GB or more, `small` on smaller GPUs, `base` on a CPU).
3. Leave **language** on *Detect automatically* or pick one, then click
   *Transcribe*.

The transcript appears line by line while the model works. Each file
then gets its own result card with an *Open in editor* button, and
its files are saved in `outputs/<date>/<n>/`. In a batch, a file that
fails is reported and the others still run. The app remembers your last
model, language and output formats.

Things it does for you:

- Parakeet has no language detection of its own, so the app detects the
  language with Whisper tiny first and warns about languages Parakeet
  was not trained on.
- Long sentences are split into subtitle-sized lines (two lines of 42
  characters, at most 7 s), using the word timings, and each line stays
  on screen into the following pause. Turn this off under *Advanced*.
- Filler words (um, uh, erm, hmm, euh, äh...) are removed, with the
  punctuation around them fixed. Words that only sound like fillers stay
  ("er" in German, "um" in Portuguese, "uh-huh"). Turn this off under
  *Advanced*; the editor can remove them later too.
- Before each file it checks how much GPU memory is free (other apps
  may hold some) and lowers the batch size, or uses the CPU, to fit.
  If the GPU still runs out of memory, it frees its models and retries
  with a smaller batch, then on the CPU, and says so on the result card.
  GPUs older than the RTX 20 series are not supported by the bundled
  PyTorch, so the app uses the CPU on them.
- *Hint words* under *Advanced* (names and terms, comma-separated, filled
  from the editor's glossary) are used by Whisper and Parakeet alike. Turn on
  *Apply glossary replacements automatically* to also replace known misheard
  terms immediately after transcription.
- Optional *Translate to English* (Whisper) and *Detect speakers* checkboxes
  under *Advanced* work across entire batches, and a **Cancel** button stops
  long batches cleanly.
- Everything runs on a CPU too; the settings switch to CPU-friendly
  precision automatically. Models are shared between the Transcribe screen
  and the subtitle editor, so *Free memory* releases everything at once.

The **Projects** tab lists your recent editor projects (with disk usage),
renames or deletes projects, and opens any video with an existing `.srt`,
`.vtt`, `.json` or plain-text `.txt` script. It also searches every project
for a word or name (each result opens the editor on that line), and exports
several projects at once into one zip, optionally with instant soft-subtitled
videos or styled burned-in videos.

### Subtitle editor

The transcript reads like a document: uncertain words are highlighted,
the spoken word is underlined during playback, and a dot in the margin
marks lines with issues (reading speed, length, overlaps). Click a word
to jump there and edit. Press `Ctrl`+`K` (`⌘`+`K` on a Mac) to search
every action, or `?` for the shortcuts.

Every change saves itself within a second (the status next to the title
says *Saved*), and each project reopens on the line and at the moment
where you left it.

It also learns from you:

- When you correct a word or a few words, it offers to fix the same
  mistake in the other lines, and to add it to the glossary. Glossary
  terms are hint words for every later transcription (Whisper and
  Parakeet) and can be applied to any project.
- `Alt`+`U` goes through the uncertain words one by one: it plays the
  word and selects it, so you type the fix or press `Alt`+`U` again to
  accept it.

Other tools in the *More* menu (or `Ctrl`+`K`):

- *Rename a speaker everywhere*: give detected speakers real names, also
  offered when you rename one line. Exports include them when *Include
  speaker names* is on.
- *Snap timings to shot changes*: finds the cuts in the video (shown as
  yellow dashes on the waveform) and moves line edges within half a
  second of a cut onto it, as subtitlers do.
- *Shift timings (±s)*: offsets all lines (or from the current line onward)
  to fix out-of-sync imported subtitles.
- *Align a plain-text script*: pastes a voiceover script or lecture notes
  and runs word alignment directly against the audio.
- *Bilingual translation lines* & *Translate all to English (Whisper)*: edits
  a second translation line per segment with live bilingual overlay and
  dual-language export.
- *Export*: choose burn-in style presets (`default`, `box`, `minimal`,
  `large`), top/bottom position and per-speaker ASS colors, or export a
  **video with soft subtitles** (`-c copy`, instant and lossless).
- *Rename* or *Delete project* directly from the header title or *More* menu.

The main shortcuts:

| Keys                  | Action                                    |
| --------------------- | ----------------------------------------- |
| `Ctrl`+`Space`        | Play / pause                              |
| `Enter`               | Edit the selected line                    |
| `Alt`+`I` / `Alt`+`O` | Set line start / end to the playhead      |
| `Alt`+`←` / `→`       | Move start by 0.1 s (`Shift` for the end) |
| `Ctrl`+`Enter`        | Split the line at the cursor              |
| `Alt`+`M`             | Merge with the next line                  |
| `Alt`+`N`             | Jump to the next line with an issue       |
| `Alt`+`U`             | Next uncertain word (again: accept it)    |
| `Ctrl`+`Z`            | Undo                                      |

## Input and output

- **Input**: audio (`.mp3`, `.wav`, `.m4a`, `.flac`, ...) or video
  (`.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, ...). Formats the browser
  cannot play get a preview copy automatically in the editor.
- **Transcription output** (in `outputs/<date>/<n>/`): one file per
  chosen format (SRT, VTT, TXT, JSON) named after the input.
- **Editor projects** are saved in `outputs/editor/<id>/` and keep
  word-level timestamps. Uploaded files are copied into the project;
  files opened by path are used where they are. Projects export to SRT,
  VTT, ASS, TXT or JSON, or to an MP4 with the subtitles burned in.

## How it works

All code is in `src/caption_obvious/`:

- `app.py` builds the Gradio interface and runs the transcription:
  hardware detection and defaults, voice activity detection,
  transcription (WhisperX, a Hugging Face Whisper model or Parakeet via
  NeMo), word alignment with a wav2vec2 model per language, batches and
  the out-of-memory fallback.
- `models.py` holds the custom Whisper, Parakeet, optional MLX Whisper
  backends and the shared `ModelRegistry` cache.
- `cli.py` implements the headless `caption-obvious transcribe` batch CLI.
- `editor.py` adds the editor's routes to Gradio's web server: project
  storage/CRUD, media streaming, waveform data, per-line re-alignment and
  re-transcription, script alignment, timing shifts, speaker detection,
  translation, styled export, lossless soft-sub muxing and burn-in.
- `static/editor.html` is the editor page, plain JavaScript with no
  dependencies. Edits save automatically; if the server is unreachable
  they are kept in the browser until it is back.
- `config.py` stores settings and loads the interface translations
  (`lang.json`); `utils.py` holds audio loading and subtitle helpers.

Parakeet itself is licensed CC BY 4.0.
