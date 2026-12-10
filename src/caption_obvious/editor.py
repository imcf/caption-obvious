"""
Backend of the subtitle editor page (/editor), mounted on Gradio's FastAPI app.

A project is a folder in outputs/editor/<id>/ holding project.json (segments
with word timestamps, the source of truth), peaks.json (waveform) and, when
the browser cannot play the source, a preview.mp4/m4a copy.
"""
import bisect
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional

import huggingface_hub
import numpy as np
import torch
import whisperx
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from huggingface_hub.errors import GatedRepoError

from .config import MODELS_DIR, read_config_value, write_config_value
from .models import HAS_MLX, HAS_NEMO, MlxWhisperModel, REGISTRY, cuda_usable, torch_device
from .utils import alignments2subtitles, float_to_time_str, srt_to_rows

PROJECTS = Path("outputs") / "editor"
DEFAULT_GLOSSARY = Path("configs") / "glossary.json"
PAGE = Path(__file__).resolve().parent / "static" / "editor.html"
LOGO = PAGE.with_name("logo.svg")
PEAKS_PER_SEC = 50
SAMPLE_RATE = 16000
# languages with a default word-alignment model in whisperx
ALIGN_LANGS = ["en", "fr", "de", "es", "it", "ja", "zh", "nl", "uk", "pt", "ar", "cs", "ru", "pl", "hu", "fi", "fa",
			   "el", "tr", "da", "he", "vi", "ko", "ur", "te", "hi", "ca", "ml", "no", "nn"]
ALLOW_LOCAL_PATHS = True  # main.py turns this off for --share
PLAYABLE_EXT = {".mp4", ".m4v", ".webm", ".mov", ".mp3", ".wav", ".m4a", ".ogg", ".oga", ".flac", ".opus"}
PLAYABLE_VCODECS = {"h264", "vp8", "vp9", "av1"}
DEVICE = "cuda" if cuda_usable() else "cpu"
ALIGN_DEVICE = torch_device()  # CUDA on NVIDIA, MPS on Apple Silicon, else CPU
def _find_tool(name: str) -> str:
	"""Resolve an external binary to an absolute path when present on PATH."""
	found = shutil.which(name)
	return os.path.abspath(found) if found else name


def _run_cmd(cmd: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
	"""Run an external command with UTF-8 decoding and no console popup on Windows."""
	kwargs: dict[str, Any] = {
		"capture_output": True,
		"text": True,
		"encoding": "utf-8",
		"errors": "replace",
	}
	if cwd is not None:
		kwargs["cwd"] = cwd
	if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
		kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
	return subprocess.run(cmd, **kwargs)


def _atomic_write_text(path: Path, text: str) -> None:
	"""Write text via temp file + atomic replace, retrying briefly for Windows file-lock hiccups."""
	path.parent.mkdir(parents=True, exist_ok=True)
	tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
	tmp.write_text(text, encoding="utf-8")
	for attempt in range(4):
		try:
			os.replace(tmp, path)
			return
		except PermissionError:
			if attempt == 3:
				tmp.unlink(missing_ok=True)
				raise
			time.sleep(0.05 * (attempt + 1))


# absolute when found, because burn()/mux() run ffmpeg from inside the project folder
FFMPEG = _find_tool("ffmpeg")
FFPROBE = _find_tool("ffprobe")

_gpu_lock = REGISTRY.lock  # one model job at a time across app and editor
_glossary_lock = threading.Lock()


def _content_disposition(filename: str) -> str:
	"""RFC 5987 Content-Disposition header safe for accented characters and quotes."""
	clean = re.sub(r"[\r\n\"\\]+", "_", filename).strip() or "download"
	ascii_fallback = clean.encode("ascii", "ignore").decode("ascii").strip() or "download"
	encoded = urllib.parse.quote(clean, safe="")
	return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


def release_models() -> None:
	"""Free every cached model and audio buffer across both app and editor."""
	REGISTRY.release_all()


# ---------- projects ----------

def _dir(pid: str) -> Path:
	"""Project folder for an id, rejecting anything that is not one of our ids."""
	if not re.fullmatch(r"[0-9a-f]{12}", pid or ""):
		raise HTTPException(404, "Unknown project")
	d = PROJECTS / pid
	if not (d / "project.json").exists():
		raise HTTPException(404, "Unknown project")
	return d


def _load(pid: str) -> dict:
	return json.loads((_dir(pid) / "project.json").read_text(encoding="utf-8"))


def _save(project: dict) -> None:
	project["updated"] = time.time()
	path = PROJECTS / project["id"] / "project.json"
	_atomic_write_text(path, json.dumps(project, ensure_ascii=False))


def _clean_segments(segments: list) -> list[dict]:
	"""Keep only the fields the editor uses, with valid types (also the trust boundary for PUT)."""
	out = []
	for s in segments:
		start, end = float(s.get("start", 0) or 0), float(s.get("end", 0) or 0)
		seg = {"start": round(start, 3), "end": round(end, 3), "text": str(s.get("text", "")).strip()}
		if s.get("speaker"):
			seg["speaker"] = str(s["speaker"])
		if s.get("translation") is not None and str(s.get("translation", "")).strip():
			seg["translation"] = str(s["translation"]).strip()
		words = []
		for w in s.get("words") or []:
			word = {"word": str(w.get("word", ""))}
			for k in ("start", "end", "score"):
				if isinstance(w.get(k), (int, float)) and np.isfinite(w[k]):
					word[k] = round(float(w[k]), 3)
			words.append(word)
		seg["words"] = words
		if s.get("stale"):
			seg["stale"] = True
		out.append(seg)
	return out


def _time(value: str) -> float:
	"""'01:02:03,450' / '02:03.450' / '3.4' -> seconds."""
	parts = str(value).strip().replace(",", ".").split(":")
	return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))


def import_script(text: str, duration: float = 0.0) -> list[dict]:
	"""Split a plain-text script into subtitle-sized segments with proportional initial timings."""
	raw = [chunk.strip() for chunk in re.split(r"\n+|(?<=[.!?…])\s+", text.strip()) if chunk.strip()]
	if not raw:
		return []
	# Further split very long sentences on commas/spaces near ~80 chars
	pieces: list[str] = []
	for line in raw:
		while len(line) > 84:
			cut = line.rfind(", ", 0, 84)
			if cut < 30:
				cut = line.rfind(" ", 0, 84)
			if cut < 1:
				cut = 84
			else:
				cut += 1 if line[cut] == "," else 0
			pieces.append(line[:cut].strip())
			line = line[cut:].strip()
		if line:
			pieces.append(line)
	total_chars = sum(len(p) for p in pieces) or 1
	span = duration if duration > 0 else max(len(pieces) * 2.5, total_chars / 14.0)
	cur = 0.0
	out = []
	for p in pieces:
		dur = max(0.5, span * (len(p) / total_chars))
		end = min(span, cur + dur) if duration > 0 else cur + dur
		out.append({"start": round(cur, 3), "end": round(max(end, cur + 0.1), 3), "text": p, "words": [], "stale": True})
		cur = end
	return out


def import_subtitles(path: str, duration: float = 0.0) -> tuple[list[dict], Optional[str]]:
	"""Read .srt/.vtt, a whisperx/app timestamps .json, or a plain-text .txt script into segments."""
	low = path.lower()
	if low.endswith(".json"):
		data = json.loads(Path(path).read_text(encoding="utf-8"))
		return _clean_segments(data.get("segments", [])), data.get("language")
	if low.endswith(".txt"):
		return import_script(Path(path).read_text(encoding="utf-8-sig"), duration), None
	return [{"start": _time(s), "end": _time(e), "text": t, "words": []} for s, e, t in srt_to_rows(path)], None


def _probe(media: str) -> tuple[str, str]:
	"""(video codec, audio codec) of a media file, '' when absent."""
	def codec(stream: str) -> str:
		r = _run_cmd([FFPROBE, "-v", "error", "-select_streams", stream, "-show_entries",
					  "stream=codec_name", "-of", "csv=p=0", media])
		return r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
	return codec("v:0"), codec("a:0")


def _video_dimensions(media: str) -> tuple[int, int]:
	"""(width, height) of the primary video stream, defaulting to 1920x1080."""
	try:
		r = _run_cmd([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
					  "stream=width,height", "-of", "csv=p=0:s=x", media])
		line = r.stdout.strip().splitlines()[0]
		w, h = (int(x) for x in line.split("x")[:2])
		if w > 0 and h > 0:
			return w, h
	except (OSError, ValueError, IndexError):
		pass
	return 1920, 1080


def _playable(media: str, folder: Path) -> tuple[str, bool]:
	"""Path the browser can play (source or a transcoded preview) and whether it has video."""
	vcodec, _ = _probe(media)
	has_video = vcodec not in ("", "mjpeg", "png")  # cover art is not video
	if Path(media).suffix.lower() in PLAYABLE_EXT and (not has_video or vcodec in PLAYABLE_VCODECS):
		return media, has_video
	print(f"Creating a browser-playable preview of {media}...")
	if has_video:
		out = folder / "preview.mp4"
		cmd = ["-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-c:a", "aac"]
	else:
		out, cmd = folder / "preview.m4a", ["-vn", "-c:a", "aac"]
	r = _run_cmd([FFMPEG, "-y", "-loglevel", "error", "-i", media, *cmd, str(out)])
	if r.returncode:
		raise RuntimeError(f"Preview transcode failed: {r.stderr[-300:]}")
	return str(out), has_video


def _audio(project: dict) -> np.ndarray:
	"""16 kHz mono audio of the project's media (shared cache)."""
	return REGISTRY.get_audio(project["media"])


def create_project(media: str, segments: list, language: Optional[str] = None, name: Optional[str] = None,
				   copy_media: bool = False) -> str:
	"""
	Create an editor project for a media file and its segments; returns the project id.
	copy_media: keep a copy in the project (for uploads, which live in Gradio's temporary cache).
	"""
	media = str(Path(media).resolve())
	if not os.path.isfile(media):
		raise FileNotFoundError(media)
	pid = uuid.uuid4().hex[:12]
	folder = PROJECTS / pid
	folder.mkdir(parents=True)
	if copy_media:
		media = str(shutil.copy2(media, folder / Path(media).name))
	preview, has_video = _playable(media, folder)
	project = {"id": pid, "name": name or Path(media).name, "media": media, "preview": preview,
			   "has_video": has_video, "language": language if language in ALIGN_LANGS else "en",
			   "segments": _clean_segments(segments)}
	audio = _audio(project)
	project["duration"] = len(audio) / SAMPLE_RATE
	step = SAMPLE_RATE // PEAKS_PER_SEC
	n = len(audio) // step
	peaks = np.abs(audio[: n * step]).reshape(n, step).max(axis=1) if n else np.zeros(0)
	peaks = np.round(peaks / max(float(peaks.max(initial=0)), 1e-6) * 100).astype(int)
	(folder / "peaks.json").write_text(json.dumps({"rate": PEAKS_PER_SEC, "data": peaks.tolist()}), encoding="utf-8")
	_save(project)
	return pid


def project_disk_bytes(folder: Path) -> int:
	"""Total size in bytes of every file inside a project folder."""
	return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def rename_project(pid: str, name: str) -> dict:
	"""Rename a project and return the updated metadata."""
	clean = name.strip()
	if not clean:
		raise HTTPException(400, "Project name cannot be empty")
	p = _load(pid)
	p["name"] = clean
	_save(p)
	return {"id": p["id"], "name": p["name"], "updated": p["updated"]}


def delete_project(pid: str) -> None:
	"""Delete a project folder permanently."""
	folder = _dir(pid)
	try:
		p = json.loads((folder / "project.json").read_text(encoding="utf-8"))
		REGISTRY.invalidate_audio(p.get("media"))
	except (OSError, ValueError):
		pass
	try:
		shutil.rmtree(folder)
	except PermissionError as e:
		raise HTTPException(409, "Could not delete project because a media file is open in another tab or app.") from e


def list_projects() -> list[dict]:
	"""Projects, most recently edited first."""
	out = []
	for f in PROJECTS.glob("*/project.json"):
		try:
			p = json.loads(f.read_text(encoding="utf-8"))
			out.append({"id": p["id"], "name": p["name"], "updated": p.get("updated", 0), "lines": len(p["segments"]),
						"duration": p.get("duration", 0), "language": p.get("language", ""),
						"size_bytes": project_disk_bytes(f.parent)})
		except (OSError, ValueError, KeyError):
			continue
	return sorted(out, key=lambda p: -p["updated"])


# ---------- speaker detection access ----------

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"  # whisperx's default, free but gated


def diarization_access() -> str:
	"""Why speaker detection cannot run yet ("" when it can): no token, or the model's terms not accepted.

	The token comes from HF_TOKEN or from `hf auth login` / the Settings tab (huggingface_hub's store).

	Returns:
		str: A message for the user, or "" when everything is in place.
	"""
	url = f"https://huggingface.co/{DIARIZATION_MODEL}"
	token = huggingface_hub.get_token()
	if not token:
		return (f"Speaker detection needs a free Hugging Face token. Accept the model's terms at {url}, "
				"then paste a token (huggingface.co/settings/tokens, type Read) in the app's Settings tab.")
	try:
		huggingface_hub.whoami(token=token)
		huggingface_hub.auth_check(DIARIZATION_MODEL, token=token)
	except GatedRepoError:
		return f"Your Hugging Face account has not accepted the speaker model's terms yet: open {url} and accept them."
	except OSError as e:  # requests/Hub HTTP errors are OSErrors too
		if getattr(getattr(e, "response", None), "status_code", 0) == 401:
			return "The Hugging Face token was refused. Paste a new one in the app's Settings tab."
		# otherwise offline or the Hub is down: the model may already be cached, so let the pipeline try
	return ""


def diarize_segments(audio: np.ndarray, segments: list[dict], min_speakers: Optional[int] = None,
					 max_speakers: Optional[int] = None) -> list[dict]:
	"""Run pyannote speaker diarization on audio and assign speakers to segments."""
	problem = diarization_access()
	if problem:
		raise HTTPException(400, problem)
	from whisperx.diarize import DiarizationPipeline
	with _gpu_lock:
		dev = ALIGN_DEVICE
		try:
			pipe = DiarizationPipeline(model_name=DIARIZATION_MODEL, token=huggingface_hub.get_token(), device=dev)
			turns = pipe(audio, min_speakers=min_speakers, max_speakers=max_speakers)
			del pipe
		except (NotImplementedError, RuntimeError):
			if dev != "mps":
				raise
			pipe = DiarizationPipeline(model_name=DIARIZATION_MODEL, token=huggingface_hub.get_token(), device="cpu")
			turns = pipe(audio, min_speakers=min_speakers, max_speakers=max_speakers)
			del pipe
	segs = _clean_segments(segments)
	result = whisperx.assign_word_speakers(turns, {"segments": [dict(s) for s in segs]})
	return _clean_segments(result["segments"])


def shift_segments(segments: list[dict], offset: float, from_index: int = 0) -> list[dict]:
	"""Shift start/end times (and word timings) by offset seconds from from_index onward, clamping at 0."""
	out = []
	for i, s in enumerate(segments):
		if i < from_index or offset == 0:
			out.append(dict(s))
			continue
		dur = max(0.0, float(s["end"]) - float(s["start"]))
		new_start = max(0.0, round(float(s["start"]) + offset, 3))
		new_end = max(new_start, round(float(s["end"]) + offset, 3))
		if new_end == new_start and dur > 0:
			new_end = round(new_start + dur, 3)
		words = []
		for w in s.get("words") or []:
			nw = dict(w)
			if "start" in nw:
				nw["start"] = max(0.0, round(float(nw["start"]) + offset, 3))
			if "end" in nw:
				nw["end"] = max(nw.get("start", 0.0), round(float(nw["end"]) + offset, 3))
			words.append(nw)
		out.append({**s, "start": new_start, "end": new_end, "words": words})
	return out


# ---------- filler words ----------

# Hesitation sounds, also stretched ("ummm", "uhh", "hmmm"). Only non-words: "er" is German for "he", "em"
# Portuguese for "in", "ah"/"oh" often carry meaning, "uh-huh"/"mhm" mean yes.
FILLER = re.compile(r"(u+[hm]+|u+h+m+|e+r+m+|h+m+|m{2,}|e+h+m*|e+u+h+|ä+h+m*|ö+h+m*)", re.I)
FILLER_KEEP = {"pt": {"um"}}  # real words in that language


def remove_fillers(segments: list[dict], language: str = "") -> list[dict]:
	"""Drop hesitation words (um, uh, erm, hmm, euh, äh...) and fix the punctuation and capitals around them.

	Lines left empty are removed. Word timings of the remaining words are kept.

	Parameters:
		segments (list[dict]): Cleaned segments (see _clean_segments).
		language (str): Language code, to keep fillers that are real words there.

	Returns:
		list[dict]: New segments without filler words.
	"""
	keep = FILLER_KEEP.get(language, set())
	out = []
	for s in segments:
		tokens = s.get("words") or [{"word": t} for t in s["text"].split()]
		words: list[dict] = []
		cap = False
		for w in tokens:
			core = w["word"].strip(".,;:!?…¿¡\"'«»-—").lower()
			if not FILLER.fullmatch(core) or core in keep:
				w = dict(w)
				if cap:  # "Um, so we" -> "So we"
					w["word"] = w["word"][:1].upper() + w["word"][1:]
					cap = False
				words.append(w)
				continue
			word = w["word"].rstrip("\"'»")
			# "so, uh." -> "so." (a trailing "..." is hesitation, not the end of a sentence)
			if word[-1:] in ".?!" and not word.endswith("..") and words and words[-1]["word"][-1:] not in ".?!…":
				words[-1]["word"] = words[-1]["word"].rstrip(",;:") + word[-1]
			cap = cap or w["word"][:1].isupper()
		if len(words) == len(tokens):
			out.append(s)
			continue
		if not words:
			continue
		starts = [w["start"] for w in words if "start" in w]
		ends = [w["end"] for w in words if "end" in w]
		out.append({**s, "text": " ".join(w["word"] for w in words),
					"start": starts[0] if starts else s["start"], "end": ends[-1] if ends else s["end"],
					"words": words if s.get("words") else []})
	return out


# ---------- subtitle-sized lines ----------

def resegment(segments: list[dict], max_chars: int = 84, max_dur: float = 7.0) -> list[dict]:
	"""
	Split long lines into subtitle-sized ones using word timestamps: at most max_chars (two lines of 42)
	and max_dur seconds each, breaking after sentence punctuation once a line is reasonably long, or after
	a comma when it is getting full. Lines without word timings are left as they are.
	"""
	def piece(base: dict, words: list[dict]) -> dict:
		starts = [w["start"] for w in words if "start" in w]
		ends = [w["end"] for w in words if "end" in w]
		return {**base, "start": starts[0] if starts else base["start"], "end": ends[-1] if ends else base["end"],
				"text": " ".join(w["word"] for w in words), "words": words}

	out = []
	for s in segments:
		words = s.get("words") or []
		if s.get("stale") or not words or (len(s["text"]) <= max_chars and s["end"] - s["start"] <= max_dur):
			out.append(s)
			continue
		base = {k: v for k, v in s.items() if k not in ("words", "text", "start", "end")}
		cur: list[dict] = []
		for w in words:
			length = len(" ".join(x["word"] for x in cur + [w]))
			first = next((x["start"] for x in cur if "start" in x), None)
			too_long = first is not None and "end" in w and w["end"] - first > max_dur
			if cur and (length > max_chars or too_long):
				out.append(piece(base, cur))
				cur = []
			cur.append(w)
			text_len = len(" ".join(x["word"] for x in cur))
			if (w["word"][-1:] in ".?!…" and text_len > max_chars * 0.35) or (w["word"][-1:] in ",;:" and text_len > max_chars * 0.7):
				out.append(piece(base, cur))
				cur = []
		if cur:
			out.append(piece(base, cur))
	# keep each subtitle on screen into the following pause (standard practice, eases reading speed):
	# up to +1 s, never past max_dur and always 2 frames (80 ms) before the next line
	for cur_seg, nxt in zip(out, out[1:] + [None]):
		limit = min(cur_seg["start"] + max_dur, cur_seg["end"] + 1.0)
		if nxt is not None:
			limit = min(limit, nxt["start"] - 0.08)
		if limit > cur_seg["end"] or (nxt is not None and 0 < nxt["start"] - cur_seg["end"] < 0.08
									  and limit > cur_seg["start"] + 0.3):
			cur_seg["end"] = round(limit, 3)  # also pulls back an end that sits less than 2 frames before the next line
	return out


# ---------- shot changes ----------

SHOT_WINDOW = 0.5  # 12 frames at 25 fps: a line edge this close to a cut snaps to it
GAP = 0.08  # 2 frames between lines, as in resegment
MIN_DUR = 0.5


def detect_shots(media: str, threshold: float = 0.35) -> list[float]:
	"""Times (s) of shot changes in a video, from ffmpeg's scene score on small copies of the frames.

	Parameters:
		media (str): Video file.
		threshold (float): Scene score (0-1) above which a frame starts a new shot.

	Returns:
		list[float]: Shot change times, ascending.
	"""
	r = _run_cmd([FFMPEG, "-hide_banner", "-nostats", "-i", media, "-an", "-sn", "-vf",
				  f"scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"])
	if r.returncode:
		raise HTTPException(500, "Shot detection failed: " + r.stderr[-300:])
	return sorted(round(float(t), 3) for t in re.findall(r"pts_time:([\d.]+)", r.stderr))


def _nearest(shots: list[float], t: float) -> Optional[float]:
	"""The shot change closest to t, or None."""
	k = bisect.bisect_left(shots, t)
	near = [shots[j] for j in (k - 1, k) if 0 <= j < len(shots)]
	return min(near, key=lambda c: abs(c - t)) if near else None


def snap_to_shots(segments: list[dict], shots: list[float]) -> tuple[list[dict], int]:
	"""Move line edges near a shot change onto it, as subtitlers do: a start onto the cut, an end to 2 frames
	before it. Lines keep at least 0.5 s and a 2-frame gap to their neighbours.

	Parameters:
		segments (list[dict]): Lines in time order.
		shots (list[float]): Shot change times, ascending.

	Returns:
		tuple[list[dict], int]: New lines, and how many of them changed.
	"""
	out = [dict(s) for s in segments]
	for s in out:  # starts first, so ends can respect the next line's new start
		c = _nearest(shots, s["start"])
		if c is not None and abs(c - s["start"]) <= SHOT_WINDOW and s["end"] - c >= MIN_DUR:
			s["start"] = c
	for i, s in enumerate(out):
		c = _nearest(shots, s["end"])
		limit = out[i + 1]["start"] - GAP if i + 1 < len(out) else float("inf")
		if c is not None and abs(c - s["end"]) <= SHOT_WINDOW and MIN_DUR <= c - GAP - s["start"] and c - GAP <= limit:
			s["end"] = round(c - GAP, 3)
	for i in range(1, len(out)):  # a start moved back onto a cut may now overlap the previous line
		a, b = out[i - 1], out[i]
		if a["end"] > b["start"] - GAP:
			if b["start"] - GAP - a["start"] >= MIN_DUR:
				a["end"] = round(b["start"] - GAP, 3)
			else:
				b["start"] = segments[i]["start"]
	changed = sum(1 for a, b in zip(segments, out) if (a["start"], a["end"]) != (b["start"], b["end"]))
	return out, changed


# ---------- search and batch export ----------

def search_projects(query: str, limit: int = 200) -> list[dict]:
	"""Lines containing query (case-insensitive) in every project, most recently edited projects first."""
	q = query.strip().casefold()
	if not q:
		return []
	hits = []
	for f in PROJECTS.glob("*/project.json"):
		try:
			p = json.loads(f.read_text(encoding="utf-8"))
		except (OSError, ValueError):
			continue
		hits += [{"id": p["id"], "name": p["name"], "updated": p.get("updated", 0), "line": i, "start": s["start"],
				  "text": s["text"]} for i, s in enumerate(p.get("segments", [])) if q in s["text"].casefold()]
	return sorted(hits, key=lambda h: (-h["updated"], h["line"]))[:limit]


def burn_file(pid: str, speakers: bool = False, max_len: int = 42, style: str = "default",
			  position: str = "bottom", font_size: Optional[int] = None, speaker_colors: bool = False,
			  bilingual: bool = False) -> Path:
	"""Render the project's video with its subtitles burned in (ffmpeg + libass); returns the MP4."""
	p, folder = _load(pid), _dir(pid)
	if not p["has_video"]:
		raise HTTPException(400, "This project has no video to burn subtitles into")
	play_res = _video_dimensions(p["media"])
	(folder / "burn.ass").write_text(
		export(p, "ass", speakers=speakers, max_len=max_len, style=style, position=position,
			   font_size=font_size, speaker_colors=speaker_colors, bilingual=bilingual, play_res=play_res),
		encoding="utf-8")
	out = folder / (Path(p["name"]).stem + "_subtitled.mp4")
	# relative filter path + cwd avoids escaping the project path inside the ffmpeg filter syntax
	r = _run_cmd([FFMPEG, "-y", "-loglevel", "error", "-i", p["media"], "-vf", "ass=burn.ass",
				  "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", out.name], cwd=folder)
	if r.returncode:
		raise HTTPException(500, r.stderr[-500:])
	return out


def mux_file(pid: str, speakers: bool = False, max_len: int = 42, container: str = "mp4",
			 bilingual: bool = False) -> Path:
	"""Embed soft subtitles into the video without re-encoding (instant, lossless)."""
	p, folder = _load(pid), _dir(pid)
	if not p["has_video"]:
		raise HTTPException(400, "This project has no video to embed subtitles into")
	ext = "mkv" if container.lower() == "mkv" else "mp4"
	sub_codec = "srt" if ext == "mkv" else "mov_text"
	srt_path = folder / "mux.srt"
	srt_path.write_text(export(p, "srt", speakers=speakers, max_len=max_len, bilingual=bilingual), encoding="utf-8")
	out = folder / (Path(p["name"]).stem + f"_softsub.{ext}")
	lang = p.get("language") or "und"
	cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", p["media"], "-i", srt_path.name,
		   "-map", "0:v", "-map", "0:a?", "-map", "1:0",
		   "-c:v", "copy", "-c:a", "copy", "-c:s", sub_codec,
		   "-metadata:s:s:0", f"language={lang}", out.name]
	r = _run_cmd(cmd, cwd=folder)
	if r.returncode:
		raise HTTPException(500, r.stderr[-500:])
	return out


def export_many(pids: list[str], formats: list[str], speakers: bool = False, max_len: int = 42,
				burn: bool = False, mux: bool = False, style: str = "default", bilingual: bool = False) -> Path:
	"""Export several projects into one zip (subtitle files, and burned-in or soft-sub videos when asked)."""
	folder = Path("outputs") / "exports"
	folder.mkdir(parents=True, exist_ok=True)
	path = folder / time.strftime("subtitles-%Y%m%d-%H%M%S.zip")
	used: set[str] = set()
	with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
		for pid in pids:
			p = _load(pid)
			stem = base = Path(p["name"]).stem
			n = 1
			while stem in used:  # two projects of files with the same name
				n += 1
				stem = f"{base}_{n}"
			used.add(stem)
			for fmt in formats:
				z.writestr(f"{stem}.{fmt}", export(p, fmt, speakers=speakers, max_len=max_len, style=style, bilingual=bilingual))
			if burn and p["has_video"]:
				z.write(burn_file(pid, speakers=speakers, max_len=max_len, style=style, bilingual=bilingual),
						f"{stem}_subtitled.mp4", compress_type=zipfile.ZIP_STORED)
			if mux and p["has_video"]:
				z.write(mux_file(pid, speakers=speakers, max_len=max_len, bilingual=bilingual),
						f"{stem}_softsub.mp4", compress_type=zipfile.ZIP_STORED)
	return path


# ---------- glossary ----------

def glossary_path() -> Path:
	"""The glossary file: CAPTION_OBVIOUS_GLOSSARY, else the file chosen in Settings, else configs/glossary.json.

	A file on a shared drive or synced folder shares everyone's corrections.
	"""
	return Path(os.environ.get("CAPTION_OBVIOUS_GLOSSARY") or read_config_value("glossary_path")[0] or DEFAULT_GLOSSARY)


def read_glossary() -> list[dict]:
	try:
		return json.loads(glossary_path().read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return []


def write_glossary(items: list[dict]) -> list[dict]:
	"""Save the glossary atomically (a shared file is never seen half-written) and return what was saved."""
	clean = [{"from": str(g.get("from", "")).strip(), "to": str(g.get("to", "")).strip()}
			 for g in items if str(g.get("from", "")).strip()]
	_atomic_write_text(glossary_path(), json.dumps(clean, ensure_ascii=False, indent=1))
	return clean


def use_glossary_file(path: str) -> str:
	"""Switch to another glossary file, e.g. a shared one; a file that does not exist yet starts with the
	current terms. An empty path goes back to this folder's own glossary.

	Parameters:
		path (str): File (or folder, meaning glossary.json in it), or "".

	Returns:
		str: What happened, for the user.
	"""
	if os.environ.get("CAPTION_OBVIOUS_GLOSSARY"):
		return "CAPTION_OBVIOUS_GLOSSARY is set and takes precedence; unset it to choose the file here."
	path = path.strip().strip('"')
	target = Path(path).expanduser() if path else DEFAULT_GLOSSARY
	if target.is_dir() or path.endswith(("/", "\\")) or not target.suffix:  # a folder, existing or not
		target = target / "glossary.json"
	current, previous = read_glossary(), read_config_value("glossary_path")[0]
	write_config_value("glossary_path", str(target) if path else None)
	try:
		if not target.exists():
			write_glossary(current)
		elif not isinstance(json.loads(target.read_text(encoding="utf-8")), list):
			raise ValueError("not a glossary")
	except (OSError, ValueError) as e:
		write_config_value("glossary_path", previous)
		return f"Could not use {target}: {e}"
	return f"Using {target.resolve()} ({len(read_glossary())} terms)."


def parse_glossary(text: str) -> list[dict]:
	"""Terms from a glossary file: JSON (a list of {"from", "to"} or {"heard": "correct"}) or a table
	with the heard and the correct spelling in the first two columns (CSV, TSV or semicolons).

	Parameters:
		text (str): File contents.

	Returns:
		list[dict]: Terms as {"from", "to"}.
	"""
	text = text.lstrip("\ufeff")
	try:
		data = json.loads(text)
	except ValueError:
		data = None
	if isinstance(data, dict):
		return [{"from": str(k), "to": str(v)} for k, v in data.items()]
	if isinstance(data, list):
		return [{"from": str(g.get("from", "")), "to": str(g.get("to", ""))} for g in data if isinstance(g, dict)]
	delim = "\t" if "\t" in text else ";" if text.count(";") > text.count(",") else ","
	rows = [r for r in csv.reader(text.splitlines(), delimiter=delim) if len(r) >= 2 and r[0].strip()]
	if rows and rows[0][0].strip().lower() in ("from", "heard", "heard as", "wrong", "incorrect"):
		rows = rows[1:]  # header
	return [{"from": r[0], "to": r[1]} for r in rows]


def merge_glossary(terms: list[dict]) -> tuple[int, int]:
	"""Add new terms to the glossary and update the spelling of known ones.

	Parameters:
		terms (list[dict]): Terms as {"from", "to"}; empty ones are skipped.

	Returns:
		tuple[int, int]: How many were added, and how many updated.
	"""
	items = read_glossary()
	known = {g["from"].strip().lower(): g for g in items}
	added = updated = 0
	for g in terms:
		heard, correct = str(g.get("from", "")).strip(), str(g.get("to", "")).strip()
		if not heard or not correct:
			continue
		old = known.get(heard.lower())
		if old is None:
			items.append({"from": heard, "to": correct})
			known[heard.lower()] = items[-1]
			added += 1
		elif old["to"] != correct:
			old["to"] = correct
			updated += 1
	write_glossary(items)
	return added, updated


def glossary_csv() -> str:
	"""The glossary as CSV (heard, correct), for spreadsheets; import reads it back."""
	out = io.StringIO()
	csv.writer(out).writerows([["heard", "correct"]] + [[g["from"], g["to"]] for g in read_glossary()])
	return out.getvalue()


def add_glossary_term(heard: str, correct: str) -> list[dict]:
	"""Add or update one correction, re-reading the file first so terms others added meanwhile are kept."""
	with _glossary_lock:
		items = [g for g in read_glossary() if g.get("from", "").strip().lower() != heard.strip().lower()]
		return write_glossary(items + [{"from": heard, "to": correct}])


def apply_glossary(segments: list[dict], terms: Optional[list[dict]] = None) -> tuple[list[dict], int]:
	"""Apply glossary from -> to replacements across all segments using word boundaries.

	Returns:
		tuple[list[dict], int]: Updated segments and the number of modified lines.
	"""
	pairs = [(re.compile(rf"(?<!\w){re.escape(g['from'].strip())}(?!\w)", re.I), g["to"].strip())
			 for g in (read_glossary() if terms is None else terms)
			 if str(g.get("from", "")).strip() and str(g.get("to", "")).strip()]
	if not pairs:
		return [dict(s) for s in segments], 0
	out = []
	changed = 0
	for s in segments:
		text = s["text"]
		for pattern, repl in pairs:
			text = pattern.sub(lambda _, r=repl: r, text)
		if text != s["text"]:
			changed += 1
			out.append({**s, "text": text, "stale": True})
		else:
			out.append(dict(s))
	return out, changed


def glossary_hint(limit: int = 40) -> str:
	"""Glossary target terms as comma-separated hint words (Whisper and Parakeet), the newest first.

	Capped because Whisper's prompt holds about 220 tokens; Parakeet would take more.
	"""
	terms = list(dict.fromkeys(g["to"] for g in reversed(read_glossary()) if g.get("to")))
	return ", ".join(terms[:limit])


# ---------- models ----------

def _align_one(seg: dict, audio: np.ndarray, language: str) -> dict:
	"""Word timestamps for one segment (whisperx may split it into sentences; merge them back)."""
	if not seg["text"].strip() or seg["end"] <= seg["start"]:
		return {**seg, "words": [], "stale": False}
	dev = ALIGN_DEVICE
	try:
		model, meta = REGISTRY.get_align(language, dev)
		res = whisperx.align([{"start": seg["start"], "end": seg["end"], "text": seg["text"]}], model, meta, audio, dev)
	except (NotImplementedError, RuntimeError):
		if dev != "mps":
			raise
		model, meta = REGISTRY.get_align(language, "cpu")
		res = whisperx.align([{"start": seg["start"], "end": seg["end"], "text": seg["text"]}], model, meta, audio, "cpu")
	words = [w for s in res["segments"] for w in s.get("words", [])]
	return {**seg, "words": _clean_segments([{"words": words}])[0]["words"], "stale": False}


def _align_model(language: str):
	"""Cached alignment model per language (shared with the Transcribe tab)."""
	return REGISTRY.get_align(language, ALIGN_DEVICE)


def _asr(name: str, language: Optional[str], hint: str, device: Optional[str] = None):
	"""Cached ASR model for re-transcribing or translating single lines (shared with the Transcribe tab)."""
	dev = device or DEVICE
	if "parakeet" in name.lower():
		dev = device or ALIGN_DEVICE
		key = (name, dev, "float32", 1, "")
	elif HAS_MLX and dev == "cpu" and "/" not in name:
		key = (name, "mlx", "mlx", 1, hint)
	else:
		compute = "float16" if dev == "cuda" else "int8"
		key = (name, dev, compute, 5, hint)
	if REGISTRY.asr_model is not None and REGISTRY.asr_key == key:
		if "parakeet" in name.lower():
			REGISTRY.asr_model.set_hints(hint)
		return REGISTRY.asr_model
	REGISTRY.asr_model = None
	REGISTRY.asr_key = None
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
	if "parakeet" in name.lower():
		from .models import load_parakeet_model
		model = load_parakeet_model(name, dev)
		model.set_hints(hint)
	elif HAS_MLX and dev == "cpu" and "/" not in name:
		model = MlxWhisperModel(name, initial_prompt=hint)
	else:
		compute = "float16" if dev == "cuda" else "int8"
		model = whisperx.load_model(name, dev, compute_type=compute,
									language=language, download_root=str(MODELS_DIR / "whisperx"),
									asr_options={"hotwords": hint or None, "initial_prompt": hint or None})
	REGISTRY.asr_key = key
	REGISTRY.asr_model = model
	return model


def _run_asr_clip(clip: np.ndarray, model_name: str, language: Optional[str], hint: str, task: str = "transcribe") -> str:
	"""Run ASR (or English translation) on one audio clip with GPU OOM fallback to CPU."""
	dev = None
	while True:
		try:
			model = _asr(model_name, language, hint, device=dev)
			if hasattr(model, "_transcribe_segments"):  # Parakeet / CustomWhisper
				if "parakeet" in model_name.lower():
					if task == "translate":
						raise HTTPException(400, "Parakeet cannot translate; pick a Whisper model to translate to English")
					_align_model(language or "en")  # load before NeMo runs (see models.load_align_model)
					return model._transcribe_segments([clip], None)[0].strip()
				return model._transcribe_segments([clip], language, task=task)[0].strip()
			if isinstance(model, MlxWhisperModel):
				res = model.transcribe(clip, language=language, task=task)
				return " ".join(s["text"].strip() for s in res["segments"]).strip()
			res = model.transcribe(clip, batch_size=1, language=language, task=task)
			return " ".join(s["text"].strip() for s in res["segments"]).strip()
		except Exception as e:
			err = str(e).lower()
			if ("out of memory" in err or "mps" in err or isinstance(e, NotImplementedError)) and dev != "cpu":
				REGISTRY.release_all()
				dev = "cpu"
				continue
			raise


# ---------- export ----------

ASS_STYLES: dict[str, dict[str, Any]] = {
	"default": {"font": "Arial", "size": 56, "primary": "&H00FFFFFF", "outline_col": "&H00000000",
				"back": "&H80000000", "border": 1, "outline": 3, "shadow": 1, "margin_v": 60},
	"box":     {"font": "Arial", "size": 52, "primary": "&H00FFFFFF", "outline_col": "&H90000000",
				"back": "&H90000000", "border": 3, "outline": 10, "shadow": 0, "margin_v": 60},
	"minimal": {"font": "Arial", "size": 44, "primary": "&H00FFFFFF", "outline_col": "&H00000000",
				"back": "&H60000000", "border": 1, "outline": 2, "shadow": 0, "margin_v": 48},
	"large":   {"font": "Arial", "size": 72, "primary": "&H00FFFFFF", "outline_col": "&H00000000",
				"back": "&H80000000", "border": 1, "outline": 4, "shadow": 2, "margin_v": 72},
}
# Readable ASS BGR colors (&H00BBGGRR) for speaker-colored subtitles
SPEAKER_ASS_COLORS = ["&H008EF7FF", "&H00A3F5B7", "&H00FFCE96", "&H00C9B8FF", "&H009CE2FF", "&H00FFB5E8"]


def _ass_time(t: float) -> str:
	cs = int(round(t * 100))
	return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _format_segment_text(seg: dict, speakers: bool, bilingual: bool) -> str:
	prefix = f"[{seg['speaker']}] " if speakers and seg.get("speaker") else ""
	main = prefix + " ".join(seg["text"].split())
	if bilingual and seg.get("translation"):
		return main + "\n" + " ".join(str(seg["translation"]).split())
	return main


def export(project: dict, fmt: str, speakers: bool = False, max_len: int = 42, style: str = "default",
		   position: str = "bottom", font_size: Optional[int] = None, speaker_colors: bool = False,
		   bilingual: bool = False, play_res: tuple[int, int] = (1920, 1080)) -> str:
	"""Render the project's segments as srt, vtt, ass, txt or json."""
	segs = [s for s in project["segments"] if s["text"].strip() and s["end"] > s["start"]]
	if fmt == "json":
		return json.dumps({"language": project.get("language", "en"), "segments": segs}, ensure_ascii=False, indent=2)
	if fmt == "txt":
		lines = []
		for s in segs:
			row = (f"[{float_to_time_str(s['start'])} - {float_to_time_str(s['end'])}] "
				   + (f"{s['speaker']}: " if speakers and s.get("speaker") else "") + s["text"])
			if bilingual and s.get("translation"):
				row += f"\n  -> {s['translation']}"
			lines.append(row)
		return "\n\n".join(lines)
	labelled = [{**s, "text": _format_segment_text(s, speakers, bilingual)} for s in segs]
	subs = alignments2subtitles(labelled, max_line_length=max_len)
	if fmt == "srt":
		return "".join(f"{s['number']}\n{s['start']} --> {s['end']}\n{s['text']}\n\n" for s in subs)
	if fmt == "vtt":
		return "WEBVTT\n\n" + "".join(
			f"{s['start'].replace(',', '.')} --> {s['end'].replace(',', '.')}\n{s['text']}\n\n" for s in subs)
	if fmt == "ass":
		cfg = dict(ASS_STYLES.get(style, ASS_STYLES["default"]))
		w, h = play_res
		# Scale font gently for portrait / smaller videos while honoring explicit font_size
		scale = min(w, h) / 1080.0
		size = int(font_size) if font_size else max(28, int(round(cfg["size"] * max(0.75, min(scale, 1.25)))))
		align = 8 if position == "top" else 2
		margin_x = max(40, int(round(w * 0.04)))
		margin_v = max(36, int(round(cfg["margin_v"] * (h / 1080.0))))
		styles = [
			f"Style: Default,{cfg['font']},{size},{cfg['primary']},&H000000FF,{cfg['outline_col']},{cfg['back']},"
			f"0,0,0,0,100,100,0,0,{cfg['border']},{cfg['outline']},{cfg['shadow']},{align},{margin_x},{margin_x},{margin_v},1"
		]
		if bilingual:
			tr_size = max(24, int(round(size * 0.88)))
			styles.append(
				f"Style: Translation,{cfg['font']},{tr_size},&H008EF7FF,&H000000FF,{cfg['outline_col']},{cfg['back']},"
				f"0,1,0,0,100,100,0,0,{cfg['border']},{cfg['outline']},{cfg['shadow']},{align},{margin_x},{margin_x},{margin_v},1"
			)
		spk_order = list(dict.fromkeys(s["speaker"] for s in segs if s.get("speaker")))
		head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\nWrapStyle: 2\n\n[V4+ Styles]\n"
				"Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
				"Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
				"MarginR, MarginV, Encoding\n" + "\n".join(styles) + "\n\n[Events]\n"
				"Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
		events = []
		for s, s2 in zip(segs, subs):
			clean_txt = s2["text"].replace("{", "(").replace("}", ")")
			if bilingual and s.get("translation"):
				parts = clean_txt.split("\n", 1)
				if len(parts) == 2:
					clean_txt = parts[0] + r"\N{\rTranslation}" + parts[1].replace("\n", r"\N")
				else:
					clean_txt = clean_txt.replace("\n", r"\N")
			else:
				clean_txt = clean_txt.replace("\n", r"\N")
			if speaker_colors and s.get("speaker") in spk_order:
				col = SPEAKER_ASS_COLORS[spk_order.index(s["speaker"]) % len(SPEAKER_ASS_COLORS)]
				clean_txt = f"{{\\c{col}}}" + clean_txt
			events.append(f"Dialogue: 0,{_ass_time(s['start'])},{_ass_time(s['end'])},Default,,0,0,0,,{clean_txt}\n")
		return head + "".join(events)
	raise HTTPException(400, f"Unknown format {fmt}")


# ---------- routes ----------

def attach(app: FastAPI) -> None:
	"""Mount the editor page and its API on Gradio's FastAPI app."""

	@app.get("/editor")
	def page():
		return FileResponse(PAGE, media_type="text/html")

	@app.get("/editor/logo.svg")
	def logo_route():
		return FileResponse(LOGO, media_type="image/svg+xml")

	@app.get("/editor/api/projects")
	def projects():
		return list_projects()

	@app.get("/editor/api/glossary")
	def get_glossary():
		return read_glossary()

	@app.put("/editor/api/glossary")
	def put_glossary(items: list = Body(...)):
		write_glossary(items)
		return {"ok": True}

	@app.post("/editor/api/glossary/add")
	def add_glossary(body: dict = Body(...)):
		heard, correct = str(body.get("from", "")).strip(), str(body.get("to", "")).strip()
		if not heard or not correct:
			raise HTTPException(400, "Both the heard and the correct spelling are needed")
		return add_glossary_term(heard, correct)

	@app.get("/editor/api/p/{pid}")
	def get_project(pid: str):
		p = _load(pid)
		return {k: p[k] for k in ("id", "name", "has_video", "language", "duration", "segments", "updated")} | {
			"align_langs": ALIGN_LANGS, "has_parakeet": HAS_NEMO}

	@app.put("/editor/api/p/{pid}")
	def put_project(pid: str, body: dict = Body(...)):
		p = _load(pid)
		if not isinstance(body.get("segments"), list):
			raise HTTPException(400, "segments must be a list")
		p["segments"] = _clean_segments(body["segments"])
		if body.get("language") in ALIGN_LANGS:
			p["language"] = body["language"]
		_save(p)
		return {"updated": p["updated"]}

	@app.patch("/editor/api/p/{pid}")
	def patch_project(pid: str, body: dict = Body(...)):
		return rename_project(pid, str(body.get("name", "")))

	@app.delete("/editor/api/p/{pid}")
	def del_project(pid: str):
		delete_project(pid)
		return {"ok": True}

	@app.get("/editor/api/p/{pid}/media")
	def media(pid: str):
		return FileResponse(_load(pid)["preview"])  # supports Range requests, so seeking works

	@app.get("/editor/api/p/{pid}/peaks")
	def peaks(pid: str):
		return FileResponse(_dir(pid) / "peaks.json")

	@app.post("/editor/api/p/{pid}/align")
	def align(pid: str, body: dict = Body(...)):
		p = _load(pid)
		language = body.get("language") if body.get("language") in ALIGN_LANGS else p["language"]
		with _gpu_lock:
			audio = _audio(p)
			return [_align_one(s, audio, language) for s in _clean_segments(body.get("segments", []))]

	@app.post("/editor/api/p/{pid}/align-script")
	def align_script(pid: str, body: dict = Body(...)):
		p = _load(pid)
		text = str(body.get("text", "")).strip()
		if not text:
			raise HTTPException(400, "Script text is empty")
		language = body.get("language") if body.get("language") in ALIGN_LANGS else p["language"]
		with _gpu_lock:
			audio = _audio(p)
			dur = len(audio) / SAMPLE_RATE
			dev = ALIGN_DEVICE
			try:
				model, meta = REGISTRY.get_align(language, dev)
				res = whisperx.align([{"start": 0.0, "end": dur, "text": text}], model, meta, audio, dev)
			except (NotImplementedError, RuntimeError):
				if dev != "mps":
					raise
				model, meta = REGISTRY.get_align(language, "cpu")
				res = whisperx.align([{"start": 0.0, "end": dur, "text": text}], model, meta, audio, "cpu")
		segs = resegment(_clean_segments(res["segments"]))
		return segs

	@app.post("/editor/api/p/{pid}/transcribe")
	def transcribe(pid: str, body: dict = Body(...)):
		p = _load(pid)
		start, end = float(body["start"]), float(body["end"])
		if not 0 <= start < end:
			raise HTTPException(400, "Invalid time range")
		task = "translate" if body.get("task") == "translate" else "transcribe"
		with _gpu_lock:
			clip = _audio(p)[int(start * SAMPLE_RATE): int(end * SAMPLE_RATE)]
			text = _run_asr_clip(clip, str(body.get("model", "large-v3")), p["language"], glossary_hint(), task=task)
		return {"text": text}

	@app.post("/editor/api/p/{pid}/translate")
	def translate_lines(pid: str, body: dict = Body(...)):
		p = _load(pid)
		model_name = str(body.get("model", "large-v3-turbo"))
		if "parakeet" in model_name.lower():
			model_name = "large-v3-turbo"
		segs = _clean_segments(body.get("segments", p["segments"]))
		with _gpu_lock:
			audio = _audio(p)
			out = []
			for s in segs:
				if s["end"] > s["start"] and s["text"].strip():
					clip = audio[int(s["start"] * SAMPLE_RATE): int(s["end"] * SAMPLE_RATE)]
					tr = _run_asr_clip(clip, model_name, p["language"], glossary_hint(), task="translate")
					out.append({**s, "translation": tr} if tr else s)
				else:
					out.append(s)
		return out

	@app.post("/editor/api/p/{pid}/diarize")
	def diarize(pid: str, body: dict = Body(default={})):
		p = _load(pid)
		return diarize_segments(_audio(p), body.get("segments", p["segments"]),
								min_speakers=body.get("min_speakers"), max_speakers=body.get("max_speakers"))

	@app.post("/editor/api/fillers")
	def fillers_route(body: dict = Body(...)):
		return remove_fillers(_clean_segments(body.get("segments", [])), str(body.get("language", "")))

	@app.post("/editor/api/resegment")
	def resegment_route(body: dict = Body(...)):
		max_chars = max(20, min(int(body.get("max_chars", 84)), 400))
		return resegment(_clean_segments(body.get("segments", [])), max_chars, float(body.get("max_dur", 7.0)))

	@app.post("/editor/api/shift")
	def shift_route(body: dict = Body(...)):
		offset = float(body.get("offset", 0.0))
		from_index = max(0, int(body.get("from_index", 0)))
		return shift_segments(_clean_segments(body.get("segments", [])), offset, from_index)

	@app.get("/editor/api/p/{pid}/export")
	def export_file(pid: str, fmt: str = "srt", speakers: bool = False, max_len: int = 42, style: str = "default",
					position: str = "bottom", font_size: Optional[int] = None, speaker_colors: bool = False,
					bilingual: bool = False):
		p = _load(pid)
		name = Path(p["name"]).stem + "." + fmt
		body = export(p, fmt, speakers=speakers, max_len=max(10, min(max_len, 200)), style=style,
					  position=position, font_size=font_size, speaker_colors=speaker_colors, bilingual=bilingual)
		return Response(body, media_type="text/plain; charset=utf-8",
						headers={"Content-Disposition": _content_disposition(name)})

	@app.post("/editor/api/p/{pid}/burn")
	def burn(pid: str, speakers: bool = False, max_len: int = 42, style: str = "default",
			 position: str = "bottom", font_size: Optional[int] = None, speaker_colors: bool = False,
			 bilingual: bool = False):
		out = burn_file(pid, speakers=speakers, max_len=max_len, style=style, position=position,
						font_size=font_size, speaker_colors=speaker_colors, bilingual=bilingual)
		return FileResponse(out, headers={"Content-Disposition": _content_disposition(out.name)})

	@app.post("/editor/api/p/{pid}/mux")
	def mux(pid: str, speakers: bool = False, max_len: int = 42, container: str = "mp4", bilingual: bool = False):
		out = mux_file(pid, speakers=speakers, max_len=max_len, container=container, bilingual=bilingual)
		return FileResponse(out, headers={"Content-Disposition": _content_disposition(out.name)})

	@app.get("/editor/api/p/{pid}/shots")
	def shots_cached(pid: str):
		f = _dir(pid) / "shots.json"
		return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []

	@app.post("/editor/api/p/{pid}/shots")
	def shots_snap(pid: str, body: dict = Body(...)):
		p, f = _load(pid), _dir(pid) / "shots.json"
		if not p["has_video"]:
			raise HTTPException(400, "This project has no video, so no shot changes")
		if not f.exists():
			f.write_text(json.dumps(detect_shots(p["media"])), encoding="utf-8")
		shots = json.loads(f.read_text(encoding="utf-8"))
		segments, changed = snap_to_shots(_clean_segments(body.get("segments", [])), shots)
		return {"shots": shots, "segments": segments, "changed": changed}
