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
import threading
import time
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
from .models import HAS_NEMO, cuda_usable, load_align_model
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
# absolute, because burn() runs ffmpeg from inside the project folder (relative PATH entries would break)
FFMPEG = os.path.abspath(shutil.which("ffmpeg") or "ffmpeg")

_gpu_lock = threading.Lock()  # one model job at a time
# shortcut: one cached audio / ASR model, align models cached per language (duplicates main tab's
# models in memory); fine for a single-user desktop tool, use a shared model registry if memory gets tight
_cache: dict[str, Any] = {"audio": (None, None), "asr": (None, None), "align": {}}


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
	tmp = path.with_suffix(".tmp")
	tmp.write_text(json.dumps(project, ensure_ascii=False), encoding="utf-8")
	os.replace(tmp, path)  # atomic, so a crash mid-save never corrupts the project


def _clean_segments(segments: list) -> list[dict]:
	"""Keep only the fields the editor uses, with valid types (also the trust boundary for PUT)."""
	out = []
	for s in segments:
		start, end = float(s.get("start", 0) or 0), float(s.get("end", 0) or 0)
		seg = {"start": round(start, 3), "end": round(end, 3), "text": str(s.get("text", "")).strip()}
		if s.get("speaker"):
			seg["speaker"] = str(s["speaker"])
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


def import_subtitles(path: str) -> tuple[list[dict], Optional[str]]:
	"""Read .srt/.vtt or a whisperx/app timestamps .json into segments (+ language if known)."""
	if path.lower().endswith(".json"):
		data = json.loads(Path(path).read_text(encoding="utf-8"))
		return _clean_segments(data.get("segments", [])), data.get("language")
	return [{"start": _time(s), "end": _time(e), "text": t, "words": []} for s, e, t in srt_to_rows(path)], None


def _probe(media: str) -> tuple[str, str]:
	"""(video codec, audio codec) of a media file, '' when absent."""
	def codec(stream: str) -> str:
		r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
							"stream=codec_name", "-of", "csv=p=0", media], capture_output=True, text=True)
		return r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
	return codec("v:0"), codec("a:0")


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
	subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", media, *cmd, str(out)], check=True)
	return str(out), has_video


def _audio(project: dict) -> np.ndarray:
	"""16 kHz mono audio of the project's media (last one cached)."""
	key, audio = _cache["audio"]
	if key != project["media"]:
		audio = whisperx.load_audio(project["media"])
		_cache["audio"] = (project["media"], audio)
	return audio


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
	(folder / "peaks.json").write_text(json.dumps({"rate": PEAKS_PER_SEC, "data": peaks.tolist()}))
	_save(project)
	return pid


def list_projects() -> list[dict]:
	"""Projects, most recently edited first."""
	out = []
	for f in PROJECTS.glob("*/project.json"):
		try:
			p = json.loads(f.read_text(encoding="utf-8"))
			out.append({"id": p["id"], "name": p["name"], "updated": p.get("updated", 0), "lines": len(p["segments"]),
						"duration": p.get("duration", 0), "language": p.get("language", "")})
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
	r = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", media, "-an", "-sn", "-vf",
						f"scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
					   capture_output=True, text=True)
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


def burn_file(pid: str, speakers: bool = False, max_len: int = 42) -> Path:
	"""Render the project's video with its subtitles burned in (ffmpeg + libass); returns the MP4."""
	p, folder = _load(pid), _dir(pid)
	if not p["has_video"]:
		raise HTTPException(400, "This project has no video to burn subtitles into")
	(folder / "burn.ass").write_text(export(p, "ass", speakers, max_len), encoding="utf-8")
	out = folder / (Path(p["name"]).stem + "_subtitled.mp4")
	# relative filter path + cwd avoids escaping the project path inside the ffmpeg filter syntax
	r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", p["media"], "-vf", "ass=burn.ass",
						"-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", out.name],
					   cwd=folder, capture_output=True, text=True)
	if r.returncode:
		raise HTTPException(500, r.stderr[-500:])
	return out


def export_many(pids: list[str], formats: list[str], speakers: bool = False, max_len: int = 42,
				burn: bool = False) -> Path:
	"""Export several projects into one zip (subtitle files, and burned-in videos when asked).

	Parameters:
		pids (list[str]): Project ids.
		formats (list[str]): Any of srt, vtt, ass, txt, json.
		speakers (bool): Prefix lines with speaker names.
		max_len (int): Characters per subtitle line.
		burn (bool): Also add an MP4 with burned-in subtitles for each video project.

	Returns:
		Path: The zip, in outputs/exports.
	"""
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
				z.writestr(f"{stem}.{fmt}", export(p, fmt, speakers, max_len))
			if burn and p["has_video"]:
				z.write(burn_file(pid, speakers, max_len), f"{stem}_subtitled.mp4", compress_type=zipfile.ZIP_STORED)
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
	path = glossary_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
	tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
	os.replace(tmp, path)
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
	"""Add or update one correction, re-reading the file first so terms others added meanwhile are kept.

	shortcut: read-modify-write without a file lock; two people adding in the same instant can lose one
	term. Fine for a team glossary; use a lock file if it ever gets busy.
	"""
	items = [g for g in read_glossary() if g.get("from", "").strip().lower() != heard.strip().lower()]
	return write_glossary(items + [{"from": heard, "to": correct}])


def glossary_hint(limit: int = 40) -> str:
	"""Glossary target terms as comma-separated hint words (Whisper and Parakeet), the newest first.

	Capped because Whisper's prompt holds about 220 tokens; Parakeet would take more.
	"""
	terms = list(dict.fromkeys(g["to"] for g in reversed(read_glossary()) if g.get("to")))
	return ", ".join(terms[:limit])


# ---------- models ----------

def _align_one(seg: dict, audio: np.ndarray, language: str) -> dict:
	"""Word timestamps for one segment (whisperx may split it into sentences; merge them back)."""
	model, meta = _align_model(language)
	if not seg["text"].strip() or seg["end"] <= seg["start"]:
		return {**seg, "words": [], "stale": False}
	res = whisperx.align([{"start": seg["start"], "end": seg["end"], "text": seg["text"]}], model, meta, audio, DEVICE)
	words = [w for s in res["segments"] for w in s.get("words", [])]
	return {**seg, "words": _clean_segments([{"words": words}])[0]["words"], "stale": False}


def _align_model(language: str):
	"""Cached alignment model per language."""
	if language not in _cache["align"]:
		_cache["align"][language] = load_align_model(language, DEVICE)
	return _cache["align"][language]


def _asr(name: str, language: Optional[str], hint: str):
	"""Cached ASR model for re-transcribing single lines."""
	key = (name, language, hint)
	if _cache["asr"][0] != key:
		_cache["asr"] = (None, None)
		if DEVICE == "cuda":
			torch.cuda.empty_cache()
		if "parakeet" in name:
			from .models import load_parakeet_model
			model = load_parakeet_model(name, DEVICE)
			model.set_hints(hint)
		else:
			model = whisperx.load_model(name, DEVICE, compute_type="float16" if DEVICE == "cuda" else "int8",
										language=language, download_root=str(MODELS_DIR / "whisperx"),
										asr_options={"hotwords": hint or None, "initial_prompt": hint or None})
		_cache["asr"] = (key, model)
	return _cache["asr"][1]


# ---------- export ----------

def _ass_time(t: float) -> str:
	cs = int(round(t * 100))
	return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def export(project: dict, fmt: str, speakers: bool = False, max_len: int = 42) -> str:
	"""Render the project's segments as srt, vtt, ass, txt or json."""
	segs = [s for s in project["segments"] if s["text"].strip() and s["end"] > s["start"]]
	if fmt == "json":
		return json.dumps({"language": project["language"], "segments": segs}, ensure_ascii=False, indent=2)
	if fmt == "txt":
		return "\n\n".join(
			f"[{float_to_time_str(s['start'])} - {float_to_time_str(s['end'])}] "
			+ (f"{s['speaker']}: " if speakers and s.get("speaker") else "") + s["text"] for s in segs)
	labelled = [{**s, "text": (f"[{s['speaker']}] " if speakers and s.get("speaker") else "") + " ".join(s["text"].split())}
				for s in segs]
	subs = alignments2subtitles(labelled, max_line_length=max_len)
	if fmt == "srt":
		return "".join(f"{s['number']}\n{s['start']} --> {s['end']}\n{s['text']}\n\n" for s in subs)
	if fmt == "vtt":
		return "WEBVTT\n\n" + "".join(
			f"{s['start'].replace(',', '.')} --> {s['end'].replace(',', '.')}\n{s['text']}\n\n" for s in subs)
	if fmt == "ass":
		head = ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 2\n\n[V4+ Styles]\n"
				"Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
				"Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
				"MarginR, MarginV, Encoding\nStyle: Default,Arial,56,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,"
				"100,100,0,0,1,3,1,2,80,80,60,1\n\n[Events]\n"
				"Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
		return head + "".join(
			f"Dialogue: 0,{_ass_time(s['start'])},{_ass_time(s['end'])},Default,,0,0,0,,"
			+ s2["text"].replace("{", "(").replace("}", ")").replace("\n", "\\N") + "\n"
			for s, s2 in zip(labelled, subs))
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

	@app.post("/editor/api/p/{pid}/transcribe")
	def transcribe(pid: str, body: dict = Body(...)):
		p = _load(pid)
		start, end = float(body["start"]), float(body["end"])
		if not 0 <= start < end:
			raise HTTPException(400, "Invalid time range")
		with _gpu_lock:
			clip = _audio(p)[int(start * SAMPLE_RATE): int(end * SAMPLE_RATE)]
			model = _asr(str(body.get("model", "large-v3")), p["language"], glossary_hint())
			if hasattr(model, "_transcribe_segments"):  # Parakeet
				_align_model(p["language"])  # load before NeMo runs (see models.load_align_model)
				text = model._transcribe_segments([clip], None)[0]
			else:
				text = " ".join(s["text"].strip() for s in model.transcribe(clip, batch_size=1, language=p["language"])["segments"])
		return {"text": text.strip()}

	@app.post("/editor/api/p/{pid}/diarize")
	def diarize(pid: str, body: dict = Body(default={})):
		p = _load(pid)
		problem = diarization_access()
		if problem:
			raise HTTPException(400, problem)
		from whisperx.diarize import DiarizationPipeline
		with _gpu_lock:
			pipe = DiarizationPipeline(model_name=DIARIZATION_MODEL, token=huggingface_hub.get_token(), device=DEVICE)
			turns = pipe(_audio(p), min_speakers=body.get("min_speakers"), max_speakers=body.get("max_speakers"))
			del pipe
		segs = _clean_segments(body.get("segments", p["segments"]))
		result = whisperx.assign_word_speakers(turns, {"segments": [dict(s) for s in segs]})
		return _clean_segments(result["segments"])

	@app.post("/editor/api/fillers")
	def fillers_route(body: dict = Body(...)):
		return remove_fillers(_clean_segments(body.get("segments", [])), str(body.get("language", "")))

	@app.post("/editor/api/resegment")
	def resegment_route(body: dict = Body(...)):
		max_chars = max(20, min(int(body.get("max_chars", 84)), 400))
		return resegment(_clean_segments(body.get("segments", [])), max_chars, float(body.get("max_dur", 7.0)))

	@app.get("/editor/api/p/{pid}/export")
	def export_file(pid: str, fmt: str = "srt", speakers: bool = False, max_len: int = 42):
		p = _load(pid)
		name = Path(p["name"]).stem + "." + fmt
		return Response(export(p, fmt, speakers, max(10, min(max_len, 200))), media_type="text/plain; charset=utf-8",
						headers={"Content-Disposition": f'attachment; filename="{name}"'})

	@app.post("/editor/api/p/{pid}/burn")
	def burn(pid: str, speakers: bool = False, max_len: int = 42):
		out = burn_file(pid, speakers, max_len)
		return FileResponse(out, filename=out.name)

	@app.get("/editor/api/p/{pid}/shots")
	def shots_cached(pid: str):
		f = _dir(pid) / "shots.json"
		return json.loads(f.read_text()) if f.exists() else []

	@app.post("/editor/api/p/{pid}/shots")
	def shots_snap(pid: str, body: dict = Body(...)):
		p, f = _load(pid), _dir(pid) / "shots.json"
		if not p["has_video"]:
			raise HTTPException(400, "This project has no video, so no shot changes")
		if not f.exists():
			f.write_text(json.dumps(detect_shots(p["media"])))
		shots = json.loads(f.read_text())
		segments, changed = snap_to_shots(_clean_segments(body.get("segments", [])), shots)
		return {"shots": shots, "segments": segments, "changed": changed}
