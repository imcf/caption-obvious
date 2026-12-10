"""
Gradio interface: one Transcribe screen (any model from one menu), Projects and Settings,
plus the subtitle editor mounted at /editor.
"""
import os
import sys

_stdout = sys.stdout
with open(os.devnull, "w", encoding="utf-8") as _devnull:
	sys.stdout = _devnull  # silence import-time noise from gradio/torch/whisperx
	try:
		import gradio as gr
		import huggingface_hub
		import torch
		import whisperx
	finally:
		sys.stdout = _stdout

import argparse
import base64
import gc
import html
import re
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from pathlib import Path

from . import editor as editor_api
from .config import LANG, LANG_DICT, MODELS_DIR, MSG, read_config_value, write_config_value
from .models import (DEFAULT_DOWNLOADS, HAS_MLX, HAS_NEMO, LANG_CODES, MlxWhisperModel, PARAKEET, REGISTRY,
					 cuda_usable, download_models, load_custom_model, load_parakeet_model, mps_usable, torch_device)
from .utils import create_save_folder, format_alignments, list_models

SAMPLE_RATE = 16000
ALIGN_LANGS = editor_api.ALIGN_LANGS
# languages Parakeet TDT 0.6B v3 was trained on
PARAKEET_LANGS = {"bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl",
				  "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"}
CODE_TO_NAME = {}
for _name, _code in LANG_CODES.items():
	CODE_TO_NAME.setdefault(_code, _name)
LANGUAGE_CHOICES = [("Detect automatically", "auto")] + sorted(
	((n.title(), c) for c, n in CODE_TO_NAME.items()), key=lambda x: x[0])
example_path = Path("examples") / "coffe_break_example.mp3"  # shown as an example when present
MEDIA_TYPES = [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".mkv", ".mov", ".avi", ".webm"]


# ---------- hardware and smart defaults ----------

def detect_hardware() -> dict:
	"""
	GPU name/memory and the defaults that suit it (model, batch size, keep models loaded).
	"""
	if torch.cuda.is_available() and not cuda_usable():
		name = torch.cuda.get_device_name(0)
		print(f"{name} is too old for this PyTorch build (needs Volta / RTX 20xx or newer), using the CPU", flush=True)
		return {"device": "cpu", "label": f"{name} unsupported · CPU", "vram": 0,
				"model": "base", "batch": 4, "keep_loaded": True}
	if torch.cuda.is_available():
		props = torch.cuda.get_device_properties(0)
		vram = props.total_memory / 1024 ** 3
		return {"device": "gpu", "label": f"{props.name} · {vram:.0f} GB", "vram": vram,
				"model": "large-v3-turbo" if vram >= 6 else "small",
				"batch": 16 if vram >= 10 else 8 if vram >= 6 else 4,
				"keep_loaded": vram >= 10}
	mac = sys.platform == "darwin"
	if mac and (HAS_MLX or mps_usable()):
		accel = "Apple Silicon · MLX" if HAS_MLX else "Apple Silicon · MPS"
		return {"device": "cpu", "label": accel, "vram": 0,
				"model": "large-v3-turbo" if HAS_MLX else "base", "batch": 4, "keep_loaded": True}
	return {"device": "cpu", "label": "Apple Silicon CPU" if mac else "CPU only", "vram": 0,
			"model": "base", "batch": 4, "keep_loaded": True}


HW = detect_hardware()


def model_choices() -> list[tuple[str, str]]:
	"""Every model the app can run, for the single model menu."""
	choices = [
		("Whisper large-v3 turbo · fast and accurate", "large-v3-turbo"),
		("Whisper large-v3 · most accurate", "large-v3"),
		("Whisper medium", "medium"),
		("Whisper small", "small"),
		("Whisper base · fast", "base"),
		("Whisper tiny · fastest", "tiny"),
	]
	if HAS_NEMO:
		choices.insert(1, ("Parakeet v3 · 25 European languages, very fast", PARAKEET))
	choices += [(f"{m} · Hugging Face", m) for m in list_models() if m != PARAKEET]
	return choices


def model_kind(model: str) -> str:
	"""'parakeet', 'hf' (a Hugging Face Whisper id) or 'whisper' (a faster-whisper size)."""
	if "parakeet" in model.lower():
		return "parakeet"
	return "hf" if "/" in model else "whisper"


# ---------- model management (shared with editor via REGISTRY) ----------

_cancel_event = threading.Event()


class CancelledError(Exception):
	"""Raised when the user cancels an in-progress batch transcription."""


def request_cancel() -> None:
	"""Signal the active transcription batch to stop as soon as possible."""
	_cancel_event.set()
	gr.Info("Cancelling after the current step...")


def _check_cancel() -> None:
	if _cancel_event.is_set():
		raise CancelledError("Cancelled by user")


def save_hf_token(token: str) -> tuple[str, str]:
	"""Store a Hugging Face token (when given) and report whether speaker detection can run.

	Parameters:
		token (str): Token pasted in Settings, or "" to only check.

	Returns:
		tuple[str, str]: Status message, and "" to clear the token field.
	"""
	if not editor_api.ALLOW_LOCAL_PATHS:
		return "Not available on a shared link.", ""
	token = (token or "").strip()
	if token:
		try:
			huggingface_hub.login(token=token, add_to_git_credential=False)
		except Exception as e:  # noqa: BLE001 - invalid token or no connection
			return f"Could not save the token: {_short_error(e)}", ""
	return editor_api.diarization_access() or "Speaker detection is ready.", ""


def glossary_status() -> str:
	"""Which glossary file is in use and how many terms it has."""
	n = len(editor_api.read_glossary())
	env = " (set by `CAPTION_OBVIOUS_GLOSSARY`)" if os.environ.get("CAPTION_OBVIOUS_GLOSSARY") else ""
	return f"Using `{editor_api.glossary_path().resolve()}`{env} · {n} term{'' if n == 1 else 's'}."


def switch_glossary(path: str) -> tuple[str, str, str]:
	"""Use another glossary file (e.g. a shared one); returns the status, the new hint words and the path."""
	if not editor_api.ALLOW_LOCAL_PATHS:
		raise gr.Error("Not available on a shared link.")
	gr.Info(editor_api.use_glossary_file(path or ""))
	return glossary_status(), editor_api.glossary_hint(), str(editor_api.glossary_path())


def import_glossary(file: str) -> tuple[str, str, None]:
	"""Merge the terms of an uploaded glossary (JSON or a CSV/TSV table) into the current one."""
	if not file:
		raise gr.Error("Choose a glossary file first.")
	try:
		terms = editor_api.parse_glossary(Path(file).read_text(encoding="utf-8"))
	except (OSError, UnicodeDecodeError) as e:
		raise gr.Error(f"Could not read the file: {e}") from e
	if not terms:
		raise gr.Error("No terms found. Use JSON, or a table with the heard and the correct spelling in its "
					   "first two columns.")
	added, updated = editor_api.merge_glossary(terms)
	gr.Info(f"{added} term{'' if added == 1 else 's'} added, {updated} updated.")
	return glossary_status(), editor_api.glossary_hint(), None


def download_glossary() -> str:
	"""The glossary as a CSV file (opens in spreadsheets; Import reads it back)."""
	folder = Path("outputs") / "exports"
	folder.mkdir(parents=True, exist_ok=True)
	path = folder / "glossary.csv"
	path.write_text(editor_api.glossary_csv(), encoding="utf-8-sig")  # BOM: Excel reads UTF-8 correctly
	return str(path)


def release_models() -> str:
	"""Free every loaded model (GPU/MPS memory too) across both the app and the subtitle editor."""
	REGISTRY.release_all()
	return "Models released from memory."


def _load_asr(model: str, device: str, compute: str, beam_size: int, hint: str):
	"""Load (or reuse) the speech-recognition model from the shared registry."""
	kind = model_kind(model)
	if kind == "whisper" and device == "cpu" and HAS_MLX:
		key = (model, "mlx", "mlx", 1, hint)
		if REGISTRY.asr_model is not None and REGISTRY.asr_key == key:
			return REGISTRY.asr_model
		REGISTRY.asr_model = MlxWhisperModel(model, initial_prompt=hint)
		REGISTRY.asr_key = key
		return REGISTRY.asr_model
	if compute == "auto":
		compute = {"whisper": "float16" if device == "cuda" else "int8",
				   "hf": "float16" if device == "cuda" else "float32"}.get(kind, "float32")
	if device == "cpu" and compute == "float16":
		compute = "int8" if kind == "whisper" else "float32"  # half precision is slow or unsupported on CPU
	if kind == "hf" and compute.startswith("int8"):
		compute = "float16" if device == "cuda" else "float32"
	# PyTorch models (Parakeet / HF Whisper) can use MPS on Apple Silicon when CPU was selected
	pt_dev = torch_device() if device == "cpu" and mps_usable() else device
	load_dev = pt_dev if kind in ("parakeet", "hf") else device
	key = (model, load_dev, compute, beam_size, hint if kind == "whisper" else "")
	if REGISTRY.asr_model is not None and REGISTRY.asr_key == key:
		if kind == "parakeet":
			REGISTRY.asr_model.set_hints(hint)  # Parakeet changes hints in place, no reload
		return REGISTRY.asr_model
	REGISTRY.asr_model = None
	REGISTRY.asr_key = None
	gc.collect()
	if kind == "whisper":
		asr = whisperx.load_model(model, load_dev, compute_type=compute, download_root=str(MODELS_DIR / "whisperx"),
								  asr_options={"beam_size": beam_size, "hotwords": hint or None,
											   "initial_prompt": hint or None})
	elif kind == "parakeet":
		asr = load_parakeet_model(model, load_dev)
		asr.set_hints(hint)
	else:
		asr = load_custom_model(model, load_dev, compute_type=compute, beam_size=beam_size,
								download_root=str(MODELS_DIR / "custom"))
	REGISTRY.asr_model = asr
	REGISTRY.asr_key = key
	return asr


def detect_language(audio, device: str) -> tuple[str, float]:
	"""Language of the first 30 s with Whisper tiny (for Parakeet, which has no language detection)."""
	if REGISTRY.lid is None:
		from faster_whisper import WhisperModel
		REGISTRY.lid = WhisperModel("tiny", device=device, compute_type="float16" if device == "cuda" else "int8",
									download_root=str(MODELS_DIR / "whisperx"))
	lang, prob, _ = REGISTRY.lid.detect_language(audio[: 30 * SAMPLE_RATE])
	return lang, prob


def _align(segments, audio, lang: str, device: str):
	"""Word timestamps, reusing the alignment model when the language is unchanged (falls back from MPS to CPU)."""
	align_dev = torch_device() if device == "cpu" and mps_usable() else device
	try:
		model, meta = REGISTRY.get_align(lang, align_dev)
		return whisperx.align(segments, model, meta, audio, align_dev, return_char_alignments=False)
	except (NotImplementedError, RuntimeError):
		if align_dev != "mps":
			raise
		model, meta = REGISTRY.get_align(lang, "cpu")
		return whisperx.align(segments, model, meta, audio, "cpu", return_char_alignments=False)


def _ensure_align(lang: str, device: str) -> None:
	"""Load the alignment model for a language unless it is already loaded."""
	align_dev = torch_device() if device == "cpu" and mps_usable() else device
	REGISTRY.get_align(lang, align_dev)


# ---------- transcription ----------

def _clock(seconds: float) -> str:
	m, s = divmod(int(round(seconds)), 60)
	h, m = divmod(m, 60)
	return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _media_list(media_files, media_path: str) -> list[tuple[str, bool]]:
	"""
	Files to transcribe as (path, uploaded): uploads, plus paths typed one per line (a folder means every
	audio/video file in it). Uploaded files are copied into editor projects; files on disk are used in place.
	"""
	items = [(f, True) for f in (media_files or [])]
	paths = [p.strip().strip('"') for p in (media_path or "").splitlines() if p.strip()]
	if paths and not editor_api.ALLOW_LOCAL_PATHS:
		raise gr.Error("Opening files by path is turned off while the app is shared.")
	for p in paths:
		if os.path.isdir(p):
			items += [(str(f), False) for f in sorted(Path(p).iterdir()) if f.suffix.lower() in MEDIA_TYPES]
		elif os.path.isfile(p):
			items.append((p, False))
		else:
			raise gr.Error(f"Not found: {p}")
	if not items:
		raise gr.Error("Choose one or more files to transcribe, or enter a file or folder path.")
	return items


def _short_error(e: Exception) -> str:
	"""One readable line for an error (ffmpeg failures otherwise show its whole build banner)."""
	text = str(e)
	if "Failed to load audio" in text:
		return "not a readable audio or video file"
	lines = [line.strip() for line in text.splitlines() if line.strip()]
	return (lines[-1] if lines else type(e).__name__)[:200]


def _stream_text(asr, kind: str, sink):
	"""Hand each piece of text to sink as the model produces it; returns a function that undoes this."""
	if isinstance(asr, MlxWhisperModel):
		return lambda: None
	name = "__call__" if kind == "whisper" else "_transcribe_segments"
	orig = getattr(asr, name)
	if kind == "whisper":
		def wrapped(*args, **kwargs):
			for out in orig(*args, **kwargs):
				_check_cancel()
				text = out["text"]
				sink(text[0] if isinstance(text, list) else text)
				yield out
	else:
		def wrapped(segments, language, *args, **kwargs):
			_check_cancel()
			texts = orig(segments, language, *args, **kwargs)
			for text in texts:
				sink(text)
			return texts
	setattr(asr, name, wrapped)
	return lambda: asr.__dict__.pop(name, None)


def _transcribe_one(media: str, model: str, language: str, hint: str, device: str, compute: str, batch_size: int,
					chunk_size: int, beam_size: int, step, on_text=None, task: str = "transcribe",
					diarize: bool = False) -> dict:
	"""Transcribe (or translate to English) and align one file; optionally detect speakers."""
	_check_cancel()
	kind = model_kind(model)
	step(0.0, "Reading audio")
	audio = whisperx.load_audio(media)  # ffmpeg decodes video too
	duration = len(audio) / SAMPLE_RATE
	notes = []
	lang = None if language == "auto" else language
	if task == "translate" and kind == "parakeet":
		notes.append("Parakeet cannot translate to English; transcribed in the original language instead")
		task = "transcribe"
	if lang is None and kind == "parakeet":
		step(0.03, "Detecting the language")
		lang, prob = detect_language(audio, device)
		notes.append(f"detected {CODE_TO_NAME.get(lang, lang).title()} ({prob:.0%} sure)")
	if kind == "parakeet" and lang and lang not in PARAKEET_LANGS:
		notes.append(f"Parakeet was not trained on {CODE_TO_NAME.get(lang, lang).title()}; a Whisper model will do better")
	if lang:  # load alignment before the ASR model: after Parakeet runs, loading it can fail (see load_align_model)
		step(0.05, "Loading the word-alignment model")
		align_target = "en" if task == "translate" else (lang if lang in ALIGN_LANGS else "en")
		_ensure_align(align_target, device)
	_check_cancel()
	step(0.08, f"Loading {model}")
	asr = _load_asr(model, device, compute, beam_size, hint)
	step(0.15, "Translating to English" if task == "translate" else "Transcribing")
	t0 = time.time()
	undo = _stream_text(asr, kind, on_text) if on_text else None
	try:
		if kind == "whisper":
			result = asr.transcribe(audio, batch_size=batch_size, language=lang, chunk_size=chunk_size, task=task)
		else:  # custom models take language names
			result = asr.transcribe(audio, batch_size=batch_size, language=CODE_TO_NAME.get(lang) if lang else None,
									chunk_size=chunk_size, print_progress=False, task=task)
	finally:
		if undo:
			undo()
	_check_cancel()
	time_asr = time.time() - t0
	lang = result.get("language") or lang or "en"
	align_lang = "en" if task == "translate" else (lang if lang in ALIGN_LANGS else "en")
	if align_lang != lang and task != "translate":
		notes.append(f"no word-alignment model for {CODE_TO_NAME.get(lang, lang).title()}, timings use English")
	step(0.78, "Aligning words")
	t0 = time.time()
	aligned = _align(result["segments"], audio, align_lang, device)
	segments = aligned["segments"]
	if diarize:
		_check_cancel()
		problem = editor_api.diarization_access()
		if problem:
			notes.append("speaker detection skipped (set Hugging Face token in Settings)")
		else:
			step(0.88, "Detecting speakers")
			segments = editor_api.diarize_segments(audio, segments)
	return {"segments": segments, "aligned": aligned, "lang": lang, "align_lang": align_lang,
			"duration": duration, "time_asr": time_asr, "time_align": time.time() - t0, "notes": notes}


# shortcut: rough GPU memory (GB) per model incl. runtime overhead, measured loosely;
# the out-of-memory fallback below catches what these miss. Unknown (Hugging Face) models count as large.
MODEL_GB = {"tiny": 0.3, "base": 0.4, "small": 1.0, "medium": 2.2, "large-v3-turbo": 2.0, "turbo": 2.0,
			PARAKEET: 2.8}
ALIGN_GB, ITEM_GB, MARGIN_GB = 1.3, 0.2, 0.5


def fit_batch(model: str, batch_size: int, free_gb: float) -> int:
	"""Largest batch size up to batch_size whose estimate fits in free_gb, or 0 if not even 1 fits.

	Parameters:
		model (str): Model name or Hugging Face id.
		batch_size (int): The batch size asked for.
		free_gb (float): GPU memory available, in GB.

	Returns:
		int: Batch size to use, 0 meaning "use the CPU".
	"""
	fixed = MODEL_GB.get(model, 3.6) + ALIGN_GB + MARGIN_GB
	return max(0, min(batch_size, int((free_gb - fixed) / ITEM_GB)))


def _plan_gpu(model: str, batch_size: int) -> tuple[str, int, str]:
	"""Device, batch size and a note, from the GPU memory free right now (other apps may hold some)."""
	free = torch.cuda.mem_get_info()[0] / 1024 ** 3
	if REGISTRY.asr_model is not None and REGISTRY.asr_key[:2] == (model, "cuda"):  # already loaded: its memory is ours to use
		free += MODEL_GB.get(model, 3.6)
	if REGISTRY.align:
		free += ALIGN_GB
	fit = fit_batch(model, batch_size, free)
	if fit < batch_size:  # our own loaded models may be what is in the way: free them and look again
		release_models()
		free = torch.cuda.mem_get_info()[0] / 1024 ** 3
		fit = fit_batch(model, batch_size, free)
	if fit == 0:
		return "cpu", batch_size, f"only {free:.1f} GB of GPU memory free (other apps?), ran on the CPU"
	if fit < batch_size:
		return "cuda", fit, f"{free:.1f} GB of GPU memory free, used batch size {fit}"
	return "cuda", batch_size, ""


def _with_memory_fallback(media, model, language, hint, device, compute, batch_size, chunk_size, beam_size, step,
						  on_text=None, task: str = "transcribe", diarize: bool = False) -> dict:
	"""
	Run _transcribe_one; when the GPU runs out of memory, free the models and retry with half the batch size,
	down to 1, then on the CPU. What was changed is added to the file's notes.
	"""
	notes = []
	if device == "cuda":
		device, batch_size, note = _plan_gpu(model, batch_size)
		notes += [note] if note else []
	while True:
		try:
			kwargs = {"on_text": on_text}
			if task != "transcribe":
				kwargs["task"] = task
			if diarize:
				kwargs["diarize"] = diarize
			r = _transcribe_one(media, model, language, hint, device, compute, batch_size, chunk_size, beam_size, step,
								**kwargs)
			r["notes"] = notes + r["notes"]
			return r
		except Exception as e:
			if "out of memory" not in str(e).lower():
				raise
			release_models()
			if device == "cuda" and batch_size > 1:
				batch_size = max(1, batch_size // 2)
				notes.append(f"GPU memory was short, used batch size {batch_size}")
			elif device == "cuda":
				device = "cpu"
				notes.append("GPU memory was short, ran on the CPU")
			else:
				raise


def transcribe(media_files, media_path, model, language, hint, formats, device, compute, batch_size, chunk_size,
			   beam_size, keep_loaded, save_root, split_lines=True, drop_fillers=True, translate_en=False,
			   diarize=False, apply_gloss=False, progress=gr.Progress()):
	"""
	Transcribe one or many files with any model: align words, save the chosen formats and create an editor
	project per file. A failing file is reported and the others still run.
	"""
	_cancel_event.clear()
	items = _media_list(media_files, media_path)
	model = (model or HW["model"]).strip()
	device = "cuda" if device == "gpu" and HW["device"] == "gpu" else "cpu"
	task = "translate" if translate_en else "transcribe"
	for key, value in (("last_model", model), ("last_language", language), ("last_formats", formats)):
		write_config_value(key, value)  # remembered for next time
	save_dir = Path(create_save_folder(save_root.strip() or "outputs"))
	n = len(items)
	texts, stamps, files, rows = [], [], [], []
	cancelled = False
	for idx, (media, uploaded) in enumerate(items):
		if _cancel_event.is_set():
			cancelled = True
			break
		name = Path(media).name
		prefix = f"{idx + 1}/{n} {name}: " if n > 1 else ""
		step = lambda f, d, i=idx: progress((i + f) / n, desc=prefix + d)  # noqa: E731
		live: list[str] = []  # lines so far, shown while the file is transcribed
		try:
			with ThreadPoolExecutor(1) as pool:
				job = pool.submit(_with_memory_fallback, media, model, language, (hint or "").strip(), device, compute,
								  int(batch_size), int(chunk_size), int(beam_size), step, on_text=live.append,
								  task=task, diarize=bool(diarize))
				shown = 0
				while True:
					try:
						r = job.result(timeout=0.5)
						break
					except TimeoutError:
						if len(live) > shown:
							shown = len(live)
							head = f"── {name} ──\n" if n > 1 else ""
							yield ("\n\n".join(texts + [head + "\n".join(t.strip() for t in live)]),
								   gr.skip(), gr.skip(), gr.skip())
		except CancelledError:
			cancelled = True
			rows.append(f'<li class="co-fail"><b>{html.escape(name)}</b> cancelled</li>')
			break
		except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch
			print(f"Failed to transcribe {media}: {e!r}", flush=True)
			reason = _short_error(e)
			if n == 1:
				raise gr.Error(f"Could not transcribe {name}: {reason}") from e
			rows.append(f'<li class="co-fail"><b>{html.escape(name)}</b> failed: {html.escape(reason)}</li>')
			continue
		step(0.92, "Saving")
		segments = editor_api._clean_segments(r["segments"])
		if drop_fillers:
			segments = editor_api.remove_fillers(segments, r["lang"] or "")
		if apply_gloss:
			segments, n_gloss = editor_api.apply_glossary(segments)
			if n_gloss:
				r["notes"].append(f"glossary updated {n_gloss} line{'' if n_gloss == 1 else 's'}")
		if split_lines:
			segments = editor_api.resegment(segments)
		project = {"language": r["align_lang"], "segments": segments}
		stem = Path(media).stem if n == 1 or not any(Path(m).stem == Path(media).stem for m, _ in items[:idx]) \
			else f"{Path(media).stem}_{idx + 1}"
		for fmt in formats or []:
			path = save_dir / f"{stem}.{fmt.lower()}"
			path.write_text(editor_api.export(project, fmt.lower(), speakers=bool(diarize)), encoding="utf-8")
			files.append(str(path))
		pid = editor_api.create_project(media, segments, r["align_lang"], copy_media=uploaded)
		text = " ".join(s["text"].strip() for s in segments)
		texts.append(f"── {name} ──\n{text}" if n > 1 else text)
		stamps.append(f"── {name} ──\n{format_alignments(project)}" if n > 1 else format_alignments(project))
		speed = r["duration"] / max(r["time_asr"], 1e-6)
		stats = (f'<span><b>{html.escape(CODE_TO_NAME.get(r["lang"], r["lang"]).title())}</b></span>'
				 f'<span><b>{_clock(r["duration"])}</b> of audio</span><span><b>{len(segments)}</b> lines</span>'
				 f'<span><b>{r["time_asr"]:.1f} s</b> · {speed:.0f}× real time</span>'
				 f'<span><b>{r["time_align"]:.1f} s</b> to align</span>')
		notes = "".join(f'<span class="co-note">{html.escape(x)}</span>' for x in r["notes"])
		rows.append(f'<li><div class="co-file"><b>{html.escape(name)}</b>{_editor_button(pid, small=n > 1)}</div>'
					f'<div class="co-stats">{stats}{notes}</div></li>')
	if not keep_loaded:
		release_models()
	done = sum(1 for r in rows if 'class="co-fail"' not in r)
	status_note = " · cancelled" if cancelled else ""
	head = (f'<p class="co-sum">{done} of {n} files transcribed{status_note} · saved in '
			f'<code>{html.escape(str(save_dir))}</code></p>') if n > 1 or cancelled else ""
	yield "\n\n".join(texts), "\n\n".join(stamps), head + f'<ul class="co-results">{"".join(rows)}</ul>', files


def _editor_button(pid: str, small: bool = False) -> str:
	return (f'<a class="co-open{" co-small" if small else ""}" href="/editor?p={pid}" target="_blank" rel="noopener">'
			f'{"Open in editor" if small else "Open in the subtitle editor"} <span aria-hidden="true">↗</span></a>')


# ---------- projects ----------

def open_existing(media_file, media_path, subs_file) -> str:
	"""Create an editor project from a media file (uploaded or by path) and optional subtitles."""
	media = media_file or (media_path or "").strip().strip('"')
	if not media:
		raise gr.Error("Choose a video or audio file, or enter its path.")
	if not media_file and not editor_api.ALLOW_LOCAL_PATHS:
		raise gr.Error("Opening files by path is turned off while the app is shared.")
	if not os.path.isfile(media):
		raise gr.Error(f"File not found: {media}")
	segments, language = editor_api.import_subtitles(subs_file) if subs_file else ([], None)
	return _editor_button(editor_api.create_project(media, segments, language, copy_media=bool(media_file)))


def _fmt_size(n: int) -> str:
	for unit in ("B", "KB", "MB", "GB"):
		if n < 1024 or unit == "GB":
			return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
		n /= 1024
	return f"{n:.1f} GB"


def projects_html() -> str:
	"""Recent editor projects as cards."""
	items = editor_api.list_projects()[:24]
	if not items:
		return '<p class="co-empty">Projects you transcribe or open appear here.</p>'
	cards = "".join(
		f'<a class="co-card" href="/editor?p={p["id"]}" target="_blank" rel="noopener">'
		f'<span class="co-card-title">{html.escape(p["name"])}</span>'
		f'<span class="co-card-meta">{_clock(p.get("duration") or 0)} · {p["lines"]} lines · '
		f'{html.escape(str(p.get("language", "")).upper())} · {_fmt_size(p.get("size_bytes", 0))}</span>'
		f'<span class="co-card-meta">Edited {time.strftime("%d %b %Y, %H:%M", time.localtime(p["updated"]))}</span></a>'
		for p in items)
	return f'<div class="co-grid">{cards}</div>'


def search_html(query: str) -> str:
	"""Every line containing query, across all projects, each linking to that line in the editor."""
	query = (query or "").strip()
	if not query:
		return ""
	hits = editor_api.search_projects(query)
	if not hits:
		return '<p class="co-empty">No line contains that.</p>'
	mark = re.compile(re.escape(html.escape(query)), re.I)
	rows = "".join(
		f'<li><a href="/editor?p={h["id"]}&line={h["line"]}" target="_blank" rel="noopener">'
		f'<b>{html.escape(h["name"])}</b><span class="co-time">{_clock(h["start"])}</span>'
		f'{mark.sub(lambda m: f"<mark>{m.group(0)}</mark>", html.escape(h["text"]))}</a></li>' for h in hits)
	more = " (the first 200)" if len(hits) == 200 else ""
	return f'<p class="co-sum">{len(hits)} lines{more}</p><ul class="co-hits">{rows}</ul>'


def project_choices() -> list[tuple[str, str]]:
	"""(label, id) of every project, for the batch export picker."""
	return [(f'{p["name"]} · {time.strftime("%d %b %Y %H:%M", time.localtime(p["updated"]))}', p["id"])
			for p in editor_api.list_projects()]


def refresh_projects():
	"""Project cards and the project picker choices (export + manage)."""
	choices = project_choices()
	return projects_html(), gr.update(choices=choices), gr.update(choices=choices, value=None)


def rename_selected_project(pid: str, new_name: str):
	if not pid:
		raise gr.Error("Choose a project first.")
	try:
		res = editor_api.rename_project(pid, new_name or "")
	except editor_api.HTTPException as e:
		raise gr.Error(str(e.detail)) from e
	gr.Info(f'Renamed to "{res["name"]}".')
	return *refresh_projects(), ""


def delete_selected_project(pid: str):
	if not pid:
		raise gr.Error("Choose a project first.")
	try:
		editor_api.delete_project(pid)
	except editor_api.HTTPException as e:
		raise gr.Error(str(e.detail)) from e
	gr.Info("Project deleted.")
	return refresh_projects()


def export_projects(pids: list, formats: list, speakers: bool, burn: bool, mux: bool = False,
					style: str = "default", bilingual: bool = False) -> str:
	"""Zip the chosen projects' subtitles (and burned-in or soft-sub videos when asked); returns the zip's path."""
	if not pids:
		raise gr.Error("Choose at least one project.")
	if not formats and not burn and not mux:
		raise gr.Error("Choose at least one format.")
	try:
		return str(editor_api.export_many(pids, [f.lower() for f in formats], speakers, 42,
										  burn=burn, mux=mux, style=style, bilingual=bilingual))
	except editor_api.HTTPException as e:
		raise gr.Error(str(e.detail)) from e


def apply_interface_language(lang: str) -> None:
	write_config_value("language", lang)
	gr.Info("Saved. Restart the app to switch the interface language.")


def restore_settings():
	"""Last used model, language and formats, plus the glossary as Whisper hint words."""
	model = read_config_value("last_model")[0] or HW["model"]
	language = read_config_value("last_language")[0] or "auto"
	formats = read_config_value("last_formats")[0] or ["SRT", "TXT"]
	return model, language, formats, editor_api.glossary_hint()


# ---------- interface ----------

THEME = gr.themes.Soft(
	primary_hue="orange", secondary_hue="amber", neutral_hue="slate", radius_size="lg",
	font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
	font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
).set(
	# quiet labels: plain text instead of the theme's filled pills
	block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
	block_label_text_color="*neutral_500", block_label_text_color_dark="*neutral_400",
	block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
	block_title_text_color="*neutral_700", block_title_text_color_dark="*neutral_200",
	block_title_padding="0", block_label_padding="0", block_title_text_weight="600",
)
CSS = """
.gradio-container { max-width: 1180px !important; margin: auto; }
footer { display: none !important; }
.co-header { display: flex; align-items: center; gap: 14px; padding: 6px 2px 2px; }
.co-header h1 { font-size: 24px; margin: 0; letter-spacing: -0.02em; }
.co-header h1 span { color: var(--color-accent); }
.co-hw { margin-left: auto; font-size: 12px; padding: 4px 10px; border-radius: 999px;
	border: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); white-space: nowrap; }
.co-stats { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 13px; color: var(--body-text-color-subdued); }
.co-stats b { color: var(--body-text-color); font-variant-numeric: tabular-nums; }
.co-open { display: inline-flex; align-items: center; gap: 6px; padding: 10px 18px; border-radius: 12px;
	background: var(--button-primary-background-fill); color: var(--button-primary-text-color) !important;
	font-weight: 600; text-decoration: none !important; }
.co-open:hover { background: var(--button-primary-background-fill-hover); }
.co-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px; }
.co-card { display: flex; flex-direction: column; gap: 4px; padding: 14px 16px; border-radius: 14px;
	border: 1px solid var(--border-color-primary); background: var(--block-background-fill);
	text-decoration: none !important; color: var(--body-text-color) !important; transition: border-color .15s, transform .15s; }
.co-card:hover { border-color: var(--color-accent); transform: translateY(-1px); }
.co-card-title { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.co-card-meta { font-size: 12px; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.co-empty { color: var(--body-text-color-subdued); }
.co-hits { list-style: none; padding: 0; margin: 0; display: grid; gap: 4px; }
.co-hits a { display: block; padding: 8px 10px; border-radius: 8px; text-decoration: none; color: inherit; }
.co-hits a:hover { background: var(--background-fill-secondary); }
.co-hits .co-time { color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; margin: 0 6px; }
.co-hits mark { background: #fde68a; color: #111; border-radius: 3px; padding: 0 2px; }
.co-results { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 10px; }
.co-results li { padding: 12px 14px; border-radius: 14px; border: 1px solid var(--border-color-primary); background: var(--block-background-fill); }
.co-results li.co-fail { border-color: #ef4444; }
.co-file { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 6px; }
.co-open.co-small { padding: 5px 12px; font-size: 13px; border-radius: 9px; }
.co-note { color: #eab308; } .co-sum { margin: 0 0 8px; color: var(--body-text-color-subdued); }
#co-go { font-size: 16px; min-height: 48px; }
"""
HEADER = f"""<div class="co-header">
<img src="data:image/svg+xml;base64,{base64.b64encode(editor_api.LOGO.read_bytes()).decode()}" width="48" height="48" alt="">
<div><h1>Caption <span>Obvious</span></h1></div>
<span class="co-hw" title="Detected hardware">{html.escape(HW["label"])}</span></div>"""

with gr.Blocks(title="Caption Obvious", theme=THEME, css=CSS) as demo:
	gr.HTML(HEADER)
	with gr.Tab("Transcribe"):
		with gr.Row(equal_height=False):
			with gr.Column(scale=5):
				media_in = gr.File(label="Audio or video files", file_types=MEDIA_TYPES, type="filepath",
								   file_count="multiple", height=170)
				with gr.Accordion("Or use files or a folder on this computer", open=False):
					path_in = gr.Textbox(show_label=False, placeholder="/path/to/recording.mp4\n/path/to/a/folder", lines=2,
										 info="One per line; a folder means every audio and video file in it. Avoids uploading large files.")
				if example_path.exists():
					gr.Examples(examples=[str(example_path)], inputs=media_in, label="Example")
				model_in = gr.Dropdown(model_choices(), value=HW["model"], label="Model", allow_custom_value=True,
									   info="Or type any Hugging Face Whisper model, like openai/whisper-small")
				lang_in = gr.Dropdown(LANGUAGE_CHOICES, value="auto", label="Language")
				with gr.Accordion("Advanced", open=False):
					hint_in = gr.Textbox(label="Hint words", lines=1,
										 info="Names and terms to expect, comma-separated. Filled from the editor's glossary.")
					formats_in = gr.CheckboxGroup(["SRT", "VTT", "TXT", "JSON"], value=["SRT", "TXT"], label="Save as")
					split_in = gr.Checkbox(value=True, label="Subtitle-sized lines",
										   info="Split long sentences into lines of at most 2 × 42 characters and 7 s")
					fillers_in = gr.Checkbox(value=True, label="Remove filler words",
										 info="Um, uh, erm, hmm, euh, äh... (the editor still has the audio)")
					with gr.Row():
						translate_in = gr.Checkbox(value=False, label="Translate to English",
												   info="Whisper translates non-English speech directly to English")
						diarize_in = gr.Checkbox(value=False, label="Detect speakers",
												 info="Uses the Hugging Face token from Settings")
					apply_gloss_in = gr.Checkbox(value=False, label="Apply glossary replacements automatically",
												 info="Replaces known misheard terms right after transcribing")
					save_root_in = gr.Textbox(label="Output folder", value="outputs", lines=1)
					with gr.Row():
						device_in = gr.Radio(["gpu", "cpu"], value=HW["device"], label="Device",
											 interactive=HW["device"] == "gpu")
						compute_in = gr.Dropdown(["auto", "float16", "int8", "int8_float16", "float32"], value="auto",
												 label="Precision", info="auto: float16 on GPU, int8 on CPU")
					with gr.Row():
						batch_in = gr.Slider(1, 64, value=HW["batch"], step=1, label="Batch size",
											 info="Set for your hardware; lower it if you run out of memory")
						chunk_in = gr.Slider(5, 30, value=20, step=1, label="Max line length (s)")
					with gr.Row():
						beam_in = gr.Slider(1, 10, value=5, step=1, label="Beam size")
						keep_in = gr.Checkbox(value=HW["keep_loaded"], label="Keep models loaded",
											  info="Faster repeated runs, uses more memory")
				with gr.Row():
					go = gr.Button("Transcribe", variant="primary", elem_id="co-go", scale=4)
					cancel_btn = gr.Button("Cancel", variant="stop", scale=1)
			with gr.Column(scale=7):
				summary_out = gr.HTML()
				text_out = gr.Textbox(label="Transcript", lines=14, max_lines=30, show_copy_button=True)
				with gr.Accordion("Timestamps", open=False):
					stamps_out = gr.Textbox(show_label=False, lines=14, max_lines=40, show_copy_button=True)
				files_out = gr.File(label="Saved files", file_count="multiple", interactive=False)

	with gr.Tab("Projects"):
		with gr.Accordion("Open a video with existing subtitles or script", open=False):
			with gr.Row():
				ex_media = gr.File(label="Video or audio", file_types=MEDIA_TYPES, type="filepath", height=130)
				with gr.Column():
					ex_path = gr.Textbox(label="Or its path on this computer", lines=1)
					ex_subs = gr.File(label="Subtitles (.srt, .vtt, .json) or plain-text script (.txt)",
									  file_types=[".srt", ".vtt", ".json", ".txt"], type="filepath", height=90)
			ex_go = gr.Button("Open in editor", variant="primary")
			ex_link = gr.HTML()
		with gr.Row():
			search_in = gr.Textbox(label="Search all projects", placeholder="A word or name, then Enter", scale=4)
			search_go = gr.Button("Search", scale=1)
		search_out = gr.HTML()
		with gr.Accordion("Export several projects at once", open=False):
			pick_in = gr.Dropdown(project_choices(), multiselect=True, label="Projects")
			with gr.Row():
				pick_fmt = gr.CheckboxGroup(["SRT", "VTT", "ASS", "TXT", "JSON"], value=["SRT"], label="Formats")
				with gr.Column():
					pick_spk = gr.Checkbox(label="Speaker names in the subtitles")
					pick_bilingual = gr.Checkbox(label="Include translations (bilingual)")
					pick_mux = gr.Checkbox(label="Also videos with soft subtitles (instant, no re-encode)")
					pick_burn = gr.Checkbox(label="Also videos with burned-in subtitles (slow)")
					pick_style = gr.Dropdown(list(editor_api.ASS_STYLES.keys()), value="default", label="Burn-in style")
			pick_go = gr.Button("Export as a zip", variant="primary")
			pick_out = gr.File(label="Zip")
		with gr.Accordion("Rename or delete a project", open=False):
			with gr.Row():
				manage_in = gr.Dropdown(project_choices(), label="Project", scale=3)
				rename_in = gr.Textbox(label="New name", placeholder="Lecture 01", scale=2)
			with gr.Row():
				rename_go = gr.Button("Rename")
				delete_go = gr.Button("Delete project", variant="stop")
		projects_out = gr.HTML()
		refresh = gr.Button("Refresh", size="sm")

	with gr.Tab("Settings"):
		gr.Markdown(f"**Hardware:** {HW['label']}  \n**Models folder:** `{MODELS_DIR}`")
		ui_lang = gr.Dropdown(list(LANG_DICT.keys()), value=LANG, label=MSG["lang_select_label"],
							  info="Language of the original interface messages")
		ui_apply = gr.Button(MSG["apply_changes"])
		free = gr.Button("Free memory (unload all models)")
		free_out = gr.Markdown()
		gr.Markdown("**Speaker detection** needs a free Hugging Face token (type *Read*, from "
					"[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)) and the terms of "
					f"[{editor_api.DIARIZATION_MODEL}](https://huggingface.co/{editor_api.DIARIZATION_MODEL}) accepted.")
		with gr.Row():
			hf_in = gr.Textbox(label="Hugging Face token", type="password", scale=4,
							   placeholder="A token is set" if huggingface_hub.get_token() else "hf_...",
							   info="Stored where the Hugging Face tools keep it (~/.cache/huggingface/token)")
			hf_go = gr.Button("Save and check", scale=1)
		hf_out = gr.Markdown()
		gr.Markdown("**Glossary**: names and terms with their correct spelling. They are hint words for every "
					"transcription, and the editor adds the corrections you make.")
		gloss_status = gr.Markdown(glossary_status())
		with gr.Row():
			gloss_path_in = gr.Textbox(label="Glossary file", value=str(editor_api.glossary_path()), scale=4,
									   info="On a shared drive or synced folder, everyone who uses the same file "
											"shares terms and corrections. Empty: this folder's own glossary.")
			gloss_use = gr.Button("Use this file", scale=1)
		with gr.Row():
			gloss_file = gr.File(label="Import terms (.json, .csv, .tsv, .txt)", type="filepath", height=150,
								 file_types=[".json", ".csv", ".tsv", ".txt"])
			with gr.Column():
				gloss_import = gr.Button("Import", variant="primary")
				gloss_dl = gr.Button("Download as CSV")
				gloss_out = gr.File(label="Glossary", height=60)

	go.click(transcribe, inputs=[media_in, path_in, model_in, lang_in, hint_in, formats_in, device_in, compute_in,
								 batch_in, chunk_in, beam_in, keep_in, save_root_in, split_in, fillers_in,
								 translate_in, diarize_in, apply_gloss_in],
			 outputs=[text_out, stamps_out, summary_out, files_out]).then(refresh_projects, outputs=[projects_out, pick_in, manage_in])
	cancel_btn.click(request_cancel)
	ex_go.click(open_existing, inputs=[ex_media, ex_path, ex_subs], outputs=ex_link).then(refresh_projects, outputs=[projects_out, pick_in, manage_in])
	refresh.click(refresh_projects, outputs=[projects_out, pick_in, manage_in])
	rename_go.click(rename_selected_project, inputs=[manage_in, rename_in], outputs=[projects_out, pick_in, manage_in, rename_in])
	delete_go.click(delete_selected_project, inputs=[manage_in], outputs=[projects_out, pick_in, manage_in])
	search_go.click(search_html, inputs=search_in, outputs=search_out)
	search_in.submit(search_html, inputs=search_in, outputs=search_out)
	pick_go.click(export_projects, inputs=[pick_in, pick_fmt, pick_spk, pick_burn, pick_mux, pick_style, pick_bilingual], outputs=pick_out)
	ui_apply.click(apply_interface_language, inputs=ui_lang)
	free.click(release_models, outputs=free_out)
	hf_go.click(save_hf_token, inputs=hf_in, outputs=[hf_out, hf_in])
	gloss_use.click(switch_glossary, inputs=gloss_path_in, outputs=[gloss_status, hint_in, gloss_path_in])
	gloss_import.click(import_glossary, inputs=gloss_file, outputs=[gloss_status, hint_in, gloss_file])
	gloss_dl.click(download_glossary, outputs=gloss_out)
	demo.load(lambda: (glossary_status(), str(editor_api.glossary_path())), outputs=[gloss_status, gloss_path_in])
	demo.load(restore_settings, outputs=[model_in, lang_in, formats_in, hint_in])
	demo.load(refresh_projects, outputs=[projects_out, pick_in, manage_in])
	# /?tab=settings (or projects) opens that tab, e.g. from the editor's Settings button
	demo.load(None, js="""() => { const t = new URLSearchParams(location.search).get("tab"); if (!t) return;
		const b = [...document.querySelectorAll('button[role="tab"]')].find((x) => x.textContent.trim().toLowerCase() === t);
		if (b) b.click(); }""")


def main() -> None:
	"""
	Start the web interface (and the subtitle editor at /editor), or run the headless CLI
	when invoked as `caption-obvious transcribe ...`.
	"""
	for stream in (sys.stdout, sys.stderr):
		if hasattr(stream, "reconfigure"):
			try:
				stream.reconfigure(encoding="utf-8", errors="replace")
			except OSError:
				pass

	if len(sys.argv) > 1 and sys.argv[1] == "transcribe":
		from .cli import main as cli_main
		cli_main(sys.argv[2:])
		return

	parser = argparse.ArgumentParser(
		description=MSG["argparse_description"] + " Use `caption-obvious transcribe ...` for headless batch CLI mode.")
	parser.add_argument("--autolaunch", action="store_true", default=False, help=MSG["autloaunch_help"])
	parser.add_argument("--share", action="store_true", default=False, help=MSG["share_help"])
	parser.add_argument("--download", default=",".join(DEFAULT_DOWNLOADS),
						help="Comma-separated models to download in the background at startup (faster-whisper sizes, "
							 "Hugging Face ids, align:<lang>), or 'none'. Default: %(default)s")
	args = parser.parse_args()
	wanted = [m.strip() for m in args.download.split(",") if m.strip() and m.strip().lower() != "none"]
	if wanted:
		threading.Thread(target=download_models, args=(wanted,), daemon=True, name="model-download").start()

	print(MSG["creating_interface"])
	editor_api.ALLOW_LOCAL_PATHS = not args.share  # never let a shared link read arbitrary files by path
	demo.launch(inbrowser=args.autolaunch, share=args.share,
				server_name="0.0.0.0" if os.path.exists("/.dockerenv") else None, prevent_thread_lock=True,
				favicon_path=str(editor_api.LOGO))
	editor_api.attach(demo.app)  # the subtitle editor page lives at /editor
	demo.block_thread()


if __name__ == "__main__":
	main()
