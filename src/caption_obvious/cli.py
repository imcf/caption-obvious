"""
Headless batch CLI for Caption Obvious:

	caption-obvious transcribe video.mp4 -f srt,vtt --diarize --apply-glossary
"""
import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional

MEDIA_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".mkv", ".mov", ".avi", ".webm"}
VALID_FORMATS = ("srt", "vtt", "ass", "txt", "json")


def collect_inputs(paths: list[str]) -> list[Path]:
	"""Expand file and directory paths into a sorted list of media files."""
	items: list[Path] = []
	for raw in paths:
		p = Path(raw).expanduser()
		if p.is_dir():
			items.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in MEDIA_EXTENSIONS))
		elif p.is_file():
			items.append(p)
		else:
			raise FileNotFoundError(f"Input not found: {raw}")
	return items


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		prog="caption-obvious transcribe",
		description="Transcribe audio/video files headlessly using WhisperX or Parakeet.",
	)
	parser.add_argument("inputs", nargs="+", help="Audio/video files or folders containing media files")
	parser.add_argument("-o", "--output-dir", default=None,
						help="Directory to write exported subtitles (default: outputs/<date>/<n>)")
	parser.add_argument("-m", "--model", default=None,
						help="Whisper size, Hugging Face model id, or nvidia/parakeet-tdt-0.6b-v3")
	parser.add_argument("-l", "--language", default="auto",
						help="ISO language code (e.g. en, fr, de, es) or 'auto' (default: auto)")
	parser.add_argument("-f", "--formats", default="srt,txt",
						help="Comma-separated output formats from srt,vtt,ass,txt,json (default: srt,txt)")
	parser.add_argument("--translate", action="store_true",
						help="Translate non-English speech to English (Whisper models)")
	parser.add_argument("--diarize", action="store_true",
						help="Detect speakers with pyannote (requires HF token)")
	parser.add_argument("--no-split", action="store_true",
						help="Do not split long sentences into subtitle-sized lines")
	parser.add_argument("--no-fillers", action="store_true",
						help="Keep hesitation filler words (um, uh, erm, euh, äh...)")
	parser.add_argument("--apply-glossary", action="store_true",
						help="Apply glossary from -> to replacements automatically after transcribing")
	parser.add_argument("--hint", default=None,
						help="Comma-separated hint words (default: terms from the glossary)")
	parser.add_argument("--no-hints", action="store_true",
						help="Disable glossary hint words")
	parser.add_argument("--create-project", action="store_true",
						help="Also save an editor project for each transcribed file")
	parser.add_argument("--mux", action="store_true",
						help="Also export a lossless soft-subtitled video copy (requires video input)")
	parser.add_argument("--burn", action="store_true",
						help="Also export an MP4 with burned-in subtitles (requires video input)")
	parser.add_argument("--style", default="default", choices=["default", "box", "minimal", "large"],
						help="ASS/burn-in subtitle style preset (default: default)")
	parser.add_argument("--max-len", type=int, default=42,
						help="Maximum characters per subtitle line (default: 42)")
	parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
						help="Compute device (default: auto)")
	parser.add_argument("--compute", default="auto", choices=["auto", "float16", "int8", "int8_float16", "float32"],
						help="Precision (default: auto)")
	parser.add_argument("--batch-size", type=int, default=None, help="ASR batch size")
	parser.add_argument("--chunk-size", type=int, default=20, help="Max VAD chunk length in seconds (default: 20)")
	parser.add_argument("--beam-size", type=int, default=5, help="Whisper beam size (default: 5)")
	return parser


def main(argv: Optional[list[str]] = None) -> int:
	for stream in (sys.stdout, sys.stderr):
		if hasattr(stream, "reconfigure"):
			try:
				stream.reconfigure(encoding="utf-8", errors="replace")
			except OSError:
				pass
	parser = build_parser()
	args = parser.parse_args(argv)

	formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
	invalid = [f for f in formats if f not in VALID_FORMATS]
	if invalid:
		parser.error(f"Unknown format(s): {', '.join(invalid)}. Choose from: {', '.join(VALID_FORMATS)}")

	try:
		items = collect_inputs(args.inputs)
	except FileNotFoundError as e:
		print(f"Error: {e}", file=sys.stderr)
		return 2
	if not items:
		print("Error: No matching audio or video files found.", file=sys.stderr)
		return 2

	# Lazy-import heavy ML modules only after CLI arguments validate
	from . import app as app_mod
	from . import editor as editor_api
	from .utils import create_save_folder

	hw = app_mod.HW
	model = (args.model or hw["model"]).strip()
	device = ("cuda" if hw["device"] == "gpu" else "cpu") if args.device == "auto" else args.device
	batch_size = args.batch_size if args.batch_size is not None else hw["batch"]
	hint = "" if args.no_hints else (args.hint if args.hint is not None else editor_api.glossary_hint())
	task = "translate" if args.translate else "transcribe"

	out_dir = Path(args.output_dir).expanduser() if args.output_dir else Path(create_save_folder("outputs"))
	out_dir.mkdir(parents=True, exist_ok=True)

	failed = 0
	used_stems: set[str] = set()
	for idx, media in enumerate(items, start=1):
		print(f"[{idx}/{len(items)}] {media.name} ({model}, {device})...", flush=True)
		try:
			r = app_mod._with_memory_fallback(
				str(media), model, args.language, hint, device, args.compute,
				batch_size, args.chunk_size, args.beam_size,
				lambda _f, d: print(f"  -> {d}", flush=True),
				task=task, diarize=args.diarize,
			)
		except Exception as e:  # noqa: BLE001
			failed += 1
			print(f"  FAILED: {app_mod._short_error(e)}", file=sys.stderr, flush=True)
			continue

		segments = editor_api._clean_segments(r["segments"])
		if not args.no_fillers:
			segments = editor_api.remove_fillers(segments, r["lang"] or "")
		if args.apply_glossary:
			segments, n_gloss = editor_api.apply_glossary(segments)
			if n_gloss:
				print(f"  -> glossary updated {n_gloss} line(s)", flush=True)
		if not args.no_split:
			segments = editor_api.resegment(segments, max_chars=args.max_len * 2)

		project = {"language": r["align_lang"], "segments": segments}
		stem = media.stem
		if stem in used_stems:
			stem = f"{stem}_{idx}"
		used_stems.add(stem)

		for fmt in formats:
			dest = out_dir / f"{stem}.{fmt}"
			dest.write_text(
				editor_api.export(project, fmt, speakers=args.diarize, max_len=args.max_len, style=args.style),
				encoding="utf-8",
			)
			print(f"  wrote {dest}", flush=True)

		if args.create_project or args.mux or args.burn:
			pid = editor_api.create_project(str(media), segments, r["align_lang"], name=media.name, copy_media=False)
			if args.create_project:
				print(f"  editor project: /editor?p={pid}", flush=True)
			if args.mux:
				muxed = editor_api.mux_file(pid, speakers=args.diarize, max_len=args.max_len)
				dest = out_dir / muxed.name
				shutil.copy2(muxed, dest)
				print(f"  wrote {dest}", flush=True)
			if args.burn:
				burned = editor_api.burn_file(pid, speakers=args.diarize, max_len=args.max_len, style=args.style)
				dest = out_dir / burned.name
				shutil.copy2(burned, dest)
				print(f"  wrote {dest}", flush=True)

		for note in r.get("notes", []):
			print(f"  note: {note}", flush=True)

	app_mod.release_models()
	print(f"Done: {len(items) - failed}/{len(items)} succeeded -> {out_dir}", flush=True)
	return 1 if failed else 0
