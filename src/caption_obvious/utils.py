import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import MODELS_DIR


def list_models() -> list[str]:
	"""
	Return the custom (Hugging Face) models already downloaded.
	"""
	models_dir = MODELS_DIR / "custom"
	if not os.path.exists(models_dir):
		os.makedirs(models_dir)
	subdirs = os.listdir(models_dir)
	models = [s for s in subdirs if s.startswith("models--")]
	models = [s.replace("models--", "").replace("--", "/") for s in models]
	return models


def create_save_folder(save_root: str) -> str:
	"""
	Create a new folder in the `save_root` directory with the current date and a counter.
		Returns the path to the created folder.
	"""
	current_date = datetime.now().strftime("%Y-%m-%d")
	date_dir = os.path.join(save_root, current_date)
	if not os.path.exists(date_dir):
		os.makedirs(date_dir)

	highest_counter = -1
	for existing_folder in os.listdir(date_dir):
		match = re.match(r"(\d+)", existing_folder)
		if match:
			highest_counter = max(highest_counter, int(match.group(1)))

	next_counter = highest_counter + 1
	save_dir = os.path.join(date_dir, f"{next_counter:04d}")
	os.makedirs(save_dir)
	return save_dir


def float_to_time_str(time_float: float) -> str:
	"""
	Convert a floating-point time value to a string in the format "HH:MM:SS" or "MM:SS".
	"""
	seconds_total = int(time_float)
	hours = seconds_total // 3600
	minutes = (seconds_total % 3600) // 60
	seconds = seconds_total % 60
	if hours > 0:
		return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
	return f"{minutes:02d}:{seconds:02d}"


def format_alignments(alignments: dict[str, Any]) -> str:
	"""
	Format the alignments as a human-readable transcription.
	"""
	formatted_transcription = []
	for segment in alignments["segments"]:
		start_time = float_to_time_str(segment["start"])
		end_time = float_to_time_str(segment["end"])
		text = segment["text"].strip()
		formatted_transcription.append(f"{start_time} - {end_time}: {text}")
	return "\n\n".join(formatted_transcription)


def alignments2subtitles(
		subtitles: list[dict[str, Any]],
		max_line_length: int = 40
) -> list[dict[str, Any]]:
	"""
	Convert the alignments to subtitles in the SRT format.
	"""
	def sec2timesrt(sec):
		total_ms = round(sec * 1000)  # round, not truncate: 10.898 must not become 10,897
		hours, remainder = divmod(total_ms, 3_600_000)
		minutes, remainder = divmod(remainder, 60_000)
		seconds, milliseconds = divmod(remainder, 1000)
		return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"

	def split_text(text, max_line_length):
		# Preserve explicit line breaks (e.g. bilingual subtitles) while wrapping each line to max_line_length
		lines = []
		for paragraph in text.split("\n"):
			t = paragraph.strip()
			while t:
				if len(t) <= max_line_length:
					lines.append(t)
					break
				split_at = t.rfind(" ", 0, max_line_length + 1)
				if split_at == -1:
					split_at = max_line_length
				lines.append(t[:split_at])
				t = t[split_at + 1:]
		return "\n".join(lines)

	converted_subtitles = []
	for index, sub in enumerate(subtitles, start=1):
		converted_subtitles.append({
			"number": index,
			"start": sec2timesrt(sub["start"]),
			"end": sec2timesrt(sub["end"]),
			"text": split_text(sub["text"], max_line_length)
		})
	return converted_subtitles


def srt_to_rows(srt_path: str) -> list[list[str]]:
	"""
	Parse an SRT (or simple VTT) file into [start, end, text] rows for the subtitle editor.
	"""
	rows = []
	content = Path(srt_path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
	for block in content.strip().split("\n\n"):
		lines = block.split("\n")
		i = next((k for k, line in enumerate(lines) if "-->" in line), None)
		if i is None:  # e.g. the WEBVTT header
			continue
		start, end = (x.strip() for x in lines[i].split("-->"))
		rows.append([start, end.split()[0], "\n".join(lines[i + 1:])])
	return rows
