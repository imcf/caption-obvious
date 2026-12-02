import os
import sys

def blockPrint():
	sys.stdout = open(os.devnull, 'w')
	# sys.stderr = open(os.devnull, 'w')
def enablePrint():
	sys.stdout = sys.__stdout__
	# sys.stderr = sys.__stderr__

blockPrint()
import gradio as gr
import torch
import whisperx
import gc
import argparse
import threading
import inspect
import time
import html
import json
import subprocess
from pathlib import Path
enablePrint()
from .models import load_custom_model, load_parakeet_model, download_models, DEFAULT_DOWNLOADS, HAS_NEMO, PARAKEET, LANG_CODES
from typing import Optional, Tuple, Callable
from .config import read_config_value, write_config_value, LANG, LANG_DICT, MSG, MODELS_DIR
from .utils import *  # noqa: F403
from . import editor as editor_api

# ensure gpu_support has correct value
gpu_support, error = read_config_value("gpu_support")
if gpu_support is False:
	write_config_value("gpu_support", "false")
	gpu_support = "false"
if error or gpu_support not in ("false", "cuda", "rocm", "mps"):
	# Check for Apple Silicon MPS
	if torch.backends.mps.is_available():
		write_config_value("gpu_support", "mps")
	# Check for NVIDIA GPU
	elif sys.platform != "darwin":  # Skip nvidia-smi check on macOS
		try:
			result = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
			if result.returncode == 0:
				write_config_value("gpu_support", "cuda")
			else:
				result = subprocess.run("lspci | grep -i 'amdgpu'", shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
				if result.returncode == 0:
					write_config_value("gpu_support", "rocm")
				else:
					write_config_value("gpu_support", "false")
		except FileNotFoundError:
			write_config_value("gpu_support", "false")
	else:
		write_config_value("gpu_support", "false")

# global variables
ALIGN_LANGS = ["en", "fr", "de", "es", "it", "ja", "zh", "nl", "uk", "pt", "ar", "cs", "ru", "pl", "hu", "fi", "fa", "el", "tr", "da", "he", "vi", "ko", "ur", "te", "hi", "ca", "ml", "no", "nn"]
g_model = None
g_model_a = None
g_model_a_metadata = None
g_params = {}
g_last = None  # last transcription, for "Review in editor"
example_path = Path("examples") / "coffe_break_example.mp3"  # shown as an example when present

def release_whisper():
	"""
	Release the whisper model from memory.
	"""
	global g_model, g_params
	del g_model
	if g_params.get("device", None) == "gpu":
		torch.cuda.empty_cache()
	else:
		gc.collect()
	g_model = None
	print(MSG["whisper_released"])

def release_align():
	"""
	Release the alignment model from memory.
	"""
	global g_model_a, g_params
	del g_model_a
	if g_params.get("device", None) == "gpu":
		torch.cuda.empty_cache()
	else:
		gc.collect()
	g_model_a = None
	print(MSG["align_released"])

def release_memory_models():
	"""
	Release both models from memory.
	"""
	global g_model, g_model_a, g_params
	del g_model, g_model_a
	if g_params.get("device", None) == "gpu":
		torch.cuda.empty_cache()
	else:
		gc.collect()
	g_model = None
	g_model_a = None
	print(MSG["both_released"])

def get_args_str(func: Callable) -> list:
	"""
	Get the names of the arguments of a function.
	"""
	return list(inspect.signature(func).parameters)

def get_params(
		func: Callable,
		values: list
) -> dict:
	"""
	Get the parameters of a function as a dictionary.
	"""
	keys = get_args_str(func)
	return {k: values[k] for k in keys}

def same_params(
		params1: dict,
		params2: dict,
		*args
) -> bool:
	"""
	Check if two sets of parameters are the same.
	If args are provided, only check the specified parameters.
	"""
	if args:
		return all(params1.get(arg, None) == params2.get(arg, None) for arg in args)
	else:
		return params1 == params2

def transcribe_whisperx(
		model_name: str,
		audio_path: str,
		micro_audio: tuple,
		device: str,
		batch_size: int,
		compute_type: str,
		language: str,
		chunk_size: int,
		beam_size: int,
		release_memory: bool,
		save_root: Optional[str],
		save_audio: bool,
		save_transcription: bool,
		save_alignments: bool,
		save_in_subfolder: bool,
		preserve_name: bool,
		alignments_format: str,
		hint_words: str = ""
) -> Tuple[str, str, str, str]:
	"""
	Transcribe an audio file using the WhisperX model.
	hint_words: names/terms Whisper should expect (faster-whisper hotwords).
		Returns the transcription and sentence-level alignments.
	"""
	print(MSG["inputs_received"])
	if device == "gpu":
		device = "cuda"
	params = get_params(transcribe_whisperx, locals())
	global g_model, g_params

	if not same_params(params, g_params, "language"):
		print(MSG["lang_changed"])
		release_align()

	if not same_params(params, g_params, "model_name", "device", "compute_type", "beam_size", "hint_words") or g_model is None:
		if g_model is not None:
			print(MSG["params_changed"])
			release_whisper()
		print(MSG["loading_model"])
		blockPrint()
		g_model = whisperx.load_model(model_name, device, compute_type=compute_type, asr_options={"beam_size": beam_size, "hotwords": hint_words.strip() or None}, download_root=str(MODELS_DIR / "whisperx"))
		enablePrint()
	g_params = params

	return _transcribe()

def transcribe_custom(
		model_name: str,
		audio_path: str,
		micro_audio: tuple,
		device: str,
		batch_size: int,
		compute_type: str,
		language: str,
		chunk_size: int,
		beam_size: int,
		release_memory: bool,
		save_root: Optional[str],
		save_audio: bool,
		save_transcription: bool,
		save_alignments: bool,
		save_in_subfolder: bool,
		preserve_name: bool,
		alignments_format: str
) -> Tuple[str, str, str, str]:
	"""
	Transcribe an audio file using a custom Whisper model.
		Returns the transcription and sentence-level alignments.
	"""
	print(MSG["inputs_received"])
	if device == "gpu":
		device = "cuda"
	if device == "cpu" and compute_type == "float16":
		compute_type = "float32"  # half precision is slow or unsupported on CPU (Macs, PCs without NVIDIA)
	params = get_params(transcribe_custom, locals())
	global g_model, g_params

	if not same_params(params, g_params, "language", "device"):
		print(MSG["lang_changed"])
		release_align()

	if not same_params(params, g_params, "model_name", "device", "compute_type", "beam_size") or g_model is None:
		if g_model is not None:
			print(MSG["params_changed"])
			release_memory_models()
		print(MSG["loading_model"])
		blockPrint()
		if "parakeet" in model_name.lower():
			g_model = load_parakeet_model(model_name, device)
		else:
			g_model = load_custom_model(model_name, device, compute_type=compute_type, beam_size=beam_size, download_root=str(MODELS_DIR / "custom"))
		enablePrint()
	g_params = params

	return _transcribe()

def _transcribe() -> Tuple[str, str, str, str]:
	"""
	Transcribe the audio file using the Whisper model.
	Models and parameters should be loaded and stored globally before calling this function.
		Returns the transcription and sentence-level alignments.
	"""
	global g_model, g_model_a, g_model_a_metadata, g_params, g_last
	# Create save folder
	save_dir = None
	temp_dir = os.path.join("temp", str(int(time.time())))  # Use timestamp for temp dir
	os.makedirs(temp_dir, exist_ok=True)
	
	if g_params["save_audio"] or g_params["save_transcription"] or g_params["save_alignments"]:
		if g_params["save_root"] is not None and g_params["save_root"] != "":
			save_root = g_params["save_root"]
		else:
			save_root = "outputs"
		if g_params["save_in_subfolder"]:
			save_dir = create_save_folder(save_root)
		else:
			save_dir = save_root

	try:
		# Load (and save) audio
		audio = load_and_save_audio(g_params["audio_path"], g_params["micro_audio"], g_params["save_audio"], save_dir, g_params["preserve_name"])

		# Transcription
		if g_params["language"] == "auto": 
			language = None
		else:
			language = g_params["language"]
		time_transcribe = time.time()
		print(MSG["starting_transcription"])
		result = g_model.transcribe(audio, batch_size=g_params["batch_size"], language=language, chunk_size=g_params["chunk_size"], print_progress=True)
		if "time" in result.keys():
			time_transcribe = result["time"]
		else:
			time_transcribe = time.time() - time_transcribe
		joined_text = " ".join([segment["text"].strip() for segment in result["segments"]])
		if g_params["save_transcription"]:
			if g_params["preserve_name"]:
				audio_name = os.path.basename(g_params["audio_path"]).split(".")[0]
				save_name = f"{audio_name}_transcription.txt"
			else:
				save_name = "transcription.txt"
			save_transcription_to_txt(joined_text, save_dir, save_name)

		if g_params["release_memory"]:
			release_whisper()

		# Word-level alignment
		lang_used = result["language"]
		if lang_used not in ALIGN_LANGS:
			print(MSG["align_lang_not_supported"].format(lang_used))
			lang_used = "en"
		if g_model_a is None:
			print(MSG["loading_align_model"])
			g_model_a, g_model_a_metadata = whisperx.load_align_model(language_code=lang_used, device=g_params["device"], model_dir=str(MODELS_DIR / "alignment"))
		print(MSG["aligning"])
		time_align = time.time()
		aligned_result = whisperx.align(result["segments"], g_model_a, g_model_a_metadata, audio, g_params["device"], return_char_alignments=False)
		time_align = time.time() - time_align
		g_last = {"media": g_params["audio_path"], "segments": aligned_result["segments"], "language": lang_used}
		if g_params["save_alignments"]:
			align_format = g_params["alignments_format"].lower()
			if g_params["preserve_name"]:
				audio_name = os.path.basename(g_params["audio_path"]).split(".")[0]
				save_name = f"{audio_name}_timestamps." + align_format
			else:
				save_name = "timestamps." + align_format
			if align_format == "json":
				save_alignments_to_json(aligned_result, save_dir, save_name)
			elif align_format == "srt":
				subtitles = alignments2subtitles(aligned_result["segments"], max_line_length=50)
				save_subtitles_to_srt(subtitles, save_dir, save_name)
		if g_params["release_memory"]:
			release_align()
		print(MSG["done"])
		
		return joined_text, format_alignments(aligned_result), f"{round(time_transcribe, 3)}s", f"{round(time_align, 3)}s"
	finally:
		# Clean up temp directory
		try:
			import shutil
			if os.path.exists(temp_dir):
				shutil.rmtree(temp_dir)
		except Exception as e:
			print(f"Warning: Could not clean up temp directory: {e}")


# Prepare interface data
whisperx_models = ["large-v3", "large-v2", "large-v1", "medium", "small", "base", "tiny", "medium.en", "small.en", "base.en", "tiny.en"]
custom_models = ([PARAKEET] if HAS_NEMO else []) + [m for m in list_models() if m != PARAKEET]
whisperx_langs = ["auto", "en", "es", "fr", "de", "it", "ja", "zh", "nl", "uk", "pt"]
custom_langs = ["auto"] + list(LANG_CODES.keys())

# Read config
gpu_support, error = read_config_value("gpu_support")
if gpu_support in ("cuda", "rocm"):
	device = "gpu"
	device_interactive = True
	device_message = ""
else:
	device = "cpu"
	device_interactive = False
	if gpu_support is None:
		device_message = MSG["select_cpu"]
	else:
		device_message = MSG["gpu_disabled"]

def apply_config(lang: str):
	prev_lang, error = read_config_value("language")
	prev_lang = prev_lang if not error else LANG
	write_config_value("language", lang)
	if lang != prev_lang:
		gr.Info(MSG["settings_updated"])

def _editor_link(pid: str) -> str:
	"""Link that opens an editor project in a new browser tab."""
	return f'<a href="/editor?p={pid}" target="_blank" rel="noopener" style="font-size:1.1em">Open the subtitle editor ↗</a>'

def review_last() -> str:
	"""
	Open the last transcription (with its word timestamps) in the subtitle editor.
	"""
	if not g_last or not g_last.get("media"):
		return "Transcribe an uploaded file first."
	return _editor_link(editor_api.create_project(g_last["media"], g_last["segments"], g_last["language"], copy_media=True))

def open_in_editor(media_file: Optional[str], media_path: str, subs_file: Optional[str]) -> str:
	"""
	Create an editor project from a media file (uploaded or by local path) and optional subtitles.
	"""
	media = media_file or (media_path or "").strip().strip('"')
	if not media:
		return "Choose a video/audio file or enter its path."
	if not media_file and not editor_api.ALLOW_LOCAL_PATHS:
		return "Opening files by path is disabled while the app is shared (--share)."
	if not os.path.isfile(media):
		return f"File not found: {html.escape(media)}"
	segments, language = editor_api.import_subtitles(subs_file) if subs_file else ([], None)
	return _editor_link(editor_api.create_project(media, segments, language, copy_media=bool(media_file)))

def projects_html() -> str:
	"""Links to the most recently edited editor projects."""
	items = editor_api.list_projects()[:15]
	if not items:
		return ""
	return "<b>Recent projects</b><ul>" + "".join(
		f'<li><a href="/editor?p={p["id"]}" target="_blank" rel="noopener">{html.escape(p["name"])}</a> – '
		f'{p["lines"]} lines, edited {time.strftime("%Y-%m-%d %H:%M", time.localtime(p["updated"]))}</li>'
		for p in items) + "</ul>"

# Gradio interface
with gr.Blocks(title="Caption Obvious") as demo:
	gr.Markdown(f"""# Caption Obvious
{MSG["gui_description"]}""")
	with gr.Tab("Faster Whisper"):
		with gr.Row():
			with gr.Column():
				model_select = gr.Dropdown(whisperx_models, value="base", label=MSG["model_select_label"], info=MSG["change_whisper_reload"])
				with gr.Group():
					file_upload = gr.File(
						label="Upload Audio/Video File",
						file_types=[".mp3", ".wav", ".m4a", ".mp4", ".avi", ".mov", ".mkv", ".webm"],
						type="filepath"
					)
					audio_record = gr.Audio(sources=["microphone"], type="numpy", label=MSG["audio_record_label"], visible=False)
					save_audio = gr.Checkbox(value=False, label="Save extracted audio", info="Save the audio/extracted audio to the output directory")
				if example_path.exists():
					gr.Examples(examples=[str(example_path)], inputs=file_upload)
				with gr.Accordion(label=MSG["advanced_options"], open=False):
					language_select = gr.Dropdown(whisperx_langs, value = "auto", label=MSG["language_select_label"], info=MSG["language_select_info"]+MSG["change_align_reload"])
					hint_box = gr.Textbox(label="Hint words", info="Names and terms Whisper should expect, comma-separated. Prefilled from the subtitle editor's glossary.", lines=1)
					device_select = gr.Radio(["gpu", "cpu"], value = device, label=MSG["device_select_label"], info=device_message+MSG["change_both_reload"], interactive=device_interactive)
					with gr.Group():
						with gr.Row():
							save_transcription = gr.Checkbox(value=True, label=MSG["save_transcription_label"])
							save_alignments = gr.Checkbox(value=True, label=MSG["save_align_label"])
						save_root = gr.Textbox(label=MSG["save_root_label"], placeholder="outputs", lines=1)
						save_in_subfolder = gr.Checkbox(value=True, label=MSG["save_subfolder_label"], info=MSG["save_subfolder_info"])
						preserve_name = gr.Checkbox(value=False, label=MSG["preserve_name_label"], info=MSG["preserve_name_info"])
						alignments_format = gr.Radio(["JSON", "SRT"], value="JSON", label=MSG["align_format_label"], interactive=True)
					gr.Markdown(f"""### {MSG["optimizations"]}""")
					compute_type_select = gr.Radio(["int8", "float16", "float32"], value = "int8", label=MSG["compute_type_label"], info=MSG["compute_type_info"]+MSG["change_whisper_reload"])
					batch_size_slider = gr.Slider(1, 128, value = 1, step=1, label=MSG["batch_size_label"], info=MSG["batch_size_info"])
					chunk_size_slider = gr.Slider(1, 80, value = 20, step=1, label=MSG["chunk_size_label"], info=MSG["chunk_size_info"])
					beam_size_slider = gr.Slider(1, 100, value = 5, step=1, label=MSG["beam_size_label"], info=MSG["beam_size_info"]+MSG["change_whisper_reload"])
					release_memory_checkbox = gr.Checkbox(label=MSG["release_memory_label"], value=True, info=MSG["release_memory_info"])
				submit_button = gr.Button(value=MSG["submit_button"])
			with gr.Column():
				transcription_output = gr.Textbox(label=MSG["transcription_textbox"], lines=15)
				alignments_output = gr.Textbox(label=MSG["align_textbox"], lines=15)
				with gr.Row():
					time_transcribe = gr.Textbox(label=MSG["time_transcribe_label"], info=MSG["time_transcribe_info"], lines=1)
					time_align = gr.Textbox(label=MSG["time_align_label"], lines=1)
				release_memory_button = gr.Button(value=MSG["release_memory_button"])
				review_button = gr.Button(value="Review in editor")
				review_link = gr.HTML()

	with gr.Tab("Custom model"):
		with gr.Row():
			with gr.Column():
				with gr.Group():
					model_select2 = gr.Dropdown(custom_models, value=None, label=MSG["model_select2_label"], allow_custom_value=True, info=MSG["change_whisper_reload"])
				with gr.Group():
					file_upload2 = gr.File(
						label="Upload Audio/Video File",
						file_types=[".mp3", ".wav", ".m4a", ".mp4", ".avi", ".mov", ".mkv", ".webm"],
						type="filepath"
					)
					audio_record2 = gr.Audio(sources=["microphone"], type="numpy", label=MSG["audio_record_label"], visible=False)
					save_audio2 = gr.Checkbox(value=False, label="Save extracted audio", info="Save the audio/extracted audio to the output directory")
				if example_path.exists():
					gr.Examples(examples=[str(example_path)], inputs=file_upload2)
				with gr.Accordion(label=MSG["advanced_options"], open=False):
					language_select2 = gr.Dropdown(custom_langs, value = "auto", label="Language", info=MSG["language_select_info"]+MSG["change_align_reload"])
					device_select2 = gr.Radio(["gpu", "cpu"], value = device, label=MSG["device_select_label"], info=device_message+MSG["change_both_reload"], interactive=device_interactive)
					with gr.Group():
						with gr.Row():
							save_transcription2 = gr.Checkbox(value=True, label=MSG["save_transcription_label"])
							save_alignments2 = gr.Checkbox(value=True, label=MSG["save_align_label"])
						save_root2 = gr.Textbox(label=MSG["save_root_label"], placeholder="outputs", lines=1)
						save_in_subfolder2 = gr.Checkbox(value=True, label=MSG["save_subfolder_label"], info=MSG["save_subfolder_info"])
						preserve_name2 = gr.Checkbox(value=False, label=MSG["preserve_name_label"], info=MSG["preserve_name_info"])
						alignments_format2 = gr.Radio(["JSON", "SRT"], value="JSON", label=MSG["align_format_label"], interactive=True)
					gr.Markdown(f"""### {MSG["optimizations"]}""")
					compute_type_select2 = gr.Radio(["float16", "float32"], value = "float16", label=MSG["compute_type_label"], info=MSG["compute_type_info"]+MSG["change_whisper_reload"])
					batch_size_slider2 = gr.Slider(1, 128, value = 1, step=1, label=MSG["batch_size_label"], info=MSG["batch_size_info"])
					chunk_size_slider2 = gr.Slider(1, 80, value = 20, step=1, label=MSG["chunk_size_label"], info=MSG["chunk_size_info"])
					beam_size_slider2 = gr.Slider(1, 100, value = 5, step=1, label=MSG["beam_size_label"], info=MSG["beam_size_info"]+MSG["change_whisper_reload"])
					release_memory_checkbox2 = gr.Checkbox(label=MSG["release_memory_label"], value=True, info=MSG["release_memory_info"])
				submit_button2 = gr.Button(value=MSG["submit_button"])
			with gr.Column():
				transcription_output2 = gr.Textbox(label=MSG["transcription_textbox"], lines=15)
				alignments_output2 = gr.Textbox(label=MSG["align_textbox"], lines=15)
				with gr.Row():
					time_transcribe2 = gr.Textbox(label=MSG["time_transcribe_label"], info=MSG["time_transcribe_info"], lines=1)
					time_align2 = gr.Textbox(label=MSG["time_align_label"], lines=1)
				release_memory_button2 = gr.Button(value=MSG["release_memory_button"])
				review_button2 = gr.Button(value="Review in editor")
				review_link2 = gr.HTML()

	with gr.Tab("Subtitle editor"):
		gr.Markdown("Review and correct subtitles while the video plays. After transcribing, use **Review in editor** "
					"in the transcription tab, or open any video/audio with an existing subtitle file here.")
		with gr.Row():
			editor_media = gr.File(label="Video or audio", file_types=[".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4", ".avi", ".mov", ".mkv", ".webm"], type="filepath")
			with gr.Column():
				editor_path = gr.Textbox(label="...or its path on this computer", info="Avoids uploading large videos again", lines=1)
				editor_subs = gr.File(label="Subtitles (.srt, .vtt, or timestamps .json from this app)", file_types=[".srt", ".vtt", ".json"], type="filepath")
		editor_open = gr.Button(value="Open in editor")
		editor_link = gr.HTML()
		editor_projects = gr.HTML()

	with gr.Tab("Settings"):
		lang_select = gr.Dropdown(LANG_DICT.keys(), value=LANG, label=MSG["lang_select_label"], allow_custom_value=True, info=MSG["lang_select_info"])
		apply_button = gr.Button(value=MSG["apply_changes"])
	
	submit_button.click(transcribe_whisperx,
						inputs=[model_select, file_upload, audio_record, device_select, batch_size_slider, compute_type_select, language_select, chunk_size_slider, beam_size_slider, release_memory_checkbox, save_root, save_audio, save_transcription, save_alignments, save_in_subfolder, preserve_name, alignments_format, hint_box],
						outputs=[transcription_output, alignments_output, time_transcribe, time_align])
	
	submit_button2.click(transcribe_custom,
						inputs=[model_select2, file_upload2, audio_record2, device_select2, batch_size_slider2, compute_type_select2, language_select2, chunk_size_slider2, beam_size_slider2, release_memory_checkbox2, save_root2, save_audio2, save_transcription2, save_alignments2, save_in_subfolder2, preserve_name2, alignments_format2],
						outputs=[transcription_output2, alignments_output2, time_transcribe2, time_align2])
	
	release_memory_button.click(release_memory_models)
	release_memory_button2.click(release_memory_models)
	review_button.click(review_last, outputs=review_link)
	review_button2.click(review_last, outputs=review_link2)
	editor_open.click(open_in_editor, inputs=[editor_media, editor_path, editor_subs], outputs=editor_link).then(projects_html, outputs=editor_projects)
	demo.load(projects_html, outputs=editor_projects)
	demo.load(editor_api.glossary_hint, outputs=hint_box)

	apply_button.click(apply_config, inputs=[lang_select])


def main() -> None:
	"""
	Start the web interface (and the subtitle editor at /editor).
	"""
	# Parse arguments
	parser = argparse.ArgumentParser(description=MSG["argparse_description"])
	parser.add_argument("--autolaunch", action="store_true", default=False, help=MSG["autloaunch_help"])
	parser.add_argument("--share", action="store_true", default=False, help=MSG["share_help"])
	parser.add_argument("--download", default=",".join(DEFAULT_DOWNLOADS),
						help="Comma-separated models to download in the background at startup (faster-whisper sizes, "
							 "Hugging Face ids, align:<lang>), or 'none'. Default: %(default)s")
	args = parser.parse_args()
	wanted = [m.strip() for m in args.download.split(",") if m.strip() and m.strip().lower() != "none"]
	if wanted:
		threading.Thread(target=download_models, args=(wanted,), daemon=True, name="model-download").start()

	# Launch the interface
	print(MSG["creating_interface"])
	# When running in Docker, we need to bind to 0.0.0.0
	is_docker = os.path.exists('/.dockerenv')
	editor_api.ALLOW_LOCAL_PATHS = not args.share  # never let a shared link read arbitrary files by path
	demo.launch(
		inbrowser=args.autolaunch,
		share=args.share,
		server_name='0.0.0.0' if is_docker else None,
		prevent_thread_lock=True
	)
	editor_api.attach(demo.app, ALIGN_LANGS)  # the subtitle editor page lives at /editor
	demo.block_thread()


if __name__ == "__main__":
	main()
