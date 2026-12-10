"""
This file contains fragments of code copy-pasted or partially based on 
Max Bain's WhisperX library https://github.com/m-bain/whisperX:

Copyright (c) 2022, Max Bain
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.
3. All advertising materials mentioning features or use of this software
   must display the following acknowledgement:
   This product includes software developed by Max Bain.
4. Neither the name of Max Bain nor the
   names of its contributors may be used to endorse or promote products
   derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDER ''AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL 
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR 
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER 
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE 
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

import torch
import whisperx
from whisperx.vads import Pyannote
# try:
# 	from whisperx.vad import VoiceActivitySegmentation
# except ModuleNotFoundError:
# 	from whisperx.vads.pyannote import VoiceActivitySegmentation
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import gc
import importlib.util
import os
import sys
import threading
import time

if sys.platform == "darwin":
	# Allow PyTorch MPS to fall back to CPU automatically for ops not yet implemented on Metal
	os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from typing import List, Optional, Collection, Dict, Any, Union
import numpy as np
from .config import MSG, MODELS_DIR

SAMPLE_RATE = 16000
LANG_CODES = {"english": "en", "spanish": "es", "french": "fr", "german": "de", "italian": "it", "catalan": "ca", "chinese": "zh", "japanese": "ja", "portuguese": "pt", "arabic": "ar", "afrikaans": "af", "albanian": "sq", "amharic": "am", "armenian": "hy", "assamese": "as", "azerbaijani": "az", "bashkir": "ba", "basque": "eu", "belarusian": "be", "bengali": "bn", "bosnian": "bs", "breton": "br", "bulgarian": "bg", "burmese": "my", "castilian": "es", "croatian": "hr", "czech": "cs", "danish": "da", "dutch": "nl", "estonian": "et", "faroese": "fo", "finnish": "fi", "flemish": "nl", "galician": "gl", "georgian": "ka", "greek": "el", "gujarati": "gu", "haitian": "ht", "haitian creole": "ht", "hausa": "ha", "hebrew": "he", "hindi": "hi", "hungarian": "hu", "icelandic": "is", "indonesian": "id", "javanese": "jv", "kannada": "kn", "kazakh": "kk", "korean": "ko", "lao": "lo", "latin": "la", "latvian": "lv", "letzeburgesch": "lb", "lingala": "ln", "lithuanian": "lt", "luxembourgish": "lb", "macedonian": "mk", "malagasy": "mg", "malay": "ms", "malayalam": "ml", "maltese": "mt", "maori": "mi", "marathi": "mr", "moldavian": "ro", "moldovan": "ro", "mongolian": "mn", "nepali": "ne", "norwegian": "no", "occitan": "oc", "panjabi": "pa", "pashto": "ps", "persian": "fa", "polish": "pl", "punjabi": "pa", "pushto": "ps", "romanian": "ro", "russian": "ru", "sanskrit": "sa", "serbian": "sr", "shona": "sn", "sindhi": "sd", "sinhala": "si", "sinhalese": "si", "slovak": "sk", "slovenian": "sl", "somali": "so", "sundanese": "su", "swahili": "sw", "swedish": "sv", "tagalog": "tl", "tajik": "tg", "tamil": "ta", "tatar": "tt", "telugu": "te", "thai": "th", "tibetan": "bo", "turkish": "tr", "turkmen": "tk", "ukrainian": "uk", "urdu": "ur", "uzbek": "uz", "valencian": "ca", "vietnamese": "vi", "welsh": "cy", "yiddish": "yi", "yoruba": "yo"}

class CustomWhisper():
	def __init__(
			self,
			model: WhisperForConditionalGeneration,
			processor: WhisperProcessor,
			vad: Any,#VoiceActivitySegmentation,
			vad_params: Dict[str, Any],
			device: str,
			compute_type: torch.dtype,
			beam_size: int
	):
		"""
		Custom Whisper model. Takes any valid whisper model, its processor and a VAD model and allows transcribing audio.

		Recommended to instantiate with load_custom_model().
		"""
		self.model = model
		self.processor = processor
		self.vad = vad
		self.vad_params = vad_params
		self.device = device
		self.compute_type = compute_type
		self.beam_size = beam_size
		self.model.to(device)
		
	def _transcribe_segments(self, audio_batches, language, task="transcribe"):
		transcriptions = []
		for audio_batch in audio_batches:
			input_features = self.processor(
				audio_batch,
				sampling_rate=SAMPLE_RATE,
				return_tensors="pt",
				padding=True  # Ensure all sequences in the batch have the same length
			).input_features.to(self.device).to(self.compute_type)

			required_length = 3000
			current_length = input_features.shape[2]
			if current_length < required_length:
				padding_length = required_length - current_length
				padding = torch.zeros((input_features.shape[0], input_features.shape[1], padding_length), device=self.device, dtype=self.compute_type)
				input_features = torch.cat([input_features, padding], dim=2)

			predicted_ids = self.model.generate(input_features, language=language, task=task, num_beams=self.beam_size)

			batch_transcriptions = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)
			transcriptions.extend(batch_transcriptions)
		return transcriptions
	
	def transcribe(
			self,
			audio: np.ndarray,
			batch_size: int = 1,
			language: str = None,
			chunk_size: Optional[int] = 20,
			print_progress: bool = True,
			task: str = "transcribe",
	) -> Dict[str, List[Dict[str, Any]]]:
		"""
		Transcribe a given audio array.
		
		Returns as:
			{"segments": [
				{
					"text": str,
					"start": float,
					"end": float
				}, ...],
			 "language": str,
			 "time": float
			 }
		"""
		# Obtain VAD segments (timestamps where speech is detected)
		print(MSG["obtaining_vad"])
		vad_segments = self.vad({
			"waveform": torch.from_numpy(audio).unsqueeze(0),
			"sample_rate": SAMPLE_RATE})
		print(MSG["merging_vad"])
		if chunk_size is None:
			chunk_size = self.vad_params["chunk_size"]
		vad_segments = Pyannote.merge_chunks(
			vad_segments,
			chunk_size,
			onset=self.vad_params["vad_onset"],
			offset=self.vad_params["vad_offset"],
		)

		# Obtain language
		lang_code = LANG_CODES.get(language, None)
		if lang_code is None and self.processor is not None:
			# Detect language for first 30s of audio (max duration a Whisper model allows)
			print(MSG["lang_not_specifyed"])
			input_features = self.processor(
				audio,
				sampling_rate=SAMPLE_RATE,
				return_tensors="pt"
			).input_features.to(self.device).to(self.compute_type)
				
			language_tokens = [t[2:-2] for t in self.processor.tokenizer.additional_special_tokens if len(t) == 6]
			possible_languages = list(set(language_tokens).intersection(LANG_CODES.values()))
			lang_code = self._detect_language(input_features, possible_languages)[0]
			language = list(LANG_CODES.keys())[list(LANG_CODES.values()).index(lang_code)]
			print(MSG["lang_detected"].format(language))

		# Transcribe
		print(MSG["transcribing"].format(language))
		segments = _audio_segment_gen(audio, vad_segments)
		audio_batches = []
		current_batch = []
		# prepare batches of size batch_size for batch inference
		for segment in segments:
			current_batch.append(segment)
			if len(current_batch) == batch_size:
				audio_batches.append(current_batch)
				current_batch = []
		if current_batch:  # Add the last batch (can have different size) if it has any segments
			audio_batches.append(current_batch)

		final_transcriptions = []
		total_batches = len(audio_batches)
		time_transcribe = time.time()
		for idx, audio_batch in enumerate(audio_batches):
			if print_progress:
				percent_complete = ((idx + 1) / total_batches) * 100
				percent_complete = round(percent_complete, 2)
				print(MSG["processing_batch"].format(idx + 1, total_batches, percent_complete))

			batch_transcriptions = self._transcribe_segments(audio_batch, lang_code, task=task)
			
			for segment_idx, transcription in enumerate(batch_transcriptions):
				actual_segment_idx = idx * batch_size + segment_idx
				if actual_segment_idx < len(vad_segments):
					vad_segment = vad_segments[actual_segment_idx]
					final_transcriptions.append({
						"text": transcription,
						"start": round(vad_segment["start"], 3),
						"end": round(vad_segment["end"], 3)
					})
		time_transcribe = time.time() - time_transcribe

		return {"segments": final_transcriptions, "language": lang_code, "time": time_transcribe}

	def _detect_language(
			self,
			input_features: torch.Tensor,
			possible_languages: Optional[Collection[str]] = None
	) -> List[Dict[str, float]]:
		# hacky, but all language tokens and only language tokens are 6 characters long
		language_tokens = [t for t in self.processor.tokenizer.additional_special_tokens if len(t) == 6]
		if possible_languages is not None:
			language_tokens = [t for t in language_tokens if t[2:-2] in possible_languages]
			if len(language_tokens) < len(possible_languages):
				raise RuntimeError(MSG["error_languages"].format(possible_languages))

		language_token_ids = self.processor.tokenizer.convert_tokens_to_ids(language_tokens)

		# 50258 is the token for transcribing
		logits = self.model(input_features,
						decoder_input_ids = torch.tensor([[50258] for _ in range(input_features.shape[0])], device=self.device)).logits
		mask = torch.ones(logits.shape[-1], dtype=torch.bool)
		mask[language_token_ids] = False
		logits[:, :, mask] = -float('inf')

		output_probs = logits.softmax(dim=-1).cpu()
		lang_probs= [
			{
				lang: output_probs[input_idx, 0, token_id].item()
				for token_id, lang in zip(language_token_ids, language_tokens)
			}
			for input_idx in range(logits.shape[0])
		]
		return [max(prob_dict, key=prob_dict.get)[2:-2] for prob_dict in lang_probs]

def load_custom_model(
		model_id: str,
		device: Union[str, torch.device],
		compute_type: str = "float32",
		beam_size: int = 5,
		download_root: str = str(MODELS_DIR / "custom"),
		vad_model: Optional[Any] = None, # VoiceActivitySegmentation
		vad_options: Optional[Dict[str, Any]] = None
):
	"""
	Load a custom Whisper model local or, if not detected, download it from HuggingFace. Returns an instance of a CustomWhisper model.
	"""
	if isinstance(compute_type, str):
		if compute_type == "float32":
			compute_type = torch.float32
		elif compute_type == "float16":
			compute_type = torch.float16
		else:
			raise ValueError(MSG["unsupported_compute_type"].format(compute_type))

	# Check if model is already downloaded
	is_local = _check_is_local(model_id, download_root)
	if not is_local:
		print(MSG["downloading_model"])

	# Load from the snapshot folder: transformers 4.57 crashes (os.listdir on the model name) when given
	# a hub id with local_files_only=True, i.e. every time a cached model is reused
	path = _snapshot(model_id, download_root, local_files_only=is_local)
	processor = WhisperProcessor.from_pretrained(path)
	model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=compute_type, use_safetensors=True)

	vad_model, default_vad_options = _load_vad(device, vad_model, vad_options)
	return CustomWhisper(model, processor, vad_model, default_vad_options, device, compute_type, beam_size)

def _load_vad(device, vad_model=None, vad_options=None):
	"""
	Load the whisperx VAD model (unless given). Returns (vad_model, vad_options).
	"""
	default_vad_options = {
		"vad_onset": 0.500,
		"vad_offset": 0.363,
	}
	if vad_options is not None:
		default_vad_options.update(vad_options)
	if vad_model is None:
		print(MSG["loading_vad"])
		vad_model = Pyannote(torch.device(device), use_auth_token=None, **default_vad_options)
	default_vad_options["chunk_size"] = 16
	return vad_model, default_vad_options

def cuda_usable() -> bool:
	"""True when there is an NVIDIA GPU and this PyTorch build has code for it.

	The CUDA 12.8 builds start at Volta (sm_70), so e.g. a GTX 1080 is visible
	but would fail on the first operation; such GPUs are treated as absent.

	Returns:
		bool: Whether models can run on the GPU.
	"""
	if not torch.cuda.is_available():
		return False
	major, minor = torch.cuda.get_device_capability(0)
	# a build for sm_XY also runs on later GPUs with the same major version
	built = [int(a[3:].rstrip("abf")) for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
	return any(sm // 10 == major and sm % 10 <= minor for sm in built)


def mps_usable() -> bool:
	"""True on Apple Silicon macOS when PyTorch Metal (MPS) is available."""
	mps = getattr(torch.backends, "mps", None)
	return bool(sys.platform == "darwin" and mps is not None and mps.is_built() and mps.is_available())


def torch_device() -> str:
	"""Best PyTorch device: 'cuda', else 'mps' on Apple Silicon, else 'cpu'."""
	if cuda_usable():
		return "cuda"
	if mps_usable():
		return "mps"
	return "cpu"


# Optional Apple Silicon Metal Whisper backend (when `mlx-whisper` is installed on macOS)
HAS_MLX = sys.platform == "darwin" and importlib.util.find_spec("mlx_whisper") is not None
MLX_REPOS = {
	"tiny": "mlx-community/whisper-tiny-mlx",
	"base": "mlx-community/whisper-base-mlx",
	"small": "mlx-community/whisper-small-mlx",
	"medium": "mlx-community/whisper-medium-mlx",
	"large-v3": "mlx-community/whisper-large-v3-mlx",
	"large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


class MlxWhisperModel:
	"""Thin adapter around mlx-whisper for fast Apple Silicon Metal transcription."""

	def __init__(self, model_name: str, initial_prompt: str = ""):
		self.repo = MLX_REPOS.get(model_name, model_name)
		self.initial_prompt = initial_prompt

	def transcribe(self, audio: np.ndarray, batch_size: int = 1, language: Optional[str] = None,
				   chunk_size: int = 20, task: str = "transcribe", **_kwargs) -> Dict[str, Any]:
		import mlx_whisper
		kwargs: Dict[str, Any] = {"path_or_hf_repo": self.repo, "task": task}
		if language:
			kwargs["language"] = language
		if self.initial_prompt:
			kwargs["initial_prompt"] = self.initial_prompt
		res = mlx_whisper.transcribe(audio, **kwargs)
		segs = [{"start": round(float(s["start"]), 3), "end": round(float(s["end"]), 3), "text": s["text"].strip()}
				for s in res.get("segments", [])]
		return {"segments": segs, "language": res.get("language") or language or "en"}


class ModelRegistry:
	"""Shared cache for ASR, word-alignment, language-ID and decoded audio across app and editor.

	Keeping one registry avoids duplicating multi-GB models in memory between the Transcribe tab
	and the subtitle editor, and guarantees "Free memory" releases everything.
	"""

	def __init__(self) -> None:
		self.lock = threading.Lock()
		self.asr_key: Any = None
		self.asr_model: Any = None
		self.align: Dict[tuple[str, str], Any] = {}
		self.lid: Any = None
		self.audio_key: Optional[str] = None
		self.audio_data: Any = None

	def get_audio(self, media_path: str) -> np.ndarray:
		if self.audio_key != media_path or self.audio_data is None:
			self.audio_data = whisperx.load_audio(media_path)
			self.audio_key = media_path
		return self.audio_data

	def invalidate_audio(self, media_path: Optional[str] = None) -> None:
		if media_path is None or self.audio_key == media_path:
			self.audio_key = None
			self.audio_data = None

	def get_align(self, language: str, device: str):
		key = (language, device)
		if key not in self.align:
			# Keep at most 2 alignment languages cached to bound memory
			if len(self.align) >= 2:
				self.align.clear()
			try:
				self.align[key] = load_align_model(language, device)
			except (NotImplementedError, RuntimeError) as e:
				if device == "mps":
					print(f"MPS alignment load failed ({e}), falling back to CPU", flush=True)
					return self.get_align(language, "cpu")
				raise
		return self.align[key]

	def release_all(self) -> None:
		self.asr_key = None
		self.asr_model = None
		self.align.clear()
		self.lid = None
		self.audio_key = None
		self.audio_data = None
		gc.collect()
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		if mps_usable() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
			torch.mps.empty_cache()


REGISTRY = ModelRegistry()


class ParakeetModel(CustomWhisper):
	"""
	NVIDIA Parakeet TDT (NeMo) behind the CustomWhisper interface: same VAD
	segmentation, same transcribe() output, so whisperx alignment still works.
	Parakeet has no language ID: with language "auto" the result has no language
	and alignment falls back to English, so pick the language for good timestamps.
	"""
	hints = ""

	def set_hints(self, hint: str) -> None:
		"""Boost comma-separated names and terms during decoding (NeMo phrase boosting).

		Parameters:
			hint (str): Comma-separated phrases, or "" to turn boosting off.
		"""
		if hint == self.hints:
			return
		import copy
		from omegaconf import open_dict
		if not hasattr(self, "_base_decoding"):
			self._base_decoding = copy.deepcopy(self.model.cfg.decoding)
		cfg = copy.deepcopy(self._base_decoding)
		phrases = [p.strip() for p in hint.split(",") if p.strip()]
		with open_dict(cfg):
			cfg.strategy = "greedy_batch"
			if phrases:
				# Tuned on the Spanish example: weight 1 fixes rare names with no false hits;
				# alpha x context_score >= 4 starts inserting unrelated phrases.
				cfg.greedy.boosting_tree = {"key_phrases_list": phrases, "context_score": 1.0, "depth_scaling": 2.0,
											"use_triton": str(self.device).startswith("cuda")}
				cfg.greedy.boosting_tree_alpha = 1.0
		self.model.change_decoding_strategy(cfg, verbose=False)
		self.hints = hint

	def _transcribe_segments(self, segments, language, task="transcribe"):
		with torch.inference_mode():
			hyps = self.model.transcribe(list(segments), batch_size=len(segments), verbose=False)
		if isinstance(hyps, tuple):  # older NeMo returns (best, all) for RNNT/TDT
			hyps = hyps[0]
		return [h.text if hasattr(h, "text") else h for h in hyps]

def load_parakeet_model(
		model_id: str,
		device: Union[str, torch.device],
		vad_model: Optional[Any] = None,
		vad_options: Optional[Dict[str, Any]] = None
) -> ParakeetModel:
	"""
	Load an NVIDIA Parakeet model (e.g. nvidia/parakeet-tdt-0.6b-v3) with NeMo.
	"""
	try:
		import nemo.collections.asr as nemo_asr
	except ImportError as e:
		hint = "NeMo does not support native Windows; run the app in WSL" if sys.platform == "win32" else "pip install 'nemo_toolkit[asr]'"
		raise ImportError(f"Parakeet models need NVIDIA NeMo ({hint})") from e
	# shortcut: always float32 and greedy TDT decoding (compute_type/beam_size ignored); 0.6B fits easily
	# map_location: NeMo otherwise loads onto the GPU even when the CPU was asked for
	model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_id, map_location=torch.device(device)).eval()
	vad_model, vad_params = _load_vad(device, vad_model, vad_options)
	return ParakeetModel(model, None, vad_model, vad_params, device, torch.float32, 1)

def _snapshot(model_id: str, cache_dir: str, local_files_only: bool = False) -> str:
	"""
	Local folder of a Hugging Face Whisper model, downloading what transformers needs if missing.
	Skips the TensorFlow/Flax/pickle copies these repos also hold.
	"""
	from huggingface_hub import snapshot_download
	return snapshot_download(model_id, cache_dir=cache_dir, local_files_only=local_files_only,
							 allow_patterns=["*.json", "*.txt", "*.safetensors"])

def _check_is_local(model_id, models_dir):
	model_folder = str(model_id).replace("/", "--")
	model_folder = "models--" + model_folder
	model_path = os.path.join(models_dir, model_folder)
	return os.path.exists(model_path)

def _audio_segment_gen(audio, segments):
	for seg in segments:
		f1 = int(seg["start"] * SAMPLE_RATE)
		f2 = int(seg["end"] * SAMPLE_RATE)
		yield audio[f1:f2]


# What the app fetches at startup unless told otherwise: the Faster Whisper tab's default model,
# Parakeet, and the English alignment model. Other models still download on first use.
PARAKEET = "nvidia/parakeet-tdt-0.6b-v3"
HAS_NEMO = importlib.util.find_spec("nemo") is not None  # not installed on Windows
DEFAULT_DOWNLOADS = ["base"] + ([PARAKEET] if HAS_NEMO else []) + ["align:en"]


def download_model(name: str) -> None:
	"""
	Download one model into the cache without keeping it loaded.

	Parameters:
		name (str): a faster-whisper size ("large-v3"), a Hugging Face id
			("openai/whisper-small", "nvidia/parakeet-tdt-0.6b-v3") or
			"align:<language code>" for a word-alignment model.
	"""
	if name.startswith("align:"):
		# shortcut: loads the model on CPU once to fetch it (~0.4 GB RAM briefly); torchaudio has no download-only call
		whisperx.load_align_model(language_code=name[6:], device="cpu", model_dir=str(MODELS_DIR / "alignment"))
	elif "parakeet" in name:
		from huggingface_hub import snapshot_download
		# only the .nemo file: the repo also holds transformers and GGUF copies (another ~3 GB) NeMo never reads.
		# NeMo's from_pretrained looks for it in the standard Hugging Face cache.
		snapshot_download(name, allow_patterns=["*.nemo"])
	elif "/" in name:
		_snapshot(name, str(MODELS_DIR / "custom"))
	else:
		from faster_whisper.utils import download_model as fw_download
		fw_download(name, cache_dir=str(MODELS_DIR / "whisperx"))


def download_models(names: List[str]) -> None:
	"""
	Download several models, reporting each one; a failure (e.g. offline) never stops the app.
	"""
	for name in names:
		try:
			print(f"Checking model {name}...", flush=True)
			download_model(name)
			print(f"Model ready: {name}", flush=True)
		except Exception as e:  # noqa: BLE001 - startup downloads are best-effort
			print(f"WARNING: could not download {name}: {e}", flush=True)


def load_align_model(language: str, device: str):
	"""
	whisperx.load_align_model into the models folder, with a diagnosis for a known intermittent failure:
	after NeMo (Parakeet) has run, unpickling the alignment checkpoint can fail with "'tuple' object is
	not callable". The app avoids it by loading alignment models before Parakeet runs; if it still happens,
	this logs which pickled global came back broken and raises a readable error.
	"""
	try:
		return whisperx.load_align_model(language_code=language, device=device, model_dir=str(MODELS_DIR / "alignment"))
	except TypeError as e:
		if "not callable" not in str(e):
			raise
		_diagnose_unpickling()
		raise RuntimeError("Loading the word-alignment model failed after a Parakeet run (a known intermittent "
						   "issue). Restart the app and try again; details were written to the console.") from e


def _diagnose_unpickling() -> None:
	"""Print which globals of the alignment checkpoints unpickle to something that is not callable."""
	import collections
	import pickle
	import types
	import torch
	print("DIAGNOSIS: pickle.Unpickler =", pickle.Unpickler, "| torch._utils._rebuild_tensor_v2 =",
		  type(torch._utils._rebuild_tensor_v2), "| collections.OrderedDict =", type(collections.OrderedDict), flush=True)

	class Logging(pickle.Unpickler):
		def find_class(self, mod, name):
			r = super().find_class(mod, name)
			if not callable(r):
				print(f"DIAGNOSIS: {mod}.{name} unpickled to {type(r).__name__}: {str(r)[:200]}", flush=True)
			return r
	module = types.ModuleType("diag_pickle")
	module.__dict__.update(pickle.__dict__)
	module.Unpickler = Logging
	for path in (MODELS_DIR / "alignment").glob("*.pth"):
		try:
			torch.load(path, map_location="cpu", weights_only=False, pickle_module=module)
		except Exception as e:  # noqa: BLE001 - diagnosis only
			print(f"DIAGNOSIS: {path.name}: {e!r}", flush=True)
