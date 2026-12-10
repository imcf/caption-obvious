"""Unit and HTTP route tests for Caption Obvious features.

Runs both standalone (`python tests/test_features.py`) and under `pytest`.
Lightweight ML stubs are installed only when heavy GPU packages (torch/whisperx)
are absent, so CI can run these checks in seconds without CUDA.
"""
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock


_HAS_REAL_FASTAPI = importlib.util.find_spec("fastapi") is not None and importlib.util.find_spec("httpx") is not None


def _install_ml_stubs_if_missing() -> None:
	"""Provide minimal stubs for torch/whisperx/huggingface_hub/fastapi when running in slim CI."""
	if importlib.util.find_spec("torch") is None:
		torch_mod = types.ModuleType("torch")
		torch_mod.float16 = "float16"
		torch_mod.float32 = "float32"
		torch_mod.dtype = object
		torch_mod.device = str
		torch_mod.Tensor = object
		torch_mod.cuda = types.SimpleNamespace(
			is_available=lambda: False,
			empty_cache=lambda: None,
			get_device_capability=lambda _i=0: (0, 0),
			get_arch_list=lambda: [],
		)
		torch_mod.backends = types.SimpleNamespace(
			mps=types.SimpleNamespace(is_built=lambda: False, is_available=lambda: False)
		)
		sys.modules["torch"] = torch_mod

	if importlib.util.find_spec("whisperx") is None:
		wx = types.ModuleType("whisperx")
		wx.load_audio = lambda _p: []
		wx.load_align_model = lambda **kw: (None, None)
		wx.align = lambda segs, *a, **kw: {"segments": segs}
		wx_vads = types.ModuleType("whisperx.vads")
		wx_vads.Pyannote = object
		sys.modules["whisperx"] = wx
		sys.modules["whisperx.vads"] = wx_vads

	if importlib.util.find_spec("transformers") is None:
		tr = types.ModuleType("transformers")
		tr.WhisperProcessor = object
		tr.WhisperForConditionalGeneration = object
		sys.modules["transformers"] = tr

	if importlib.util.find_spec("huggingface_hub") is None:
		hf = types.ModuleType("huggingface_hub")
		hf.get_token = lambda: None
		hf_err = types.ModuleType("huggingface_hub.errors")
		hf_err.GatedRepoError = type("GatedRepoError", (Exception,), {})
		sys.modules["huggingface_hub"] = hf
		sys.modules["huggingface_hub.errors"] = hf_err

	if importlib.util.find_spec("fastapi") is None:
		fa = types.ModuleType("fastapi")
		fa.Body = lambda *a, **k: None
		fa.FastAPI = object
		class _HTTPException(Exception):
			def __init__(self, status_code: int, detail: str = ""):
				super().__init__(detail)
				self.status_code = status_code
				self.detail = detail
		fa.HTTPException = _HTTPException
		fa_resp = types.ModuleType("fastapi.responses")
		fa_resp.FileResponse = object
		fa_resp.Response = object
		sys.modules["fastapi"] = fa
		sys.modules["fastapi.responses"] = fa_resp


_install_ml_stubs_if_missing()

from caption_obvious import cli, editor, models  # noqa: E402


def test_content_disposition_utf8_and_sanitization():
	hdr = editor._content_disposition('Café "Talk" — 2026.srt')
	assert hdr.startswith('attachment; filename="Caf _Talk_  2026.srt"; filename*=UTF-8\'\'')
	assert "Caf%C3%A9" in hdr
	assert "\n" not in editor._content_disposition("bad\r\nname.srt")


def test_apply_glossary():
	segs = [
		{"start": 0.0, "end": 2.0, "text": "We used micro scope and grosh today.", "words": []},
		{"start": 2.0, "end": 4.0, "text": "Unchanged groshery store.", "words": []},
	]
	terms = [{"from": "grosh", "to": "Grusch"}, {"from": "micro scope", "to": "microscope"}]
	out, changed = editor.apply_glossary(segs, terms)
	assert changed == 1
	assert out[0]["text"] == "We used microscope and Grusch today."
	assert out[0].get("stale") is True
	assert out[1]["text"] == "Unchanged groshery store."  # word boundary respected


def test_shift_segments():
	segs = [
		{"start": 1.0, "end": 2.5, "text": "first", "words": [{"word": "first", "start": 1.0, "end": 2.5}]},
		{"start": 3.0, "end": 5.0, "text": "second", "words": [{"word": "second", "start": 3.0, "end": 5.0}]},
	]
	# Shift all backward with clamping at 0
	back = editor.shift_segments(segs, -2.0)
	assert back[0]["start"] == 0.0 and back[0]["end"] == 0.5
	assert back[1]["start"] == 1.0 and back[1]["end"] == 3.0
	assert back[1]["words"][0]["start"] == 1.0

	# Shift only from line index 1 onward
	part = editor.shift_segments(segs, 1.5, from_index=1)
	assert part[0]["start"] == 1.0 and part[0]["end"] == 2.5
	assert part[1]["start"] == 4.5 and part[1]["end"] == 6.5


def test_import_script_and_txt_subtitles():
	script = "First sentence here. Second sentence is also here!\nThird paragraph."
	segs = editor.import_script(script, duration=12.0)
	assert len(segs) == 3
	assert segs[0]["start"] == 0.0
	assert abs(segs[-1]["end"] - 12.0) < 0.05
	assert all(s["stale"] for s in segs)

	with tempfile.TemporaryDirectory() as tmp:
		p = Path(tmp) / "notes.txt"
		p.write_text(script, encoding="utf-8")
		loaded, lang = editor.import_subtitles(str(p), duration=10.0)
		assert lang is None and len(loaded) == 3


def test_bilingual_and_styled_exports():
	proj = {
		"language": "fr",
		"segments": editor._clean_segments([
			{"start": 0.5, "end": 2.5, "text": "Bonjour tout le monde", "translation": "Hello everyone",
			 "speaker": "Alice", "words": []},
			{"start": 3.0, "end": 5.0, "text": "Bienvenue ici", "translation": "Welcome here",
			 "speaker": "Bob", "words": []},
		]),
	}
	srt_bi = editor.export(proj, "srt", speakers=True, bilingual=True)
	assert "[Alice] Bonjour tout le monde\nHello everyone" in srt_bi

	txt_bi = editor.export(proj, "txt", speakers=True, bilingual=True)
	assert "Alice: Bonjour tout le monde\n  -> Hello everyone" in txt_bi

	ass_box = editor.export(proj, "ass", speakers=True, style="box", position="top",
							speaker_colors=True, bilingual=True, play_res=(1080, 1920))
	assert "PlayResX: 1080\nPlayResY: 1920" in ass_box
	assert "Style: Translation," in ass_box
	assert ",3,10,0,8," in ass_box  # box BorderStyle=3, Outline=10, Shadow=0, Alignment=8 (top)
	assert r"\N{\rTranslation}" in ass_box
	assert editor.SPEAKER_ASS_COLORS[0] in ass_box
	assert editor.SPEAKER_ASS_COLORS[1] in ass_box


def test_project_crud_and_disk_size():
	with tempfile.TemporaryDirectory() as tmp:
		orig_projects = editor.PROJECTS
		editor.PROJECTS = Path(tmp)
		try:
			pid = "a1b2c3d4e5f6"
			folder = editor.PROJECTS / pid
			folder.mkdir()
			proj = {"id": pid, "name": "demo.mp4", "media": str(folder / "demo.mp4"),
					"preview": str(folder / "demo.mp4"), "has_video": True, "language": "en",
					"duration": 10.0, "segments": [{"start": 0, "end": 2, "text": "hi", "words": []}]}
			(folder / "demo.mp4").write_bytes(b"0" * 2048)
			editor._save(proj)

			items = editor.list_projects()
			assert len(items) == 1 and items[0]["size_bytes"] >= 2048

			renamed = editor.rename_project(pid, "Lecture 01")
			assert renamed["name"] == "Lecture 01"
			assert editor._load(pid)["name"] == "Lecture 01"

			editor.delete_project(pid)
			assert not folder.exists()
			assert editor.list_projects() == []
		finally:
			editor.PROJECTS = orig_projects


def test_model_registry_release():
	reg = models.ModelRegistry()
	reg.asr_key = ("base", "cpu")
	reg.asr_model = object()
	reg.align[("en", "cpu")] = (object(), object())
	reg.lid = object()
	reg.audio_key = "a.mp3"
	reg.audio_data = [1, 2, 3]
	reg.release_all()
	assert reg.asr_model is None and reg.asr_key is None
	assert reg.align == {} and reg.lid is None and reg.audio_data is None


def test_cli_parser_and_collect_inputs():
	parser = cli.build_parser()
	args = parser.parse_args(["a.mp4", "-f", "srt,vtt", "--diarize", "--apply-glossary", "--translate", "--style", "box"])
	assert args.inputs == ["a.mp4"]
	assert args.formats == "srt,vtt"
	assert args.diarize and args.apply_glossary and args.translate and args.style == "box"

	with tempfile.TemporaryDirectory() as tmp:
		d = Path(tmp)
		(d / "b.mp4").write_bytes(b"")
		(d / "a.wav").write_bytes(b"")
		(d / "ignore.txt").write_text("hi")
		found = cli.collect_inputs([str(d)])
		assert [p.name for p in found] == ["a.wav", "b.mp4"]


def test_fastapi_routes_when_available():
	if not _HAS_REAL_FASTAPI:
		return
	from fastapi import FastAPI
	from fastapi.testclient import TestClient

	with tempfile.TemporaryDirectory() as tmp:
		orig_projects = editor.PROJECTS
		editor.PROJECTS = Path(tmp)
		try:
			pid = "deadbeef1234"
			folder = editor.PROJECTS / pid
			folder.mkdir()
			(folder / "peaks.json").write_text(json.dumps({"rate": 50, "data": [10, 20]}))
			editor._save({
				"id": pid, "name": "Café Talk.mp4", "media": str(folder / "m.mp4"),
				"preview": str(folder / "m.mp4"), "has_video": True, "language": "fr",
				"duration": 5.0, "segments": [{"start": 1.0, "end": 2.0, "text": "Salut", "words": []}],
			})

			app = FastAPI()
			editor.attach(app)
			client = TestClient(app)

			assert client.get("/editor/logo.svg").status_code == 200
			r = client.get(f"/editor/api/p/{pid}")
			assert r.status_code == 200 and r.json()["name"] == "Café Talk.mp4"

			r_exp = client.get(f"/editor/api/p/{pid}/export?fmt=srt")
			assert r_exp.status_code == 200 and "Salut" in r_exp.text
			assert "filename*=UTF-8''Caf%C3%A9" in r_exp.headers["content-disposition"]

			r_shift = client.post("/editor/api/shift", json={"segments": [{"start": 1.0, "end": 2.0, "text": "x"}], "offset": 0.5})
			assert r_shift.status_code == 200 and r_shift.json()[0]["start"] == 1.5

			assert client.patch(f"/editor/api/p/{pid}", json={"name": "Renamed"}).json()["name"] == "Renamed"
			assert client.delete(f"/editor/api/p/{pid}").status_code == 200
			assert client.get(f"/editor/api/p/{pid}").status_code == 404
		finally:
			editor.PROJECTS = orig_projects


def test_cli_end_to_end_mocked():
	with tempfile.TemporaryDirectory() as tmp:
		d = Path(tmp)
		media = d / "clip.wav"
		media.write_bytes(b"RIFF")
		out_dir = d / "out"

		fake_app = types.ModuleType("caption_obvious.app")
		fake_app.HW = {"device": "cpu", "model": "base", "batch": 4}
		fake_app._with_memory_fallback = lambda *a, **k: {
			"segments": [{"start": 0.0, "end": 2.0, "text": "Um, hello grosh.", "words": [
				{"word": "Um,", "start": 0.0, "end": 0.3},
				{"word": "hello", "start": 0.4, "end": 1.0},
				{"word": "grosh.", "start": 1.1, "end": 1.8},
			]}],
			"lang": "en", "align_lang": "en", "notes": [],
		}
		fake_app._short_error = str
		fake_app.release_models = lambda: None

		orig_gloss = editor.read_glossary
		editor.read_glossary = lambda: [{"from": "grosh", "to": "Grusch"}]
		try:
			with mock.patch.dict(sys.modules, {"caption_obvious.app": fake_app}):
				rc = cli.main([str(media), "-o", str(out_dir), "-f", "srt,txt", "--apply-glossary", "--no-hints"])
			assert rc == 0
			srt = (out_dir / "clip.srt").read_text(encoding="utf-8")
			assert "Hello Grusch." in srt
			assert "Um" not in srt
		finally:
			editor.read_glossary = orig_gloss


def test_find_tool_and_atomic_write():
	assert editor._find_tool("definitely_missing_binary_xyz_123") == "definitely_missing_binary_xyz_123"
	with tempfile.TemporaryDirectory() as tmp:
		p = Path(tmp) / "sub" / "Café.json"
		editor._atomic_write_text(p, '{"ok": true}')
		assert p.read_text(encoding="utf-8") == '{"ok": true}'


def test_ffmpeg_media_pipeline():
	"""End-to-end cross-OS smoke test against real ffmpeg/ffprobe (UTF-8 paths, probe, shots, mux, burn)."""
	import shutil
	if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
		return
	with tempfile.TemporaryDirectory() as tmp:
		tmp_path = Path(tmp)
		# Use accented filename + spaces to exercise Windows/macOS/Linux path & UTF-8 handling
		media = tmp_path / "Café talk.mp4"
		r = editor._run_cmd([
			editor.FFMPEG, "-y", "-loglevel", "error",
			"-f", "lavfi", "-i", "color=c=navy:s=320x240:d=1.2",
			"-f", "lavfi", "-i", "sine=frequency=440:duration=1.2",
			"-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(media),
		])
		assert r.returncode == 0 and media.exists(), r.stderr

		vcodec, acodec = editor._probe(str(media))
		assert vcodec == "h264" and acodec == "aac", (vcodec, acodec)
		assert editor._video_dimensions(str(media)) == (320, 240)
		playable, has_video = editor._playable(str(media), tmp_path)
		assert playable == str(media) and has_video is True
		assert isinstance(editor.detect_shots(str(media)), list)

		orig_projects = editor.PROJECTS
		editor.PROJECTS = tmp_path / "projects"
		try:
			pid = "cafe12345678"
			folder = editor.PROJECTS / pid
			folder.mkdir(parents=True)
			editor._save({
				"id": pid, "name": media.name, "media": str(media), "preview": str(media),
				"has_video": True, "language": "fr", "duration": 1.2,
				"segments": [{"start": 0.1, "end": 1.0, "text": "Bonjour café", "translation": "Hello coffee", "words": []}],
			})
			muxed = editor.mux_file(pid, bilingual=True)
			assert muxed.exists() and muxed.stat().st_size > 0
			burned = editor.burn_file(pid, style="box", bilingual=True)
			assert burned.exists() and burned.stat().st_size > 0
		finally:
			editor.PROJECTS = orig_projects


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_") and callable(fn):
			fn()
	print("ok")
