"""Round-trip checks for subtitle import/export. Run: pixi run test"""
import json
import os
import tempfile
from pathlib import Path

from caption_obvious.editor import _clean_segments, _time, export, import_subtitles, remove_fillers, resegment, snap_to_shots

project = {"language": "es", "segments": _clean_segments([
	{"start": 1, "end": 2.5, "text": "Hola qué tal", "speaker": "SPEAKER_00",
	 "words": [{"word": "Hola", "start": 1.0, "end": 1.4, "score": 0.9}, {"word": "qué", "score": float("nan")}]},
	{"start": 3, "end": 4, "text": "Bien", "words": []},
	{"start": 5, "end": 5, "text": "zero-length lines are not exported", "words": []},
])}
assert project["segments"][0]["words"][1] == {"word": "qué"}, "NaN scores must be dropped (invalid JSON)"
assert _time("01:02:03,450") == 3723.45 and _time("02:03.5") == 123.5

tmp = Path(tempfile.mkdtemp())
for fmt in ("srt", "vtt", "json"):
	(tmp / f"s.{fmt}").write_text(export(project, fmt, speakers=False), encoding="utf-8")
	segs, _ = import_subtitles(str(tmp / f"s.{fmt}"))
	assert [(s["start"], s["end"], s["text"]) for s in segs] == [(1.0, 2.5, "Hola qué tal"), (3.0, 4.0, "Bien")], (fmt, segs)
assert "[SPEAKER_00] Hola" in export(project, "srt", speakers=True)
assert "Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,Hola qué tal" in export(project, "ass")
long = {"language": "en", "segments": [{"start": 0, "end": 9, "text": "word " * 30, "words": []}]}
assert all(len(line) <= 42 for line in export(long, "srt").splitlines()), "export must wrap at max_len"
json.loads(export(project, "json"))
assert "00:00:10,898 --> 00:00:59,999" in export({"segments": [{"start": 10.898, "end": 59.9994, "text": "x", "words": []}]}, "srt")

# resegment: long lines become subtitle-sized pieces without losing or reordering words
words = [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4, "score": 0.9}
		 for i, w in enumerate(("Esto es una frase larga, con muchas palabras que no caben en una sola linea. "
								"Y aqui empieza otra frase que tambien es bastante larga para un subtitulo.").split())]
long_seg = {"start": 0.0, "end": words[-1]["end"], "text": " ".join(w["word"] for w in words), "words": words, "speaker": "A"}
pieces = resegment([long_seg, {"start": 50, "end": 51, "text": "short", "words": []}])
assert [w for p in pieces[:-1] for w in p["words"]] == words, "words lost or reordered"
assert all(len(p["text"]) <= 84 and p["end"] - p["start"] <= 7 and p["speaker"] == "A" for p in pieces[:-1]), pieces
assert pieces[-1]["text"] == "short" and len(pieces) > 2
assert all(b["start"] - a["end"] >= 0.079 for a, b in zip(pieces, pieces[1:])), "extended ends must leave a 2-frame gap"

# remove_fillers: hesitations go, punctuation and capitals are fixed, real words stay
def seg(text):
	ws = [{"word": w, "start": i, "end": i + 0.5} for i, w in enumerate(text.split())]
	return {"start": 0, "end": len(ws), "text": text, "words": ws}


def clean(text, lang="en"):
	return [s["text"] for s in remove_fillers([seg(text)], lang)]


assert clean("Um, so we, uh, went there. Hmm.") == ["So we, went there."]
assert clean("It was, uhm... fine") == ["It was, fine"]  # "..." is not a full stop
assert clean("Uh-huh, mhm, I agree") == ["Uh-huh, mhm, I agree"]  # these mean yes
assert clean("Euh, je pense, euh, que oui", "fr") == ["Je pense, que oui"]
assert clean("Ähm, er kommt", "de") == ["Er kommt"]  # "er" is a word in German
assert clean("Comprei um carro", "pt") == ["Comprei um carro"]
assert clean("Mmm. Uhh.") == []
s = remove_fillers([seg("Um so")])[0]
assert s["start"] == 1 and [w["word"] for w in s["words"]] == ["So"], s
assert remove_fillers([{"start": 0, "end": 2, "text": "uh hello", "words": []}])[0]["text"] == "hello"

# snap_to_shots: starts move onto nearby cuts, ends to 2 frames before them, neighbours never overlap
lines = [{"start": 1.0, "end": 3.7, "text": "a", "words": []}, {"start": 4.2, "end": 6.0, "text": "b", "words": []},
		 {"start": 6.1, "end": 8.0, "text": "c", "words": []}, {"start": 20.0, "end": 22.0, "text": "d", "words": []}]
snapped, changed = snap_to_shots(lines, [1.3, 4.0, 6.05, 30.0])
assert [(x["start"], x["end"]) for x in snapped] == [(1.3, 3.92), (4.0, 5.97), (6.05, 8.0), (20.0, 22.0)], snapped
assert changed == 3 and lines[0]["start"] == 1.0, "input must not change"
assert all(b["start"] - a["end"] >= 0.079 for a, b in zip(snapped, snapped[1:]))
assert snap_to_shots([{"start": 1.0, "end": 1.3, "text": "x", "words": []}], [1.2])[1] == 0  # too short to move

# glossary import: JSON list or object, CSV/TSV/semicolon tables with or without a header; merging
from caption_obvious import editor  # noqa: E402

pair = [{"from": "Grosh", "to": "Grusch"}]
assert editor.parse_glossary(json.dumps(pair)) == pair
assert editor.parse_glossary('{"Grosh": "Grusch"}') == pair
assert editor.parse_glossary("\ufeffheard,correct\nGrosh,Grusch\n") == pair
assert editor.parse_glossary("Grosh\tGrusch") == pair
assert editor.parse_glossary("Grosh;Grusch\n") == pair
assert editor.parse_glossary("just some text") == []
with tempfile.TemporaryDirectory() as tmp:
	os.environ["CAPTION_OBVIOUS_GLOSSARY"] = os.path.join(tmp, "g.json")
	assert editor.merge_glossary(pair + [{"from": "Kongres", "to": "Congreso"}, {"from": "x", "to": ""}]) == (2, 0)
	assert editor.merge_glossary([{"from": "grosh", "to": "Grüsch"}, {"from": "Kongres", "to": "Congreso"}]) == (0, 1)
	assert editor.parse_glossary(editor.glossary_csv()) == [{"from": "Grosh", "to": "Grüsch"}, {"from": "Kongres", "to": "Congreso"}]
	del os.environ["CAPTION_OBVIOUS_GLOSSARY"]

print("ok")
