"""
Settings (configs/config.json in the folder the app runs from) and the
interface language: LANG_DICT holds every translation, MSG the active one.
"""
import json
import os
from pathlib import Path
from typing import Any

CONFIG_PATH = Path("configs") / "config.json"
# downloaded models live outside the project, shared by every folder the app runs from
MODELS_DIR = Path(os.environ.get("CAPTION_OBVIOUS_MODELS")
				  or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "caption-obvious" / "models")


def _read() -> dict:
	try:
		return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return {}


def read_config_value(key: str) -> tuple[Any, int]:
	"""
	Return (value, error): error is 0 on success, 1 if the setting is missing or empty.
	"""
	value = _read().get(key)
	return value, 0 if value is not None else 1


def write_config_value(key: str, value: Any) -> None:
	"""
	Store one setting, creating the config file if needed.
	"""
	config = _read()
	config[key] = value
	CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
	CONFIG_PATH.write_text(json.dumps(config, indent=4), encoding="utf-8")


def reformat_lang_dict(lang_dict: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
	"""
	Turn {message: {lang: text}} into {lang: {message: text}}.
	"""
	reformatted: dict[str, dict[str, str]] = {}
	for message, translations in lang_dict.items():
		for lang, text in translations.items():
			reformatted.setdefault(lang, {})[message] = text
	return reformatted


LANG_DICT = reformat_lang_dict(json.loads((Path(__file__).parent / "lang.json").read_text(encoding="utf-8")))
LANG = read_config_value("language")[0] or "en"
if LANG not in LANG_DICT:
	print(f"WARNING! Language {LANG} not supported for the interface. Using English instead")
	LANG = "en"
MSG: dict[str, str] = LANG_DICT[LANG]
