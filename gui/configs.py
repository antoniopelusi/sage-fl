# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DEMO_CONFIG = ROOT / "demo" / "demo.json"

settings = {"demo": False}

_NAME_RE = re.compile(r"^[\w.+-]+\.json$")

_SAVE_SCRIPT = """
on run argv
    activate
    set target to choose file name with prompt "Save config" default name (item 1 of argv) default location ((POSIX file (item 2 of argv)) as alias)
    return POSIX path of target
end run
"""


def list_configs():
    """
    Return the sorted names of the config files available.

    Globs `*.json` in `CONFIG_DIR` and keeps only the names matching `_NAME_RE`.
    """
    return sorted(p.name for p in CONFIG_DIR.glob("*.json") if _NAME_RE.match(p.name))


def json_error(text):
    """
    Return a description of the JSON syntax error in the text, if any.

    Returns None for empty or blank text and for valid JSON; otherwise a message with the
    line, column and reason reported by `json.loads`.
    """
    if not text or not text.strip():
        return None
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return f"Line {error.lineno}, column {error.colno}: {error.msg}"
    return None


def read_demo_config():
    """
    Return the text of the demo config.

    Reads `DEMO_CONFIG` as UTF-8.
    """
    return DEMO_CONFIG.read_text(encoding="utf-8")


def _checked(path):
    """
    Return a validated config path inside the configs directory.

    Relative paths are resolved against `CONFIG_DIR` and a ".json" suffix is appended if
    missing. Raises ValueError if the parent is not `CONFIG_DIR` or the name is invalid.
    """
    path = Path(path)
    if not path.is_absolute():
        path = CONFIG_DIR / path
    if path.suffix != ".json":
        path = path.with_name(path.name + ".json")
    if path.parent.resolve() != CONFIG_DIR.resolve() or not _NAME_RE.match(path.name):
        raise ValueError("The file must be saved in configs/ with a valid name.")
    return path


def read_config(name):
    """
    Return the text of a saved config file.

    Reads the file validated by `_checked` as UTF-8 and parses it as JSON only to ensure it
    is valid, returning the original text.
    """
    text = _checked(name).read_text(encoding="utf-8")
    json.loads(text)
    return text


def save_config(text, target):
    """
    Save the config text to a file in the configs directory.

    Validates the target with `_checked`, writes the text as UTF-8 and returns the file name.
    """
    path = _checked(target)
    path.write_text(text, encoding="utf-8")
    return path.name


def derive_name(text):
    """
    Return a config file name derived from the config JSON text.

    Builds "<model>_<dataset>[_dp_<epsilon>].json" from the last path segment of the model
    and dataset names; the epsilon suffix is omitted when `dp.epsilon` is None, and
    integral float epsilons are written as ints.
    """
    config = json.loads(text)
    model = str(config["model"]["name"]).split("/")[-1]
    dataset = str(config["dataset"]["name"]).split("/")[-1]
    epsilon = config["dp"]["epsilon"]
    if isinstance(epsilon, float) and epsilon == int(epsilon):
        epsilon = int(epsilon)
    suffix = f"_dp_{epsilon}" if epsilon is not None else ""
    return f"{model}_{dataset}{suffix}.json"


def demo_name(text):
    """
    Return the config file name to use for a demo run.

    Prefixes the name derived from the config text by `derive_name` with "demo+".
    """
    return f"demo+{derive_name(text)}"


def native_save_dialog_available():
    """
    Tell whether the native save dialog can be used.

    Returns True only when `sys.platform` is "darwin", since the dialog relies on osascript.
    """
    return sys.platform == "darwin"


async def choose_save_path(default_name):
    """
    Ask the user for a save path through the native macOS dialog.

    Runs `osascript` with `_SAVE_SCRIPT`, passing the default file name and `CONFIG_DIR`.
    Returns the chosen POSIX path, or None if the dialog fails or the output is empty.
    """
    proc = await asyncio.create_subprocess_exec(
        "osascript",
        "-e",
        _SAVE_SCRIPT,
        default_name,
        str(CONFIG_DIR),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    if proc.returncode != 0:
        return None
    return out.decode("utf-8").strip() or None
