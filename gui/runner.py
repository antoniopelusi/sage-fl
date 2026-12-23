# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import asyncio
import codecs
import os
import re
import shutil
import signal
import sys
import tempfile
from pathlib import Path

from .configs import ROOT, settings

COMMAND = ["bash", "sage.sh"]

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_BAR_TAIL = re.compile(r"^  .{16}: +\d+%\|[^|]*\| \S+ \[[^\]]*\].+")
_active = set()


def _clean(segment):
    """
    Return a cleaned output line.

    Keeps the text after the last carriage return, strips ANSI escapes and trailing
    whitespace, and returns an empty string for progress-bar tails.
    """
    line = _ANSI.sub("", segment.rstrip("\r").rsplit("\r", 1)[-1]).rstrip()
    return "" if _BAR_TAIL.match(line) else line


class Run:
    """
    Represent one pipeline run executed as a subprocess.

    Starts `COMMAND` on a temporary copy of the config, streams its output and can stop it.
    """

    def __init__(self, config_name, config_text):
        """
        Initialize the run with its config and an empty process state.

        Stores the config name and text; the process, return code and temporary directory
        stay unset until `start` and `chunks` fill them.
        """
        self.config_name = config_name
        self.config_text = config_text
        self.proc = None
        self.returncode = None
        self.tmp_dir = None
        self.stopped = False

    async def start(self):
        """
        Start the pipeline subprocess on the config.

        Writes the config into a new temp directory and launches `COMMAND` in a new session
        with merged stdout/stderr (ignoring warnings in demo mode), then registers the run
        in `_active`.
        """
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if settings["demo"]:
            env["PYTHONWARNINGS"] = "ignore"
        self.tmp_dir = tempfile.mkdtemp(prefix="sage-gui-")
        config_path = os.path.join(self.tmp_dir, self.config_name)
        await asyncio.to_thread(
            Path(config_path).write_text, self.config_text, encoding="utf-8"
        )
        self.proc = await asyncio.create_subprocess_exec(
            *COMMAND,
            config_path,
            cwd=ROOT,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        _active.add(self)

    async def chunks(self):
        """
        Yield the cleaned output of the process as (lines, partial_line) pairs.

        Reads stdout in chunks, echoes it to the console, decodes it incrementally and
        splits it into lines, discarding the data once stopped. At the end it yields a
        "Run stopped" or "Run failed" message when applicable, then stores `returncode`,
        removes the temp directory and unregisters the run.
        """
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buffer = ""
        try:
            while data := await self.proc.stdout.read(65536):
                if self.stopped:
                    continue
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
                buffer += decoder.decode(data)
                *lines, buffer = buffer.split("\n")
                yield [_clean(line) for line in lines], _clean(buffer)
            if self.stopped:
                message = "===========================| Run stopped by the GUI."
                sys.stdout.write(f"\n{message}\n")
                sys.stdout.flush()
                yield [message], ""
            else:
                buffer += decoder.decode(b"", final=True)
                if buffer.strip():
                    yield [_clean(buffer)], ""
                if await self.proc.wait() != 0:
                    message = "===========================| Run failed."
                    sys.stdout.write(f"\n{message}\n")
                    sys.stdout.flush()
                    yield [message], ""
        finally:
            self.returncode = await self.proc.wait()
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            _active.discard(self)

    def stop(self):
        """
        Stop the running process.

        If the process is still alive, sets `stopped` and sends SIGTERM to its process
        group, ignoring a process that has already exited.
        """
        if self.proc is not None and self.proc.returncode is None:
            self.stopped = True
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def remove_artifacts(paths):
    """
    Delete the given files and directories.

    Removes directories recursively ignoring errors and unlinks files, ignoring missing ones.
    """
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def stop_all():
    """
    Stop every active run.

    Iterates over a copy of `_active` and calls `stop` on each run.
    """
    for run in list(_active):
        run.stop()
