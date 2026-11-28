"""Where quantprobe finds stock llama.cpp binaries - one locator for every command.

Every command searches the same places in the same order: an explicit --llama-dir, then
$QUANTPROBE_LLAMA_DIR, then PATH. Three modules used to carry their own copy of this search
(runtime, probe, ollama) and they had drifted: one walked up to the drive root looking for a
development build, one ignored --llama-dir, one found its binary only on Windows. One function
now, so a change to the search policy is made once.
"""

from __future__ import annotations

import os
import shutil


def exe(name):
    """The binary's file name on this OS."""
    return name + (".exe" if os.name == "nt" else "")


def _named_dirs(explicit=None, extra_dirs=()):
    """The directories quantprobe was TOLD to look in, in order. Nothing is searched beyond these
    and PATH: a directory walk is how a planted binary gets run."""
    named = ([explicit] if explicit else []) + [os.environ.get("QUANTPROBE_LLAMA_DIR")]
    return [d for d in named + list(extra_dirs) if d]


def locate(tool, explicit=None, extra_dirs=()):
    """Full path of llama.cpp's `tool` (e.g. "llama-bench"), or None."""
    for d in _named_dirs(explicit, extra_dirs):
        p = os.path.join(d, exe(tool))
        if os.path.isfile(p):
            return p
    return shutil.which(tool) or shutil.which(tool + ".exe")


def locate_dir(tool, explicit=None):
    """The DIRECTORY holding `tool`, or None: a named directory is returned exactly as given,
    a PATH hit as its folder. probe builds every tool path from this one directory."""
    for d in _named_dirs(explicit):
        if os.path.isfile(os.path.join(d, exe(tool))):
            return d
    w = shutil.which(tool) or shutil.which(tool + ".exe")
    return os.path.dirname(w) if w else None
