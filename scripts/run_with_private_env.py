#!/usr/bin/env python3
"""Exec one command with an allowlisted subset of a mode-0600 private env file."""

from __future__ import annotations

import argparse
import os
import re
import stat
from pathlib import Path
from typing import Iterable


KNOWN_PRIVATE_KEYS = {"KAGGLE_API_TOKEN", "SARVAM_API_KEY"}


class PrivateEnvError(RuntimeError):
    pass


def parse_private_env(
    path: Path,
    *,
    allowed: Iterable[str],
    required: Iterable[str] = (),
) -> dict[str, str]:
    allowed_set = set(allowed)
    required_set = set(required)
    unknown_policy = allowed_set - KNOWN_PRIVATE_KEYS
    if unknown_policy:
        raise PrivateEnvError(f"unapproved requested variables: {sorted(unknown_policy)}")
    if not required_set <= allowed_set:
        raise PrivateEnvError("required variables must also be allowlisted")
    resolved = path.resolve(strict=True)
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode):
        raise PrivateEnvError("private env path is not a regular file")
    if info.st_uid != os.getuid():
        raise PrivateEnvError("private env file is not owned by the current user")
    if stat.S_IMODE(info.st_mode) != 0o600:
        raise PrivateEnvError("private env file must have mode 0600")

    parsed: dict[str, str] = {}
    for number, raw in enumerate(resolved.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Z][A-Z0-9_]*)=(.*)", line)
        if not match:
            raise PrivateEnvError(f"invalid assignment syntax on line {number}")
        name, value = match.groups()
        if name not in KNOWN_PRIVATE_KEYS:
            raise PrivateEnvError(f"unapproved variable {name!r} on line {number}")
        if name in parsed:
            raise PrivateEnvError(f"duplicate variable {name!r}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if not value or "\x00" in value:
            raise PrivateEnvError(f"empty or invalid value for {name!r}")
        parsed[name] = value

    missing = required_set - set(parsed)
    if missing:
        raise PrivateEnvError(f"private env lacks required variables: {sorted(missing)}")
    return {name: parsed[name] for name in sorted(allowed_set) if name in parsed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--allow", action="append", default=[])
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    selected = parse_private_env(
        args.env_file,
        allowed=args.allow,
        required=args.require,
    )
    environment = dict(os.environ)
    for name in KNOWN_PRIVATE_KEYS:
        environment.pop(name, None)
    environment.update(selected)
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
