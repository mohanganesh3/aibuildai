#!/usr/bin/env python3
"""Exec one command with an allowlisted subset of a mode-0600 private env file."""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import threading
from pathlib import Path
from typing import Iterable


KNOWN_PRIVATE_KEYS = {"KAGGLE_API_TOKEN", "SARVAM_API_KEY"}


class PrivateEnvError(RuntimeError):
    pass


_CREDENTIAL_PATTERNS = (
    re.compile(rb"(?i)Bearer[ \t]+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(rb"(?i)(?:sk|KGAT)[_-][A-Za-z0-9_-]{8,}"),
    re.compile(
        rb"(?i)(?:api[_-]?key|access[_-]?token|password|secret)[ \t]*[:=][ \t]*[^\s,;]+"
    ),
)


def _redact_chunk(chunk: bytes, secret_values: Iterable[str]) -> bytes:
    """Remove exact injected values and common credential-shaped strings.

    This is defense in depth for detached scientific jobs.  It does not make
    an untrusted program safe, but it prevents a well-behaved child (or an
    exception renderer) from copying an injected credential into its log.
    """

    redacted = chunk
    for value in secret_values:
        encoded = value.encode("utf-8")
        if encoded:
            redacted = redacted.replace(encoded, b"[REDACTED]")
    for pattern in _CREDENTIAL_PATTERNS:
        redacted = pattern.sub(b"[REDACTED]", redacted)
    return redacted


def run_with_redacted_logs(
    command: list[str],
    *,
    environment: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    secret_values: Iterable[str],
) -> int:
    """Run ``command`` while streaming credential-redacted, owner-only logs."""

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_fd = os.open(stdout_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    stderr_fd = os.open(stderr_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(stdout_fd, 0o600)
    os.fchmod(stderr_fd, 0o600)
    process = subprocess.Popen(
        command,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
    )
    assert process.stdout is not None
    assert process.stderr is not None

    def pump(stream, descriptor: int) -> None:
        try:
            # readline keeps ordinary text credentials in one chunk.  Exact
            # value redaction is complemented by the shape-based patterns.
            for chunk in iter(stream.readline, b""):
                os.write(descriptor, _redact_chunk(chunk, secret_values))
        finally:
            stream.close()

    threads = (
        threading.Thread(target=pump, args=(process.stdout, stdout_fd), daemon=True),
        threading.Thread(target=pump, args=(process.stderr, stderr_fd), daemon=True),
    )
    for thread in threads:
        thread.start()
    returncode = process.wait()
    for thread in threads:
        thread.join()
    for descriptor in (stdout_fd, stderr_fd):
        os.fsync(descriptor)
        os.close(descriptor)
    return int(returncode)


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
    parser.add_argument("--stdout-log", type=Path)
    parser.add_argument("--stderr-log", type=Path)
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
    if (args.stdout_log is None) != (args.stderr_log is None):
        parser.error("--stdout-log and --stderr-log must be supplied together")
    if args.stdout_log is not None and args.stderr_log is not None:
        raise SystemExit(
            run_with_redacted_logs(
                command,
                environment=environment,
                stdout_path=args.stdout_log,
                stderr_path=args.stderr_log,
                secret_values=selected.values(),
            )
        )
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
