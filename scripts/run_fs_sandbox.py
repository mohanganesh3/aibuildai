#!/usr/bin/env python3
"""Exec a command with Linux Landlock writes confined to approved directories."""

from __future__ import annotations

import argparse
import ctypes
import errno
import os
import platform
from pathlib import Path


LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38

ACCESS_FS_WRITE_FILE = 1 << 1
ACCESS_FS_REMOVE_DIR = 1 << 4
ACCESS_FS_REMOVE_FILE = 1 << 5
ACCESS_FS_MAKE_CHAR = 1 << 6
ACCESS_FS_MAKE_DIR = 1 << 7
ACCESS_FS_MAKE_REG = 1 << 8
ACCESS_FS_MAKE_SOCK = 1 << 9
ACCESS_FS_MAKE_FIFO = 1 << 10
ACCESS_FS_MAKE_BLOCK = 1 << 11
ACCESS_FS_MAKE_SYM = 1 << 12
ACCESS_FS_REFER = 1 << 13
ACCESS_FS_TRUNCATE = 1 << 14

BASE_WRITE_ACCESS = (
    ACCESS_FS_WRITE_FILE
    | ACCESS_FS_REMOVE_DIR
    | ACCESS_FS_REMOVE_FILE
    | ACCESS_FS_MAKE_CHAR
    | ACCESS_FS_MAKE_DIR
    | ACCESS_FS_MAKE_REG
    | ACCESS_FS_MAKE_SOCK
    | ACCESS_FS_MAKE_FIFO
    | ACCESS_FS_MAKE_BLOCK
    | ACCESS_FS_MAKE_SYM
)


class SandboxError(RuntimeError):
    pass


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def _syscall_numbers() -> tuple[int, int, int]:
    machine = platform.machine().lower()
    if machine not in {"aarch64", "amd64", "arm64", "x86_64"}:
        raise SandboxError(f"unsupported Linux architecture for Landlock: {machine}")
    return 444, 445, 446


def _syscall(libc: ctypes.CDLL, number: int, *args: object) -> int:
    result = int(libc.syscall(number, *args))
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def landlock_abi() -> int:
    if platform.system() != "Linux":
        raise SandboxError("filesystem sandbox requires Linux Landlock")
    create, _add, _restrict = _syscall_numbers()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    try:
        return _syscall(
            libc,
            create,
            ctypes.c_void_p(),
            ctypes.c_size_t(0),
            ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION),
        )
    except OSError as exc:
        if exc.errno in {errno.ENOSYS, errno.EOPNOTSUPP}:
            raise SandboxError("kernel does not support Landlock") from exc
        raise


def restrict_writes(
    allowed_directories: list[Path], allowed_files: list[Path] | None = None
) -> int:
    abi = landlock_abi()
    handled = BASE_WRITE_ACCESS
    if abi >= 2:
        handled |= ACCESS_FS_REFER
    if abi >= 3:
        handled |= ACCESS_FS_TRUNCATE

    create, add, restrict = _syscall_numbers()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    attr = RulesetAttr(handled_access_fs=handled)
    ruleset_fd = _syscall(
        libc,
        create,
        ctypes.byref(attr),
        ctypes.sizeof(attr),
        ctypes.c_uint32(0),
    )
    try:
        for raw in allowed_directories:
            path = raw.resolve(strict=True)
            if not path.is_dir():
                raise SandboxError(f"allowed write root is not a directory: {path}")
            parent_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathBeneathAttr(allowed_access=handled, parent_fd=parent_fd)
                _syscall(
                    libc,
                    add,
                    ruleset_fd,
                    ctypes.c_int(LANDLOCK_RULE_PATH_BENEATH),
                    ctypes.byref(rule),
                    ctypes.c_uint32(0),
                )
            finally:
                os.close(parent_fd)

        for raw in allowed_files or []:
            path = raw.resolve(strict=True)
            if path.is_dir():
                raise SandboxError(f"allowed write file is a directory: {path}")
            parent_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                file_access = ACCESS_FS_WRITE_FILE
                if abi >= 3:
                    file_access |= ACCESS_FS_TRUNCATE
                rule = PathBeneathAttr(
                    allowed_access=file_access,
                    parent_fd=parent_fd,
                )
                _syscall(
                    libc,
                    add,
                    ruleset_fd,
                    ctypes.c_int(LANDLOCK_RULE_PATH_BENEATH),
                    ctypes.byref(rule),
                    ctypes.c_uint32(0),
                )
            finally:
                os.close(parent_fd)

        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        _syscall(libc, restrict, ruleset_fd, ctypes.c_uint32(0))
    finally:
        os.close(ruleset_fd)
    return abi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-write", action="append", required=True, type=Path)
    parser.add_argument("--allow-write-file", action="append", default=[], type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command and not args.check:
        parser.error("a command is required after --")

    abi = restrict_writes(args.allow_write, args.allow_write_file)
    if args.check:
        print(
            f"landlock_abi={abi} write_roots={len(args.allow_write)} "
            f"write_files={len(args.allow_write_file)}"
        )
        return
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
