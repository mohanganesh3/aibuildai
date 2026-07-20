#!/usr/bin/env python3
"""Score-blind readiness preflight for the exact released JSMB B0 programs.

This command never trains, grades, calls a network service, or reads a private
tree.  It establishes whether the pinned released source *can be attempted* in
the selected environment: source hashes, public layout, imports, module-load
compatibility, offline model assets, and CPU/CUDA capability are all recorded.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.jsmb_datamaster import PINNED_DATAMASTER_COMMIT, validate_reference
from src.jsmb_released_baseline import (
    BASE_DATALOADER_SHA256,
    RELEASED_INITIAL_HASHES,
    RUNTIME_ARCHIVE_RULES,
    inspect_runtime_archives,
)
from src.jsmb_tasks import JSMB_TASK_IDS, discover_public_task, sha256_file


PREFLIGHT_VERSION = "jsmb-released-b0-preflight-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CHECK_ID = re.compile(r"^[a-z][a-z0-9_]{1,79}$")
_SENSITIVE_ENV = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|credential|kaggle|sarvam|anthropic|openai)"
)


@dataclasses.dataclass(frozen=True)
class PublicLayout:
    files: tuple[str, ...]
    prefixes: tuple[str, ...] = ()


PUBLIC_LAYOUTS: Mapping[str, PublicLayout] = {
    "aerial-cactus-identification": PublicLayout(
        ("train.csv", "sample_submission.csv", "train.zip", "test.zip")
    ),
    "denoising-dirty-documents": PublicLayout(
        (), ("train/", "train_cleaned/", "test/")
    ),
    "jigsaw-toxic-comment-classification-challenge": PublicLayout(
        ("train.csv", "test.csv")
    ),
    "leaf-classification": PublicLayout(("train.csv", "test.csv"), ("images/",)),
    "nomad2018-predict-transparent-conductors": PublicLayout(
        ("train.csv", "test.csv")
    ),
    "spooky-author-identification": PublicLayout(("train.csv", "test.csv")),
    "text-normalization-challenge-english-language": PublicLayout(
        (
            "en_train.csv.zip",
            "en_test_2.csv.zip",
            "en_sample_submission_2.csv.zip",
        )
    ),
    "text-normalization-challenge-russian-language": PublicLayout(
        (
            "ru_train.csv.zip",
            "ru_test_2.csv.zip",
            "ru_sample_submission_2.csv.zip",
        )
    ),
}


@dataclasses.dataclass(frozen=True)
class AssetSpec:
    kind: str
    identity: str
    required_files: tuple[tuple[str, ...], ...] = ()


ASSET_SPECS: Mapping[str, tuple[AssetSpec, ...]] = {
    "aerial-cactus-identification": (
        AssetSpec("torch_hub", "resnet18-f37072fd.pth"),
    ),
    "leaf-classification": (
        AssetSpec("torch_hub_glob", "efficientnet_b0*.pth"),
    ),
    "jigsaw-toxic-comment-classification-challenge": (
        AssetSpec(
            "huggingface",
            "microsoft/deberta-v3-base",
            (
                ("config.json",),
                ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json"),
                ("spm.model", "tokenizer.json"),
            ),
        ),
    ),
    "spooky-author-identification": (
        AssetSpec(
            "huggingface",
            "microsoft/deberta-v3-large",
            (
                ("config.json",),
                ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json"),
                ("spm.model", "tokenizer.json"),
            ),
        ),
    ),
}

# Packages loaded indirectly by the exact source rather than by a top-level
# import statement.
DYNAMIC_IMPORTS: Mapping[str, tuple[str, ...]] = {
    "jigsaw-toxic-comment-classification-challenge": (
        "google.protobuf",
        "sentencepiece",
    ),
    "spooky-author-identification": (
        "accelerate",
        "google.protobuf",
        "sentencepiece",
    ),
}

# Only Spooky has a source-level CPU incompatibility: TrainingArguments always
# receives fp16=True.  Other neural programs may be expensive on CPU, but that
# is reported as a risk rather than converted into an invented hard failure.
CUDA_REQUIRED_BY_SOURCE = frozenset({"spooky-author-identification"})
CUDA_RECOMMENDED_FOR_BUDGET = frozenset(
    {
        "aerial-cactus-identification",
        "denoising-dirty-documents",
        "jigsaw-toxic-comment-classification-challenge",
        "leaf-classification",
        "spooky-author-identification",
        "text-normalization-challenge-russian-language",
    }
)


class PreflightError(RuntimeError):
    """The preflight invocation or immutable evidence boundary is invalid."""


class PreflightResumeError(PreflightError):
    """A prior immutable report differs from the current preflight."""


def _canonical(value: Any) -> bytes:
    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PreflightError("preflight evidence is not canonical JSON") from exc


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value).rstrip(b"\n")).hexdigest()


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise PreflightResumeError(f"immutable preflight report drifted: {path.name}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _safe_details(value: Mapping[str, Any]) -> dict[str, Any]:
    encoded = _canonical(dict(value))
    if len(encoded) > 100_000:
        raise PreflightError("one preflight check produced excessive evidence")
    text = encoded.decode("utf-8", errors="replace")
    if re.search(r"\b(?:sk_|KGAT_)[A-Za-z0-9_-]{12,}\b", text):
        raise PreflightError("credential-shaped data reached preflight evidence")
    return dict(value)


@dataclasses.dataclass(frozen=True)
class PreflightCheck:
    check_id: str
    status: str
    reason: str
    details: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def validate(self) -> None:
        if _CHECK_ID.fullmatch(self.check_id) is None:
            raise PreflightError("preflight check ID is invalid")
        if self.status not in {"pass", "censored"}:
            raise PreflightError("preflight check status must be pass or censored")
        if not isinstance(self.reason, str) or not 1 <= len(self.reason) <= 500:
            raise PreflightError("preflight check reason is invalid")
        _safe_details(self.details)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "check_id": self.check_id,
            "status": self.status,
            "reason": self.reason,
            "details": dict(self.details),
        }


@dataclasses.dataclass(frozen=True)
class ReleasedB0Preflight:
    task_id: str
    status: str
    checks: tuple[PreflightCheck, ...]
    datamaster_commit: str
    public_manifest_sha256: str | None
    source_assembled_sha256: str | None
    python_executable: str
    gpu_device: int | None
    runtime_probe_identity: str
    training_started: bool
    private_score_accessed: bool
    network_accessed: bool
    report_sha256: str

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "version": PREFLIGHT_VERSION,
            "task_id": self.task_id,
            "status": self.status,
            "checks": [check.to_dict() for check in self.checks],
            "datamaster_commit": self.datamaster_commit,
            "public_manifest_sha256": self.public_manifest_sha256,
            "source_assembled_sha256": self.source_assembled_sha256,
            "python_executable": self.python_executable,
            "gpu_device": self.gpu_device,
            "runtime_probe_identity": self.runtime_probe_identity,
            "training_started": self.training_started,
            "private_score_accessed": self.private_score_accessed,
            "network_accessed": self.network_accessed,
        }

    def validate(self) -> None:
        if self.task_id not in JSMB_TASK_IDS:
            raise PreflightError("preflight task is outside JSMB-8")
        if self.status not in {"ready", "censored"}:
            raise PreflightError("preflight overall status is invalid")
        if not self.checks or len({check.check_id for check in self.checks}) != len(
            self.checks
        ):
            raise PreflightError("preflight checks are absent or duplicated")
        for check in self.checks:
            check.validate()
        expected = "censored" if any(c.status == "censored" for c in self.checks) else "ready"
        if self.status != expected:
            raise PreflightError("preflight status differs from its checks")
        for digest in (self.public_manifest_sha256, self.source_assembled_sha256):
            if digest is not None and _SHA256.fullmatch(digest) is None:
                raise PreflightError("preflight evidence hash is invalid")
        if self.datamaster_commit != PINNED_DATAMASTER_COMMIT:
            raise PreflightError("preflight DataMaster commit changed")
        if self.training_started or self.private_score_accessed or self.network_accessed:
            raise PreflightError("preflight crossed a score-blind boundary")
        if self.report_sha256 != _stable_hash(self._payload()):
            raise PreflightError("preflight report hash changed")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return self._payload() | {"report_sha256": self.report_sha256}


RuntimeProbe = Callable[[Path, tuple[str, ...], bytes, int | None], Mapping[str, Any]]
AssetProbe = Callable[[str], Mapping[str, Any]]


def _executable_path(value: Path) -> Path:
    """Return an absolute interpreter path without dereferencing a venv symlink.

    CPython uses the invoked path to discover the adjacent ``pyvenv.cfg``.
    Calling :meth:`Path.resolve` here silently escapes symlink-based virtual
    environments and probes the base interpreter instead.
    """

    return Path(os.path.abspath(os.path.expanduser(os.fspath(value))))


def _source_paths(reference_dir: Path, task_id: str) -> tuple[Path, Path, Path]:
    root = Path(reference_dir).resolve()
    task = root / "initial_code" / "data_loader_format" / task_id
    return (
        root
        / "playground"
        / "search_dataset_tools"
        / "operate_submission"
        / "base_dataloader.py",
        task / "data_loader.py",
        task / "algo.py",
    )


def _imports(source: bytes) -> tuple[str, ...]:
    try:
        tree = ast.parse(source.decode("utf-8"))
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise PreflightError("released source does not parse as UTF-8 Python") from exc
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return tuple(sorted(roots - set(sys.stdlib_module_names)))


_RUNTIME_SCRIPT = r"""
import importlib.metadata as md
import importlib.util
import json
import os
import sys

network_attempts=[]
def deny_network(event,args):
    if event in {"socket.connect","socket.connect_ex","socket.getaddrinfo","socket.gethostbyname"}:
        network_attempts.append(event)
        raise RuntimeError("JSMB score-blind preflight network denial")
sys.addaudithook(deny_network)

modules=json.loads(sys.argv[1])
assembled=sys.argv[2]
distributions=md.packages_distributions()
availability={name: bool(importlib.util.find_spec(name)) for name in modules}
versions={}
for name in modules:
    rows=[]
    for dist in distributions.get(name, []):
        try: rows.append({"distribution":dist,"version":md.version(dist)})
        except md.PackageNotFoundError: pass
    versions[name]=rows

torch_probe={"requested": "torch" in modules}
if availability.get("torch"):
    try:
        import torch
        torch_probe.update({
            "version":str(torch.__version__),
            "built_cuda":torch.version.cuda,
            "cuda_available":bool(torch.cuda.is_available()),
            "device_count":int(torch.cuda.device_count()),
            "arch_list":list(torch.cuda.get_arch_list()) if torch.cuda.is_available() else [],
        })
        if torch.cuda.is_available():
            torch_probe["device_name"]=str(torch.cuda.get_device_name(0))
            torch_probe["capability"]=list(torch.cuda.get_device_capability(0))
    except Exception as exc:
        torch_probe["error"]=type(exc).__name__+": "+str(exc)[:300]

module_load={"attempted":all(availability.values()),"success":False,"network_denied":True}
if module_load["attempted"]:
    try:
        payload=open(assembled,"rb").read()
        namespace={"__name__":"jsmb_score_blind_preflight","__file__":assembled}
        exec(compile(payload,assembled,"exec"),namespace,namespace)
        module_load["success"]=True
    except Exception as exc:
        module_load["error"]=type(exc).__name__+": "+str(exc)[:500]

print(json.dumps({
    "python_version":sys.version.split()[0],
    "availability":availability,
    "versions":versions,
    "torch":torch_probe,
    "module_load":module_load | {"network_attempts":network_attempts},
},sort_keys=True))
"""


def probe_runtime(
    python_executable: Path,
    modules: tuple[str, ...],
    assembled: bytes,
    gpu_device: int | None,
) -> Mapping[str, Any]:
    """Probe imports/module load/CUDA in an offline child without running main()."""

    executable = _executable_path(Path(python_executable))
    if not executable.is_file():
        return {"probe_error": "python_executable_missing"}
    environment = {
        key: value
        for key, value in os.environ.items()
        if key in {"HOME", "LANG", "LC_ALL", "PATH", "TMPDIR"}
        and not _SENSITIVE_ENV.search(key)
    }
    environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "WANDB_DISABLED": "true",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": "" if gpu_device is None else str(gpu_device),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    with tempfile.TemporaryDirectory(prefix="jsmb-b0-preflight-") as folder:
        source = Path(folder) / "released_initial.py"
        source.write_bytes(assembled)
        try:
            completed = subprocess.run(
                [
                    str(executable),
                    "-B",
                    "-c",
                    _RUNTIME_SCRIPT,
                    json.dumps(list(modules), separators=(",", ":")),
                    str(source),
                ],
                check=False,
                capture_output=True,
                timeout=60,
                env=environment,
            )
        except subprocess.TimeoutExpired:
            return {"probe_error": "runtime_probe_timeout"}
    stdout = completed.stdout.decode("utf-8", errors="replace").strip().splitlines()
    if completed.returncode != 0 or not stdout:
        return {
            "probe_error": "runtime_probe_failed",
            "returncode": completed.returncode,
            "stderr_tail": completed.stderr.decode("utf-8", errors="replace")[-1000:],
        }
    try:
        value = json.loads(stdout[-1])
    except json.JSONDecodeError:
        return {"probe_error": "runtime_probe_invalid_json"}
    return value if isinstance(value, dict) else {"probe_error": "runtime_probe_invalid_type"}


def _hf_cache_root() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _torch_cache_root() -> Path:
    if os.environ.get("TORCH_HOME"):
        return Path(os.environ["TORCH_HOME"]).expanduser() / "hub" / "checkpoints"
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "torch" / "hub" / "checkpoints"
    return Path.home() / ".cache" / "torch" / "hub" / "checkpoints"


def _asset_file_record(path: Path, root: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": path.relative_to(root).as_posix(),
        "resolved_object": resolved.name,
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def probe_assets(task_id: str) -> Mapping[str, Any]:
    """Check content-addressed local caches only; never fetch an asset."""

    records: list[dict[str, Any]] = []
    all_present = True
    for spec in ASSET_SPECS.get(task_id, ()):
        if spec.kind == "torch_hub":
            root = _torch_cache_root()
            matches = [root / spec.identity] if (root / spec.identity).is_file() else []
            present = len(matches) == 1
            files = [_asset_file_record(path, root) for path in matches]
        elif spec.kind == "torch_hub_glob":
            root = _torch_cache_root()
            matches = sorted(path for path in root.glob(spec.identity) if path.is_file())
            present = len(matches) >= 1
            files = [_asset_file_record(path, root) for path in matches]
        elif spec.kind == "huggingface":
            root = _hf_cache_root()
            model = root / ("models--" + spec.identity.replace("/", "--"))
            ref = model / "refs" / "main"
            revision = ref.read_text(encoding="utf-8").strip() if ref.is_file() else ""
            snapshot = model / "snapshots" / revision if revision else Path()
            files = []
            missing_groups: list[list[str]] = []
            if revision and snapshot.is_dir():
                for group in spec.required_files:
                    candidates = [snapshot / name for name in group]
                    existing = [path for path in candidates if path.is_file()]
                    if not existing:
                        missing_groups.append(list(group))
                    else:
                        files.append(_asset_file_record(existing[0], model))
                # Sharded models also require every shard named by the index.  We
                # record all snapshot links without reading model bytes.
                for path in sorted(snapshot.iterdir()):
                    if path.is_file() and path.name not in {row["path"] for row in files}:
                        files.append(_asset_file_record(path, model))
            else:
                missing_groups = [list(group) for group in spec.required_files]
            present = bool(revision) and snapshot.is_dir() and not missing_groups
            records.append(
                {
                    "kind": spec.kind,
                    "identity": spec.identity,
                    "present": present,
                    "revision": revision or None,
                    "missing_groups": missing_groups,
                    "files": files,
                    "cache_manifest_sha256": _stable_hash(files),
                }
            )
            all_present &= present
            continue
        else:  # pragma: no cover - constant table is closed above.
            raise PreflightError(f"unknown asset kind: {spec.kind}")
        records.append(
            {
                "kind": spec.kind,
                "identity": spec.identity,
                "present": present,
                "files": files,
                "cache_manifest_sha256": _stable_hash(files),
            }
        )
        all_present &= present
    return {
        "required": bool(ASSET_SPECS.get(task_id)),
        "all_present": all_present,
        "network_needed_if_attempted": bool(ASSET_SPECS.get(task_id)) and not all_present,
        "network_policy": "offline_fail_closed",
        "assets": records,
    }


def _check_source(reference_dir: Path, task_id: str) -> tuple[PreflightCheck, bytes | None, str | None]:
    try:
        reference = validate_reference(reference_dir)
        base, loader, algorithm = _source_paths(reference_dir, task_id)
        actual = {
            "base_dataloader_sha256": sha256_file(base),
            "data_loader_sha256": sha256_file(loader),
            "algo_sha256": sha256_file(algorithm),
        }
        expected = {
            "base_dataloader_sha256": BASE_DATALOADER_SHA256,
            "data_loader_sha256": RELEASED_INITIAL_HASHES[task_id]["data_loader_sha256"],
            "algo_sha256": RELEASED_INITIAL_HASHES[task_id]["algo_sha256"],
        }
        if actual != expected:
            return (
                PreflightCheck(
                    "source_pin",
                    "censored",
                    "released algorithm, loader, or BaseDataLoader hash drifted",
                    {"expected": expected, "actual": actual},
                ),
                None,
                None,
            )
        assembled = (
            base.read_bytes()
            + b"\n\n"
            + loader.read_bytes()
            + b"\n\n"
            + algorithm.read_bytes()
        )
        return (
            PreflightCheck(
                "source_pin",
                "pass",
                "exact pinned released BaseDataLoader, task loader, and algorithm verified",
                {
                    "commit": reference["commit"],
                    **actual,
                    "a_open_substitution": False,
                },
            ),
            assembled,
            hashlib.sha256(assembled).hexdigest(),
        )
    except Exception as exc:
        return (
            PreflightCheck(
                "source_pin",
                "censored",
                "pinned released source could not be verified",
                {"failure_class": type(exc).__name__, "message": str(exc)[:500]},
            ),
            None,
            None,
        )


def _check_public(data_root: Path, task_id: str) -> tuple[PreflightCheck, PreflightCheck, str | None]:
    prepared = Path(data_root).resolve() / task_id / "prepared"
    if os.path.lexists(prepared / "private"):
        boundary = PreflightCheck(
            "public_boundary",
            "censored",
            "prepared/private exists on the execution host",
            {"private_tree_opened": False},
        )
    else:
        boundary = PreflightCheck(
            "public_boundary",
            "pass",
            "prepared/private is absent; preflight is public-only",
            {"private_tree_opened": False},
        )
    try:
        manifest = discover_public_task(data_root, task_id)
        paths = {str(item["path"]) for item in manifest.files}
        layout = PUBLIC_LAYOUTS[task_id]
        missing_files = sorted(set(layout.files) - paths)
        missing_prefixes = sorted(
            prefix for prefix in layout.prefixes if not any(path.startswith(prefix) for path in paths)
        )
        if missing_files or missing_prefixes:
            layout_check = PreflightCheck(
                "public_layout",
                "censored",
                "prepared/public omits sources required by the frozen runtime staging contract",
                {
                    "missing_files": missing_files,
                    "missing_prefixes": missing_prefixes,
                    "manifest_sha256": manifest.manifest_sha256,
                },
            )
        else:
            archive_inspection = inspect_runtime_archives(
                prepared / "public", task_id
            )
            layout_check = PreflightCheck(
                "public_layout",
                "pass",
                "audited prepared files can be staged into the released loader path contract",
                {
                    "prepared_required_files": list(layout.files),
                    "prepared_required_prefixes": list(layout.prefixes),
                    "runtime_archive_rule_count": len(
                        RUNTIME_ARCHIVE_RULES.get(task_id, ())
                    ),
                    "runtime_archive_contract_sha256": archive_inspection[
                        "contract_sha256"
                    ],
                    "runtime_target_count": archive_inspection[
                        "runtime_target_count"
                    ],
                    "filename_aliases": archive_inspection["filename_aliases"],
                    "manifest_sha256": manifest.manifest_sha256,
                    "public_tree_sha256": manifest.public_tree_sha256,
                },
            )
        return boundary, layout_check, manifest.manifest_sha256
    except Exception as exc:
        return (
            boundary,
            PreflightCheck(
                "public_layout",
                "censored",
                "prepared/public could not be audited for the released loader",
                {"failure_class": type(exc).__name__, "message": str(exc)[:500]},
            ),
            None,
        )


def _runtime_checks(
    *,
    task_id: str,
    python_executable: Path,
    assembled: bytes | None,
    gpu_device: int | None,
    runtime_probe: RuntimeProbe,
) -> tuple[PreflightCheck, PreflightCheck, PreflightCheck]:
    if assembled is None:
        blocked = {"reason": "source_unavailable"}
        return (
            PreflightCheck("python_imports", "censored", "imports were not probed because source pin failed", blocked),
            PreflightCheck("module_load", "censored", "module load was not probed because source pin failed", blocked),
            PreflightCheck("accelerator", "censored", "accelerator compatibility was not probed because source pin failed", blocked),
        )
    try:
        modules = tuple(sorted(set(_imports(assembled)) | set(DYNAMIC_IMPORTS.get(task_id, ()))))
        raw = runtime_probe(Path(python_executable), modules, assembled, gpu_device)
        probe = dict(raw)
    except Exception as exc:
        probe = {"probe_error": type(exc).__name__, "message": str(exc)[:500]}
        modules = _imports(assembled)
    availability = probe.get("availability")
    if not isinstance(availability, Mapping):
        import_check = PreflightCheck(
            "python_imports",
            "censored",
            "runtime import availability probe failed",
            {"required_modules": list(modules), "probe": probe},
        )
    else:
        missing = sorted(name for name in modules if availability.get(name) is not True)
        import_check = PreflightCheck(
            "python_imports",
            "censored" if missing else "pass",
            (
                "required released-source Python imports are missing"
                if missing
                else "all released-source and dynamic runtime imports are discoverable"
            ),
            {
                "required_modules": list(modules),
                "missing_modules": missing,
                "versions": probe.get("versions", {}),
                "python_version": probe.get("python_version"),
            },
        )
    loaded = probe.get("module_load")
    success = isinstance(loaded, Mapping) and loaded.get("success") is True
    module_check = PreflightCheck(
        "module_load",
        "pass" if success else "censored",
        (
            "exact assembled released source imports and defines without running main"
            if success
            else "exact assembled released source does not load in this environment"
        ),
        dict(loaded) if isinstance(loaded, Mapping) else {"probe": probe},
    )

    torch = probe.get("torch")
    requires_cuda = task_id in CUDA_REQUIRED_BY_SOURCE
    uses_torch = "torch" in modules
    if not uses_torch:
        accelerator = PreflightCheck(
            "accelerator",
            "pass",
            "released source is CPU-native and does not import Torch",
            {"execution_mode": "cpu", "cuda_required_by_source": False},
        )
    elif not isinstance(torch, Mapping) or torch.get("error"):
        accelerator = PreflightCheck(
            "accelerator",
            "censored",
            "Torch accelerator probe failed",
            {"torch": torch},
        )
    elif gpu_device is None:
        accelerator = PreflightCheck(
            "accelerator",
            "censored" if requires_cuda else "pass",
            (
                "released source hard-codes fp16 and cannot execute on CPU"
                if requires_cuda
                else "released source has a CPU fallback; CUDA remains a campaign-budget recommendation"
            ),
            {
                "execution_mode": "cpu",
                "cuda_required_by_source": requires_cuda,
                "cuda_recommended_for_budget": task_id in CUDA_RECOMMENDED_FOR_BUDGET,
                "torch": dict(torch),
            },
        )
    elif torch.get("cuda_available") is not True or int(torch.get("device_count", 0)) < 1:
        accelerator = PreflightCheck(
            "accelerator",
            "censored",
            "selected GPU is not visible to this Python/Torch environment",
            {"selected_gpu": gpu_device, "torch": dict(torch)},
        )
    else:
        capability = torch.get("capability")
        arch_list = tuple(map(str, torch.get("arch_list", [])))
        arch = (
            f"sm_{int(capability[0])}{int(capability[1])}"
            if isinstance(capability, list) and len(capability) == 2
            else None
        )
        supported = arch is None or not arch_list or arch in arch_list
        accelerator = PreflightCheck(
            "accelerator",
            "pass" if supported else "censored",
            (
                "selected CUDA device is visible and supported by the Torch binary"
                if supported
                else "Torch binary does not contain code for the selected CUDA capability"
            ),
            {"selected_gpu": gpu_device, "derived_arch": arch, "torch": dict(torch)},
        )
    return import_check, module_check, accelerator


def preflight_task(
    *,
    task_id: str,
    reference_dir: Path,
    data_root: Path,
    python_executable: Path | None = None,
    gpu_device: int | None = None,
    report_path: Path | None = None,
    runtime_probe: RuntimeProbe = probe_runtime,
    runtime_probe_identity: str = "offline-subprocess-module-load-v1",
    asset_probe: AssetProbe = probe_assets,
) -> ReleasedB0Preflight:
    """Evaluate and optionally seal one score-blind released-B0 preflight."""

    if task_id not in JSMB_TASK_IDS:
        raise PreflightError(f"task is outside locked JSMB-8: {task_id}")
    if gpu_device is not None and gpu_device not in {1, 2, 3}:
        raise PreflightError("preflight may select only GPU 1, 2, or 3")
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", runtime_probe_identity):
        raise PreflightError("runtime probe identity is invalid")
    executable = _executable_path(Path(python_executable or sys.executable))
    source_check, assembled, assembled_sha = _check_source(reference_dir, task_id)
    boundary_check, layout_check, public_sha = _check_public(data_root, task_id)
    import_check, module_check, accelerator_check = _runtime_checks(
        task_id=task_id,
        python_executable=executable,
        assembled=assembled,
        gpu_device=gpu_device,
        runtime_probe=runtime_probe,
    )
    try:
        assets = dict(asset_probe(task_id))
        asset_ok = assets.get("all_present") is True
        asset_check = PreflightCheck(
            "offline_assets",
            "pass" if asset_ok else "censored",
            (
                "all model assets required by released source are present in local offline caches"
                if asset_ok
                else "released source requires model assets absent from local offline caches"
            ),
            assets,
        )
    except Exception as exc:
        asset_check = PreflightCheck(
            "offline_assets",
            "censored",
            "offline model-cache probe failed",
            {"failure_class": type(exc).__name__, "message": str(exc)[:500]},
        )
    checks = (
        source_check,
        boundary_check,
        layout_check,
        import_check,
        module_check,
        asset_check,
        accelerator_check,
    )
    status = "censored" if any(check.status == "censored" for check in checks) else "ready"
    payload = {
        "schema_version": 1,
        "version": PREFLIGHT_VERSION,
        "task_id": task_id,
        "status": status,
        "checks": [check.to_dict() for check in checks],
        "datamaster_commit": PINNED_DATAMASTER_COMMIT,
        "public_manifest_sha256": public_sha,
        "source_assembled_sha256": assembled_sha,
        "python_executable": str(executable),
        "gpu_device": gpu_device,
        "runtime_probe_identity": runtime_probe_identity,
        "training_started": False,
        "private_score_accessed": False,
        "network_accessed": False,
    }
    result = ReleasedB0Preflight(
        task_id=task_id,
        status=status,
        checks=checks,
        datamaster_commit=PINNED_DATAMASTER_COMMIT,
        public_manifest_sha256=public_sha,
        source_assembled_sha256=assembled_sha,
        python_executable=str(executable),
        gpu_device=gpu_device,
        runtime_probe_identity=runtime_probe_identity,
        training_started=False,
        private_score_accessed=False,
        network_accessed=False,
        report_sha256=_stable_hash(payload),
    )
    result.validate()
    if report_path is not None:
        _write_once(Path(report_path), _canonical(result.to_dict()))
    return result


def preflight_campaign(
    *,
    task_ids: Sequence[str],
    reference_dir: Path,
    data_root: Path,
    output_root: Path,
    python_executable: Path | None = None,
    gpu_device: int | None = None,
) -> tuple[ReleasedB0Preflight, ...]:
    """Seal task reports and a hash-bound campaign index."""

    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise PreflightError("campaign tasks must be nonempty and unique")
    root = Path(output_root).resolve()
    results = tuple(
        preflight_task(
            task_id=task_id,
            reference_dir=reference_dir,
            data_root=data_root,
            python_executable=python_executable,
            gpu_device=gpu_device,
            report_path=root / f"{task_id}.json",
        )
        for task_id in task_ids
    )
    index = {
        "schema_version": 1,
        "version": PREFLIGHT_VERSION,
        "tasks": [
            {
                "task_id": result.task_id,
                "status": result.status,
                "report_sha256": result.report_sha256,
            }
            for result in results
        ],
        "ready": sum(result.status == "ready" for result in results),
        "censored": sum(result.status == "censored" for result in results),
        "training_started": False,
        "private_score_accessed": False,
        "network_accessed": False,
    }
    _write_once(root / "index.json", _canonical(index | {"index_sha256": _stable_hash(index)}))
    return results


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--gpu-device", type=int)
    parser.add_argument("--task-id", action="append", choices=JSMB_TASK_IDS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    tasks = tuple(args.task_id or JSMB_TASK_IDS)
    results = preflight_campaign(
        task_ids=tasks,
        reference_dir=args.reference_dir,
        data_root=args.data_root,
        output_root=args.output_root,
        python_executable=args.python_executable,
        gpu_device=args.gpu_device,
    )
    summary = {
        "ready": [result.task_id for result in results if result.status == "ready"],
        "censored": [result.task_id for result in results if result.status == "censored"],
        "training_started": False,
        "private_score_accessed": False,
        "network_accessed": False,
    }
    sys.stdout.buffer.write(_canonical(summary))
    return 0 if not summary["censored"] else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ASSET_SPECS",
    "PREFLIGHT_VERSION",
    "PUBLIC_LAYOUTS",
    "PreflightCheck",
    "PreflightError",
    "PreflightResumeError",
    "ReleasedB0Preflight",
    "main",
    "preflight_campaign",
    "preflight_task",
    "probe_assets",
    "probe_runtime",
]
