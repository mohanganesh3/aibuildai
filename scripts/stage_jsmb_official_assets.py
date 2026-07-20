#!/usr/bin/env python3
"""Pin, acquire, verify, and activate the public B0 model assets.

This utility is deliberately score-blind: it reads no task data, launches no
training, and accepts no credentials.  Every immutable pin is written before
the first content request.  Final activation is followed by offline-only model
construction using the same public package APIs as the released baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
ASSET_STAGE_VERSION = "jsmb-official-assets-v1"
HF_REPO = "microsoft/deberta-v3-base"
HF_REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
HF_FILES = {
    "config.json": {
        "bytes": 579,
        "git_blob": "904b7ba900060d5ff61289fb29bee393189716c7",
    },
    "pytorch_model.bin": {
        "bytes": 371_146_213,
        "sha256": "691d48a2800b926a19e3051def466fc2cca4f59a15e42ce4a0cf7f1b380b5e33",
    },
    "spm.model": {
        "bytes": 2_464_616,
        "sha256": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
    },
    "tokenizer_config.json": {
        "bytes": 52,
        "git_blob": "acfd94e399c5659e4bed75f91b4ee24b111fc7a6",
    },
}
TORCH_ASSETS = {
    "resnet18": {
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "filename": "resnet18-f37072fd.pth",
        "bytes": 46_830_571,
        "sha256": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        "consumer": "aerial-cactus-identification",
        "consumer_sha256": "5fafbd22431400aacd4032769c6270d4fde5ca282181a5fd9a377edae42613d9",
    },
    "efficientnet_b0": {
        "url": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
        "filename": "efficientnet_b0_rwightman-7f5810bc.pth",
        "bytes": 21_444_401,
        "sha256": "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",
        "consumer": "leaf-classification",
        "consumer_sha256": "840468f5e71ebd8d5c0d281d75c39de2f6f4bd8a3722d63ee038a2189ac5a64b",
        "compatibility_alias": "efficientnet_b0_rwightman-3dd342df.pth",
        "alias_reason": (
            "torchvision-0.13.1 enum filename has an upstream-corrected hash; "
            "the alias is byte-identical to the corrected official asset"
        ),
    },
}


class AssetStageError(RuntimeError):
    pass


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _receipt(payload: dict[str, Any]) -> dict[str, Any]:
    return {**payload, "receipt_sha256": hashlib.sha256(_canonical(payload)).hexdigest()}


def _write_once(path: Path, value: dict[str, Any]) -> None:
    raw = _canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise AssetStageError(f"immutable receipt drifted: {path.name}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_pin_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AssetStageError(f"immutable pin receipt is unreadable: {path.name}") from exc
        stable = {key: value for key, value in existing.items() if key not in {"pinned_at_utc", "receipt_sha256"}}
        expected = {key: value for key, value in payload.items() if key != "pinned_at_utc"}
        if path.is_symlink() or stable != expected:
            raise AssetStageError(f"immutable pin receipt drifted: {path.name}")
        return
    _write_once(path, _receipt(payload))


def _pin_receipts(
    *, receipt_root: Path, torch_cache: Path, hf_cache: Path
) -> dict[str, Path]:
    now = datetime.now(timezone.utc).isoformat()
    paths: dict[str, Path] = {}
    for identity, spec in TORCH_ASSETS.items():
        payload = {
            "schema_version": SCHEMA_VERSION,
            "version": ASSET_STAGE_VERSION,
            "role": "official_public_asset_pin",
            "pinned_at_utc": now,
            "identity": identity,
            "producer": "download.pytorch.org",
            "immutable_url": spec["url"],
            "expected_filename": spec["filename"],
            "expected_bytes": spec["bytes"],
            "expected_sha256": spec["sha256"],
            "consumer_task": spec["consumer"],
            "consumer_source_sha256": spec["consumer_sha256"],
            "cache_root": str(torch_cache),
            "final_path": str(torch_cache / str(spec["filename"])),
            "compatibility_alias": spec.get("compatibility_alias"),
            "compatibility_alias_reason": spec.get("alias_reason"),
            "authentication": "none",
            "training_started": False,
            "score_accessed": False,
            "offline_after_activation": True,
        }
        path = receipt_root / f"{identity}--pin.json"
        _write_pin_once(path, payload)
        paths[identity] = path

    hf_payload = {
        "schema_version": SCHEMA_VERSION,
        "version": ASSET_STAGE_VERSION,
        "role": "official_public_hf_snapshot_pin",
        "pinned_at_utc": now,
        "repo_id": HF_REPO,
        "resolved_commit": HF_REVISION,
        "immutable_base_url": f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}",
        "allowlist": HF_FILES,
        "selected_metadata_sha256": "ad3df0736a60d787f3452141ed49223a904b10e184f2f785657bf49f0b3a7a61",
        "consumer_task": "jigsaw-toxic-comment-classification-challenge",
        "consumer_loader_sha256": "c103ffd16d091f97489e1301695a236c8e2d00488d853ac1db1b9670abc4db27",
        "consumer_algorithm_sha256": "226ea9fa7de1377e67b6a1b13a0dec9e45a3cfee5a1ca8eea0c9ad185e8532f0",
        "cache_root": str(hf_cache),
        "authentication": "none",
        "training_started": False,
        "score_accessed": False,
        "offline_after_activation": True,
    }
    path = receipt_root / f"microsoft--deberta-v3-base--{HF_REVISION}--pin.json"
    _write_pin_once(path, hf_payload)
    paths["deberta_v3_base"] = path
    return paths


def _download_verified(url: str, target: Path, size: int, expected_sha: str) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.is_symlink() or not target.is_file():
            raise AssetStageError(f"asset target is not a regular file: {target}")
        if target.stat().st_size != size or _sha(target) != expected_sha:
            raise AssetStageError(f"existing asset content drifted: {target.name}")
        return url
    temporary = target.with_name(f".{target.name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    written = 0
    final_url = url
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "jsmb-asset-stage/1"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open(
            "xb"
        ) as output:
            final_url = response.geturl()
            while chunk := response.read(1024 * 1024):
                written += len(chunk)
                if written > size:
                    raise AssetStageError("asset exceeded pinned size")
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if written != size or digest.hexdigest() != expected_sha:
            raise AssetStageError("downloaded asset differs from immutable pin")
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return final_url


def _stage_torch_assets(receipt_root: Path, torch_cache: Path) -> None:
    for identity, spec in TORCH_ASSETS.items():
        target = torch_cache / str(spec["filename"])
        final_url = _download_verified(
            str(spec["url"]), target, int(spec["bytes"]), str(spec["sha256"])
        )
        alias = spec.get("compatibility_alias")
        alias_path: Path | None = None
        if alias:
            alias_path = torch_cache / str(alias)
            if alias_path.exists():
                if alias_path.is_symlink() or _sha(alias_path) != spec["sha256"]:
                    raise AssetStageError("EfficientNet compatibility alias drifted")
            else:
                os.link(target, alias_path)
            if alias_path.stat().st_size != spec["bytes"]:
                raise AssetStageError("EfficientNet compatibility alias size drifted")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "version": ASSET_STAGE_VERSION,
            "role": "official_public_asset_content",
            "identity": identity,
            "requested_url": spec["url"],
            "response_url": final_url,
            "path": str(target),
            "bytes": target.stat().st_size,
            "sha256": _sha(target),
            "regular_file": target.is_file() and not target.is_symlink(),
            "compatibility_alias_path": str(alias_path) if alias_path else None,
            "compatibility_alias_sha256": _sha(alias_path) if alias_path else None,
            "compatibility_alias_same_inode": (
                target.stat().st_ino == alias_path.stat().st_ino if alias_path else None
            ),
            "training_started": False,
            "score_accessed": False,
        }
        _write_once(receipt_root / f"{identity}--content.json", _receipt(payload))


def _stage_hf_asset(receipt_root: Path, hf_cache: Path) -> Path:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=HF_REPO,
            revision=HF_REVISION,
            allow_patterns=tuple(HF_FILES),
            cache_dir=hf_cache,
            token=False,
        )
    )
    expected_snapshot = (
        hf_cache
        / "models--microsoft--deberta-v3-base"
        / "snapshots"
        / HF_REVISION
    )
    if snapshot.resolve() != expected_snapshot.resolve():
        raise AssetStageError("Hugging Face snapshot resolved outside the immutable pin")
    files: list[dict[str, Any]] = []
    for name, expected in HF_FILES.items():
        path = snapshot / name
        if not path.exists() or not path.is_file() or path.stat().st_size != expected["bytes"]:
            raise AssetStageError(f"Hugging Face asset missing or changed: {name}")
        digest = _sha(path)
        expected_digest = expected.get("sha256")
        if expected_digest is not None and digest != expected_digest:
            raise AssetStageError(f"Hugging Face asset hash changed: {name}")
        resolved = path.resolve()
        try:
            resolved.relative_to(hf_cache.resolve())
        except ValueError as exc:
            raise AssetStageError("Hugging Face blob escapes the pinned cache") from exc
        files.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "snapshot_symlink": path.is_symlink(),
                "resolved_blob": str(resolved),
            }
        )

    reference = hf_cache / "models--microsoft--deberta-v3-base" / "refs" / "main"
    reference.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=reference.parent, delete=False
    ) as handle:
        # huggingface_hub 0.36 reads refs verbatim (without stripping), so the
        # cache-native ref file must contain the 40-hex commit and no newline.
        handle.write(HF_REVISION)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, reference)
    if reference.read_text(encoding="utf-8").strip() != HF_REVISION:
        raise AssetStageError("Hugging Face main reference activation failed")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "version": ASSET_STAGE_VERSION,
        "role": "official_public_hf_snapshot_content",
        "repo_id": HF_REPO,
        "revision": HF_REVISION,
        "snapshot": str(snapshot),
        "files": files,
        "ref_main": str(reference),
        "ref_main_active": HF_REVISION,
        "authentication": "none",
        "training_started": False,
        "score_accessed": False,
    }
    _write_once(
        receipt_root / f"microsoft--deberta-v3-base--{HF_REVISION}--content.json",
        _receipt(payload),
    )
    return snapshot


def _offline_activation(receipt_root: Path, torch_cache: Path, snapshot: Path) -> None:
    # Any accidental socket operation during activation is a hard failure.
    original_connect = socket.socket.connect

    def deny_connect(self, address):  # type: ignore[no-untyped-def]
        raise AssetStageError(f"network attempted during offline activation: {address!r}")

    socket.socket.connect = deny_connect  # type: ignore[method-assign]
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_CACHE": str(snapshot.parents[2]),
            "TRANSFORMERS_OFFLINE": "1",
            "TORCH_HOME": str(torch_cache.parents[1]),
        }
    )
    checks: dict[str, Any] = {}
    try:
        from torchvision import models
        from transformers import AutoModel, AutoTokenizer

        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        checks["resnet18_parameters"] = sum(item.numel() for item in resnet.parameters())
        del resnet
        efficientnet = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )
        checks["efficientnet_b0_parameters"] = sum(
            item.numel() for item in efficientnet.parameters()
        )
        del efficientnet
        tokenizer = AutoTokenizer.from_pretrained(HF_REPO, local_files_only=True)
        model = AutoModel.from_pretrained(HF_REPO, local_files_only=True)
        checks["deberta_tokenizer_class"] = type(tokenizer).__name__
        checks["deberta_model_class"] = type(model).__name__
        checks["deberta_parameters"] = sum(item.numel() for item in model.parameters())
        checks["deberta_snapshot"] = str(snapshot)
        del tokenizer, model
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "version": ASSET_STAGE_VERSION,
        "role": "offline_asset_activation",
        "checks": checks,
        "network_denied": True,
        "network_attempted": False,
        "training_started": False,
        "score_accessed": False,
    }
    _write_once(receipt_root / "offline-activation.json", _receipt(payload))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt-root", type=Path, required=True)
    parser.add_argument("--torch-cache", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    args = parser.parse_args()
    receipt_root = args.receipt_root.resolve()
    torch_cache = args.torch_cache.resolve()
    hf_cache = args.hf_cache.resolve()
    torch_cache.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    pins = _pin_receipts(
        receipt_root=receipt_root, torch_cache=torch_cache, hf_cache=hf_cache
    )
    print(
        json.dumps(
            {
                "phase": "pins_written_before_acquisition",
                "pin_receipts": {key: str(value) for key, value in pins.items()},
            },
            sort_keys=True,
        ),
        flush=True,
    )
    _stage_torch_assets(receipt_root, torch_cache)
    snapshot = _stage_hf_asset(receipt_root, hf_cache)
    _offline_activation(receipt_root, torch_cache, snapshot)

    receipt_hashes = {
        path.name: _sha(path) for path in sorted(receipt_root.glob("*.json"))
    }
    print(
        json.dumps(
            {
                "status": "complete",
                "receipt_hashes": receipt_hashes,
                "training_started": False,
                "score_accessed": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
