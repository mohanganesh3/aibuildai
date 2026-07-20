"""Command-line interface for offline verification and deterministic smoke checks."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .common import GENESIS_HASH
from .integrity import verify_package
from .ledger import AppendOnlyJSONL
from .models import AlgorithmManifest


def _hash(character: str) -> str:
    return character * 64


def smoke() -> dict[str, object]:
    algorithm = AlgorithmManifest.create(
        task_id="spooky-author-identification",
        producer_identity="a_open",
        agent_seed=0,
        plan_sha256=_hash("1"),
        compiler_grammar_sha256=_hash("2"),
        code_sha256=_hash("3"),
        config_sha256=_hash("4"),
        tuning_history_sha256=_hash("5"),
        oof_predictions_sha256=_hash("6"),
        inference_entrypoint="generated/infer.py",
        submission_entrypoint="generated/submit.py",
        capabilities=("cpu", "predict_proba"),
    )
    with tempfile.TemporaryDirectory(prefix="jsmb-smoke-") as directory:
        ledger = AppendOnlyJSONL(Path(directory) / "algorithms.jsonl", "algorithm_manifest")
        before = ledger.root_hash
        after = ledger.append(algorithm)
        restored = ledger.read()[0]
        return {
            "ok": before == GENESIS_HASH and after == ledger.root_hash and restored == algorithm,
            "record_id": algorithm.algorithm_id,
            "ledger_root": after,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jsmb", description="Verify the immutable JSMB-8 package")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify", help="verify protocol, evidence, and integrity")
    verify_parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    verify_parser.add_argument("--complete", action="store_true", help="require all final experiment ledgers")
    subparsers.add_parser("smoke", help="exercise content addressing and ledger round-trip")
    args = parser.parse_args(argv)
    if args.command == "smoke":
        payload = smoke()
        print(json.dumps(payload, sort_keys=True))
        return 0 if payload["ok"] else 1
    report = verify_package(args.root, require_complete=args.complete)
    print(json.dumps(report.to_dict(), sort_keys=True))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
