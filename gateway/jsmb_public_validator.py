#!/usr/bin/env python3
"""Public-only DataMaster submission validator for the JSMB isolation seam."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, request

from src.jsmb_tasks import TaskAdapterError, discover_public_task, validate_submission


def create_app(data_root: Path, task_id: str) -> Flask:
    data_root = Path(data_root).resolve(strict=True)
    manifest = discover_public_task(data_root, task_id)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024

    @app.get("/health")
    def health():
        return jsonify({"status": "running", "scope": "public_submission_shape_only"})

    @app.post("/validate")
    def validate():
        if request.headers.get("exp-id") != task_id or "file" not in request.files:
            return jsonify({"error": "invalid public validation request"}), 400
        # Keep the temporary file beneath the already audited data root.  On
        # macOS the process-wide temp directory is commonly spelled ``/var``
        # even though it is a symlink to ``/private/var``; the isolation layer
        # correctly rejects that symlink chain.
        descriptor, name = tempfile.mkstemp(
            prefix="jsmb-candidate-", suffix=".csv", dir=data_root
        )
        os.close(descriptor)
        path = Path(name)
        try:
            request.files["file"].save(path)
            record = validate_submission(path, manifest)
            return jsonify(
                {
                    "is_valid": True,
                    "result": {
                        "task_id": record.task_id,
                        "submission_sha256": record.submission_sha256,
                        "row_count": record.row_count,
                        "columns": list(record.columns),
                        "id_order_sha256": record.id_order_sha256,
                        "finite_values": record.finite_values,
                        "score_accessed": False,
                        "validation_sha256": record.validation_sha256,
                    },
                }
            )
        except (TaskAdapterError, OSError) as exc:
            return jsonify({"error": "public submission validation failed", "details": str(exc)}), 400
        finally:
            path.unlink(missing_ok=True)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    create_app(args.data_root, args.task_id).run(
        host=args.host, port=args.port, debug=False, use_reloader=False
    )


if __name__ == "__main__":
    main()
