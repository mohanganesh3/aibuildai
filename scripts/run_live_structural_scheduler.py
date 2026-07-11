#!/usr/bin/env python3
"""Execute the prospective structural scheduler one revealed grid cell at a time."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from src.prospective_scheduler_v2 import (
    Cell,
    LiveDecisionLedger,
    LiveObservation,
    StructuralSchedulerV2,
    run_live_trajectory,
)
from src.run_grid import atomic_write_json, cell_paths, load_spec, sha256_file, stable_json_hash


class GridCellEvaluator:
    def __init__(
        self,
        *,
        spec_path: Path,
        python: Path,
        threads: int,
        seed_workers: int,
    ) -> None:
        self.spec_path = spec_path
        self.python = python
        self.threads = threads
        self.seed_workers = seed_workers
        self.spec, self.execution_spec_sha256 = load_spec(spec_path)
        self.project_root = Path(__file__).resolve().parents[1]
        if "template" in spec_path.name or "__SELECTION" in spec_path.read_text():
            raise RuntimeError("live scheduler requires the materialized frozen execution spec")

    def _run_seed(self, cell: Cell, seed: int) -> None:
        row, column = cell
        command = [
            str(self.python),
            "src/run_grid.py",
            "--spec",
            str(self.spec_path),
            "--only-row",
            row,
            "--only-col",
            column,
            "--only-seed",
            str(seed),
            "--column-scope",
            "all",
            "--threads",
            str(self.threads),
        ]
        environment = dict(os.environ)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[name] = str(self.threads)
        completed = subprocess.run(
            command,
            cwd=self.project_root,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log_path = Path(
            f"out/{self.spec['task']}_live_logs/{row}__{column}__{seed}.log"
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(
                f"grid cell {row}/{column}/seed{seed} failed; inspect {log_path}"
            )

    def __call__(self, cell: Cell) -> LiveObservation:
        seeds = [int(value) for value in self.spec["seeds"]]
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.seed_workers, len(seeds))
        ) as executor:
            futures = [executor.submit(self._run_seed, cell, seed) for seed in seeds]
            for future in futures:
                future.result()
        results: list[dict[str, Any]] = []
        artifact_records: list[dict[str, str]] = []
        for seed in seeds:
            paths = cell_paths(str(self.spec["task"]), cell[0], cell[1], seed)
            if not all(paths[name].exists() for name in ("result", "oof", "meta")):
                raise RuntimeError(f"completed cell artifacts are missing for {cell}/seed{seed}")
            result = json.loads(paths["result"].read_text(encoding="utf-8"))
            if result.get("spec_hash") != self.execution_spec_sha256:
                raise RuntimeError("live cell belongs to a different execution spec")
            results.append(result)
            artifact_records.append(
                {
                    "seed": str(seed),
                    "result_sha256": sha256_file(paths["result"]),
                    "oof_sha256": sha256_file(paths["oof"]),
                    "meta_sha256": sha256_file(paths["meta"]),
                }
            )
        return LiveObservation(
            cell=cell,
            loss=float(sum(float(value["cv_logloss"]) for value in results) / len(results)),
            process_cost_s=float(sum(float(value["cpu_s"]) for value in results)),
            artifact_sha256=stable_json_hash(artifact_records),
        )


def scheduler_from_spec(spec: dict[str, Any]) -> StructuralSchedulerV2:
    cfg = spec["scheduler_v2"]
    external = [
        str(name)
        for name, value in spec["columns"].items()
        if value.get("op") == "approved_external_csv"
    ]
    return StructuralSchedulerV2(
        algorithms=list(spec["rows"]),
        data_states=list(spec["columns"]),
        anchor_algorithm=str(spec["anchor_row"]),
        baseline_data=str(spec["baseline_column"]),
        external_data_states=external,
        interaction_tolerance=float(cfg["interaction_tolerance_logloss"]),
        target_regret=float(cfg["target_regret_logloss"]),
        min_interaction_probes=int(cfg["min_interaction_probes"]),
        max_interaction_probes=int(cfg["max_interaction_probes"]),
        external_risk_multiplier=float(cfg["external_interaction_risk_multiplier"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed-workers", type=int, default=3)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    scheduler = scheduler_from_spec(spec)
    ledger_path = args.ledger or Path(
        f"out/{spec['task']}_live_scheduler_v2.jsonl"
    )
    output_path = args.output or Path(
        f"out/{spec['task']}_live_scheduler_v2_summary.json"
    )
    ledger = LiveDecisionLedger(ledger_path, scheduler.config_sha256)
    evaluator = GridCellEvaluator(
        spec_path=args.spec,
        python=args.python,
        threads=args.threads,
        seed_workers=args.seed_workers,
    )
    history, terminal = run_live_trajectory(
        scheduler=scheduler,
        evaluator=evaluator,
        ledger=ledger,
    )
    selected = min(
        history,
        key=lambda value: (
            value.loss,
            scheduler.cells.index(value.cell),
        ),
    )
    payload = {
        "schema_version": 1,
        "task": spec["task"],
        "role": "prospective_live_structural_scheduler_v2",
        "scheduler_config": scheduler.config_dict(),
        "scheduler_config_sha256": scheduler.config_sha256,
        "scientific_spec_sha256": stable_json_hash(
            {key: value for key, value in spec.items() if key != "external_data_confirmed_legal"}
        ),
        "spec_file_sha256": sha256_file(args.spec),
        "logical_cells_evaluated": len(history),
        "total_logical_cells": len(scheduler.cells),
        "observations": [value.to_dict() for value in history],
        "selected_cell": list(selected.cell),
        "selected_loss": selected.loss,
        "terminal_decision": terminal.to_dict(),
        "ledger": ledger.audit(),
    }
    atomic_write_json(output_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
