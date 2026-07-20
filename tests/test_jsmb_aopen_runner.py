from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.jsmb_v1.jsmb import AlgorithmManifest
from src.jsmb_aopen import (
    TaskContext,
    canonical_json,
    deterministic_designer_payload,
    deterministic_manager_payload,
    parse_manager_response,
    sha256_json,
)
from src.jsmb_aopen_runner import (
    FinalizationRequest,
    FinalizationResult,
    NoSuccessfulCandidateError,
    ProfileFinalizationError,
    ProfileRunnerError,
    PublicEvaluation,
    PublicEvaluationRequest,
    ResumeDriftError,
    run_aopen_profile,
)


EVALUATOR_SHA = sha256_json({"unit": "public-evaluator-v1"})
FINALIZER_SHA = sha256_json({"unit": "public-finalizer-v1"})
TASK = TaskContext(
    "spooky-author-identification",
    "text_classification",
    "classification",
    "multiclass_log_loss",
    "minimize",
)


def costs(value: float = 1.0):
    return {
        "process_cpu_s": value,
        "wall_s": value / 2,
        "max_rss_mb": 128.0 + value,
        "gpu_s": 0.0,
    }


def zero_costs():
    return {
        "process_cpu_s": 0.0,
        "wall_s": 0.0,
        "max_rss_mb": 0.0,
        "gpu_s": 0.0,
    }


class RecordingEvaluator:
    def __init__(self, *, fail_indices=(), tie=False):
        self.calls: list[PublicEvaluationRequest] = []
        self.fail_indices = set(fail_indices)
        self.tie = tie

    def __call__(self, request: PublicEvaluationRequest) -> PublicEvaluation:
        self.calls.append(request)
        if request.evaluation_index in self.fail_indices:
            return PublicEvaluation.failure(
                failure_code="public_fit_failed",
                costs=costs(10 + request.evaluation_index),
            )
        metric = 0.5 if self.tie else 1.0 - request.evaluation_index / 100.0
        return PublicEvaluation.success(
            metric_value=metric,
            oof_predictions={
                "evaluation_index": request.evaluation_index,
                "values": [metric, 1.0 - metric],
            },
            costs=costs(1 + request.evaluation_index),
        )


class RecordingFinalizer:
    def __init__(self, *, checkpoint: bytes | None = b"deterministic-checkpoint-v1"):
        self.calls: list[FinalizationRequest] = []
        self.checkpoint = checkpoint

    def __call__(self, request: FinalizationRequest) -> FinalizationResult:
        self.calls.append(request)
        return FinalizationResult.create(
            oof_predictions={
                "refit": True,
                "selected_evaluation_index": request.selected_evaluation_index,
                "values": [0.25, 0.75],
            },
            costs=costs(50),
            checkpoint_bytes=self.checkpoint,
        )


class DeterministicPlannerTransport:
    def __init__(self, task: TaskContext, seed: int):
        self.task = task
        self.seed = seed
        self.calls = []
        self.manager = None

    def complete(self, request):
        self.calls.append(copy.deepcopy(request))
        stage = request["metadata"]["stage"]
        if stage == "manager":
            payload = deterministic_manager_payload(self.task, self.seed)
            self.manager = parse_manager_response(
                payload, expected_task=self.task, expected_seed=self.seed
            )
            return payload
        assert stage == "designer"
        assert self.manager is not None
        return deterministic_designer_payload(self.task, self.manager)


def run_smoke(
    output: Path,
    *,
    task: TaskContext = TASK,
    evaluator=None,
    finalizer=None,
    evaluator_sha=EVALUATOR_SHA,
    finalizer_sha=FINALIZER_SHA,
):
    evaluator = evaluator or RecordingEvaluator()
    finalizer = finalizer or RecordingFinalizer()
    result = run_aopen_profile(
        task,
        0,
        output,
        public_evaluator=evaluator,
        evaluator_sha256=evaluator_sha,
        finalizer=finalizer,
        finalizer_sha256=finalizer_sha,
        planner_mode="deterministic_mock",
    )
    return result, evaluator, finalizer


def tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_smoke_evaluates_every_candidate_rung_and_materializes_hash_bound_bundle(
    tmp_path: Path,
):
    evaluator = RecordingEvaluator(fail_indices={14})
    finalizer = RecordingFinalizer()
    result, _, _ = run_smoke(
        tmp_path / "profile", evaluator=evaluator, finalizer=finalizer
    )
    assert [request.evaluation_index for request in evaluator.calls] == list(range(15))
    assert len({request.candidate.candidate_id for request in evaluator.calls}) == 5
    by_candidate = {}
    for request in evaluator.calls:
        by_candidate.setdefault(request.candidate.candidate_id, []).append(
            request.candidate.tuning_rung
        )
        assert request.evaluation_scope == "public_validation_only"
        assert request.agent_seed == 0
    assert by_candidate == {
        "anchor": [0, 1, 2],
        "c1": [0, 1, 2],
        "c2": [0, 1, 2],
        "c3": [0, 1, 2],
        "c4": [0, 1, 2],
    }
    # Rung 14 is the best metric but explicitly failed, so deterministic selection
    # falls back to the best valid public result at index 13.
    assert result.evaluation_count == 15
    assert result.failed_evaluation_count == 1
    assert result.selected_candidate_id == evaluator.calls[13].candidate.candidate_id
    assert result.selected_tuning_rung == evaluator.calls[13].candidate.tuning_rung
    assert len(finalizer.calls) == 1
    assert finalizer.calls[0].selected_evaluation_index == 13
    assert finalizer.calls[0].evaluation_scope == "public_training_and_validation_only"

    expected_files = {
        "algorithm_manifest.json",
        "bundle_manifest.json",
        "checkpoint.bin",
        "config.json",
        "inference.py",
        "oof_predictions.json",
        "plan.json",
        "plugin.py",
        "submission.py",
        "tuning_history.json",
    }
    assert {path.name for path in result.output_dir.iterdir()} == expected_files
    assert not (tmp_path / ".profile.work").exists()
    manifest = AlgorithmManifest.from_dict(
        load_json(result.output_dir / "algorithm_manifest.json")
    )
    assert manifest == result.algorithm_manifest
    assert manifest.producer_identity == "a_open"
    assert manifest.task_id == TASK.task_id
    assert manifest.agent_seed == 0
    assert manifest.code_sha256 == hashlib.sha256(
        (result.output_dir / "plugin.py").read_bytes()
    ).hexdigest()
    assert manifest.config_sha256 == hashlib.sha256(
        (result.output_dir / "config.json").read_bytes()
    ).hexdigest()
    assert manifest.checkpoint_sha256 == hashlib.sha256(
        b"deterministic-checkpoint-v1"
    ).hexdigest()
    assert "checkpoint" in manifest.capabilities
    tuning = load_json(result.output_dir / "tuning_history.json")
    assert len(tuning) == 15
    assert tuning[14]["status"] == "failed"
    assert tuning[14]["failure_code"] == "public_fit_failed"
    assert tuning[14]["costs"] == costs(24)
    assert "oof_predictions" not in tuning[0]
    config = load_json(result.output_dir / "config.json")
    assert config["evaluation_scope"] == "public_validation_only"
    assert config["finalization"]["attempts"] == [
        {
            "attempt_index": 0,
            "status": "complete",
            "failure_code": None,
            "costs": costs(50),
        }
    ]


def test_manager_designer_mode_uses_exactly_two_injected_planner_calls(tmp_path: Path):
    transport = DeterministicPlannerTransport(TASK, 0)
    evaluator = RecordingEvaluator()
    finalizer = RecordingFinalizer(checkpoint=None)
    result = run_aopen_profile(
        TASK,
        0,
        tmp_path / "profile",
        public_evaluator=evaluator,
        evaluator_sha256=EVALUATOR_SHA,
        finalizer=finalizer,
        finalizer_sha256=FINALIZER_SHA,
        planner_mode="manager_designer",
        planner_transport=transport,
    )
    assert [call["metadata"]["stage"] for call in transport.calls] == [
        "manager",
        "designer",
    ]
    assert result.evaluation_count == 15
    assert result.algorithm_manifest.checkpoint_sha256 is None
    assert not (result.output_dir / "checkpoint.bin").exists()


def test_deterministic_mock_mode_forbids_any_transport(tmp_path: Path):
    transport = DeterministicPlannerTransport(TASK, 0)
    with pytest.raises(ProfileRunnerError, match="forbids a planner transport"):
        run_aopen_profile(
            TASK,
            0,
            tmp_path / "profile",
            public_evaluator=RecordingEvaluator(),
            evaluator_sha256=EVALUATOR_SHA,
            finalizer=RecordingFinalizer(),
            finalizer_sha256=FINALIZER_SHA,
            planner_mode="deterministic_mock",
            planner_transport=transport,
        )
    assert transport.calls == []


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_metric_ties_select_first_frozen_evaluation(direction: str, tmp_path: Path):
    task = TaskContext(
        "tie-task-" + direction,
        "text_classification",
        "classification",
        "score",
        direction,
    )
    evaluator = RecordingEvaluator(tie=True)
    finalizer = RecordingFinalizer(checkpoint=None)
    result, _, _ = run_smoke(
        tmp_path / direction,
        task=task,
        evaluator=evaluator,
        finalizer=finalizer,
    )
    assert result.selected_candidate_id == "anchor"
    assert result.selected_tuning_rung == 0
    assert finalizer.calls[0].selected_evaluation_index == 0


def test_evaluator_exception_is_retained_as_a_failed_cell_and_run_continues(
    tmp_path: Path,
):
    class RaisesOnce(RecordingEvaluator):
        def __call__(self, request):
            if request.evaluation_index == 4:
                self.calls.append(request)
                raise RuntimeError("message and data are deliberately not persisted")
            return super().__call__(request)

    evaluator = RaisesOnce()
    result, _, _ = run_smoke(tmp_path / "profile", evaluator=evaluator)
    assert result.failed_evaluation_count == 1
    history = load_json(result.output_dir / "tuning_history.json")
    assert history[4]["status"] == "failed"
    assert history[4]["failure_code"] == "evaluator_exception.RuntimeError"
    assert history[4]["costs"] == zero_costs()


def test_all_failures_are_journaled_and_no_finalizer_runs(tmp_path: Path):
    evaluator = RecordingEvaluator(fail_indices=set(range(15)))
    finalizer = RecordingFinalizer()
    output = tmp_path / "profile"
    with pytest.raises(NoSuccessfulCandidateError, match="all frozen"):
        run_smoke(output, evaluator=evaluator, finalizer=finalizer)
    assert len(evaluator.calls) == 15
    assert finalizer.calls == []
    state = load_json(tmp_path / ".profile.work" / "state.json")
    assert len(state["evaluations"]) == 15
    assert all(record["status"] == "failed" for record in state["evaluations"])
    forbidden = RecordingEvaluator()
    with pytest.raises(NoSuccessfulCandidateError):
        run_smoke(output, evaluator=forbidden, finalizer=finalizer)
    assert forbidden.calls == []


def test_kill_resume_skips_completed_cells_and_matches_clean_run_byte_for_byte(
    tmp_path: Path,
):
    class InterruptAtFive(RecordingEvaluator):
        def __call__(self, request):
            if request.evaluation_index == 5:
                raise KeyboardInterrupt("simulated process kill")
            return super().__call__(request)

    interrupted_output = tmp_path / "interrupted"
    interrupted = InterruptAtFive()
    with pytest.raises(KeyboardInterrupt):
        run_smoke(interrupted_output, evaluator=interrupted)
    assert [request.evaluation_index for request in interrupted.calls] == [0, 1, 2, 3, 4]
    state = load_json(tmp_path / ".interrupted.work" / "state.json")
    assert len(state["evaluations"]) == 5

    resumed_evaluator = RecordingEvaluator()
    resumed_finalizer = RecordingFinalizer()
    resumed, _, _ = run_smoke(
        interrupted_output,
        evaluator=resumed_evaluator,
        finalizer=resumed_finalizer,
    )
    assert [request.evaluation_index for request in resumed_evaluator.calls] == list(
        range(5, 15)
    )
    assert resumed.resumed is False

    clean_output = tmp_path / "clean"
    clean, _, _ = run_smoke(
        clean_output,
        evaluator=RecordingEvaluator(),
        finalizer=RecordingFinalizer(),
    )
    assert resumed.algorithm_manifest.algorithm_id == clean.algorithm_manifest.algorithm_id
    assert tree_bytes(interrupted_output) == tree_bytes(clean_output)


def test_completed_replay_is_read_only_and_byte_exact(tmp_path: Path):
    output = tmp_path / "profile"
    first, _, _ = run_smoke(output)
    before = tree_bytes(output)

    def forbidden_evaluator(_request):
        raise AssertionError("completed replay must not evaluate")

    def forbidden_finalizer(_request):
        raise AssertionError("completed replay must not refit")

    replay = run_aopen_profile(
        TASK,
        0,
        output,
        public_evaluator=forbidden_evaluator,
        evaluator_sha256=EVALUATOR_SHA,
        finalizer=forbidden_finalizer,
        finalizer_sha256=FINALIZER_SHA,
        planner_mode="deterministic_mock",
    )
    assert replay.resumed is True
    assert replay.algorithm_manifest == first.algorithm_manifest
    assert tree_bytes(output) == before


def test_work_resume_refuses_evaluator_identity_drift(tmp_path: Path):
    class InterruptImmediately:
        def __call__(self, _request):
            raise KeyboardInterrupt

    output = tmp_path / "profile"
    with pytest.raises(KeyboardInterrupt):
        run_smoke(output, evaluator=InterruptImmediately())
    with pytest.raises(ResumeDriftError, match="scientific invocation drifted"):
        run_smoke(
            output,
            evaluator=RecordingEvaluator(),
            evaluator_sha=sha256_json({"changed": "evaluator"}),
        )


def test_work_resume_refuses_state_tampering(tmp_path: Path):
    class InterruptAtOne(RecordingEvaluator):
        def __call__(self, request):
            if request.evaluation_index == 1:
                raise KeyboardInterrupt
            return super().__call__(request)

    output = tmp_path / "profile"
    with pytest.raises(KeyboardInterrupt):
        run_smoke(output, evaluator=InterruptAtOne())
    state_path = tmp_path / ".profile.work" / "state.json"
    state = load_json(state_path)
    state["evaluations"][0]["metric_value"] = 999.0
    state_path.write_text(canonical_json(state) + "\n", encoding="utf-8")
    with pytest.raises(ResumeDriftError, match="content hash mismatch"):
        run_smoke(output, evaluator=RecordingEvaluator())


def test_completed_replay_refuses_any_artifact_tampering(tmp_path: Path):
    output = tmp_path / "profile"
    run_smoke(output)
    with (output / "plugin.py").open("ab") as handle:
        handle.write(b"\n# tamper\n")
    with pytest.raises(ResumeDriftError, match="plugin.py changed"):
        run_smoke(output)


def test_failed_finalizer_attempt_is_retained_before_successful_retry(tmp_path: Path):
    class FailingFinalizer:
        def __init__(self):
            self.calls = []

        def __call__(self, request):
            self.calls.append(request)
            raise RuntimeError("refit failure")

    output = tmp_path / "profile"
    evaluator = RecordingEvaluator()
    failing = FailingFinalizer()
    with pytest.raises(ProfileFinalizationError, match="journal retained"):
        run_smoke(output, evaluator=evaluator, finalizer=failing)
    assert len(evaluator.calls) == 15
    state = load_json(tmp_path / ".profile.work" / "state.json")
    assert state["finalization_attempts"] == [
        {
            "attempt_index": 0,
            "status": "failed",
            "failure_code": "finalizer_exception.RuntimeError",
            "costs": zero_costs(),
        }
    ]
    resumed_evaluator = RecordingEvaluator()
    successful = RecordingFinalizer(checkpoint=None)
    result, _, _ = run_smoke(
        output,
        evaluator=resumed_evaluator,
        finalizer=successful,
    )
    assert resumed_evaluator.calls == []
    assert len(successful.calls) == 1
    attempts = load_json(result.output_dir / "config.json")["finalization"]["attempts"]
    assert [attempt["status"] for attempt in attempts] == ["failed", "complete"]
    assert attempts[0]["failure_code"] == "finalizer_exception.RuntimeError"
    assert attempts[1]["costs"] == costs(50)


def test_public_result_schema_rejects_private_label_fields_and_incomplete_costs():
    with pytest.raises(ProfileRunnerError, match="private-label-shaped"):
        PublicEvaluation.success(
            metric_value=0.5,
            oof_predictions={"private_labels": [0, 1]},
            costs=costs(),
        )
    with pytest.raises(ProfileRunnerError, match="exactly"):
        PublicEvaluation.success(
            metric_value=0.5,
            oof_predictions=[0.1, 0.9],
            costs={"wall_s": 1.0},
        )
    with pytest.raises(ProfileRunnerError, match="finite"):
        PublicEvaluation.success(
            metric_value=float("nan"),
            oof_predictions=[0.1, 0.9],
            costs=costs(),
        )


def test_malicious_direct_evaluation_object_is_recorded_as_failure(tmp_path: Path):
    class MaliciousEvaluator(RecordingEvaluator):
        def __call__(self, request):
            self.calls.append(request)
            if request.evaluation_index == 0:
                return PublicEvaluation(
                    status="complete",
                    metric_value=0.0,
                    oof_predictions_json=canonical_json({"private_labels": [1]}),
                    costs_json=canonical_json(costs()),
                    failure_code=None,
                )
            return PublicEvaluation.success(
                metric_value=0.5,
                oof_predictions=[0.2, 0.8],
                costs=costs(),
            )

    result, _, _ = run_smoke(tmp_path / "profile", evaluator=MaliciousEvaluator())
    history = load_json(result.output_dir / "tuning_history.json")
    assert history[0]["status"] == "failed"
    assert history[0]["failure_code"] == "evaluator_exception.ProfileRunnerError"


def test_mapping_task_input_and_invalid_hashes_fail_before_work(tmp_path: Path):
    task_mapping = TASK.to_dict()
    result, _, _ = run_smoke(tmp_path / "mapping", task=TaskContext.from_mapping(task_mapping))
    assert result.algorithm_manifest.task_id == TASK.task_id
    with pytest.raises(ProfileRunnerError, match="evaluator_sha256"):
        run_aopen_profile(
            task_mapping,
            0,
            tmp_path / "bad",
            public_evaluator=RecordingEvaluator(),
            evaluator_sha256="bad",
            finalizer=RecordingFinalizer(),
            finalizer_sha256=FINALIZER_SHA,
            planner_mode="deterministic_mock",
        )
    assert not (tmp_path / "bad").exists()
