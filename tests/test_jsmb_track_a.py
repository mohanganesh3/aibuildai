from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.jsmb_v1.jsmb import AppendOnlyJSONL, TaskSpec, sha256_file
from src import jsmb_track_a
from src.jsmb_tasks import discover_public_task
from src.jsmb_track_a import (
    ARMS,
    ArmIsolationError,
    JointPlan,
    PrivateDataViolation,
    PublicExecutionResult,
    TrackABlockSpec,
    TrackAError,
    TrackAExecutors,
    randomized_arm_order,
    run_track_a_block,
)
from src.jsmb_track_a import _reject_private_path


MODEL_GENERATOR = "a" * 64
DATA_GENERATOR = "b" * 64
ENVIRONMENT = "c" * 64
DEPENDENCIES = "d" * 64
GRADER_COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"


def _public_task(tmp_path: Path) -> tuple[Path, TaskSpec]:
    data_root = tmp_path / "data"
    public = (
        data_root
        / "spooky-author-identification"
        / "prepared"
        / "public"
    )
    public.mkdir(parents=True)
    (public / "description.md").write_text("Frozen public rules.\n", encoding="utf-8")
    (public / "train.csv").write_text(
        "id,text,author\ntr1,one,EAP\ntr2,two,HPL\ntr3,three,MWS\n",
        encoding="utf-8",
    )
    (public / "test.csv").write_text(
        "id,text\nte1,four\nte2,five\n", encoding="utf-8"
    )
    (public / "sample_submission.csv").write_text(
        "id,EAP,HPL,MWS\nte1,0.3,0.3,0.4\nte2,0.3,0.3,0.4\n",
        encoding="utf-8",
    )
    manifest = discover_public_task(data_root, "spooky-author-identification")
    task = TaskSpec.create(
        task_id="spooky-author-identification",
        competition="spooky-author-identification",
        modality="text",
        metric_name="multiclass_log_loss",
        metric_direction="minimize",
        submission_schema={"id": "id", "targets": ["EAP", "HPL", "MWS"]},
        public_split_sha256=manifest.public_tree_sha256,
        rules_sha256=manifest.rules_sha256,
        resource_budget={"wall_seconds": 5400, "cpu_threads": 8, "memory_gb": 32},
        grader_commit=GRADER_COMMIT,
        development_overlap=True,
    )
    return public, task


def _block_spec(tmp_path: Path) -> TrackABlockSpec:
    public, task = _public_task(tmp_path)
    return TrackABlockSpec(
        task_spec=task,
        public_data_dir=public,
        output_root=tmp_path / "track-a-output",
        agent_seed=0,
        training_seed=17,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
        model_generator_sha256=MODEL_GENERATOR,
        data_generator_sha256=DATA_GENERATOR,
    )


class FakeExecutors:
    def __init__(self, *, crash_on_arm_number: int | None = None):
        self.arm_starts: list[str] = []
        self.joint_calls: list[tuple[str, str]] = []
        self.crash_on_arm_number = crash_on_arm_number
        self._seen_starts: set[str] = set()

    def _start(self, arm: str) -> None:
        if arm not in self._seen_starts:
            self._seen_starts.add(arm)
            self.arm_starts.append(arm)
            if (
                self.crash_on_arm_number is not None
                and len(self.arm_starts) == self.crash_on_arm_number
            ):
                raise KeyboardInterrupt("simulated kill")

    @staticmethod
    def _files(context, stem: str) -> tuple[Path, Path]:
        generated = context.output_dir / "generated"
        generated.mkdir(parents=True, exist_ok=True)
        predictions = generated / f"{stem}-predictions.json"
        submission = generated / f"{stem}-submission.csv"
        predictions.write_text(json.dumps({"stem": stem}) + "\n", encoding="utf-8")
        submission.write_text(
            "id,EAP,HPL,MWS\nte1,0.4,0.3,0.3\nte2,0.4,0.3,0.3\n",
            encoding="utf-8",
        )
        return predictions, submission

    def _generic(self, context, metric: float) -> PublicExecutionResult:
        self._start(context.arm)
        context.memory.put_once("arm_identity", context.arm)
        assert context.memory.read("arm_identity") == context.arm
        origins = {
            "B0": ("released_initial", "original"),
            "M": ("a_open", "original"),
            "D": ("released_initial", "released_datamaster"),
            "SEQ": ("a_open", "released_datamaster"),
        }[context.arm]
        predictions, submission = self._files(context, context.arm)
        return PublicExecutionResult(
            algorithm_id=f"algorithm_{context.arm}",
            data_state_id=f"data_{context.arm}",
            algorithm_origin=origins[0],
            data_origin=origins[1],
            status="complete",
            public_metric_value=metric,
            predictions_path=predictions,
            submission_path=submission,
            costs={
                "process_cpu_s": 1.0,
                "wall_s": 1.0,
                "max_rss_mb": 16.0,
                "gpu_s": 0.0,
            },
            sarvam_usage={"input_tokens": 1, "output_tokens": 1, "inr": 0.01},
            model_generator_sha256=(
                MODEL_GENERATOR if context.arm in {"M", "SEQ"} else None
            ),
            data_generator_sha256=(
                DATA_GENERATOR if context.arm in {"D", "SEQ"} else None
            ),
        )

    def b0(self, context):
        return self._generic(context, 0.80)

    def model(self, context):
        return self._generic(context, 0.70)

    def data(self, context):
        return self._generic(context, 0.75)

    def sequential(self, context):
        return self._generic(context, 0.65)

    def joint_plan(self, context) -> JointPlan:
        self._start(context.arm)
        algorithms = (
            "joint_anchor",
            "joint_model_1",
            "joint_model_2",
            "joint_model_3",
            "joint_model_4",
        )
        data_states = ("joint_original", "joint_data")
        cells = {
            (algorithm, data)
            for algorithm in algorithms
            for data in data_states
        }
        return JointPlan(
            algorithms=algorithms,
            data_states=data_states,
            algorithm_origins={algorithm: "a_open" for algorithm in algorithms},
            data_origins={
                "joint_original": "original",
                "joint_data": "released_datamaster",
            },
            anchor_algorithm_id="joint_anchor",
            baseline_data_id="joint_original",
            expected_costs={cell: 1.0 for cell in cells},
            expected_gains={cell: 0.0 for cell in cells},
            prior_sha256="e" * 64,
            model_generator_sha256=MODEL_GENERATOR,
            data_generator_sha256=DATA_GENERATOR,
            budget_s=10.0,
            max_steps=1,
        )

    def joint_cell(self, context, cell) -> PublicExecutionResult:
        self.joint_calls.append(cell)
        stem = hashlib.sha256(repr(cell).encode("utf-8")).hexdigest()[:12]
        predictions, submission = self._files(context, stem)
        root = cell == ("joint_anchor", "joint_original")
        return PublicExecutionResult(
            algorithm_id=cell[0],
            data_state_id=cell[1],
            algorithm_origin="a_open",
            data_origin=(
                "original" if cell[1] == "joint_original" else "released_datamaster"
            ),
            status="complete",
            public_metric_value=0.80 if root else 0.50,
            predictions_path=predictions,
            submission_path=submission,
            costs={
                "process_cpu_s": 1.0,
                "wall_s": 1.0,
                "max_rss_mb": 16.0,
                "gpu_s": 0.0,
            },
            sarvam_usage={"input_tokens": 1, "output_tokens": 1, "inr": 0.01},
            model_generator_sha256=MODEL_GENERATOR,
            data_generator_sha256=DATA_GENERATOR,
        )

    @staticmethod
    def validate_submission(_context, path: Path) -> None:
        assert path.is_file()
        assert path.read_bytes().startswith(b"id,EAP,HPL,MWS\n")

    def bundle(self) -> TrackAExecutors:
        return TrackAExecutors(
            b0=self.b0,
            model=self.model,
            data=self.data,
            sequential=self.sequential,
            joint_plan=self.joint_plan,
            joint_cell=self.joint_cell,
            validate_submission=self.validate_submission,
        )


def test_five_arm_block_closes_hashed_submissions_and_joint_is_live(tmp_path: Path):
    spec = _block_spec(tmp_path)
    fake = FakeExecutors()
    result = run_track_a_block(
        spec,
        fake.bundle(),
        clock=lambda: "2026-07-14T10:00:00Z",
    )

    assert set(result.execution_order) == set(ARMS)
    assert result.execution_order == randomized_arm_order(spec.task_spec.task_id, 0)
    assert set(fake.arm_starts) == set(ARMS)
    # Root is purchased first; exactly one further cell is materialized after
    # the live scheduler commits it.  The unselected two cells never execute.
    assert fake.joint_calls[0] == ("joint_anchor", "joint_original")
    assert len(fake.joint_calls) == 2
    assert len(set(fake.joint_calls)) == 2
    assert len(result.closed_runs) == 5
    assert len(result.observations) == 6

    by_arm = {closed.arm: closed for closed in result.closed_runs}
    joint_observations = [item for item in result.observations if item.arm == "JOINT"]
    selected_joint = next(
        item
        for item in joint_observations
        if item.observation_id == by_arm["JOINT"].selected_observation_id
    )
    assert selected_joint.metric_value == pytest.approx(0.50)
    assert selected_joint.metric_direction == "minimize"

    for arm, closed in by_arm.items():
        receipt = json.loads(
            (result.block_root / "arms" / arm / "closure.json").read_text(
                encoding="utf-8"
            )
        )
        artifact = result.block_root / "arms" / arm / receipt["artifact_relative"]
        assert sha256_file(artifact) == closed.submission_sha256
        assert closed.decision_ledger_root != "0" * 64


def test_nomad_seed_one_arm_order_remains_frozen():
    assert randomized_arm_order(
        "nomad2018-predict-transparent-conductors",
        agent_seed=1,
        randomization_seed=1549346454,
    ) == ("D", "M", "JOINT", "B0", "SEQ")


def test_implementation_version_bump_does_not_change_arm_order(monkeypatch):
    inputs = {
        "task_id": "nomad2018-predict-transparent-conductors",
        "agent_seed": 1,
        "randomization_seed": 1549346454,
    }
    frozen_order = randomized_arm_order(**inputs)

    monkeypatch.setattr(
        jsmb_track_a,
        "TRACK_A_VERSION",
        "jsmb-track-a-v999-future-maintenance-release",
    )

    assert randomized_arm_order(**inputs) == frozen_order


def test_completed_arms_resume_without_executor_replay(tmp_path: Path):
    spec = _block_spec(tmp_path)
    interrupted = FakeExecutors(crash_on_arm_number=3)
    expected_order = randomized_arm_order(spec.task_spec.task_id, 0)
    with pytest.raises(KeyboardInterrupt):
        run_track_a_block(
            spec,
            interrupted.bundle(),
            clock=lambda: "2026-07-14T10:00:00Z",
        )
    closed = AppendOnlyJSONL(
        spec.output_root
        / spec.task_spec.task_id
        / "agent-seed-0"
        / "closed_runs.jsonl",
        "closed_run",
    ).read()
    assert [item.arm for item in closed] == list(expected_order[:2])

    resumed_executor = FakeExecutors()
    resumed = run_track_a_block(
        spec,
        resumed_executor.bundle(),
        clock=lambda: "2026-07-14T10:00:01Z",
    )
    assert resumed.resumed_arms == expected_order[:2]
    assert set(resumed_executor.arm_starts) == set(expected_order[2:])
    assert len(resumed.closed_runs) == 5

    before_calls = list(resumed_executor.arm_starts)
    second_resume = run_track_a_block(
        spec,
        resumed_executor.bundle(),
        clock=lambda: "2099-01-01T00:00:00Z",
    )
    assert second_resume.resumed_arms == expected_order
    assert resumed_executor.arm_starts == before_calls
    assert [run.to_dict() for run in second_resume.closed_runs] == [
        run.to_dict() for run in resumed.closed_runs
    ]


def test_private_shaped_file_fails_before_any_executor_runs(tmp_path: Path):
    spec = _block_spec(tmp_path)
    (spec.public_data_dir / "private_labels.csv").write_text(
        "id,author\nte1,EAP\n", encoding="utf-8"
    )
    fake = FakeExecutors()
    with pytest.raises(PrivateDataViolation):
        run_track_a_block(spec, fake.bundle())
    assert fake.arm_starts == []


def test_private_sibling_on_execution_host_is_rejected_without_reading_it(
    tmp_path: Path,
):
    spec = _block_spec(tmp_path)
    private = spec.public_data_dir.parent / "private"
    private.mkdir()
    (private / "labels.csv").write_text("must-not-be-read\n", encoding="utf-8")
    fake = FakeExecutors()
    with pytest.raises(PrivateDataViolation, match="must not exist"):
        run_track_a_block(spec, fake.bundle())
    assert fake.arm_starts == []


def test_macos_private_var_prefix_is_not_a_private_data_signal():
    _reject_private_path(
        Path(
            "/private/var/folders/xy/pytest/spooky-author-identification/"
            "prepared/public"
        ),
        "macOS temporary public root",
    )
    with pytest.raises(PrivateDataViolation):
        _reject_private_path(
            Path(
                "/private/var/folders/xy/pytest/spooky-author-identification/"
                "prepared/private/labels.csv"
            ),
            "private sibling",
        )


def test_executor_artifacts_must_remain_inside_its_arm(tmp_path: Path):
    spec = _block_spec(tmp_path)
    fake = FakeExecutors()
    outside = tmp_path / "outside.csv"
    outside.write_text("not arm local\n", encoding="utf-8")

    def escape(context):
        result = fake._generic(context, 0.5)
        return dataclasses.replace(
            result, predictions_path=outside, submission_path=outside
        )

    escaped = TrackAExecutors(
        b0=escape,
        model=escape,
        data=escape,
        sequential=escape,
        joint_plan=fake.joint_plan,
        joint_cell=lambda context, _cell: escape(context),
        validate_submission=fake.validate_submission,
    )
    with pytest.raises(TrackAError, match="inside its arm"):
        run_track_a_block(spec, escaped)


def test_cross_arm_write_is_detected(tmp_path: Path):
    spec = _block_spec(tmp_path)
    fake = FakeExecutors()

    def mutate_foreign(context):
        foreign = next(arm for arm in ARMS if arm != context.arm)
        target = context.output_dir.parent / foreign
        target.mkdir(parents=True, exist_ok=True)
        (target / "tamper.txt").write_text("tamper\n", encoding="utf-8")
        return fake._generic(context, 0.5)

    malicious = TrackAExecutors(
        b0=mutate_foreign,
        model=mutate_foreign,
        data=mutate_foreign,
        sequential=mutate_foreign,
        joint_plan=lambda context: (mutate_foreign(context), fake.joint_plan(context))[1],
        joint_cell=fake.joint_cell,
        validate_submission=fake.validate_submission,
    )
    with pytest.raises(ArmIsolationError):
        run_track_a_block(spec, malicious)


def test_joint_rejects_generator_drift(tmp_path: Path):
    spec = _block_spec(tmp_path)
    fake = FakeExecutors()

    def drifted_plan(context):
        return dataclasses.replace(
            fake.joint_plan(context), model_generator_sha256="f" * 64
        )

    drifted = TrackAExecutors(
        b0=fake.b0,
        model=fake.model,
        data=fake.data,
        sequential=fake.sequential,
        joint_plan=drifted_plan,
        joint_cell=fake.joint_cell,
        validate_submission=fake.validate_submission,
    )
    with pytest.raises(TrackAError, match="model generator"):
        run_track_a_block(spec, drifted)


def test_runtime_planner_failure_is_closed_and_counted(tmp_path: Path):
    spec = _block_spec(tmp_path)
    fake = FakeExecutors()

    def failed_plan(_context):
        raise RuntimeError("transient planner failure")

    executors = TrackAExecutors(
        b0=fake.b0,
        model=fake.model,
        data=fake.data,
        sequential=fake.sequential,
        joint_plan=failed_plan,
        joint_cell=fake.joint_cell,
        validate_submission=fake.validate_submission,
    )
    result = run_track_a_block(
        spec, executors, clock=lambda: "2026-07-14T10:00:00Z"
    )
    joint = [observation for observation in result.observations if observation.arm == "JOINT"]
    assert len(joint) == 1
    assert joint[0].status == "failed"
    assert joint[0].failure_class == "RuntimeError"
    assert len(result.closed_runs) == 5
