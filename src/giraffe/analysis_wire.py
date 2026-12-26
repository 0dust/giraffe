"""Request and public response models for read-only saved analyses."""

import re
from typing import Annotated, Literal, get_args

from pydantic import (
    AfterValidator, BaseModel, ConfigDict, Field, FiniteFloat, StrictBool, StrictInt,
    ValidationError, ValidationInfo, field_validator, model_validator,
)

from .baselines import valid_identifier
from .deployment import LAUNCH_DTYPES, REDACTED, sanitize
from .evidence import _has_non_finite
from .fixtures import without_answer_excerpts
from .launch_settings import SPECULATIVE_METHODS, positive_launch_integer
from .models import Model


def _folder_id(value: str) -> str:
    if not valid_identifier(value):
        raise ValueError("Choose a valid History folder ID")
    return value


Selection = Annotated[str, Field(strict=True, min_length=1)]
FolderId = Annotated[Selection, AfterValidator(_folder_id)]


class RecheckRequest(Model):
    target: Selection
    first_output_ms: Annotated[float, Field(strict=True, gt=0)] | None = None
    min_correctness: Annotated[float, Field(strict=True, ge=0, le=1)] | None = None

    @model_validator(mode="after")
    def one_limit(self):
        limits = self.model_fields_set & {"first_output_ms", "min_correctness"}
        if len(limits) != 1 or getattr(self, next(iter(limits))) is None:
            raise ValueError("Supply exactly one numeric recheck limit")
        return self


class PairRequest(Model):
    a_id: FolderId
    b_id: FolderId
    order: Literal["AB", "BA"]


class ExperimentRequest(Model):
    target: Selection
    point_id: Selection
    pairs: list[PairRequest] = Field(min_length=1)


_PRIVATE_PATH = re.compile(r"(?i)(?<![\w/\\])(?:file://|(?:(?:~|\.\.?)?//?|[a-z]:[\\/]|\\\\)(?=[^\s/\\]))")
_UNRECOGNIZED_EXCERPT = re.compile(r"^\s*(?:expected|received)\s*:", re.IGNORECASE)


def public_reason(text: str) -> str:
    lines = []
    # The shared helper recognizes inline excerpts after a space and multi-line excerpts as written.
    for line in without_answer_excerpts(text).splitlines():
        line = without_answer_excerpts(" " + line).removeprefix(" ")
        if not (_PRIVATE_PATH.search(line) or _UNRECOGNIZED_EXCERPT.match(line)):
            lines.append(line)
    visible = "\n".join(lines).strip()
    return sanitize(visible or ("Saved reason contains private details." if text.strip() else ""))


PublicReason = Annotated[str, AfterValidator(public_reason)]


class FirstAnswerVerdict(BaseModel):
    limit_ms: float | None
    p95_ms: float | None
    eligible_count: int
    status: str
    reason: PublicReason


class CorrectnessVerdict(BaseModel):
    min_correctness: float
    accuracy: float | None
    attempted: int
    completed: int
    scored: int
    correct: int
    status: str
    reason: PublicReason


class RecheckResponse(BaseModel):
    run_id: str
    target: str
    check_id: Literal["first_output", "correctness"]
    original: FirstAnswerVerdict | CorrectnessVerdict
    revised: FirstAnswerVerdict | CorrectnessVerdict
    caveat: PublicReason | None = None


def public_recheck(result: dict, check_id: Literal["first_output", "correctness"]) -> RecheckResponse:
    payload = {**result, "check_id": check_id}
    for name in ("original", "revised"):
        side = payload[name] = dict(result[name])
        if check_id == "correctness":
            side["accuracy"] = side["correct"] / side["scored"] if side["scored"] else None
    return RecheckResponse.model_validate(payload)


Numbers = dict[str, int | float | None]


class Distribution(BaseModel):
    count: int
    mean: float | None
    p50: float | None
    p95: float | None


class Lengths(BaseModel):
    output_tokens: Distribution
    input_tokens: Distribution
    total_output_tokens: int | None


class Goodput(BaseModel):
    state: str
    value: float | None
    reason: PublicReason | None
    timely_correct: int | None


class Timing(BaseModel):
    clock: str
    quality: str
    qualified: dict[str, bool]
    generation_status: Literal["client_delayed", "unknown", "qualified"]
    raw_percentiles: Numbers
    first_answer_p50_ms: float | None
    first_answer_p95_ms: float | None
    completion_p50_ms: float | None
    completion_p95_ms: float | None


class Cohort(BaseModel):
    status: str | None
    reason: PublicReason | None = None
    counts: Numbers
    coverage: dict[str, bool | int | float | None]
    rates: Numbers
    timing: Timing
    generation: Distribution
    goodput: Goodput
    outcomes: Numbers
    lengths: Lengths


class Group(Cohort):
    shape: str | None


class Delivery(BaseModel):
    state: str
    reason: PublicReason | None
    sent_fraction: float | None
    schedule_overflow: int | None
    server_evidenced_concurrency: int | None


class Window(BaseModel):
    sending_seconds: float | None
    drain_seconds: float | None
    recorded_drain_seconds: float | None
    observation_seconds: float | None
    completed_during_drain: int | None
    completed_during_sending: int | None
    sending_completed_requests_per_second: float | None
    consistent: bool


class Observation(Cohort):
    # Pair reasons carry these once, after validating the entire observation.
    issues: list[PublicReason] = Field(exclude=True)
    window: Window
    delivery: Delivery
    groups: list[Group]


RankKey = Literal["tp_rank", "dp_rank", "ep_rank", "pp_rank"]
_RANK_KEYS = frozenset(get_args(RankKey))


class SchedulerGauge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    labels: dict[RankKey, str]

    @field_validator("labels", mode="before")
    @classmethod
    def rank_labels(cls, labels):
        if not isinstance(labels, dict):
            return labels
        return {key: value for key, value in labels.items()
                if key in _RANK_KEYS
                and isinstance(value, str) and value.isascii() and value.isdecimal()}


AcceptanceRatio = Annotated[FiniteFloat, Field(strict=True, ge=0, le=1)]
AcceptanceLength = Annotated[FiniteFloat, Field(strict=True, ge=0)]


class SchedulerAcceptanceRatio(SchedulerGauge):
    acceptance_ratio: AcceptanceRatio


class SchedulerAcceptanceLength(SchedulerGauge):
    acceptance_length: AcceptanceLength


class TelemetryMetric(BaseModel):
    state: str | None = None


class ScalarTelemetryMetric(TelemetryMetric):
    value: Annotated[FiniteFloat, Field(strict=True)] | None = None


class SchedulerAcceptanceRatioMetric(TelemetryMetric):
    value: AcceptanceRatio | list[SchedulerAcceptanceRatio] | None = None


class SchedulerAcceptanceLengthMetric(TelemetryMetric):
    value: AcceptanceLength | list[SchedulerAcceptanceLength] | None = None


class SpeculationMetrics(BaseModel):
    spec_decode_drafts: ScalarTelemetryMetric | None
    spec_decode_draft_tokens: ScalarTelemetryMetric | None
    spec_decode_accepted_tokens: ScalarTelemetryMetric | None
    spec_decode_proposal_length: ScalarTelemetryMetric | None
    spec_decode_acceptance_ratio: ScalarTelemetryMetric | None
    spec_decode_sglang_acceptance_length: SchedulerAcceptanceLengthMetric | None
    spec_decode_sglang_acceptance_ratio: SchedulerAcceptanceRatioMetric | None


class ServerTelemetry(BaseModel):
    scope: Literal["server-wide"]
    attribution: str
    metrics: SpeculationMetrics


class ExperimentSide(BaseModel):
    run_id: str | None
    started_at: str | None
    finished_at: str | None
    acceptance: str | None
    observation: Observation | None
    serving_telemetry: ServerTelemetry | None


DeploymentSource = Literal["configured", "reported", "declared"]
_DEPLOYMENT_SOURCES = get_args(DeploymentSource)
_PUBLIC_MEASUREMENTS = {
    "serving.context_limit", "serving.max_num_seqs", "serving.max_num_batched_tokens",
    "serving.gpu_memory_utilization", "serving.prefix_caching",
    "hardware.gpu_count", "hardware.tensor_parallel", "hardware.pipeline_parallel",
}
_INTEGER_LAUNCH_FLAGS = {"--max-model-len", "--pipeline-parallel-size", "--num-gpu-blocks-override"}
MeasurementStatus = Literal["unverified", "runtime_reported", "stale"]
Measurement = StrictBool | StrictInt | Annotated[FiniteFloat, Field(strict=True)]


class DeploymentMeasurement(BaseModel):
    value: Measurement
    status: MeasurementStatus | None = None

    @field_validator("status", mode="before")
    @classmethod
    def public_status(cls, value):
        return value if value in get_args(MeasurementStatus) else None


class ChangedField(BaseModel):
    field: str
    change: str
    baseline: dict[DeploymentSource, DeploymentMeasurement] | None = None
    current: dict[DeploymentSource, DeploymentMeasurement] | None = None

    @field_validator("baseline", "current", mode="before")
    @classmethod
    def public_measurements(cls, facts, info: ValidationInfo):
        # Saved facts can also contain paths, scope, full argv and arbitrary configuration.
        if (info.data.get("field") not in _PUBLIC_MEASUREMENTS
                or info.data.get("change") == "no_observed_change" or not isinstance(facts, dict)):
            return None
        return {source: fact for source, fact in facts.items()
                if source in _DEPLOYMENT_SOURCES and isinstance(fact, dict)
                and type(fact.get("value")) in (bool, int, float)} or None


class SpeculativeSetting(BaseModel):
    method: str
    num_speculative_tokens: StrictInt

    @field_validator("method")
    @classmethod
    def known_method(cls, value):
        if value not in SPECULATIVE_METHODS:
            raise ValueError("Unknown speculation method")
        return value


SettingValue = Measurement | SpeculativeSetting | str | None


class ChangedSetting(BaseModel):
    flag: str
    change: str
    intended: bool
    source: DeploymentSource | None = None
    baseline: SettingValue = None
    current: SettingValue = None

    @field_validator("source", mode="before")
    @classmethod
    def public_source(cls, value):
        return value if value in _DEPLOYMENT_SOURCES else None

    @field_validator("baseline", "current", mode="before")
    @classmethod
    def public_setting(cls, value, info: ValidationInfo):
        # Some numeric options remain strings in the launch comparison. Check
        # the flag as well as the value so numeric identifiers stay private.
        if isinstance(value, str):
            flag = info.data.get("flag")
            if flag in _INTEGER_LAUNCH_FLAGS:
                try:
                    positive_launch_integer(value)
                except ValueError:
                    return REDACTED
                return value
            return value if flag == "--dtype" and value in LAUNCH_DTYPES else REDACTED
        if isinstance(value, list):
            return REDACTED
        return value


class LaunchComparison(BaseModel):
    status: str
    settings: list[ChangedSetting]
    warnings: list[str]


class Continuity(BaseModel):
    baseline: str
    current: str


class DeploymentDifferences(BaseModel):
    fields: list[ChangedField]
    unknown_fields: list[str]
    confounded: bool
    interpretation: str
    launch_comparison: LaunchComparison
    continuity: Continuity


class Repeatability(BaseModel):
    delta_direction: str
    counts: Numbers
    window: Numbers
    output_tokens: Numbers


class BaselinePoint(BaseModel):
    status: str
    reason: PublicReason | None = None


class BaselineSummary(BaseModel):
    status: str
    point: BaselinePoint | None


class ExperimentPair(BaseModel):
    order: Literal["AB", "BA"]
    a: ExperimentSide
    b: ExperimentSide
    status: Literal["matched", "invalid"]
    reasons: list[PublicReason]
    warnings: list[PublicReason]
    baseline: BaselineSummary | None
    deployment_differences: DeploymentDifferences | None
    identity_changes: list[str]
    deltas: Numbers | None
    repeatability: Repeatability | None
    group_deltas: dict[str, Numbers] | None


class PairCounts(BaseModel):
    attempted: int
    matched: int
    invalid: int


class ExperimentSummary(PairCounts):
    orders: dict[str, PairCounts]
    metrics: dict[str, dict[Literal["pairs"], int]]


class ExperimentResponse(BaseModel):
    target: str
    point_id: str
    delta_direction: str
    interpretation: str
    pairs: list[ExperimentPair]
    summary: ExperimentSummary


def validate_experiment_side(side: dict) -> list[str]:
    """An invalid optional section must not discard the other side or later rows."""
    issues = []
    for field, model, reason in (
        ("observation", Observation, "Saved Load observations are invalid."),
        ("serving_telemetry", ServerTelemetry, "Saved serving telemetry is invalid."),
    ):
        if side[field] is None:
            continue
        try:
            # Derived rates can overflow even when the saved numbers are finite.
            if _has_non_finite(side[field]):
                raise ValueError("Non-finite experiment measurement")
            validated = model.model_validate(side[field])
        except ValueError:
            side[field] = None
            issues.append(reason)
        else:
            if isinstance(validated, Observation):
                issues.extend(validated.issues)
    return issues


def public_experiment(result: dict) -> ExperimentResponse:
    pairs = []
    for pair in result["pairs"]:
        public = {**pair, "identity_changes": sorted(pair["identity_changes"])}
        for field, model in (("deployment_differences", DeploymentDifferences), ("baseline", BaselineSummary)):
            if public[field] is None:
                continue
            try:
                public[field] = model.model_validate(public[field])
            except ValidationError:
                public[field] = None
                public["warnings"] = [*public["warnings"], "Some saved comparison details are unavailable."]
        pairs.append(ExperimentPair.model_validate(public))
    return ExperimentResponse.model_validate({**result, "pairs": pairs})
