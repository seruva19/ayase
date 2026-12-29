"""Candidate cohorts, isolated evaluation and deterministic score ranking."""

from __future__ import annotations

import logging
import math
import sys
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass, field
from itertools import combinations
from threading import Event
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Union

from .in_memory import InMemoryMedia, is_in_memory_path
from .models import DatasetStats, QualityMetrics, Sample
from .runtime import ModelWeightPool, PhaseTimings, _max_clip_images_per_forward

if TYPE_CHECKING:
    from .pipeline import AyasePipeline, Pipeline

logger = logging.getLogger(__name__)


@dataclass
class CandidateGroup:
    group_id: str
    candidates: Sequence[Union[InMemoryMedia, Sample]]
    expected_candidates: Optional[int] = None
    condition: Optional[str] = None
    cancel_event: Optional[Event] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id.strip():
            raise ValueError("group_id must be a non-empty string")
        if self.expected_candidates is None:
            self.expected_candidates = len(self.candidates)
        if self.condition is not None and not isinstance(self.condition, str):
            raise ValueError("condition must be a string")
        if type(self.expected_candidates) is not int or self.expected_candidates < 0:
            raise ValueError("expected_candidates must be a nonnegative integer")

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()


@dataclass
class GroupRankingPolicy:
    ranking_metric: str
    higher_is_better: bool = True
    tie_tolerance: float = 1e-6
    fp32_reeval_margin: float = 1e-4
    tie_breaker: Literal["tie", "candidate_order"] = "tie"

    def __post_init__(self) -> None:
        if self.ranking_metric not in QualityMetrics.model_fields:
            raise ValueError(f"Unknown ranking metric: {self.ranking_metric}")
        for name in ("tie_tolerance", "fp32_reeval_margin"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.tie_breaker not in ("tie", "candidate_order"):
            raise ValueError("Invalid tie_breaker")


@dataclass
class CandidateRankingEntry:
    candidate_id: str
    rank: int
    score: Optional[float]
    fp32_reevaluated: bool = False
    tie_group_index: Optional[int] = None


@dataclass
class GroupEvaluationResult:
    group_id: str
    condition: Optional[str]
    expected_candidates: int
    completed_candidates: int
    complete: bool
    cancelled: bool
    ordered_candidates: List[str]
    results: List[Sample]
    dataset_stats: DatasetStats
    unsupported_modules: Dict[str, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    rankings: List[CandidateRankingEntry] = field(default_factory=list)
    winner_id: Optional[str] = None
    tie_groups: List[List[str]] = field(default_factory=list)
    fp32_reevaluated_candidates: List[str] = field(default_factory=list)
    phase_timings: PhaseTimings = field(default_factory=PhaseTimings)


def _score(sample: Sample, metric: str) -> Optional[float]:
    value = getattr(sample.quality_metrics, metric, None)
    if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _rank(report: GroupEvaluationResult, policy: GroupRankingPolicy) -> None:
    scores = {
        i: score
        for i, sample in enumerate(report.results)
        if (score := _score(sample, policy.ranking_metric)) is not None
    }
    order = sorted(scores, key=scores.__getitem__, reverse=policy.higher_is_better)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order):
            gap = abs(scores[order[end]] - scores[order[end - 1]])
            if gap > policy.tie_tolerance:
                break
            end += 1
        members = order[start:end]
        ids = [report.ordered_candidates[i] for i in members]
        tie = None
        if len(ids) > 1:
            tie = len(report.tie_groups)
            report.tie_groups.append(ids)
        if start == 0 and report.complete and len(order) == len(report.results):
            if tie is None or policy.tie_breaker == "candidate_order":
                report.winner_id = report.ordered_candidates[min(members)]
        for i, cid in zip(members, ids):
            report.rankings.append(
                CandidateRankingEntry(
                    cid,
                    start + 1,
                    scores[i],
                    cid in report.fp32_reevaluated_candidates,
                    tie,
                )
            )
        start = end


@dataclass
class _Cohort:
    group: CandidateGroup
    pipeline: Pipeline
    report: GroupEvaluationResult
    media: List[InMemoryMedia] = field(default_factory=list)
    samples: List[Sample] = field(default_factory=list)

    def prepare(self) -> None:
        for i, candidate in enumerate(self.group.candidates):
            if isinstance(candidate, InMemoryMedia):
                # Bind the group without mutating the caller or copying the borrowed pixels.
                entry = copy(candidate)
                entry.group_id = self.group.group_id
                entry.candidate_id = entry.candidate_id or entry.sample_id or str(i)
                if self.group.condition is not None:
                    entry.condition = self.group.condition
                self.media.append(entry)
                sample = entry.to_sample()
                cid = entry.candidate_id
            else:
                sample = candidate.model_copy(deep=True)
                cid = str(
                    sample.metadata.get("candidate_id") or sample.metadata.get("sample_id") or i
                )
                sample.metadata.update(group_id=self.group.group_id, candidate_id=cid)
                if self.group.condition is not None:
                    sample.metadata["condition"] = self.group.condition
            sample.metadata["expected_candidates"] = self.group.expected_candidates
            if cid in self.report.ordered_candidates:
                raise ValueError(f"Duplicate candidate_id: {cid}")
            self.report.ordered_candidates.append(cid)
            self.samples.append(sample)


def _preencode(app: AyasePipeline, cohorts: Sequence[_Cohort], pool: ModelWeightPool) -> dict:
    """Snapshot detached rows keyed by media state, frame position and encoder policy."""
    from .pipeline import Pipeline

    active = [c for c in cohorts if not c.group.cancelled and not c.report.errors and c.samples]
    if len(active) < 2 or not active[0].pipeline._cache_enabled:
        return {}
    encoders = [
        m
        for m in active[0].pipeline.modules
        if hasattr(m, "_clip_frame_features") and m.supports_in_memory_rgb
    ]
    if not encoders:
        return {}
    # A speculative failure (including a file decoder failure) must not mark any group.
    modules = app._clone_modules(encoders)
    budgets = [
        int(m.config["clip_feature_cache_max_bytes"])
        for m in active[0].pipeline.modules
        if "clip_feature_cache_max_bytes" in m.config
    ]
    if budgets:
        if min(budgets) <= 0:
            return {}
        for module in modules:
            module.config["clip_feature_cache_max_bytes"] = min(budgets)
    pipeline = Pipeline(modules, _weight_pool=pool)
    with pipeline._scoped_in_memory_inputs([entry for c in active for entry in c.media]):
        pipeline.start()
        try:
            for module in pipeline.modules:
                if not pipeline._can_process(module) or not getattr(module, "_ml_available", False):
                    continue
                samples = [s for c in active if not c.group.cancelled for s in c.samples]
                if module.name == "clip_temporal":
                    samples = [s for s in samples if s.is_video]
                elif getattr(module, "_backend", None) == "transformers":
                    caption = getattr(module, "_get_caption_text")
                    samples = [s for s in samples if caption(s)]
                else:
                    continue
                if samples:
                    # Apportion the joint forward by participating sample count.
                    started = perf_counter()
                    try:
                        getattr(module, "_clip_frame_features")(samples)
                    finally:
                        per_sample = (perf_counter() - started) * 1000 / len(samples)
                        included = {id(s) for s in samples}
                        for cohort in active:
                            count = sum(id(s) in included for s in cohort.samples)
                            cohort.report.phase_timings.compute_ms += count * per_sample
            cache = pipeline.peek_runtime_value(("clip_frame_features",))
            return dict(cache.rows) if cache else {}
        finally:
            pipeline.stop()


def _run(cohort: _Cohort, size: int, shared: dict) -> None:
    pipeline, report, group = cohort.pipeline, cohort.report, cohort.group
    with pipeline._scoped_in_memory_inputs(cohort.media):
        pipeline.start()
        try:
            pipeline._shared_clip_rows = MappingProxyType(shared)
            if not group.cancelled:
                for chunk in pipeline._candidate_chunks(cohort.samples):
                    for batch in pipeline.iter_processed_batches(chunk, batch_size=size):
                        report.results.extend(batch)
                        if group.cancelled:
                            break
                    report.phase_timings.merge(pipeline.last_phase_timings)
                    if group.cancelled:
                        break
            pipeline._incomplete_cohort |= len(report.results) != len(cohort.samples)
        finally:
            pipeline._shared_clip_rows = {}
            pipeline._stop_with_samples(report.results)
    status = pipeline.get_run_status()
    report.errors.extend(f"{name}: {detail}" for name, detail in pipeline.module_failures.items())
    for sample in report.results:
        report.errors.extend(
            f"{sample.metadata['candidate_id']}: {issue.message}"
            for issue in sample.validation_issues
            if issue.issue_type == "module_error"
        )
    report.complete = bool(
        status["complete"] and report.results and len(report.results) == report.expected_candidates
    )


def _reevaluate(app: AyasePipeline, cohort: _Cohort, policy: GroupRankingPolicy) -> None:
    from .base_modules import BatchMetricModule
    from .pipeline import Pipeline

    report, original = cohort.report, cohort.pipeline
    metric = policy.ranking_metric
    scores = [_score(s, metric) for s in report.results]
    disputed: set[int] = set()
    for i, j in combinations(range(len(scores)), 2):
        a, b = scores[i], scores[j]
        if a is not None and b is not None and abs(a - b) <= policy.fp32_reeval_margin:
            disputed.update((i, j))
    if not disputed:
        return
    indices = sorted(disputed)

    templates = []
    full_cohort = False
    for module in original.modules:
        if module.cohort_policy != "independent" or isinstance(module, BatchMetricModule):
            outputs = original._output_metadata.get(module.name, {}).get("output_fields", ())
            if metric not in outputs and not original._hooks.get(module.name):
                continue
            full_cohort = True
        templates.append(module)

    reference = Pipeline(
        app._clone_modules(templates, fp32=True),
        _weight_pool=original._weight_pool,
        allow_provenance=list(original._allowed_provenance),
    )
    reference._hooks = app._clone_pipeline_hooks(original._hooks)
    evaluated = range(len(cohort.samples)) if full_cohort else indices
    selected = [cohort.samples[i] for i in evaluated]
    results: List[Sample] = []
    if any(is_in_memory_path(s.path) for s in selected):
        reference._prepare_rgb(selected, rgb_only=all(is_in_memory_path(s.path) for s in selected))
    with reference._scoped_in_memory_inputs(cohort.media), ExitStack() as stack:
        # A training caller may already be inside autocast before entering Ayase.
        torch = sys.modules.get("torch")
        if torch is not None:
            stack.enter_context(torch.autocast("cpu", enabled=False))
            if torch.cuda.is_available():
                stack.enter_context(torch.autocast("cuda", enabled=False))
        reference.start()
        started = perf_counter()
        try:
            for chunk in reference._candidate_chunks(selected):
                for candidate in chunk:
                    if cohort.group.cancelled:
                        reference._incomplete_cohort = True
                        return
                    results.append(reference.process_sample(candidate))
        finally:
            report.phase_timings.compute_ms += (perf_counter() - started) * 1000
            reference._stop_with_samples(results)
    for i, result in zip(evaluated, results):
        if i not in disputed:
            continue
        sample = report.results[i]
        cid = report.ordered_candidates[i]
        for issue in result.validation_issues:
            if issue not in sample.validation_issues:
                sample.validation_issues.append(issue)
        score = _score(result, metric)
        if score is None or result.failed_modules or reference.module_failures:
            report.errors.append(f"FP32 evaluation failed for {cid}")
            continue
        setattr(sample.quality_metrics, metric, score)
        report.fp32_reevaluated_candidates.append(cid)
    original._rebuild_sample_stats(report.results)


def _evaluate_groups(
    app: AyasePipeline,
    groups: Sequence[CandidateGroup],
    policy: Optional[GroupRankingPolicy],
    strict: bool,
    size: int,
    cross: bool,
    pool: ModelWeightPool,
) -> List[GroupEvaluationResult]:
    cohorts = []
    for group in groups:
        pipeline = app._rebuild_pipeline(preserve_public_state=True)
        pipeline.strict_input_capabilities = strict
        report = GroupEvaluationResult(
            group.group_id,
            group.condition,
            group.expected_candidates or 0,
            0,
            False,
            group.cancelled,
            [],
            [],
            pipeline.stats,
        )
        cohort = _Cohort(group, pipeline, report)
        cohorts.append(cohort)
        try:
            cohort.prepare()
        except Exception as exc:
            report.errors.append(str(exc))
        if not group.cancelled and any(is_in_memory_path(s.path) for s in cohort.samples):
            pipeline._prepare_rgb(
                cohort.samples, rgb_only=all(is_in_memory_path(s.path) for s in cohort.samples)
            )
            report.unsupported_modules = dict(pipeline.unsupported_modules)

    shared: dict = {}
    if cross:
        try:
            shared = _preencode(app, cohorts, pool)
        except Exception as exc:
            logger.warning("Joint CLIP encode failed, retrying per group: %s", exc)
    for cohort in cohorts:
        group, pipeline, report = cohort.group, cohort.pipeline, cohort.report
        pipeline._weight_pool = pool
        started = perf_counter()
        shared_ms = report.phase_timings.compute_ms
        try:
            if group.cancelled or not cohort.samples or report.errors:
                continue
            accelerated = (
                cross
                or size > 1
                or any(
                    m.config.get("amp_enabled", True)
                    or m.config.get("dtype", "auto") != "float32"
                    or _max_clip_images_per_forward(m) > 1
                    for m in pipeline.modules
                )
            )
            # The primary pass mutates its samples. Keep pristine input for FP32.
            pristine = (
                [s.model_copy(deep=True) for s in cohort.samples] if policy and accelerated else []
            )
            _run(cohort, size, shared)
            if policy and not group.cancelled and not report.errors:
                if accelerated:
                    cohort.samples = pristine
                    _reevaluate(app, cohort, policy)
                report.complete &= not group.cancelled and not report.errors
                _rank(report, policy)
        except Exception as exc:
            report.errors.append(str(exc))
        finally:
            report.dataset_stats = pipeline.stats
            report.completed_candidates = len(report.results)
            report.cancelled = group.cancelled
            report.complete &= not report.cancelled and not report.errors
            if not report.complete:
                report.winner_id = None
            times = report.phase_timings
            times.total_ms = (
                (perf_counter() - started) * 1000 + shared_ms + times.transfer_ms + times.cuda_sync_ms
            )
            pipeline.last_phase_timings = times
            pipeline._weight_pool = app._weight_pool
    return [c.report for c in cohorts]
