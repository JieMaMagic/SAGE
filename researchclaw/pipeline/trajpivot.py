"""TrajPivot runtime helpers for REFINE/PIVOT trajectory analysis."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RECOMMEND_CONTINUE_REFINE = "CONTINUE_REFINE"
RECOMMEND_PIVOT = "PIVOT"
RECOMMEND_AMBIGUOUS_FLAT = "AMBIGUOUS_FLAT"
RECOMMEND_LOW_SIGNAL_NOISY = "LOW_SIGNAL_NOISY"
RECOMMEND_INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class TrajectoryPoint:
    raw_primary: float
    primary: float
    quality: float
    config_hash: str
    config_snapshot: dict[str, Any]


@dataclass(frozen=True)
class TrajectoryFeatures:
    slope: float
    marginal_decay: float
    plateau: bool
    gap: float | None
    volatility: float
    ever_improved: bool
    setup_consistent: bool
    K: int
    n_missing: int


@dataclass(frozen=True)
class TrajSignal:
    recommendation: str
    confidence: float
    evidence: dict[str, Any]
    primary_series: list[float]
    source: str = "refinement_log"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_run(run_dir: Path, config: Any) -> TrajSignal:
    points, n_missing = _load_trajectory(run_dir, config)
    thresholds = config.decision.trajpivot.thresholds
    features = _extract_features(points, config, thresholds, n_missing)
    return _map_signal(points, features, thresholds)


def write_traj_signal(stage_dir: Path, signal: TrajSignal) -> None:
    (stage_dir / "trajpivot_signal.json").write_text(
        json.dumps(signal.to_dict(), indent=2), encoding="utf-8"
    )


def write_failure_profile(
    run_dir: Path,
    signal: TrajSignal,
    *,
    llm: Any | None = None,
    domain_role: str = "senior research scientist",
) -> Path:
    archive_dir = run_dir / "failure_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    exhausted = _summarize_exhausted_directions(
        llm, domain_role, signal.evidence.get("raw_config_diffs", []), signal.primary_series
    )
    profile = {
        "failed_hypothesis": _read_latest_hypothesis(run_dir),
        "trajectory": {
            "primary_series": signal.primary_series,
            "n_iterations": len(signal.primary_series),
            "peak_value": max(signal.primary_series) if signal.primary_series else None,
            "peak_at_iter": (
                signal.primary_series.index(max(signal.primary_series)) + 1
                if signal.primary_series
                else None
            ),
        },
        "trajpivot_evidence": signal.evidence,
        "exhausted_directions": exhausted,
        "raw_config_diffs": signal.evidence.get("raw_config_diffs", []),
    }
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = archive_dir / f"pivot_{timestamp}.json"
    suffix = 1
    while path.exists():
        path = archive_dir / f"pivot_{timestamp}_{suffix}.json"
        suffix += 1
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path


def format_trajpivot_hint(signal: TrajSignal) -> str:
    evidence = signal.evidence
    lines = [
        "\n\n## TRAJPIVOT TRAJECTORY SIGNAL",
        f"Recommendation: {signal.recommendation}",
        f"Confidence: {signal.confidence:.3f}",
        "Evidence:",
    ]
    for key in (
        "K",
        "slope",
        "marginal_decay",
        "plateau",
        "gap",
        "volatility",
        "ever_improved",
        "setup_consistent",
        "n_missing",
    ):
        if key in evidence:
            lines.append(f"- {key}: {evidence[key]}")
    lines.append(
        "Use this as an advisory signal only; the Stage 15 LLM remains the final decision maker."
    )
    return "\n".join(lines) + "\n"


def load_failure_profiles(run_dir: Path) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    archive_dir = run_dir / "failure_archive"
    if not archive_dir.is_dir():
        return profiles
    for path in sorted(archive_dir.glob("pivot_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict):
            profiles.append(data)
    return profiles


def format_failure_context(profiles: list[dict[str, Any]]) -> str:
    if not profiles:
        return ""
    lines = [
        "## PRIOR FAILURE CONTEXT (from TrajPivot)",
        "",
        "The current run has already attempted and abandoned the following hypotheses. "
        "The new hypothesis MUST be semantically distinct and explore mechanisms or "
        "dimensions that the failed attempts did NOT.",
    ]
    for idx, profile in enumerate(profiles, start=1):
        trajectory = profile.get("trajectory") if isinstance(profile.get("trajectory"), dict) else {}
        evidence = (
            profile.get("trajpivot_evidence")
            if isinstance(profile.get("trajpivot_evidence"), dict)
            else {}
        )
        lines.extend([
            "",
            f"--- Failed Attempt {idx} ---",
            f"Hypothesis: {profile.get('failed_hypothesis', '')}",
            (
                "Optimization trajectory: "
                f"{trajectory.get('primary_series', [])} over "
                f"{trajectory.get('n_iterations', len(trajectory.get('primary_series', []) or []))} iterations"
            ),
            f"Peak achieved: {trajectory.get('peak_value')}",
            f"TrajPivot diagnosis: {evidence.get('matched_failure_mode', evidence.get('recommendation', 'trajectory_exhausted'))}",
            "Already-exhausted directions to AVOID:",
        ])
        directions = profile.get("exhausted_directions")
        if isinstance(directions, list) and directions:
            lines.extend(f"  - {item}" for item in directions)
        else:
            lines.append("  - No natural-language exhausted directions were available.")
    lines.extend([
        "",
        "REQUIREMENT:",
        "1. The new hypothesis must propose a mechanism orthogonal to, not a variant of, the failed attempts.",
        "2. Do not re-propose the listed exhausted directions, even under different phrasing.",
        "3. If the meaningful hypothesis space is exhausted, say so explicitly.",
    ])
    return "\n".join(lines)


def apply_distinctness_gate(
    hypotheses_md: str,
    profiles: list[dict[str, Any]],
    llm: Any | None,
    config: Any,
    stage_dir: Path,
    *,
    unbiased_hypotheses: str = "",
) -> str:
    if llm is None or not profiles:
        return hypotheses_md
    judge_cfg = config.decision.trajpivot.judge
    verdicts: list[dict[str, Any]] = []
    candidate = hypotheses_md
    fallback_reason = ""
    for attempt in range(int(judge_cfg.max_retries) + 1):
        verdict = _judge_distinctness(candidate, profiles, llm, config)
        if verdict.get("verdict") == "distinct" and float(verdict.get("confidence", 0.0) or 0.0) < float(judge_cfg.confidence_floor):
            verdict["verdict"] = "ambiguous"
            verdict["downgraded_from_low_confidence_distinct"] = True
        verdicts.append(verdict)
        if verdict.get("verdict") == "distinct":
            _write_judge_log(stage_dir, verdicts, "accepted")
            return candidate
        if verdict.get("verdict") == "ambiguous":
            fallback_reason = "ambiguous"
            accepted = unbiased_hypotheses or candidate
            _write_judge_log(stage_dir, verdicts, fallback_reason)
            return accepted
        if attempt < int(judge_cfg.max_retries):
            candidate = _regenerate_distinct_hypothesis(candidate, profiles, llm)
    fallback_reason = "forced_low_novelty"
    accepted = candidate.rstrip() + "\n\nfailure_archive_forced_low_novelty: true\n"
    _write_judge_log(stage_dir, verdicts, fallback_reason)
    return accepted


def _judge_distinctness(
    candidate: str,
    profiles: list[dict[str, Any]],
    llm: Any,
    config: Any,
) -> dict[str, Any]:
    judge_cfg = config.decision.trajpivot.judge
    role = _domain_role(config)
    failed_lines = []
    for idx, profile in enumerate(profiles, start=1):
        failed_lines.append(
            f"{idx}. Hypothesis: {profile.get('failed_hypothesis', '')}\n"
            f"   Already-explored sub-directions: {profile.get('exhausted_directions', [])}"
        )
    system = (
        f"You are a senior {role} with PhD-level training and ~10 years of "
        "experience evaluating research proposals. Distinguish genuinely new "
        "research directions from variants of failed attempts."
    )
    user = (
        "## Previously Failed Hypotheses\n\n"
        + "\n\n".join(failed_lines)
        + "\n\n## Proposed New Hypothesis\n\n"
        + candidate
        + "\n\nClassify the proposed hypothesis as exactly one of: distinct, variant, ambiguous.\n"
        "Output JSON only with keys verdict, key_difference, shared_with, confidence."
    )
    try:
        resp = llm.chat(
            [{"role": "user", "content": user}],
            system=system,
            model=judge_cfg.judge_model or None,
            temperature=float(judge_cfg.temperature),
            json_mode=True,
            max_tokens=1024,
        )
        data = json.loads(resp.content)
    except Exception as exc:  # noqa: BLE001
        return {
            "verdict": "ambiguous",
            "key_difference": "judge failed",
            "shared_with": None,
            "confidence": 0.0,
            "error": str(exc),
        }
    if not isinstance(data, dict):
        return {"verdict": "ambiguous", "key_difference": "invalid judge output", "shared_with": None, "confidence": 0.0}
    verdict = str(data.get("verdict", "ambiguous"))
    if verdict not in {"distinct", "variant", "ambiguous"}:
        verdict = "ambiguous"
    return {
        "verdict": verdict,
        "key_difference": str(data.get("key_difference", "")),
        "shared_with": data.get("shared_with"),
        "confidence": float(data.get("confidence", 0.0) or 0.0),
    }


def _regenerate_distinct_hypothesis(
    candidate: str,
    profiles: list[dict[str, Any]],
    llm: Any,
) -> str:
    prompt = (
        "The proposed hypothesis was judged a variant of a prior failed direction. "
        "Generate a revised hypothesis that uses a genuinely different mechanism.\n\n"
        f"Prior failure context:\n{format_failure_context(profiles)}\n\n"
        f"Rejected candidate:\n{candidate}\n"
    )
    try:
        resp = llm.chat([{"role": "user", "content": prompt}], max_tokens=4096)
        return resp.content
    except Exception:  # noqa: BLE001
        return candidate


def _write_judge_log(
    stage_dir: Path,
    verdicts: list[dict[str, Any]],
    fallback_reason: str,
) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "trajpivot_judge.json").write_text(
        json.dumps(
            {
                "verdicts": verdicts,
                "retry_count": max(0, len(verdicts) - 1),
                "fallback_reason": fallback_reason,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _domain_role(config: Any) -> str:
    judge_cfg = config.decision.trajpivot.judge
    domains = getattr(config.research, "domains", ())
    domain = str(domains[0]) if domains else ""
    return (
        judge_cfg.domain_role_map.get(domain)
        or judge_cfg.domain_role_map.get(domain.upper())
        or judge_cfg.domain_role_map.get(domain.capitalize())
        or judge_cfg.fallback_role
    )


def _load_trajectory(run_dir: Path, config: Any) -> tuple[list[TrajectoryPoint], int]:
    candidates = sorted(
        run_dir.glob("stage-13*/refinement_log.json"),
        key=lambda p: _stage_order_key(p.parent.name),
    )
    points: list[TrajectoryPoint] = []
    n_missing = 0
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            n_missing += 1
            continue
        metric = _select_metric(data, config.experiment.metric_key)
        if metric is None:
            n_missing += 1
            continue
        summary = _select_summary(data)
        points.append(
            TrajectoryPoint(
                raw_primary=metric,
                primary=_normalize_metric(metric, config.experiment.metric_direction),
                quality=float(summary.get("_summary_quality_score", 1.0) or 1.0),
                config_hash=_config_hash(summary),
                config_snapshot=summary,
            )
        )
    if len(points) < 2 and candidates:
        # A single refinement_log may contain an internal repair cycle. Use it as
        # auxiliary signal when the outer Stage 15 trajectory is still short.
        points, n_missing = _load_internal_iterations(candidates[-1], config)
    return points, n_missing


def _stage_order_key(name: str) -> tuple[int, int]:
    base = name
    version = 0
    if "_v" in name:
        base, _, suffix = name.partition("_v")
        try:
            version = int(suffix)
        except ValueError:
            version = 0
    try:
        stage_num = int(base.split("-")[1])
    except (IndexError, ValueError):
        stage_num = 0
    return stage_num, version


def _load_internal_iterations(path: Path, config: Any) -> tuple[list[TrajectoryPoint], int]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return [], 1
    points: list[TrajectoryPoint] = []
    n_missing = 0
    for item in data.get("iterations", []):
        if not isinstance(item, dict):
            continue
        metric = _metric_from_mapping(item, config.experiment.metric_key)
        if metric is None:
            n_missing += 1
            continue
        summary = item.get("experiment_summary")
        if not isinstance(summary, dict):
            summary = {}
        points.append(
            TrajectoryPoint(
                raw_primary=metric,
                primary=_normalize_metric(metric, config.experiment.metric_direction),
                quality=float(summary.get("_summary_quality_score", 1.0) or 1.0),
                config_hash=_config_hash(summary),
                config_snapshot=summary,
            )
        )
    return points, n_missing


def _select_metric(data: dict[str, Any], metric_key: str) -> float | None:
    for key in ("best_metric", "metric"):
        val = _as_float(data.get(key))
        if val is not None:
            return val
    iterations = data.get("iterations")
    if isinstance(iterations, list):
        for item in reversed(iterations):
            if isinstance(item, dict):
                val = _metric_from_mapping(item, metric_key)
                if val is not None:
                    return val
    return None


def _metric_from_mapping(data: dict[str, Any], metric_key: str) -> float | None:
    metrics = data.get("metrics")
    if isinstance(metrics, dict):
        val = _metric_from_metrics_dict(metrics, metric_key)
        if val is not None:
            return val
    for nested_key in ("sandbox", "sandbox_after_fix"):
        nested = data.get(nested_key)
        if not isinstance(nested, dict):
            continue
        nested_metrics = nested.get("metrics")
        if isinstance(nested_metrics, dict):
            val = _metric_from_metrics_dict(nested_metrics, metric_key)
            if val is not None:
                return val
    return _as_float(data.get("metric"))


def _metric_from_metrics_dict(metrics: dict[str, Any], metric_key: str) -> float | None:
    val = _as_float(metrics.get(metric_key))
    if val is not None:
        return val
    wanted = metric_key.lower()
    for key, raw in metrics.items():
        if str(key).lower() == wanted:
            val = _as_float(raw)
            if val is not None:
                return val
    return None


def _select_summary(data: dict[str, Any]) -> dict[str, Any]:
    iterations = data.get("iterations")
    if isinstance(iterations, list):
        for item in reversed(iterations):
            if isinstance(item, dict) and isinstance(item.get("experiment_summary"), dict):
                return item["experiment_summary"]
    summary = data.get("experiment_summary")
    return summary if isinstance(summary, dict) else {}


def _extract_features(
    points: list[TrajectoryPoint],
    config: Any,
    thresholds: Any,
    n_missing: int,
) -> TrajectoryFeatures:
    values = [p.primary for p in points]
    K = len(values)
    if K < 2:
        return TrajectoryFeatures(0.0, 0.0, False, None, 0.0, False, True, K, n_missing)

    diffs = [b - a for a, b in zip(values, values[1:])]
    slope = _linear_slope(values)
    window = max(2, int(thresholds.window))
    recent = values[-window:]
    plateau = max(recent) - min(recent) <= float(thresholds.epsilon)
    volatility = statistics.pstdev(values) if K > 1 else 0.0
    ever_improved = any(d >= float(thresholds.tau_improve) for d in diffs)
    marginal_decay = _marginal_decay(diffs)
    setup_consistent = len({p.config_hash for p in points if p.config_hash}) <= 1
    gap = _gap(values, config)
    return TrajectoryFeatures(
        slope=slope,
        marginal_decay=marginal_decay,
        plateau=plateau,
        gap=gap,
        volatility=volatility,
        ever_improved=ever_improved,
        setup_consistent=setup_consistent,
        K=K,
        n_missing=n_missing,
    )


def _map_signal(
    points: list[TrajectoryPoint],
    features: TrajectoryFeatures,
    thresholds: Any,
) -> TrajSignal:
    evidence = asdict(features)
    evidence["raw_config_diffs"] = _raw_config_diffs(points)
    primary_series = [p.raw_primary for p in points]
    if features.K < 2 or not features.setup_consistent:
        recommendation = RECOMMEND_INSUFFICIENT_DATA
        signal_factor = 0.2
    elif features.volatility > float(thresholds.volatility):
        recommendation = RECOMMEND_LOW_SIGNAL_NOISY
        signal_factor = 0.5
    elif features.plateau and not features.ever_improved:
        recommendation = RECOMMEND_AMBIGUOUS_FLAT
        signal_factor = 0.5
    elif (
        features.plateau
        and features.marginal_decay >= 0.8
        and features.gap is not None
        and features.gap < 0
        and features.ever_improved
    ):
        recommendation = RECOMMEND_PIVOT
        signal_factor = 0.8
    elif features.slope > float(thresholds.tau_improve) / 2 and features.marginal_decay < 0.8:
        recommendation = RECOMMEND_CONTINUE_REFINE
        signal_factor = 0.75
    else:
        recommendation = RECOMMEND_INSUFFICIENT_DATA
        signal_factor = 0.3
    confidence = _confidence(points, features, signal_factor)
    return TrajSignal(
        recommendation=recommendation,
        confidence=confidence,
        evidence=evidence,
        primary_series=primary_series,
    )


def _linear_slope(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2
    y_mean = sum(values) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0:
        return 0.0
    return sum((i - x_mean) * (y - y_mean) for i, y in enumerate(values)) / denom


def _marginal_decay(diffs: list[float]) -> float:
    positives = [d for d in diffs if d > 0]
    if len(positives) < 2:
        return 1.0 if positives else 0.0
    first = positives[0]
    last = positives[-1]
    if first <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (last / first)))


def _gap(values: list[float], config: Any) -> float | None:
    threshold = float(getattr(config.experiment, "keep_threshold", 0.0) or 0.0)
    if threshold <= 0:
        return None
    normalized_threshold = _normalize_metric(threshold, config.experiment.metric_direction)
    return max(values) - normalized_threshold


def _confidence(
    points: list[TrajectoryPoint],
    features: TrajectoryFeatures,
    signal_factor: float,
) -> float:
    k_factor = max(0.0, min(1.0, (features.K - 1) / 3))
    quality_factor = sum(p.quality for p in points) / len(points) if points else 0.0
    missing_penalty = max(0.0, 1.0 - features.n_missing * 0.15)
    return round(max(0.0, min(1.0, k_factor * signal_factor * quality_factor * missing_penalty)), 3)


def _normalize_metric(value: float, direction: str) -> float:
    return -value if str(direction).lower() == "minimize" else value


def _as_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _config_hash(summary: dict[str, Any]) -> str:
    keys = ("metric_key", "dataset", "baseline", "hyperparameters", "params")
    payload = {key: summary.get(key) for key in keys if key in summary}
    return json.dumps(payload, sort_keys=True, default=str)


def _raw_config_diffs(points: list[TrajectoryPoint]) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for idx, point in enumerate(points, start=1):
        diffs.append({"iteration": idx, "config_snapshot": point.config_snapshot})
    return diffs


def _read_latest_hypothesis(run_dir: Path) -> str:
    for path in sorted(run_dir.glob("stage-08*/hypotheses.md"), reverse=True):
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            continue
    return ""


def _summarize_exhausted_directions(
    llm: Any | None,
    domain_role: str,
    raw_config_diffs: Any,
    primary_series: list[float],
) -> list[str]:
    if llm is None:
        return []
    system = (
        f"You are a senior {domain_role} with deep experience designing and "
        "analyzing experimental sweeps. Summarize what has been tried objectively."
    )
    user = (
        "Given experimental config diffs and the primary metric series, identify "
        "1-3 directions that were explored and found ineffective. Output JSON array "
        "of strings only.\n\n"
        f"Config diffs across rounds:\n{json.dumps(raw_config_diffs, default=str)}\n\n"
        f"Primary metric series:\n{primary_series}\n"
    )
    try:
        resp = llm.chat(
            [{"role": "user", "content": user}],
            system=system,
            json_mode=True,
            temperature=0,
            max_tokens=512,
        )
        data = json.loads(resp.content)
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(data, list):
        return []
    return [str(item)[:240] for item in data if isinstance(item, str)][:3]
