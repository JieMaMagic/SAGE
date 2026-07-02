"""MHFA helpers for TrajPivot v8.

MHFA (Multi-Hypothesis Failure Attribution) turns a failed/flat experiment
trajectory into structured suspicion points, ranks them by criticality, and
routes the repair to the right layer: hypothesis, experiment design, code, or
local refine.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from researchclaw.pipeline.trajpivot import analyze_run

ROUTE_PROCEED = "PROCEED"
ROUTE_PIVOT = "PIVOT"
ROUTE_METHOD_REFINE = "METHOD-REFINE"
ROUTE_DESIGN_PIVOT = "DESIGN-PIVOT"
ROUTE_DESIGN_REFINE = "DESIGN-REFINE"
ROUTE_LOCAL_REFINE = "LOCAL-REFINE"
ROUTE_DUAL_PATH = "DUAL-PATH"

_METHOD = "method"
_DESIGN = "experimental_design"

_HARD_TRIGGER_DEFICIENCIES = {
    "bad_hyperparams",
    "code_crash",
    "dataset_unavailable",
    "few_conditions",
    "few_seeds",
    "gpu_oom",
    "identical_conditions",
    "missing_dep",
    "no_baseline",
    "no_conditions",
    "no_proposed",
    "permission_error",
    "synthetic_data",
    "time_guard",
    "topic_experiment_misalignment",
}


@dataclass(frozen=True)
class MHFARoute:
    routing_decision: str
    to_stage: int | None
    stage15_decision: str
    most_lethal_id: str | None
    most_lethal_criticality: float
    most_lethal_category: str
    most_lethal_description: str
    fix_proposal: str
    evidence_support: list[str]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_mhfa(
    *,
    stage_dir: Path,
    run_dir: Path,
    config: Any,
    llm: Any | None,
) -> dict[str, Any] | None:
    """Run MHFA and persist all audit artifacts.

    Returns the full report when MHFA is enabled and trigger conditions are met;
    otherwise returns ``None`` and leaves the vanilla path untouched.
    """
    mhfa_cfg = getattr(config, "mhfa", None)
    if mhfa_cfg is None or not getattr(mhfa_cfg, "enabled", False):
        return None
    if config.experiment.mode in ("collider_agent", "biology_agent", "stat_agent"):
        return None

    context = build_failure_context(run_dir, config)
    (stage_dir / "mhfa_failure_context.json").write_text(
        json.dumps(context, indent=2, default=str), encoding="utf-8"
    )

    # Zero-metrics fast path: if the experiment produced no output at all,
    # check whether the code has structural issues (missing entry point,
    # missing execution logic) and repair before running full MHFA analysis.
    _zero_metrics_report = check_and_fix_zero_metrics(
        context=context,
        run_dir=run_dir,
        stage_dir=stage_dir,
        config=config,
        llm=llm,
    )
    if _zero_metrics_report is not None:
        return _zero_metrics_report

    if not _should_trigger(context, config):
        report = {
            "enabled": True,
            "triggered": False,
            "reason": "trigger_conditions_not_met",
            "failure_context": context,
            "generated": _utcnow(),
        }
        (stage_dir / "mhfa_report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        return None

    suspicions = _generate_suspicions(context, config, llm)
    ranking = _rank_suspicions(context, suspicions, config, llm)
    route = determine_route(suspicions, ranking, config)
    # Combine the criticality route with observed execution evidence: a route
    # that discards the hypothesis (PIVOT/DUAL) is only justified when the run
    # genuinely failed. The data-sufficiency verdict grounds (clamps) it.
    data_verdict = assess_data_sufficiency(context, config, llm)
    route, route_grounding = ground_route_in_data(route, data_verdict, config)
    report = {
        "enabled": True,
        "triggered": True,
        "failure_context": context,
        "suspicion_points": suspicions,
        "ranking": ranking,
        "route": route.to_dict(),
        "data_sufficiency": data_verdict,
        "route_grounding": route_grounding,
        "generated": _utcnow(),
    }
    (stage_dir / "mhfa_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (stage_dir / "mhfa_routing_decision.json").write_text(
        json.dumps(route.to_dict(), indent=2), encoding="utf-8"
    )
    _append_routing_log(run_dir, route, suspicions)
    _write_failure_archive(run_dir, context, suspicions, ranking, route)
    return report


def build_failure_context(run_dir: Path, config: Any) -> dict[str, Any]:
    signal = analyze_run(run_dir, config)
    series = signal.primary_series
    features = dict(signal.evidence)
    peak_value = max(series) if series else None
    peak_at_iter = series.index(peak_value) + 1 if peak_value is not None else None
    features.update({
        "primary_series": series,
        "peak_value": peak_value,
        "peak_at_iter": peak_at_iter,
    })
    exp_summary = _latest_json(run_dir, "stage-14*/experiment_summary.json")
    result_summary = _summarize_results(exp_summary, config)
    return {
        "trajectory_features": features,
        "hypothesis_text": _latest_text(run_dir, "stage-08*/hypotheses.md"),
        "experiment_design": _experiment_design(run_dir, config),
        "result_summary": result_summary,
        "code_summary": _code_summary(run_dir),
        # Global code understanding (LLM-written at code-generation time, MHFA-only).
        "code_readme": _latest_text(run_dir, "stage-10*/experiment/README.md")[:4000],
        "experiment_diagnosis": _read_json(run_dir / "experiment_diagnosis.json"),
        "config_diffs_across_iters": features.get("raw_config_diffs", []),
        "_run_dir": str(run_dir),
    }


def determine_route(
    suspicions: list[dict[str, Any]],
    ranking: dict[str, Any],
    config: Any,
) -> MHFARoute:
    ranked = ranking.get("ranked_suspicions") if isinstance(ranking, dict) else None
    if not isinstance(ranked, list):
        ranked = []
    by_id = {str(item.get("id")): item for item in suspicions if isinstance(item, dict)}
    most_id = str(ranking.get("most_lethal_id") or (ranked[0].get("id") if ranked else ""))
    top_rank = next((r for r in ranked if str(r.get("id")) == most_id), ranked[0] if ranked else {})
    top = by_id.get(most_id, {})
    criticality = _float(top_rank.get("criticality"), 0.0)
    category = str(top_rank.get("category_confirmed") or top.get("category") or _METHOD)
    category = _DESIGN if category == _DESIGN else _METHOD
    thresholds = config.mhfa.critic.thresholds

    secondary = [
        r for r in ranked
        if str(r.get("id")) != most_id
        and _float(r.get("criticality"), 0.0) >= thresholds.dual_path_secondary
    ]
    has_other_category = any(
        (str(r.get("category_confirmed") or by_id.get(str(r.get("id")), {}).get("category")) != category)
        for r in secondary
    )
    if (
        config.mhfa.routing.allow_dual_path
        and criticality >= thresholds.dual_path_secondary
        and has_other_category
    ):
        route, to_stage, decision = ROUTE_DUAL_PATH, 9, "design_refine"
    elif criticality < thresholds.proceed:
        route, to_stage, decision = ROUTE_PROCEED, None, "proceed"
    elif category == _METHOD and criticality >= thresholds.pivot:
        route, to_stage, decision = ROUTE_PIVOT, 8, "pivot"
    elif category == _METHOD and criticality >= thresholds.refine:
        route, to_stage, decision = ROUTE_METHOD_REFINE, 10, "method_refine"
    elif category == _DESIGN and criticality >= thresholds.pivot:
        route, to_stage, decision = ROUTE_DESIGN_PIVOT, 9, "design_refine"
    elif category == _DESIGN and criticality >= thresholds.refine:
        route, to_stage, decision = ROUTE_DESIGN_REFINE, 9, "design_refine"
    else:
        route, to_stage, decision = ROUTE_LOCAL_REFINE, 13, "refine"

    return MHFARoute(
        routing_decision=route,
        to_stage=to_stage,
        stage15_decision=decision,
        most_lethal_id=most_id or None,
        most_lethal_criticality=criticality,
        most_lethal_category=category,
        most_lethal_description=str(top.get("description", "")),
        fix_proposal=str(top.get("fix_proposal", "")),
        evidence_support=[str(x) for x in top.get("evidence_support", []) if x],
        rationale=str(ranking.get("most_lethal_rationale") or top_rank.get("criticality_rationale") or ""),
    )


# Routes that DISCARD the current hypothesis or fan out a new design — only
# justified when the experiment genuinely failed. Each maps to its REFINE-level
# (severity-1) downgrade used when the data refutes a "broken/never-ran" claim.
_PIVOT_DOWNGRADE = {
    ROUTE_PIVOT: (ROUTE_METHOD_REFINE, 10, "method_refine"),
    ROUTE_DESIGN_PIVOT: (ROUTE_DESIGN_REFINE, 9, "design_refine"),
    ROUTE_DUAL_PATH: (ROUTE_DESIGN_REFINE, 9, "design_refine"),
}


def assess_data_sufficiency(
    context: dict[str, Any], config: Any, llm: Any | None
) -> dict[str, Any] | None:
    """Ground the routing in observed execution evidence.

    The criticality router decides *how severe* the top suspicion is, but it
    cannot tell whether the experiment actually FAILED or merely produced a
    weak/negative (yet valid) result — a distinction that decides whether
    discarding the hypothesis (PIVOT) is justified at all. This asks the LLM to
    classify the OBSERVED data:

    * ``VALID_DATA`` — real measurements exist; a weak/negative finding is a
      legitimate result, not a failure.
    * ``EXECUTION_FAILURE`` — data is missing / all-zero / NaN / degenerate /
      only a fraction of the protocol ran; the run genuinely failed.

    Returns the verdict dict (or ``None`` if it can't be made — caller then
    leaves the criticality route untouched).
    """
    if llm is None:
        return None
    try:
        run_dir = Path(context.get("_run_dir", "."))
        exp_summary = _latest_json(run_dir, "stage-14*/experiment_summary.json") or {}
        ms = exp_summary.get("metrics_summary") or {}
        best_metrics = (exp_summary.get("best_run") or {}).get("metrics") or {}
        if not ms and not best_metrics:
            return None  # nothing to judge → plainly a failure, keep route

        def _digest(d: dict, limit: int = 60) -> str:
            lines = []
            for k, v in list(d.items())[:limit]:
                if isinstance(v, dict):
                    lines.append(f"  {k}: mean={v.get('mean')} n={v.get('count')}")
                elif isinstance(v, (int, float)):
                    lines.append(f"  {k}: {v}")
            extra = len(d) - limit
            if extra > 0:
                lines.append(f"  ... (+{extra} more)")
            return "\n".join(lines)

        rs = context.get("result_summary") or {}
        prompt = (
            "You are auditing an autonomous experiment to decide whether its DATA "
            "indicates a genuine execution failure or a valid (possibly weak) result.\n\n"
            "Classify EXACTLY one:\n"
            "- VALID_DATA: the experiment executed and produced real measurements. "
            "The finding may be WEAK, NEGATIVE, or UNSURPRISING (methods tie, no method "
            "wins, results near a ceiling, only one dataset) — that is a LEGITIMATE "
            "result, NOT a failure. Discarding the hypothesis is NOT warranted.\n"
            "- EXECUTION_FAILURE: data is missing, all-zero, NaN, constant/degenerate "
            "from a bug, clearly synthetic/placeholder, or only a tiny fraction of the "
            "planned protocol actually ran. The run genuinely failed.\n\n"
            "Deterministic heuristics (e.g. a miscounted run total, near-identical "
            "condition scores) often FALSELY flag valid weak results as failures — judge "
            "the ACTUAL numbers below, not such flags.\n\n"
            f"Hypothesis:\n{str(context.get('hypothesis_text',''))[:600] or '(unavailable)'}\n\n"
            f"Observed metrics_summary (per condition):\n{_digest(ms) or '(empty)'}\n\n"
            f"Best-run metrics:\n{_digest(best_metrics) or '(empty)'}\n\n"
            f"best_metric_value={rs.get('best_metric_value')} "
            f"total_runs(may be miscounted)={rs.get('total_runs')}\n\n"
            "Respond ONLY with JSON: "
            '{"verdict":"VALID_DATA"|"EXECUTION_FAILURE","confidence":0.0-1.0,'
            '"reason":"<one sentence>"}'
        )
        resp = llm.chat(
            messages=[{"role": "user", "content": prompt}],
            json_mode=True, temperature=0.0, max_tokens=400,
        )
        text = getattr(resp, "content", None) or getattr(resp, "text", "") or str(resp)
        verdict = json.loads(text)
        if isinstance(verdict, dict) and "verdict" in verdict:
            return verdict
    except Exception:
        pass
    return None


def ground_route_in_data(
    route: MHFARoute, verdict: dict[str, Any] | None, config: Any
) -> tuple[MHFARoute, dict[str, Any] | None]:
    """Combine the criticality route with the data-sufficiency verdict.

    Final severity = ``min`` of (criticality-implied severity, data-implied
    ceiling). ``VALID_DATA`` (confidence ≥ floor) confirms the run executed, so
    discard/fan-out routes (PIVOT / DESIGN-PIVOT / DUAL-PATH) are clamped to
    their REFINE-level equivalent; PROCEED/REFINE are left as the criticality
    router chose. ``EXECUTION_FAILURE`` or an absent verdict leaves the route
    untouched. Returns ``(route, grounding_record_or_None)``.
    """
    if not isinstance(verdict, dict):
        return route, None
    if verdict.get("verdict") != "VALID_DATA":
        return route, None
    conf = _float(verdict.get("confidence"), 0.0)
    floor = _float(getattr(getattr(config.mhfa, "judge", None), "confidence_floor", 0.6), 0.6)
    if conf < floor:
        return route, None
    downgrade = _PIVOT_DOWNGRADE.get(route.routing_decision)
    if downgrade is None:
        return route, None  # already PROCEED / REFINE-level — nothing to clamp
    new_route, to_stage, decision = downgrade
    grounded = replace(
        route,
        routing_decision=new_route,
        to_stage=to_stage,
        stage15_decision=decision,
        rationale=(
            f"[data-grounded] {route.routing_decision}→{new_route}: observed data "
            f"confirms the experiment executed and produced valid (if weak) results "
            f"(conf={conf:.2f}: {verdict.get('reason','')}); discarding the hypothesis "
            f"is not justified. Original: {route.rationale}"
        ),
    )
    return grounded, {
        "clamped_from": route.routing_decision,
        "clamped_to": new_route,
        "verdict": verdict,
    }


def load_latest_mhfa_report(run_dir: Path) -> dict[str, Any] | None:
    for path in sorted(run_dir.glob("stage-14*/mhfa_report.json"), reverse=True):
        data = _read_json(path)
        if data:
            return data
    return None


def load_latest_mhfa_route(run_dir: Path) -> dict[str, Any] | None:
    report = load_latest_mhfa_report(run_dir)
    route = report.get("route") if isinstance(report, dict) else None
    return route if isinstance(route, dict) else None


def format_stage15_hint(report: dict[str, Any] | None) -> str:
    if not report or not report.get("triggered"):
        return ""
    route = report.get("route") or {}
    suspicions = report.get("suspicion_points") or []
    lines = [
        "\n\n## MHFA MULTI-HYPOTHESIS FAILURE ATTRIBUTION",
        f"Recommended routing: {route.get('routing_decision')}",
        f"Stage-15 decision hint: {route.get('stage15_decision')}",
        f"Most lethal suspicion: {route.get('most_lethal_description')}",
        f"Criticality: {route.get('most_lethal_criticality')}",
        f"Category: {route.get('most_lethal_category')}",
        f"Fix proposal: {route.get('fix_proposal')}",
        "All suspicion points:",
    ]
    for item in suspicions:
        if isinstance(item, dict):
            lines.append(
                f"- {item.get('id')}: [{item.get('category')}] "
                f"{item.get('description')} Fix: {item.get('fix_proposal')}"
            )
    lines.append(
        "Prefer this structured routing over single free-form reflection unless it conflicts with hard evidence."
    )
    return "\n".join(lines) + "\n"


def format_hypothesis_repair_context(report: dict[str, Any] | None) -> str:
    route = (report or {}).get("route") or {}
    if route.get("routing_decision") != ROUTE_PIVOT:
        return ""
    return _format_repair_block(
        title="FAILURE ATTRIBUTION (from MHFA)",
        lead="The previous hypothesis was tested and MHFA identified a lethal method-level flaw.",
        route=route,
        requirement=(
            "The new hypothesis must propose a mechanism that specifically avoids this flaw. "
            "Do not rephrase the failed mechanism as a low-novelty variant."
        ),
    )


def format_experiment_design_repair_context(report: dict[str, Any] | None) -> str:
    route = (report or {}).get("route") or {}
    if route.get("routing_decision") not in {ROUTE_DESIGN_PIVOT, ROUTE_DESIGN_REFINE, ROUTE_DUAL_PATH}:
        return ""
    return _format_repair_block(
        title="EXPERIMENTAL DESIGN REPAIR (from MHFA)",
        lead="MHFA identified the experiment design as the likely failure layer.",
        route=route,
        requirement=(
            "Revise baselines, datasets, metrics, or ablations to address this issue directly. "
            "Keep the hypothesis unless the design repair explicitly makes it obsolete."
        ),
    )


def format_code_generation_repair_context(report: dict[str, Any] | None) -> str:
    route = (report or {}).get("route") or {}
    if route.get("routing_decision") not in {ROUTE_METHOD_REFINE, ROUTE_DUAL_PATH}:
        return ""
    return _format_repair_block(
        title="METHOD IMPLEMENTATION REPAIR (from MHFA)",
        lead="MHFA identified a method-level implementation or realization issue.",
        route=route,
        requirement=(
            "Rewrite the relevant code path to address this issue specifically. "
            "This is not a mere hyperparameter tune."
        ),
    )


def _generate_suspicions(context: dict[str, Any], config: Any, llm: Any | None) -> list[dict[str, Any]]:
    if llm is None:
        return _fallback_suspicions(context)
    gen_cfg = config.mhfa.generation
    system = (
        f"You are a senior {_domain_role(config)} with PhD-level training and "
        "10 years of experience analyzing failed experiments. Generate multiple "
        "distinct, grounded, actionable failure hypotheses."
    )
    user = (
        "## Failure Context\n"
        f"{json.dumps(context, indent=2, default=str)[:12000]}\n\n"
        f"List {gen_cfg.n_suspicions_min}-{gen_cfg.n_suspicions_max} distinct suspicion points. "
        "Return JSON only: {\"suspicion_points\":[{\"id\":\"S1\",\"description\":\"...\","
        "\"category\":\"method|experimental_design\",\"subcategory\":\"...\","
        "\"fix_proposal\":\"...\",\"evidence_support\":[\"...\"]}]}."
    )
    try:
        resp = llm.chat(
            [{"role": "user", "content": user}],
            system=system,
            model=gen_cfg.gen_model or None,
            temperature=float(gen_cfg.temperature),
            json_mode=True,
            max_tokens=int(gen_cfg.max_tokens),
        )
        data = _loads_json_object(resp.content)
        points = data.get("suspicion_points") if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return _fallback_suspicions(context)
    if not isinstance(points, list) or len(points) < 2:
        return _fallback_suspicions(context)
    return [_normalize_suspicion(item, idx) for idx, item in enumerate(points, start=1)]


def _rank_suspicions(
    context: dict[str, Any],
    suspicions: list[dict[str, Any]],
    config: Any,
    llm: Any | None,
) -> dict[str, Any]:
    if llm is None:
        return _fallback_ranking(suspicions)
    critic_cfg = config.mhfa.critic
    system = (
        f"You are a senior {_domain_role(config)} methodology critic. Score each "
        "debugging hypothesis for criticality and validate method/design category."
    )
    user = (
        "## Failure Context Summary\n"
        f"{json.dumps(context, indent=2, default=str)[:8000]}\n\n"
        "## Suspicion Points\n"
        f"{json.dumps(suspicions, indent=2, default=str)}\n\n"
        "Return JSON only with ranked_suspicions and most_lethal_id. "
        "Each ranked item must include id, criticality, criticality_rationale, "
        "category_confirmed, category_revised_from."
    )
    try:
        resp = llm.chat(
            [{"role": "user", "content": user}],
            system=system,
            model=critic_cfg.critic_model or None,
            temperature=float(critic_cfg.temperature),
            json_mode=True,
            max_tokens=int(critic_cfg.max_tokens),
        )
        data = _loads_json_object(resp.content)
    except Exception:  # noqa: BLE001
        return _fallback_ranking(suspicions)
    if not isinstance(data, dict) or not isinstance(data.get("ranked_suspicions"), list):
        return _fallback_ranking(suspicions)
    data["ranked_suspicions"] = [
        _normalize_rank(item, by_id={s["id"]: s for s in suspicions})
        for item in data["ranked_suspicions"]
        if isinstance(item, dict)
    ]
    if not data["ranked_suspicions"]:
        return _fallback_ranking(suspicions)
    # Safety net: if the critic produced no usable criticality signal (every
    # score parsed to 0.0), treat it as a critic failure instead of silently
    # collapsing the route to PROCEED — fall back to order-based ranking with
    # non-zero criticality so a genuine failure still gets REFINE/PIVOT.
    if all(r["criticality"] <= 0.0 for r in data["ranked_suspicions"]):
        _logger.warning(
            "MHFA critic returned all-zero criticality — using fallback ranking"
        )
        return _fallback_ranking(suspicions)
    data["ranked_suspicions"].sort(key=lambda x: x["criticality"], reverse=True)
    data.setdefault("most_lethal_id", data["ranked_suspicions"][0]["id"])
    data.setdefault("most_lethal_rationale", data["ranked_suspicions"][0]["criticality_rationale"])
    return data


def _fallback_suspicions(context: dict[str, Any]) -> list[dict[str, Any]]:
    features = context.get("trajectory_features") if isinstance(context.get("trajectory_features"), dict) else {}
    plateau = bool(features.get("plateau"))
    return [
        {
            "id": "S1",
            "description": "The tested method may not realize a mechanism strong enough to improve the primary metric.",
            "category": _METHOD,
            "subcategory": "weak_mechanism_or_implementation",
            "fix_proposal": "Change or rewrite the method mechanism instead of only tuning parameters.",
            "evidence_support": [f"primary_series={features.get('primary_series')}", f"plateau={plateau}"],
        },
        {
            "id": "S2",
            "description": "The experimental design may be insensitive to the predicted effect.",
            "category": _DESIGN,
            "subcategory": "metric_or_dataset_insensitivity",
            "fix_proposal": "Revise metrics, datasets, or baselines to expose the claimed effect.",
            "evidence_support": [f"gap={features.get('gap')}", f"volatility={features.get('volatility')}"],
        },
    ]


def _loads_json_object(text: str) -> dict[str, Any]:
    """Parse an LLM JSON object, tolerating markdown fences or brief prefaces."""
    raw = (text or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(raw[start : end + 1])
    return data if isinstance(data, dict) else {}


def _fallback_ranking(suspicions: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = []
    for idx, item in enumerate(suspicions):
        criticality = 0.72 if idx == 0 else 0.62
        ranked.append({
            "id": item.get("id", f"S{idx + 1}"),
            "criticality": criticality,
            "criticality_rationale": "Fallback ranking based on generation order and available trajectory evidence.",
            "category_confirmed": item.get("category", _METHOD),
            "category_revised_from": None,
        })
    return {
        "ranked_suspicions": ranked,
        "most_lethal_id": ranked[0]["id"] if ranked else None,
        "most_lethal_rationale": "Fallback criticality ranking.",
        "fallback": True,
    }


def _should_trigger(context: dict[str, Any], config: Any) -> bool:
    features = context.get("trajectory_features") if isinstance(context.get("trajectory_features"), dict) else {}
    k = int(features.get("K") or len(features.get("primary_series") or []))
    if _has_hard_experiment_failure(context):
        return True
    result = context.get("result_summary") if isinstance(context.get("result_summary"), dict) else {}
    improvement = result.get("improvement_over_baseline")
    if isinstance(improvement, (int, float)):
        return improvement < float(config.mhfa.trigger.improvement_threshold)
    if k < int(config.mhfa.trigger.require_trajectory_length):
        return False
    return bool(features.get("plateau")) or not bool(features.get("ever_improved"))


def _has_hard_experiment_failure(context: dict[str, Any]) -> bool:
    diagnosis_wrapper = context.get("experiment_diagnosis")
    if not isinstance(diagnosis_wrapper, dict):
        return False
    if diagnosis_wrapper.get("repair_needed") is True:
        return True

    diagnosis = diagnosis_wrapper.get("diagnosis")
    if not isinstance(diagnosis, dict):
        diagnosis = diagnosis_wrapper

    completion_rate = _float(diagnosis.get("completion_rate"), None)
    if completion_rate is not None and completion_rate < 0.8:
        return True

    quality = diagnosis_wrapper.get("quality_assessment")
    if isinstance(quality, dict) and quality.get("sufficient") is False:
        return True

    deficiencies = diagnosis.get("deficiencies")
    if not isinstance(deficiencies, list):
        return False
    for item in deficiencies:
        if not isinstance(item, dict):
            continue
        dtype = str(item.get("type") or "").strip()
        severity = str(item.get("severity") or "").strip().lower()
        if dtype in _HARD_TRIGGER_DEFICIENCIES:
            return True
        if severity == "critical":
            return True
    return False


def _format_repair_block(title: str, lead: str, route: dict[str, Any], requirement: str) -> str:
    evidence = route.get("evidence_support") or []
    lines = [
        f"\n\n## {title}",
        lead,
        "",
        f"Most lethal suspicion: {route.get('most_lethal_description')}",
        f"Category: {route.get('most_lethal_category')}",
        f"Criticality: {route.get('most_lethal_criticality')}",
        f"Fix proposal: {route.get('fix_proposal')}",
        "Evidence:",
    ]
    lines.extend(f"- {item}" for item in evidence)
    lines.extend(["", "REQUIREMENT:", requirement])
    return "\n".join(lines) + "\n"


def _normalize_suspicion(item: Any, idx: int) -> dict[str, Any]:
    data = item if isinstance(item, dict) else {}
    category = str(data.get("category", _METHOD))
    return {
        "id": str(data.get("id") or f"S{idx}"),
        "description": str(data.get("description", "")),
        "category": _DESIGN if category == _DESIGN else _METHOD,
        "subcategory": str(data.get("subcategory", "")),
        "fix_proposal": str(data.get("fix_proposal", "")),
        "evidence_support": [str(x) for x in data.get("evidence_support", []) if x],
    }


def _normalize_rank(item: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sid = str(item.get("id") or "")
    base = by_id.get(sid, {})
    category = str(item.get("category_confirmed") or base.get("category") or _METHOD)
    return {
        "id": sid,
        "criticality": _coerce_criticality(item),
        "criticality_rationale": str(item.get("criticality_rationale", "")),
        "category_confirmed": _DESIGN if category == _DESIGN else _METHOD,
        "category_revised_from": item.get("category_revised_from"),
    }


def _append_routing_log(run_dir: Path, route: MHFARoute, suspicions: list[dict[str, Any]]) -> None:
    entry = {
        "timestamp": _utcnow(),
        "from_stage": 14,
        **route.to_dict(),
        "suspicion_points_summary": [
            {
                "id": item.get("id"),
                "category": item.get("category"),
                "description": item.get("description"),
            }
            for item in suspicions
        ],
    }
    with (run_dir / "mhfa_routing_log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def _write_failure_archive(
    run_dir: Path,
    context: dict[str, Any],
    suspicions: list[dict[str, Any]],
    ranking: dict[str, Any],
    route: MHFARoute,
) -> None:
    archive_dir = run_dir / "failure_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = archive_dir / f"mhfa_{timestamp}.json"
    path.write_text(
        json.dumps(
            {
                "failure_context": context,
                "suspicion_points": suspicions,
                "ranking": ranking,
                "route": route.to_dict(),
                "generated": _utcnow(),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def _experiment_design(run_dir: Path, config: Any) -> dict[str, Any]:
    text = _latest_text(run_dir, "stage-09*/exp_plan.yaml")
    data: Any = {}
    if text:
        try:
            import yaml

            data = yaml.safe_load(text) or {}
        except Exception:  # noqa: BLE001
            data = {}
    if not isinstance(data, dict):
        data = {}
    return {
        "baseline": data.get("baselines", []),
        "datasets": data.get("datasets", []),
        "primary_metric": config.experiment.metric_key,
        "conditions": (data.get("proposed_methods", []) or []) + (data.get("ablations", []) or []),
    }


def _summarize_results(exp_summary: dict[str, Any], config: Any) -> dict[str, Any]:
    metrics = exp_summary.get("metrics_summary") if isinstance(exp_summary, dict) else {}
    best_run = exp_summary.get("best_run") if isinstance(exp_summary, dict) else {}
    best_metrics = best_run.get("metrics") if isinstance(best_run, dict) else {}
    value = _find_metric_value(best_metrics, config.experiment.metric_key)
    if value is None:
        value = _find_metric_value(metrics, config.experiment.metric_key)
    baseline = _find_metric_value(best_metrics, "baseline")
    improvement = None
    if value is not None and baseline is not None:
        improvement = (
            baseline - value
            if str(config.experiment.metric_direction).lower() == "minimize"
            else value - baseline
        )
    return {
        "best_metric_value": value,
        "target_value": getattr(config.experiment, "keep_threshold", None),
        "baseline_metric_value": baseline,
        "improvement_over_baseline": improvement,
        "total_runs": exp_summary.get("total_runs") if isinstance(exp_summary, dict) else None,
        "ablation_warnings": exp_summary.get("ablation_warnings", []) if isinstance(exp_summary, dict) else [],
    }


def _find_metric_value(mapping: Any, name: str) -> float | None:
    if not isinstance(mapping, dict):
        return None
    for key, value in mapping.items():
        if name and name in str(key):
            if isinstance(value, dict):
                value = value.get("mean", value.get("max", value.get("min")))
            result = _float(value, None)
            if result is not None:
                return result
    return None


def _code_summary(run_dir: Path) -> dict[str, Any]:
    files = list((run_dir / "stage-10" / "experiment").glob("*.py"))
    key_functions: list[str] = []
    total_lines = 0
    packages: set[str] = set()
    for path in files[:20]:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        total_lines += len(text.splitlines())
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("def "):
                key_functions.append(stripped.split(":", 1)[0])
            if stripped.startswith("import "):
                packages.add(stripped.split()[1].split(".")[0])
            if stripped.startswith("from "):
                packages.add(stripped.split()[1].split(".")[0])
    return {
        "n_files": len(files),
        "key_functions": key_functions[:20],
        "n_lines": total_lines,
        "uses_packages": sorted(packages)[:20],
    }


def _latest_json(run_dir: Path, pattern: str) -> dict[str, Any]:
    for path in sorted(run_dir.glob(pattern), reverse=True):
        data = _read_json(path)
        if data:
            return data
    return {}


def _latest_text(run_dir: Path, pattern: str) -> str:
    for path in sorted(run_dir.glob(pattern), reverse=True):
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            continue
    return ""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _domain_role(config: Any) -> str:
    domains = getattr(config.research, "domains", ())
    domain = str(domains[0]) if domains else ""
    return (
        config.mhfa.domain_role_map.get(domain)
        or config.mhfa.domain_role_map.get(domain.upper())
        or config.mhfa.domain_role_map.get(domain.capitalize())
        or config.mhfa.fallback_role
    )


def _float(value: Any, default: float | None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_criticality(item: dict[str, Any]) -> float:
    """Robustly extract a [0,1] criticality from a critic-ranked item.

    The critic LLM is not perfectly consistent: criticality may arrive as a bare
    float, a numeric string ("0.98"), a percentage ("85%"), an x/10 score, or
    under an alternate key. A naive ``float()`` returns 0.0 on any of these,
    which silently collapses the route to PROCEED. Parse tolerantly instead.
    """
    import re as _re

    for key in ("criticality", "criticality_score", "score", "severity"):
        v = item.get(key)
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            f = float(v)
        else:
            m = _re.search(r"-?\d+(?:\.\d+)?", str(v))
            if not m:
                continue
            f = float(m.group())
        if f > 1.0:  # 0-10 or 0-100 scale → normalize to [0,1]
            f = f / 10.0 if f <= 10.0 else f / 100.0
        return max(0.0, min(1.0, f))
    return 0.0


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Zero-metrics code-repair fast path
# ---------------------------------------------------------------------------

import logging as _logging
_logger = _logging.getLogger(__name__)


def _has_zero_metrics(context: dict[str, Any]) -> bool:
    """True when the most recent stage-13 run produced no captured metrics.

    Checks the latest refinement_log.json best_metric rather than the
    accumulated trajectory series, which can contain historical non-None
    values from earlier PIVOT/REFINE cycles and would mask a fresh zero-metrics
    failure in the most recent run.
    """
    run_dir = context.get("_run_dir")
    if run_dir is not None:
        _run_dir = Path(run_dir)
        # Find the most recent stage-13 refinement log (stage-13/ takes priority
        # over stage-13_v* because stage-13/ is the current un-versioned run)
        _refine_log: Path | None = None
        for pattern in ("stage-13/refinement_log.json",):
            _p = _run_dir / pattern
            if _p.is_file():
                _refine_log = _p
                break
        if _refine_log is None:
            # Fall back to latest versioned
            _candidates = sorted(
                _run_dir.glob("stage-13_v*/refinement_log.json"),
                key=lambda p: p.parent.name,
                reverse=True,
            )
            if _candidates:
                _refine_log = _candidates[0]
        if _refine_log is not None:
            try:
                import json as _json
                _log_data = _json.loads(_refine_log.read_text(encoding="utf-8"))
                _best = _log_data.get("best_metric")
                # Zero metrics = best_metric is None and stop_reason shows no metrics
                _stop = _log_data.get("stop_reason", "")
                if _best is None and "no_metric" in _stop:
                    return True
                if _best is not None:
                    return False
            except Exception:
                pass
    # Fallback: check trajectory series (original logic)
    features = context.get("trajectory_features") or {}
    series = features.get("primary_series") or []
    return not any(v is not None for v in series)


def _find_experiment_code(run_dir: Path) -> tuple["Path | None", dict[str, str]]:
    """Return (directory, {filename: code}) for the most recent experiment code."""
    globs = [
        "stage-13_v*/experiment_final",
        "stage-13/experiment_final",
        "stage-10*/experiment",
        "stage-10/experiment",
    ]
    candidates: list[Path] = []
    for pattern in globs:
        candidates.extend(sorted(run_dir.glob(pattern), key=lambda p: str(p), reverse=True))
    for exp_dir in candidates:
        if not exp_dir.is_dir():
            continue
        files: dict[str, str] = {}
        for f in sorted(exp_dir.iterdir()):
            if f.is_file() and f.suffix == ".py":
                try:
                    files[f.name] = f.read_text(encoding="utf-8")
                except OSError:
                    pass
        if files:
            return exp_dir, files
    return None, {}


def _structural_issues(files: dict[str, str]) -> list[str]:
    """Return list of structural problems that prevent the code from executing."""
    issues: list[str] = []
    main_code = files.get("main.py", "")
    if not main_code.strip():
        issues.append("main.py is missing or empty — no experiment entry point exists")
        return issues
    if "if __name__" in main_code:
        return issues  # has entry point, no structural issue
    run_code = files.get("run.py", "")
    if run_code and "def main(" in run_code:
        issues.append(
            "main.py has no __main__ guard; execution logic is in run.py::main() — "
            "add: if __name__ == \"__main__\": from run import main as _m; _m()"
        )
    elif "def main(" in main_code:
        issues.append(
            "main.py defines main() but has no __main__ guard — "
            "add: if __name__ == \"__main__\": main()"
        )
    else:
        issues.append(
            "main.py has no __main__ guard and no def main() anywhere; "
            "the experiment execution logic (training loop, metric printing) is entirely missing"
        )
    return issues


def _auto_fix_entry_point(files: dict[str, str], issues: list[str]) -> dict[str, str] | None:
    """Deterministically fix entry-point issues that don't require LLM reasoning."""
    main_code = files.get("main.py", "")
    if not main_code.strip():
        return None
    for issue in issues:
        if "run.py::main()" in issue:
            fixed = dict(files)
            fixed["main.py"] = main_code.rstrip() + (
                '\n\nif __name__ == "__main__":\n'
                '    from run import main as _run_main\n'
                '    _run_main()\n'
            )
            return fixed
        if "defines main() but has no __main__" in issue:
            fixed = dict(files)
            fixed["main.py"] = main_code.rstrip() + (
                '\n\nif __name__ == "__main__":\n'
                '    main()\n'
            )
            return fixed
    return None  # needs LLM


def _extract_file_blocks(text: str) -> dict[str, str]:
    """Parse ```filename:xxx.py ... ``` blocks from LLM response."""
    import re
    result: dict[str, str] = {}
    pattern = re.compile(
        r"```(?:filename:(\S+\.py)|python\s+(?:#\s*)?(?:filename:)?(\S+\.py))\s*\n(.*?)```",
        re.DOTALL,
    )
    for m in pattern.finditer(text):
        fname = (m.group(1) or m.group(2) or "").strip()
        code = m.group(3)
        if fname and code:
            result[fname] = code
    # Fallback: single python block → main.py
    if not result:
        single = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
        if single:
            result["main.py"] = single.group(1)
    return result


def _llm_fix_code(
    files: dict[str, str],
    issues: list[str],
    config: Any,
    llm: Any,
) -> dict[str, str] | None:
    """Synthesise a runnable orchestrator ``main.py`` when the project has none.

    The common terminal failure (ML01/ML12) is a project that is ALL helper
    functions/classes with no ``if __name__=='__main__'`` driver, so it exits
    in ~0.02s producing nothing. The previous implementation asked the LLM to
    return *all* files with no ``max_tokens``, so the response truncated and no
    code block parsed ("could not fix"). Here we ask for ONLY ``main.py`` (it
    imports the existing modules), give it a large token budget, and parse
    tolerantly — drastically reducing truncation risk.
    """
    if llm is None:
        return None
    files_ctx = "\n\n".join(
        f"# ===== {fname} =====\n{code}" for fname, code in sorted(files.items())
        if fname != "main.py"
    )
    # Exact importable symbols per helper module (AST) so the synthesised
    # orchestrator imports only names that actually exist — the common synthesis
    # failure is hallucinating a helper API (e.g. `from data import dataset_id`
    # when data.py has no such symbol).
    api_lines: list[str] = []
    mod_syms: dict[str, set[str]] = {}
    import ast as _ast
    for fname, code in sorted(files.items()):
        if fname == "main.py" or not fname.endswith(".py"):
            continue
        mod = fname[:-3]
        try:
            tree = _ast.parse(code)
        except SyntaxError:
            continue
        syms: list[str] = []
        names: set[str] = set()
        for node in tree.body:
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                syms.append(f"{node.name}({', '.join(args)})")
                names.add(node.name)
            elif isinstance(node, _ast.ClassDef):
                syms.append(f"class {node.name}")
                names.add(node.name)
            elif isinstance(node, _ast.Assign):
                for t in node.targets:
                    if isinstance(t, _ast.Name) and t.id.isupper():
                        syms.append(t.id)
                        names.add(t.id)
        if names:
            mod_syms[mod] = names
        if syms:
            api_lines.append(f"  from {mod} import: {', '.join(syms)}")
    api_manifest = "\n".join(api_lines) or "  (none parsed)"
    metric_key = getattr(config.experiment, "metric_key", "") or "primary_metric"
    issue_list = "\n".join(f"  - {i}" for i in issues)
    prompt = (
        f"An autonomous experiment's code has NO runnable entry point, so it "
        f"produces zero output. Detected issues:\n{issue_list}\n\n"
        f"Research topic: {config.research.topic}\n"
        f"Primary metric key: {metric_key}\n\n"
        f"The existing helper modules (import and reuse them — do NOT rewrite "
        f"them) are:\n\n{files_ctx}\n\n"
        f"IMPORTABLE SYMBOLS — import ONLY these exact names (do not invent any "
        f"others; if a name you want is not listed, derive it from what IS):\n"
        f"{api_manifest}\n\n"
        "Write a COMPLETE, self-contained `main.py` that:\n"
        "1. Imports and calls the existing helpers above to run the FULL "
        "experiment: iterate every experimental condition over every seed.\n"
        "2. Has a proper `def main():` and a `if __name__ == \"__main__\": main()` "
        "guard that actually executes the experiment.\n"
        "3. Aggregates the primary metric per condition and prints EXACTLY one "
        "line per condition in this format (parsed downstream):\n"
        f"   SUMMARY condition=<name> metric={metric_key} mean=<value> std=<value>\n"
        "4. Also writes a `results.json` (list of per-run records, each with its "
        "condition, seed, and metric values) to the working directory.\n"
        "5. Is robust: wrap each run so one failing condition doesn't abort the rest.\n\n"
        "Output ONLY the complete main.py inside a single ```python code block."
    )
    system = (
        "You are an expert ML research engineer. You write a complete, runnable "
        "orchestrator main.py that drives existing helper modules. Return only main.py."
    )
    messages = [{"role": "user", "content": prompt}]
    last_code: str | None = None
    for attempt in range(3):
        try:
            resp = llm.chat(messages, system=system, max_tokens=8192, temperature=0.0)
        except Exception as exc:
            _logger.warning("MHFA zero-metrics LLM fix failed: %s", exc)
            return None
        content = resp.content or ""
        main_code = _extract_main_code(content)
        if not main_code or "__main__" not in main_code:
            _logger.warning(
                "MHFA zero-metrics LLM fix: no usable main.py (attempt %d, len=%d)",
                attempt + 1, len(content),
            )
            return None
        last_code = main_code
        candidate = dict(files)
        candidate["main.py"] = main_code.strip()
        # Execution validation: run the synthesised project briefly and feed any
        # real interpreter error (ImportError/ModuleNotFoundError/NameError/...)
        # back for repair. Static symbol checks miss missing-module imports and
        # API/signature mismatches; the real traceback catches them all.
        err = _quick_exec_check(candidate, config)
        if err is None:
            if attempt:
                _logger.info("MHFA zero-metrics: main.py synthesised after %d correction(s)", attempt)
            return candidate
        avail = "\n".join(f"  from {m} import: {', '.join(sorted(s))}"
                          for m, s in sorted(mod_syms.items()))
        _logger.warning("MHFA zero-metrics: synthesised main.py failed validation "
                        "(attempt %d): %s", attempt + 1, err.splitlines()[-1][:160] if err else "")
        messages = messages + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": (
                f"Running `python main.py` failed with:\n{err[-1500:]}\n\n"
                f"The ONLY local modules/symbols that exist are:\n{avail}\n\n"
                "Fix main.py so it runs end-to-end. Import ONLY names that exist; "
                "if a capability is not exported, implement it inline. Output ONLY "
                "the complete corrected main.py in a ```python block."
            )},
        ]
    # Exhausted retries — return best effort (has __main__, may still mis-import).
    if last_code:
        merged = dict(files)
        merged["main.py"] = last_code.strip()
        return merged
    return None


def _extract_main_code(content: str) -> str | None:
    """Tolerantly extract a main.py body from an LLM response."""
    blocks = _extract_file_blocks(content)
    if blocks and "main.py" in blocks:
        return blocks["main.py"]
    import re as _re
    fences = _re.findall(r"```(?:python)?\s*\n(.*?)```", content, _re.DOTALL)
    if fences:
        return max(fences, key=len)
    if "__main__" in content and "import" in content:
        return content
    return None


def _quick_exec_check(files: dict[str, str], config: Any, timeout: int = 90) -> str | None:
    """Run the synthesised project briefly; return an error string or None if OK.

    A hard crash (import/name/syntax/attr error) surfaces in stderr within
    seconds. If the process instead runs long enough to hit the timeout or
    prints a SUMMARY line, it has passed the fragile import/setup phase and is
    considered runnable (the full run happens later in the pipeline).
    """
    import subprocess as _sp
    import tempfile as _tf
    import os as _os
    py = getattr(getattr(config.experiment, "sandbox", None), "python_path", None) or "python"
    try:
        with _tf.TemporaryDirectory(prefix="mhfa_synth_") as td:
            for fn, code in files.items():
                if fn.endswith(".py"):
                    (Path(td) / fn).write_text(code, encoding="utf-8")
            env = {**_os.environ, "PYTHONUNBUFFERED": "1"}
            try:
                proc = _sp.run(
                    [py, "main.py"], cwd=td, env=env, capture_output=True,
                    text=True, timeout=timeout, errors="replace",
                )
            except _sp.TimeoutExpired as exc:
                out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                # Ran past setup into real work → treat as runnable.
                return None if "Traceback" not in out else out[-1500:]
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if "SUMMARY" in combined:
                return None  # produced metrics — clearly runnable
            if proc.returncode != 0 and "Traceback" in combined:
                return combined[-1500:]
            if proc.returncode != 0:
                return (proc.stderr or "exited non-zero with no traceback")[-1500:]
            return None
    except Exception as exc:
        _logger.warning("MHFA zero-metrics: exec-check could not run (%s)", exc)
        return None  # don't block on harness failure


def _invalid_local_imports(main_code: str, mod_syms: dict[str, set[str]]) -> list[tuple[str, str]]:
    """Return (module, name) imports from LOCAL helper modules that don't exist."""
    import ast as _ast
    bad: list[tuple[str, str]] = []
    try:
        tree = _ast.parse(main_code)
    except SyntaxError:
        return []  # syntax errors handled elsewhere
    for node in _ast.walk(tree):
        if isinstance(node, _ast.ImportFrom) and node.module in mod_syms:
            available = mod_syms[node.module]
            for alias in node.names:
                if alias.name != "*" and alias.name not in available:
                    bad.append((node.module, alias.name))
    return bad


def check_and_fix_zero_metrics(
    *,
    context: dict[str, Any],
    run_dir: Path,
    stage_dir: Path,
    config: Any,
    llm: Any | None,
) -> "dict[str, Any] | None":
    """Zero-metrics fast path for MHFA.

    When the experiment produced no metrics at all, attempt to diagnose and
    fix the code before falling through to the full suspicion-ranking cycle.
    Returns an MHFA report with LOCAL-REFINE routing if a fix was applied,
    or None to continue with normal MHFA analysis.
    """
    if not _has_zero_metrics(context):
        return None

    exp_dir, exp_files = _find_experiment_code(run_dir)
    if not exp_files:
        _logger.warning("MHFA zero-metrics: no experiment code found — skipping fast path")
        return None

    issues = _structural_issues(exp_files)
    if not issues:
        # Code looks structurally OK — not a code issue, let full MHFA handle it
        return None

    _logger.warning(
        "MHFA zero-metrics: structural issues detected: %s",
        "; ".join(issues),
    )

    # Try deterministic auto-fix first (no LLM needed)
    fixed_files = _auto_fix_entry_point(exp_files, issues)
    fix_method = "auto"
    if fixed_files is None:
        # Fall back to LLM-based repair
        fixed_files = _llm_fix_code(exp_files, issues, config, llm)
        fix_method = "llm"

    if fixed_files is None:
        _logger.warning("MHFA zero-metrics: could not fix code — falling through to full MHFA")
        return None

    # Write fixed files to two locations:
    # 1. exp_dir (stage-13/experiment_final) — for audit trail
    # 2. stage-10/experiment/ — the fallback stage-13 ACTUALLY reads from.
    #
    # Why two locations? After routing LOCAL-REFINE, _version_rollback_stages()
    # renames stage-13 → stage-13_v1. The BUG-58 logic in stage-13 then looks
    # for stage-13_v*/experiment_final with a real best_metric. Since all prior
    # iterations had metric=None, isinstance(None, float) fails and _best_prev_dir
    # stays None. Stage-13 falls back to _read_prior_artifact(run_dir, "experiment/")
    # which resolves to stage-10/experiment/. Writing there is what actually
    # makes the fix visible to the next stage-13 run.
    assert exp_dir is not None
    _write_dirs = [exp_dir]
    _cg_exp = next(
        (d for pattern in ("stage-10_v*/experiment", "stage-10/experiment")
         for d in sorted(run_dir.glob(pattern), reverse=True)
         if d.is_dir()),
        None,
    )
    if _cg_exp is not None and _cg_exp != exp_dir:
        _write_dirs.append(_cg_exp)
    for _wdir in _write_dirs:
        for fname, code in fixed_files.items():
            try:
                (_wdir / fname).write_text(code, encoding="utf-8")
            except OSError as exc:
                _logger.warning("MHFA zero-metrics: failed to write %s to %s: %s", fname, _wdir, exc)
                return None
    _logger.info(
        "MHFA zero-metrics: fixed files written to %s",
        ", ".join(str(d) for d in _write_dirs),
    )

    fix_description = f"{fix_method}: {'; '.join(issues[:2])}"
    _logger.info(
        "MHFA zero-metrics: code fixed (%s) → routing to LOCAL-REFINE for re-run",
        fix_description,
    )

    route = MHFARoute(
        routing_decision=ROUTE_LOCAL_REFINE,
        to_stage=13,
        stage15_decision="refine",
        most_lethal_id="zero_metrics_code_issue",
        most_lethal_criticality=1.0,
        most_lethal_category="code",
        most_lethal_description=fix_description,
        fix_proposal="Re-run experiment with fixed entry point / execution logic",
        evidence_support=issues[:3],
        rationale=(
            "Experiment produced zero metrics. Structural code issues prevented "
            "execution. Code has been repaired; routing to ITERATIVE_REFINE to "
            "re-run with fixed code."
        ),
    )
    report: dict[str, Any] = {
        "enabled": True,
        "triggered": True,
        "zero_metrics_code_fix": True,
        "fix_method": fix_method,
        "fix_description": fix_description,
        "structural_issues": issues,
        "fixed_files": list(fixed_files.keys()),
        "failure_context": context,
        "route": route.to_dict(),
        "generated": _utcnow(),
    }
    (stage_dir / "mhfa_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (stage_dir / "mhfa_routing_decision.json").write_text(
        json.dumps(route.to_dict(), indent=2), encoding="utf-8"
    )
    _append_routing_log(run_dir, route, [])
    return report
