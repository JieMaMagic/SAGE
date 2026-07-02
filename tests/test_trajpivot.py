import json
from pathlib import Path

import pytest

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.llm.client import LLMResponse
from researchclaw.pipeline.runner import _record_decision_history
from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision
from researchclaw.pipeline.stage_impls._synthesis import _execute_hypothesis_gen
from researchclaw.pipeline.stages import Stage
from researchclaw.pipeline.trajpivot import (
    RECOMMEND_AMBIGUOUS_FLAT,
    RECOMMEND_CONTINUE_REFINE,
    RECOMMEND_INSUFFICIENT_DATA,
    RECOMMEND_LOW_SIGNAL_NOISY,
    RECOMMEND_PIVOT,
    analyze_run,
    apply_distinctness_gate,
    format_trajpivot_hint,
)


class FakeLLM:
    def __init__(self, response: str):
        self.response = response
        self.calls: list[tuple[list[dict[str, str]], dict[str, object]]] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: object) -> LLMResponse:
        self.calls.append((messages, kwargs))
        return LLMResponse(content=self.response, model="fake-model")


class SequenceLLM:
    def __init__(self, responses: list[str]):
        self.responses = responses
        self.calls: list[tuple[list[dict[str, str]], dict[str, object]]] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: object) -> LLMResponse:
        self.calls.append((messages, kwargs))
        response = self.responses.pop(0)
        return LLMResponse(content=response, model=str(kwargs.get("model") or "fake-model"))


def _config(
    *,
    metric_direction: str = "maximize",
    keep_threshold: float = 0.9,
    epsilon: float = 0.02,
    tau_improve: float = 0.05,
    volatility: float = 0.3,
) -> RCConfig:
    return RCConfig.from_dict(
        {
            "project": {"name": "demo", "mode": "docs-first"},
            "research": {"topic": "Test topic", "domains": ["ML"]},
            "runtime": {"timezone": "UTC"},
            "notifications": {"channel": "local"},
            "knowledge_base": {"backend": "markdown", "root": "docs/kb"},
            "openclaw_bridge": {},
            "llm": {
                "provider": "openai-compatible",
                "base_url": "https://example.invalid/v1",
                "api_key_env": "OPENAI_API_KEY",
                "primary_model": "fake-model",
            },
            "experiment": {
                "mode": "sandbox",
                "metric_key": "score",
                "metric_direction": metric_direction,
                "keep_threshold": keep_threshold,
            },
            "decision": {
                "trajpivot": {
                    "enabled": True,
                    "thresholds": {
                        "epsilon": epsilon,
                        "window": 3,
                        "tau_improve": tau_improve,
                        "volatility": volatility,
                    },
                }
            },
        },
        project_root=Path("/tmp"),
        check_paths=False,
    )


def _write_refinement_log(run_dir: Path, stage_name: str, metrics: list[float]) -> None:
    stage_dir = run_dir / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    iterations = [
        {
            "version": f"v{i}",
            "metric": metric,
            "metrics": {"score": metric},
            "experiment_summary": {
                "metric_key": "score",
                "dataset": "synthetic",
                "baseline": "baseline",
                "_summary_quality_score": 0.8,
            },
        }
        for i, metric in enumerate(metrics, start=1)
    ]
    (stage_dir / "refinement_log.json").write_text(
        json.dumps({"best_metric": metrics[-1], "iterations": iterations}),
        encoding="utf-8",
    )


def test_analyze_run_returns_insufficient_data_for_single_iteration(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.5])

    signal = analyze_run(tmp_path, _config())

    assert signal.recommendation == RECOMMEND_INSUFFICIENT_DATA
    assert signal.evidence["K"] == 1


def test_analyze_run_recommends_continue_when_slope_is_productive(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.4])
    _write_refinement_log(tmp_path, "stage-13_v1", [0.52])
    _write_refinement_log(tmp_path, "stage-13_v2", [0.67])
    _write_refinement_log(tmp_path, "stage-13_v3", [0.83])

    signal = analyze_run(tmp_path, _config())

    assert signal.recommendation == RECOMMEND_CONTINUE_REFINE
    assert signal.evidence["slope"] > 0
    assert signal.confidence > 0


def test_analyze_run_recommends_pivot_after_improvement_then_plateau(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.5])
    _write_refinement_log(tmp_path, "stage-13_v1", [0.72])
    _write_refinement_log(tmp_path, "stage-13_v2", [0.73])
    _write_refinement_log(tmp_path, "stage-13_v3", [0.731])

    signal = analyze_run(tmp_path, _config(keep_threshold=0.9))

    assert signal.recommendation == RECOMMEND_PIVOT
    assert signal.evidence["plateau"] is True
    assert signal.evidence["ever_improved"] is True
    assert signal.evidence["gap"] < 0


def test_analyze_run_returns_ambiguous_flat_when_never_improved(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.5])
    _write_refinement_log(tmp_path, "stage-13_v1", [0.505])
    _write_refinement_log(tmp_path, "stage-13_v2", [0.506])

    signal = analyze_run(tmp_path, _config(tau_improve=0.05))

    assert signal.recommendation == RECOMMEND_AMBIGUOUS_FLAT
    assert signal.evidence["ever_improved"] is False


def test_analyze_run_returns_low_signal_noisy_for_high_volatility(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.2])
    _write_refinement_log(tmp_path, "stage-13_v1", [0.9])
    _write_refinement_log(tmp_path, "stage-13_v2", [0.25])

    signal = analyze_run(tmp_path, _config(volatility=0.1))

    assert signal.recommendation == RECOMMEND_LOW_SIGNAL_NOISY
    assert signal.evidence["volatility"] > 0.1


def test_analyze_run_normalizes_minimize_metric_improvement(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.9])
    _write_refinement_log(tmp_path, "stage-13_v1", [0.7])
    _write_refinement_log(tmp_path, "stage-13_v2", [0.55])
    _write_refinement_log(tmp_path, "stage-13_v3", [0.42])

    signal = analyze_run(
        tmp_path,
        _config(metric_direction="minimize", keep_threshold=0.3),
    )

    assert signal.recommendation == RECOMMEND_CONTINUE_REFINE
    assert signal.evidence["slope"] > 0


def test_format_trajpivot_hint_includes_evidence():
    hint = format_trajpivot_hint(
        analyze_run(Path("/missing"), _config())
    )

    assert "## TRAJPIVOT TRAJECTORY SIGNAL" in hint
    assert RECOMMEND_INSUFFICIENT_DATA in hint


def test_stage15_injects_trajpivot_hint_and_writes_signal(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.5])
    _write_refinement_log(tmp_path, "stage-13_v1", [0.72])
    _write_refinement_log(tmp_path, "stage-13_v2", [0.73])
    _write_refinement_log(tmp_path, "stage-13_v3", [0.731])
    stage_dir = tmp_path / "stage-15"
    stage_dir.mkdir()
    llm = FakeLLM("## Decision\nPIVOT\n\n## Justification\nTrajectory is exhausted.")

    result = _execute_research_decision(
        stage_dir,
        tmp_path,
        _config(keep_threshold=0.9),
        AdapterBundle(),
        llm=llm,
    )

    assert result.decision == "pivot"
    prompt = llm.calls[0][0][0]["content"]
    assert "## TRAJPIVOT TRAJECTORY SIGNAL" in prompt
    signal = json.loads((stage_dir / "trajpivot_signal.json").read_text(encoding="utf-8"))
    assert signal["recommendation"] == RECOMMEND_PIVOT


def test_record_decision_history_includes_trajpivot_divergence(tmp_path: Path):
    signal = analyze_run(tmp_path, _config())

    _record_decision_history(
        tmp_path,
        "pivot",
        Stage.HYPOTHESIS_GEN,
        1,
        traj_signal=signal,
    )

    history = json.loads((tmp_path / "decision_history.json").read_text(encoding="utf-8"))
    assert history[0]["trajpivot"]["recommendation"] == RECOMMEND_INSUFFICIENT_DATA
    assert history[0]["trajpivot"]["divergence"] is True


def test_stage15_writes_failure_archive_for_accepted_trajpivot_pivot(tmp_path: Path):
    _write_refinement_log(tmp_path, "stage-13", [0.5])
    _write_refinement_log(tmp_path, "stage-13_v1", [0.72])
    _write_refinement_log(tmp_path, "stage-13_v2", [0.73])
    _write_refinement_log(tmp_path, "stage-13_v3", [0.731])
    stage8 = tmp_path / "stage-08"
    stage8.mkdir()
    (stage8 / "hypotheses.md").write_text("# Hypothesis\nTry capacity scaling.", encoding="utf-8")
    stage_dir = tmp_path / "stage-15"
    stage_dir.mkdir()
    llm = FakeLLM("## Decision\nPIVOT\n\n## Justification\nTrajectory is exhausted.")

    _execute_research_decision(
        stage_dir,
        tmp_path,
        _config(keep_threshold=0.9),
        AdapterBundle(),
        llm=llm,
    )

    archives = list((tmp_path / "failure_archive").glob("pivot_*.json"))
    assert len(archives) == 1
    profile = json.loads(archives[0].read_text(encoding="utf-8"))
    assert profile["failed_hypothesis"].startswith("# Hypothesis")
    assert profile["trajectory"]["primary_series"] == [0.5, 0.72, 0.73, 0.731]
    assert profile["trajpivot_evidence"]["ever_improved"] is True
    assert profile["exhausted_directions"] == []


def test_stage8_without_failure_archive_does_not_inject_prior_failure(tmp_path: Path):
    stage7 = tmp_path / "stage-07"
    stage7.mkdir()
    (stage7 / "synthesis.md").write_text("Synthesis body", encoding="utf-8")
    stage8 = tmp_path / "stage-08"
    stage8.mkdir()
    llm = FakeLLM("# Hypothesis\nA fresh idea")

    _execute_hypothesis_gen(stage8, tmp_path, _config(), AdapterBundle(), llm=llm)

    all_user_text = "\n".join(call[0][0]["content"] for call in llm.calls)
    assert "PRIOR FAILURE CONTEXT (from TrajPivot)" not in all_user_text


def test_stage8_injects_failure_archive_into_some_perspectives(tmp_path: Path):
    stage7 = tmp_path / "stage-07"
    stage7.mkdir()
    (stage7 / "synthesis.md").write_text("Synthesis body", encoding="utf-8")
    archive = tmp_path / "failure_archive"
    archive.mkdir()
    (archive / "pivot_20260101T000000Z.json").write_text(
        json.dumps({
            "failed_hypothesis": "Use larger models",
            "trajectory": {"primary_series": [0.5, 0.7, 0.71], "peak_value": 0.71},
            "trajpivot_evidence": {"matched_failure_mode": "saturation"},
            "exhausted_directions": ["Increase model capacity (tried 3x, plateaued at 0.71)"],
        }),
        encoding="utf-8",
    )
    stage8 = tmp_path / "stage-08"
    stage8.mkdir()
    llm = FakeLLM("# Hypothesis\nA fresh idea")

    _execute_hypothesis_gen(stage8, tmp_path, _config(), AdapterBundle(), llm=llm)

    perspective_user_texts = [call[0][0]["content"] for call in llm.calls[:3]]
    assert any("PRIOR FAILURE CONTEXT (from TrajPivot)" in text for text in perspective_user_texts)
    assert any("PRIOR FAILURE CONTEXT (from TrajPivot)" not in text for text in perspective_user_texts)


def test_distinctness_gate_accepts_confident_distinct(tmp_path: Path):
    llm = SequenceLLM([
        json.dumps({"verdict": "distinct", "key_difference": "new mechanism", "shared_with": None, "confidence": 0.8})
    ])

    accepted = apply_distinctness_gate(
        "# Hypothesis\nUse causal constraints",
        [{"failed_hypothesis": "Use larger models", "exhausted_directions": []}],
        llm,
        _config(),
        tmp_path,
        unbiased_hypotheses="# Hypothesis\nUnbiased",
    )

    assert accepted == "# Hypothesis\nUse causal constraints"
    log = json.loads((tmp_path / "trajpivot_judge.json").read_text(encoding="utf-8"))
    assert log["verdicts"][0]["verdict"] == "distinct"


def test_distinctness_gate_treats_low_confidence_distinct_as_ambiguous(tmp_path: Path):
    llm = SequenceLLM([
        json.dumps({"verdict": "distinct", "key_difference": "unclear", "shared_with": None, "confidence": 0.4})
    ])

    accepted = apply_distinctness_gate(
        "# Hypothesis\nMaybe different",
        [{"failed_hypothesis": "Use larger models", "exhausted_directions": []}],
        llm,
        _config(),
        tmp_path,
        unbiased_hypotheses="# Hypothesis\nUnbiased",
    )

    assert accepted == "# Hypothesis\nUnbiased"
    log = json.loads((tmp_path / "trajpivot_judge.json").read_text(encoding="utf-8"))
    assert log["fallback_reason"] == "ambiguous"


def test_distinctness_gate_marks_forced_low_novelty_after_repeated_variants(tmp_path: Path):
    llm = SequenceLLM([
        json.dumps({"verdict": "variant", "key_difference": "none", "shared_with": "larger models", "confidence": 0.9}),
        "# Hypothesis\nReword larger models",
        json.dumps({"verdict": "variant", "key_difference": "none", "shared_with": "larger models", "confidence": 0.9}),
        "# Hypothesis\nReword again",
        json.dumps({"verdict": "variant", "key_difference": "none", "shared_with": "larger models", "confidence": 0.9}),
    ])

    accepted = apply_distinctness_gate(
        "# Hypothesis\nUse bigger networks",
        [{"failed_hypothesis": "Use larger models", "exhausted_directions": []}],
        llm,
        _config(),
        tmp_path,
        unbiased_hypotheses="",
    )

    assert "failure_archive_forced_low_novelty: true" in accepted
    log = json.loads((tmp_path / "trajpivot_judge.json").read_text(encoding="utf-8"))
    assert log["fallback_reason"] == "forced_low_novelty"
