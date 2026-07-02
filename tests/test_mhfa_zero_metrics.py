"""Tests for MHFA zero-metrics code-repair fast path."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from researchclaw.pipeline.mhfa import (
    _has_zero_metrics,
    _find_experiment_code,
    _structural_issues,
    _auto_fix_entry_point,
    check_and_fix_zero_metrics,
    ROUTE_LOCAL_REFINE,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_refinement_log(stage_dir: Path, best_metric: float | None = None) -> None:
    log = {"best_metric": best_metric, "iterations": []}
    (stage_dir / "refinement_log.json").write_text(json.dumps(log))


def _make_config(topic: str = "dropout comparison on tabular data") -> MagicMock:
    cfg = MagicMock()
    cfg.research.topic = topic
    cfg.mhfa.enabled = True
    return cfg


# ---------------------------------------------------------------------------
# _has_zero_metrics
# ---------------------------------------------------------------------------

class TestHasZeroMetrics:
    def test_all_none(self):
        ctx = {"trajectory_features": {"primary_series": [None, None, None]}}
        assert _has_zero_metrics(ctx) is True

    def test_has_values(self):
        ctx = {"trajectory_features": {"primary_series": [0.81, 0.80, None]}}
        assert _has_zero_metrics(ctx) is False

    def test_empty_series(self):
        ctx = {"trajectory_features": {"primary_series": []}}
        assert _has_zero_metrics(ctx) is True

    def test_missing_features(self):
        assert _has_zero_metrics({}) is True

    def test_recent_run_zero_overrides_historical_values(self, tmp_path: Path):
        """Historical trajectory has non-None values, but most recent stage-13 had zero metrics."""
        s13 = tmp_path / "stage-13"
        s13.mkdir()
        import json
        (s13 / "refinement_log.json").write_text(json.dumps({
            "best_metric": None,
            "stop_reason": "consecutive_no_metrics",
            "iterations": [{"iteration": i, "metric": None} for i in range(1, 4)],
        }))
        ctx = {
            "_run_dir": str(tmp_path),
            "trajectory_features": {"primary_series": [0.93, 0.97]},  # historical
        }
        assert _has_zero_metrics(ctx) is True

    def test_recent_run_with_metric_returns_false(self, tmp_path: Path):
        """Most recent stage-13 produced a real metric — not zero."""
        s13 = tmp_path / "stage-13"
        s13.mkdir()
        import json
        (s13 / "refinement_log.json").write_text(json.dumps({
            "best_metric": 0.95,
            "stop_reason": "no_improvement_for_2_iterations",
        }))
        ctx = {"_run_dir": str(tmp_path), "trajectory_features": {"primary_series": []}}
        assert _has_zero_metrics(ctx) is False


# ---------------------------------------------------------------------------
# _find_experiment_code
# ---------------------------------------------------------------------------

class TestFindExperimentCode:
    def test_finds_stage13_experiment_final(self, tmp_path: Path):
        exp_dir = tmp_path / "stage-13" / "experiment_final"
        exp_dir.mkdir(parents=True)
        (exp_dir / "main.py").write_text("class Config: pass")
        (exp_dir / "run.py").write_text("def main(): pass")

        found_dir, files = _find_experiment_code(tmp_path)
        assert found_dir == exp_dir
        assert "main.py" in files
        assert "run.py" in files

    def test_falls_back_to_stage10(self, tmp_path: Path):
        exp_dir = tmp_path / "stage-10" / "experiment"
        exp_dir.mkdir(parents=True)
        (exp_dir / "main.py").write_text("class Config: pass")

        found_dir, files = _find_experiment_code(tmp_path)
        assert found_dir == exp_dir
        assert "main.py" in files

    def test_prefers_stage13_over_stage10(self, tmp_path: Path):
        s10 = tmp_path / "stage-10" / "experiment"
        s10.mkdir(parents=True)
        (s10 / "main.py").write_text("# stage10")

        s13 = tmp_path / "stage-13" / "experiment_final"
        s13.mkdir(parents=True)
        (s13 / "main.py").write_text("# stage13")

        found_dir, files = _find_experiment_code(tmp_path)
        assert found_dir == s13

    def test_empty_dir_returns_empty(self, tmp_path: Path):
        found_dir, files = _find_experiment_code(tmp_path)
        assert found_dir is None
        assert files == {}


# ---------------------------------------------------------------------------
# _structural_issues
# ---------------------------------------------------------------------------

class TestStructuralIssues:
    def test_no_issue_when_has_main_guard(self):
        files = {"main.py": 'def main():\n    pass\n\nif __name__ == "__main__":\n    main()\n'}
        assert _structural_issues(files) == []

    def test_detects_missing_guard_with_run_py(self):
        files = {
            "main.py": "class Config: pass",
            "run.py": "def main():\n    print('running')\n",
        }
        issues = _structural_issues(files)
        assert len(issues) == 1
        assert "run.py" in issues[0]

    def test_detects_missing_guard_main_fn_in_main(self):
        files = {"main.py": "def main():\n    print('hi')\n"}
        issues = _structural_issues(files)
        assert len(issues) == 1
        assert "defines main()" in issues[0]

    def test_detects_entirely_missing_execution_logic(self):
        # stage-13_v1 real-world case: only config classes, no execution
        files = {
            "main.py": "class Config:\n    seeds = [0, 1, 2]\n\nclass ConditionSpec:\n    pass\n",
            "data.py": "def load(): pass",
            "models.py": "class MLP: pass",
        }
        issues = _structural_issues(files)
        assert len(issues) == 1
        assert "entirely missing" in issues[0]

    def test_empty_main_py(self):
        files = {"main.py": "   "}
        issues = _structural_issues(files)
        assert any("missing or empty" in i for i in issues)


# ---------------------------------------------------------------------------
# _auto_fix_entry_point
# ---------------------------------------------------------------------------

class TestAutoFixEntryPoint:
    def test_fix_run_py_case(self):
        files = {
            "main.py": "class Config: pass",
            "run.py": "def main():\n    print('running')\n",
        }
        issues = _structural_issues(files)
        fixed = _auto_fix_entry_point(files, issues)
        assert fixed is not None
        assert 'if __name__ == "__main__"' in fixed["main.py"]
        assert "from run import main" in fixed["main.py"]

    def test_fix_main_fn_case(self):
        files = {"main.py": "def main():\n    print('hi')\n"}
        issues = _structural_issues(files)
        fixed = _auto_fix_entry_point(files, issues)
        assert fixed is not None
        assert 'if __name__ == "__main__"' in fixed["main.py"]
        assert "main()" in fixed["main.py"]

    def test_returns_none_when_llm_needed(self):
        # No run.py, no def main() → needs LLM
        files = {"main.py": "class Config: seeds = [0,1,2]"}
        issues = _structural_issues(files)
        assert _auto_fix_entry_point(files, issues) is None


# ---------------------------------------------------------------------------
# check_and_fix_zero_metrics  (integration)
# ---------------------------------------------------------------------------

class TestCheckAndFixZeroMetrics:

    def _zero_context(self):
        return {"trajectory_features": {"primary_series": [None, None, None]}}

    def _nonzero_context(self):
        return {"trajectory_features": {"primary_series": [0.81, 0.80]}}

    def test_skips_when_metrics_present(self, tmp_path: Path):
        result = check_and_fix_zero_metrics(
            context=self._nonzero_context(),
            run_dir=tmp_path,
            stage_dir=tmp_path / "stage-14",
            config=_make_config(),
            llm=None,
        )
        assert result is None

    def test_skips_when_no_code_found(self, tmp_path: Path):
        (tmp_path / "stage-14").mkdir()
        result = check_and_fix_zero_metrics(
            context=self._zero_context(),
            run_dir=tmp_path,
            stage_dir=tmp_path / "stage-14",
            config=_make_config(),
            llm=None,
        )
        assert result is None

    def test_skips_when_no_structural_issue(self, tmp_path: Path):
        """Code has entry point → not a structural issue → let full MHFA handle."""
        s13 = tmp_path / "stage-13" / "experiment_final"
        s13.mkdir(parents=True)
        (s13 / "main.py").write_text(
            'def main():\n    pass\nif __name__=="__main__":\n    main()\n'
        )
        (tmp_path / "stage-14").mkdir()
        result = check_and_fix_zero_metrics(
            context=self._zero_context(),
            run_dir=tmp_path,
            stage_dir=tmp_path / "stage-14",
            config=_make_config(),
            llm=None,
        )
        assert result is None

    def test_auto_fix_run_py_case(self, tmp_path: Path):
        """stage-13 code has run.py with main() but no __main__ in main.py → auto-fix."""
        s13 = tmp_path / "stage-13" / "experiment_final"
        s13.mkdir(parents=True)
        (s13 / "main.py").write_text("class Config: pass\n")
        (s13 / "run.py").write_text("def main():\n    print('SUMMARY condition=A metric=acc mean=0.9 std=0.01')\n")

        # stage-10/experiment/ must exist as write-back target
        s10_exp = tmp_path / "stage-10" / "experiment"
        s10_exp.mkdir(parents=True)
        (s10_exp / "main.py").write_text("class Config: pass\n")
        (s10_exp / "run.py").write_text("def main(): pass\n")

        stage14 = tmp_path / "stage-14"
        stage14.mkdir()

        result = check_and_fix_zero_metrics(
            context=self._zero_context(),
            run_dir=tmp_path,
            stage_dir=stage14,
            config=_make_config(),
            llm=None,
        )

        assert result is not None
        assert result["zero_metrics_code_fix"] is True
        assert result["fix_method"] == "auto"
        assert result["route"]["routing_decision"] == ROUTE_LOCAL_REFINE
        assert result["route"]["stage15_decision"] == "refine"

        # Fixed code must be written to stage-10/experiment/ (where stage-13 reads from)
        fixed_main = (s10_exp / "main.py").read_text()
        assert 'if __name__ == "__main__"' in fixed_main
        assert "from run import main" in fixed_main

        # Also written to original exp_dir for audit trail
        fixed_main_s13 = (s13 / "main.py").read_text()
        assert 'if __name__ == "__main__"' in fixed_main_s13

        # mhfa_routing_decision.json must be written
        routing = json.loads((stage14 / "mhfa_routing_decision.json").read_text())
        assert routing["routing_decision"] == ROUTE_LOCAL_REFINE

    def test_llm_fix_when_no_main_fn(self, tmp_path: Path):
        """No def main() anywhere → calls LLM, writes result."""
        s13 = tmp_path / "stage-13" / "experiment_final"
        s13.mkdir(parents=True)
        (s13 / "main.py").write_text("class Config:\n    seeds = [0, 1, 2]\n")
        (s13 / "models.py").write_text("class MLP: pass\n")

        s10_exp = tmp_path / "stage-10" / "experiment"
        s10_exp.mkdir(parents=True)
        (s10_exp / "main.py").write_text("class Config:\n    seeds = [0, 1, 2]\n")

        stage14 = tmp_path / "stage-14"
        stage14.mkdir()

        # Mock LLM that returns a fixed main.py
        mock_llm = MagicMock()
        mock_llm.chat.return_value = MagicMock(content=(
            "Here is the fixed code:\n\n"
            "```filename:main.py\n"
            "class Config:\n    seeds = [0, 1, 2]\n\n"
            "def main():\n"
            "    print('SUMMARY condition=A metric=acc mean=0.9 std=0.01')\n\n"
            'if __name__ == "__main__":\n    main()\n'
            "```\n"
        ))

        result = check_and_fix_zero_metrics(
            context=self._zero_context(),
            run_dir=tmp_path,
            stage_dir=stage14,
            config=_make_config(),
            llm=mock_llm,
        )

        assert result is not None
        assert result["fix_method"] == "llm"
        assert result["route"]["routing_decision"] == ROUTE_LOCAL_REFINE

        # LLM was called
        mock_llm.chat.assert_called_once()

        # Fixed code written to stage-10
        fixed = (s10_exp / "main.py").read_text()
        assert 'if __name__ == "__main__"' in fixed

    def test_no_stage10_still_writes_exp_dir(self, tmp_path: Path):
        """When stage-10/experiment/ doesn't exist, still writes to exp_dir only."""
        s13 = tmp_path / "stage-13" / "experiment_final"
        s13.mkdir(parents=True)
        (s13 / "main.py").write_text("class Config: pass\n")
        (s13 / "run.py").write_text("def main():\n    print('done')\n")

        stage14 = tmp_path / "stage-14"
        stage14.mkdir()

        result = check_and_fix_zero_metrics(
            context=self._zero_context(),
            run_dir=tmp_path,
            stage_dir=stage14,
            config=_make_config(),
            llm=None,
        )

        assert result is not None
        assert result["fix_method"] == "auto"
        fixed_main = (s13 / "main.py").read_text()
        assert 'if __name__ == "__main__"' in fixed_main
