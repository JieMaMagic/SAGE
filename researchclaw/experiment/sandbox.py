"""Sandbox environment for safe experiment code execution."""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Protocol

from researchclaw.config import SandboxConfig
from researchclaw.hardware import is_metric_name

logger = logging.getLogger(__name__)


def validate_entry_point(entry_point: str) -> str | None:
    """Validate *entry_point* syntax (no filesystem access needed).

    Returns an error message if invalid, ``None`` if valid.
    Call this **before** copying files to fail fast on obviously bad input.
    """
    if not entry_point or not entry_point.strip():
        return "Entry point is empty"
    ep = Path(entry_point)
    posix_ep = PurePosixPath(entry_point)
    windows_ep = PureWindowsPath(entry_point)
    if ep.is_absolute() or posix_ep.is_absolute() or windows_ep.is_absolute():
        return f"Entry point must be a relative path, got: {entry_point}"
    if ".." in ep.parts:
        return f"Entry point must not contain '..': {entry_point}"
    return None


def validate_entry_point_resolved(staging: Path, entry_point: str) -> str | None:
    """Validate that *entry_point* resolves inside *staging*.

    Returns an error message if invalid, ``None`` if valid.
    Call this **after** copying files so that symlinks are resolved against
    the real staging contents.
    """
    resolved = (staging / entry_point).resolve()
    staging_resolved = staging.resolve()
    if not resolved.is_relative_to(staging_resolved):
        return f"Entry point escapes staging directory: {entry_point}"
    return None

# Matches both plain "metric: value" and "condition=xxx metric: value" formats
_FLOAT_RE = r"[+-]?\d+\.?\d*(?:[eE][+-]?\d+)?"
_METRIC_PATTERN = re.compile(
    rf"^(?:\S+=\S+\s+)?(\w[\w.]*)\s*:\s*({_FLOAT_RE})\s*$"
)
# R17: Extract per-condition metrics with optional extra tags:
#   "condition=<name> [regime=<r>] [H=<h>] [seed=<s>] metric: value"
# Captures: (condition_name, extra_tags_string, metric_name, value)
_CONDITION_METRIC_PATTERN = re.compile(
    rf"^condition=(\S+)\s+((?:\S+=\S+\s+)*)(\w[\w.]*)\s*:\s*({_FLOAT_RE})\s*$"
)
# R16-1: Ratio format with optional extra tags
_CONDITION_RATIO_PATTERN = re.compile(
    r"^condition=(\S+)\s+((?:\S+=\S+\s+)*)(\w[\w.]*)\s*:\s*(\d+)/(\d+)\s*$"
)
# BUG-181: Parse SUMMARY lines: "SUMMARY condition=X metric=Y mean=M std=S [success_rate=R]"
_SUMMARY_PATTERN = re.compile(
    r"^SUMMARY\s+condition=(\S+)\s+metric=(\S+)\s+mean=("
    + _FLOAT_RE
    + r")\s+std=("
    + _FLOAT_RE
    + r")"
)
# BUG-181: Multi-metric condition line: extract all "metric: value" pairs
_CONDITION_MULTI_METRIC_RE = re.compile(
    r"(\w[\w.]*)\s*:\s*(" + _FLOAT_RE + r")"
)


def _to_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _summary_lines_from_results_data(data: object) -> list[str]:
    """Synthesise SUMMARY lines from one parsed results.json payload.

    Handles three on-disk shapes seen from generated experiments:
      A) a list of per-run records ``[{"condition":..., "test_accuracy":...}]``
      B) ``{"aggregated": {"<cond>": {"mean":..., "std":...}}}``  (name-less)
      C) a flat ``{"<cond>": {<metric>: <value>}}`` dict
    """
    import math as _math

    summary_lines: list[str] = []
    if isinstance(data, list):
        rows: list = data
    elif isinstance(data, dict):
        rows = data.get("results", data.get("aggregated", []))
        if isinstance(rows, dict):
            # aggregated/results given as {condition: {metrics...}} → rows.
            # When the inner dict is a name-less aggregate ({"mean":..}), label
            # the value "primary_metric" so downstream fuzzy matching still
            # resolves the configured metric_key.
            rebuilt = []
            for k, v in rows.items():
                if not isinstance(v, dict):
                    continue
                if "mean" in v and not any(
                    isinstance(iv, dict) for iv in v.values()
                ):
                    rebuilt.append({"condition": k, "primary_metric": v.get("mean"),
                                    "primary_metric_std": v.get("std", 0.0)})
                else:
                    rebuilt.append({"condition": k, **v})
            rows = rebuilt
        elif not isinstance(rows, list):
            # Try flat dict of condition → metrics
            rows = [{"condition": k, **v} for k, v in data.items()
                    if isinstance(v, dict)]
    else:
        return summary_lines

    for entry in rows:
        if not isinstance(entry, dict):
            continue
        cond = str(
            entry.get("condition", entry.get("name", entry.get("method", "cond")))
        ).replace(" ", "_")
        ds = str(entry.get("dataset", "")).replace(" ", "_")
        key = f"{cond}__{ds}" if ds else cond
        # Metrics may be nested under "metrics" (per-run records) or flat on the
        # entry. Extract EVERY numeric metric generically — don't hard-code a
        # classification-only name list (that silently dropped regression
        # results like rmse/mae/r2 nested under entry["metrics"]).
        mdict = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else entry
        if not isinstance(mdict, dict):
            continue
        for mk, mv in mdict.items():
            if not isinstance(mv, (int, float)) or isinstance(mv, bool):
                continue
            if mk.endswith("_std"):
                continue
            try:
                v = float(mv)
            except Exception:
                continue
            if _math.isnan(v) or _math.isinf(v):
                continue
            base = mk[:-5] if mk.endswith("_mean") else mk
            try:
                s = float(mdict.get(f"{base}_std", 0.0) or 0.0)
            except Exception:
                s = 0.0
            summary_lines.append(
                f"SUMMARY condition={key} metric={base} mean={v:.6f} std={s:.6f}"
            )
    return summary_lines


def _locate_results_json(sandbox_project: "Path") -> list["Path"]:
    """Find candidate results.json files, project root first then subdirs.

    Generated experiments frequently write to ``results/results.json`` or
    ``output/.../results.json`` rather than the project root; the metric
    augmentation must look there too or the refine loop sees zero metrics
    while Stage 14 (which searches subdirs) reports real ones.
    """
    candidates: list = []
    seen = set()
    preferred = [
        sandbox_project / "results.json",
        sandbox_project / "results" / "results.json",
        sandbox_project / "output" / "results.json",
        sandbox_project / "output" / "data" / "results.json",
    ]
    for p in preferred:
        try:
            if p.is_file():
                rp = p.resolve()
                if rp not in seen:
                    candidates.append(p)
                    seen.add(rp)
        except OSError:
            continue
    try:
        for p in sorted(sandbox_project.rglob("results.json")):
            try:
                rp = p.resolve()
            except OSError:
                continue
            if rp not in seen:
                candidates.append(p)
                seen.add(rp)
    except OSError:
        pass
    return candidates


def _augment_from_results_json(result: "SandboxResult", sandbox_project: "Path") -> "SandboxResult":
    """If metrics are empty but a results.json exists, synthesise SUMMARY lines.

    Searches the project root *and* common subdirectories (results/, output/),
    then picks the payload yielding the most metrics — a list of per-run records
    (named metrics) beats a name-less aggregate dict or a stub.
    """
    import json as _json

    candidates = _locate_results_json(sandbox_project)
    if not candidates:
        return result

    summary_lines: list[str] = []
    for path in candidates:
        try:
            data = _json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        lines = _summary_lines_from_results_data(data)
        if len(lines) > len(summary_lines):
            summary_lines = lines

    if not summary_lines:
        return result

    augmented_stdout = result.stdout + "\n" + "\n".join(summary_lines) + "\n"
    new_metrics = parse_metrics(augmented_stdout)
    return SandboxResult(
        returncode=result.returncode,
        stdout=augmented_stdout,
        stderr=result.stderr,
        elapsed_sec=result.elapsed_sec,
        metrics=new_metrics,
        timed_out=result.timed_out,
    )


_RESULT_FILE_EXTS = (".json", ".jsonl", ".csv", ".tsv", ".txt", ".yaml", ".yml", ".log", ".out")
_RESULT_NAME_PRIORITY = ("result", "metric", "summary", "score", "eval", "output", "final")
_RESULT_SKIP_DIRS = {
    "__pycache__", ".git", "data", "data_cache", "datasets", "hf",
    ".cache", "checkpoints", "wandb", "node_modules", ".ipynb_checkpoints",
}


def gather_result_files(
    project_dir: "Path", *, max_files: int = 12, max_bytes: int = 2_000_000
) -> list["Path"]:
    """Collect candidate result/output files anywhere under ``project_dir``.

    Searches ALL files (not just ``results.json``) so that runs writing metrics
    to ``metrics.json`` / ``scores.csv`` / ``summary.txt`` / ``*.jsonl`` are not
    missed. Skips code, caches and dataset dirs. Ranked by name relevance, then
    JSON-first, then size (smaller summaries before huge dumps).
    """
    files: list = []
    try:
        for p in project_dir.rglob("*"):
            try:
                if not p.is_file():
                    continue
                if any(part in _RESULT_SKIP_DIRS for part in p.parts):
                    continue
                if p.suffix.lower() not in _RESULT_FILE_EXTS:
                    continue
                size = p.stat().st_size
            except OSError:
                continue
            if size == 0 or size > max_bytes:
                continue
            files.append(p)
    except OSError:
        return []

    def _rank(p) -> tuple:
        name = p.name.lower()
        prio = next((i for i, k in enumerate(_RESULT_NAME_PRIORITY) if k in name),
                    len(_RESULT_NAME_PRIORITY))
        ext_rank = 0 if p.suffix.lower() == ".json" else 1
        try:
            sz = p.stat().st_size
        except OSError:
            sz = 1 << 30
        return (prio, ext_rank, sz)

    files.sort(key=_rank)
    return files[:max_files]


def llm_extract_metrics_from_dir(
    project_dir: "Path",
    metric_key: str,
    llm: "Any",
    *,
    per_file_cap: int = 8000,
    total_cap: int = 60000,
) -> dict[str, float]:
    """LLM-based metric extraction from a run directory's output files.

    Robust fallback for when deterministic parsing finds nothing: the generated
    code may write metrics under arbitrary keys/structures/filenames (e.g. ``ari``
    while the pipeline expects ``adjusted_rand_score``). Feeds the result files to
    the LLM and asks it to extract per-condition numeric metrics, aligning the
    primary metric to ``metric_key`` (and its common synonyms). Returns a metrics
    dict in the same ``{cond}/{metric}`` shape as :func:`parse_metrics`.
    """
    import json as _json

    if llm is None:
        return {}
    files = gather_result_files(project_dir)
    if not files:
        return {}

    parts: list[str] = []
    budget = total_cap
    for p in files:
        if budget <= 0:
            break
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        snippet = text[: min(per_file_cap, budget)]
        budget -= len(snippet)
        try:
            rel = p.relative_to(project_dir)
        except ValueError:
            rel = p.name
        parts.append(f"=== FILE: {rel} ===\n{snippet}")

    if not parts:
        return {}

    prompt = (
        "You are extracting numeric experiment metrics from an autonomous run's "
        "output files. Different runs use different key names, structures and "
        "filenames.\n\n"
        f"The PRIMARY metric of interest is `{metric_key}`. Recognise common "
        "synonyms/abbreviations and map them to this canonical name (e.g. "
        "ari↔adjusted_rand_score, nmi↔normalized_mutual_info, acc↔accuracy, "
        "rmse/mse/mae, f1, auc/roc_auc, silhouette). Also extract any other clearly "
        "numeric evaluation metrics you find, grouped by experimental condition.\n\n"
        "Rules:\n"
        "- Only real measured metric values (floats/ints). Ignore config params "
        "(seeds, batch_size, n_bins, dim, sample_size), timings (fit_time), and "
        "counts unless they ARE the metric.\n"
        "- If records have a 'condition' field, use it as the condition name; else "
        "synthesise a short stable name from distinguishing fields.\n"
        "- Aggregate across seeds by reporting the mean per (condition, metric).\n"
        "- If you find NO genuine metrics, return an empty conditions object.\n\n"
        "Output ONLY JSON: "
        '{"conditions": {"<condition>": {"<canonical_metric>": <mean_value>, ...}, ...}}\n\n'
        "Files:\n\n" + "\n\n".join(parts)
    )
    try:
        resp = llm.chat(
            messages=[{"role": "user", "content": prompt}],
            json_mode=True, temperature=0.0, max_tokens=2000,
        )
        text = getattr(resp, "content", None) or getattr(resp, "text", "") or str(resp)
        data = _json.loads(text)
    except Exception:
        return {}

    conditions = data.get("conditions") if isinstance(data, dict) else None
    if not isinstance(conditions, dict):
        return {}

    metrics: dict[str, float] = {}
    for cond, mp in conditions.items():
        if not isinstance(mp, dict):
            continue
        cname = str(cond).strip().replace(" ", "_") or "default"
        for mname, mval in mp.items():
            try:
                fv = float(mval)
            except (TypeError, ValueError):
                continue
            if math.isnan(fv) or math.isinf(fv):
                continue
            mn = str(mname).strip()
            if not is_metric_name(mn):
                continue
            metrics[f"{cname}/{mn}"] = fv
            metrics[f"{cname}/{mn}_mean"] = fv
            metrics[mn] = fv
    return metrics


def llm_augment_result_metrics(
    result: "SandboxResult", sandbox_project: "Path", config: "Any", llm: "Any" = None
) -> "SandboxResult":
    """OURS-ONLY metric recovery: when the configured ``metric_key`` is absent
    from ``result.metrics``, recover it via LLM extraction over the run's output
    files (handles arbitrary key names/structures and aliases the metric, e.g.
    ``ari`` → ``adjusted_rand_score``, which deterministic parsing cannot).

    Gated on ``config.mhfa.enabled`` so it only affects the *ours* arm — the
    baseline keeps the deterministic behaviour, keeping the ablation clean.
    Returns ``result`` unchanged when disabled, already-present, or on failure.
    """
    if not getattr(getattr(config, "mhfa", None), "enabled", False):
        return result
    metric_key = getattr(config.experiment, "metric_key", "") or "primary_metric"
    existing = result.metrics or {}
    if any(metric_key in str(k) for k in existing):
        return result
    if llm is None:
        try:
            from researchclaw.llm.client import LLMClient
            llm = LLMClient.from_rc_config(config)
        except Exception:
            return result
    try:
        extra = llm_extract_metrics_from_dir(sandbox_project, metric_key, llm)
    except Exception:
        return result
    if not extra:
        return result
    merged = dict(existing)
    merged.update(extra)
    logger.info(
        "ours: LLM recovered %d metrics (metric_key=%s) from output files "
        "that deterministic parsing missed", len(extra), metric_key,
    )
    return SandboxResult(
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
        elapsed_sec=result.elapsed_sec,
        metrics=merged,
        timed_out=result.timed_out,
    )


def parse_metrics(stdout: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for line in stdout.splitlines():
        stripped = line.strip()

        # BUG-181: Parse SUMMARY lines first (most reliable, one metric per line)
        # Format: "SUMMARY condition=X metric=Y mean=M std=S [success_rate=R]"
        summary_match = _SUMMARY_PATTERN.match(stripped)
        if summary_match:
            cond_name, metric_name, mean_str, std_str = summary_match.groups()
            if is_metric_name(metric_name):
                try:
                    mean_val = float(mean_str)
                    std_val = float(std_str)
                except ValueError:
                    continue
                if not (math.isnan(mean_val) or math.isinf(mean_val)):
                    metrics[f"{cond_name}/{metric_name}"] = mean_val
                    metrics[f"{cond_name}/{metric_name}_mean"] = mean_val
                    metrics[f"{cond_name}/{metric_name}_std"] = std_val
                    metrics[metric_name] = mean_val
            continue

        # R16-1: Try ratio format first: "condition=X [tags] metric: N/M"
        ratio_match = _CONDITION_RATIO_PATTERN.match(stripped)
        if ratio_match:
            cond_name, extra_tags, name, num, den = ratio_match.groups()
            if is_metric_name(name):
                try:
                    val = float(num) / float(den) if float(den) != 0 else 0.0
                except (ValueError, ZeroDivisionError):
                    continue
                # Build composite key from condition + extra tags
                tag_parts = [cond_name]
                for tag in extra_tags.strip().split():
                    if "=" in tag:
                        tag_parts.append(tag.split("=", 1)[1])
                composite_key = "/".join(tag_parts)
                metrics[f"{composite_key}/{name}"] = val
                metrics[f"{cond_name}/{name}"] = val
                metrics[name] = val
            continue

        # Try condition-prefixed format: "condition=X [tags] metric: value"
        cond_match = _CONDITION_METRIC_PATTERN.match(stripped)
        if cond_match:
            cond_name, extra_tags, name, value = cond_match.groups()
            if is_metric_name(name):
                try:
                    val = float(value)
                except ValueError:
                    continue
                if math.isnan(val) or math.isinf(val):
                    logger.warning("Skipping non-finite metric %s=%s", name, value)
                    continue
                # Build composite key from condition + extra tags
                tag_parts = [cond_name]
                for tag in extra_tags.strip().split():
                    if "=" in tag:
                        tag_parts.append(tag.split("=", 1)[1])
                composite_key = "/".join(tag_parts)
                metrics[f"{composite_key}/{name}"] = val
                metrics[f"{cond_name}/{name}"] = val
                metrics[name] = val
            continue

        # BUG-181: Multi-metric condition line fallback
        # Handles: "condition=X seed=S metric1: v1 metric2: v2 ..."
        # (lines not matched by _CONDITION_METRIC_PATTERN due to multiple metrics)
        if stripped.startswith("condition="):
            _parts = stripped.split()
            _cond = _parts[0].split("=", 1)[1] if "=" in _parts[0] else None
            _seed = None
            for _p in _parts[1:]:
                if _p.startswith("seed="):
                    _seed = _p.split("=", 1)[1]
                    break
            if _cond:
                for _mm in _CONDITION_MULTI_METRIC_RE.finditer(stripped):
                    _mname, _mval_str = _mm.groups()
                    if is_metric_name(_mname):
                        try:
                            _mval = float(_mval_str)
                        except ValueError:
                            continue
                        if math.isnan(_mval) or math.isinf(_mval):
                            continue
                        if _seed is not None:
                            metrics[f"{_cond}/{_seed}/{_mname}"] = _mval
                        metrics[f"{_cond}/{_mname}"] = _mval
                        metrics[_mname] = _mval
                continue

        # Plain format: "metric: value"
        match = _METRIC_PATTERN.match(stripped)
        if match is None:
            continue
        name, value = match.groups()
        if not is_metric_name(name):
            continue
        try:
            val = float(value)
        except ValueError:
            continue
        # R5-3: Skip NaN/Inf values — they indicate divergence
        if math.isnan(val) or math.isinf(val):
            logger.warning("Skipping non-finite metric %s=%s", name, value)
            continue
        metrics[name] = val
    return metrics


def extract_paired_comparisons(stdout: str) -> list[dict[str, object]]:
    """R18-1: Extract PAIRED statistical comparison lines from stdout.

    Matches: PAIRED: <method> vs <baseline> [regime=<r>] mean_diff=<v> ...
    Returns a list of dicts with method, baseline, regime, and stats.
    """
    results: list[dict[str, object]] = []
    pattern = re.compile(
        r"^PAIRED:\s+(\S+)\s+vs\s+(\S+)\s*(.*?)mean_diff=([+-]?\d+\.?\d*)"
        r".*?std_diff=([+-]?\d+\.?\d*)"
        r".*?t_stat=([+-]?\d+\.?\d*)"
        r".*?p_value=([+-]?\d+\.?\d*)"
    )
    for line in stdout.splitlines():
        m = pattern.match(line.strip())
        if m:
            method, baseline, tags, mean_diff, std_diff, t_stat, p_value = m.groups()
            entry: dict[str, object] = {
                "method": method,
                "baseline": baseline,
                "mean_diff": float(mean_diff),
                "std_diff": float(std_diff),
                "t_stat": float(t_stat),
                "p_value": float(p_value),
            }
            # Extract regime if present
            regime_m = re.search(r"regime=(\S+)", tags)
            if regime_m:
                entry["regime"] = regime_m.group(1)
            # Extract CI if present
            ci_m = re.search(r"ci95=\(([^,]+),([^)]+)\)", line)
            if ci_m:
                entry["ci95_low"] = float(ci_m.group(1))
                entry["ci95_high"] = float(ci_m.group(2))
            results.append(entry)
    return results


def detect_nan_divergence(stdout: str, stderr: str) -> str | None:
    """Check stdout/stderr for NaN/Inf/divergence indicators.

    Returns a description of the issue if detected, None otherwise.
    """
    issues: list[str] = []
    combined = (stdout or "") + "\n" + (stderr or "")
    lower = combined.lower()

    # Check for NaN indicators
    if "nan" in lower:
        for pattern in ("loss: nan", "nan loss", "math domain error", "loss is nan"):
            if pattern in lower:
                issues.append(f"NaN detected: '{pattern}' found in output")
                break
        else:
            # Generic NaN mention — could be a false positive but worth flagging
            if re.search(r"\bnan\b", lower):
                issues.append("Possible NaN detected in output")

    # Check for Inf indicators
    if "inf" in lower:
        if re.search(r"\binf\b", lower) and "info" not in lower.split("inf")[0][-4:]:
            issues.append("Possible Inf value detected in output")

    # Check for divergence (loss > 100 is a common fast-fail threshold)
    for line in stdout.splitlines():
        match = _METRIC_PATTERN.match(line.strip())
        if match:
            name, value = match.groups()
            try:
                val = float(value)
                if math.isnan(val) or math.isinf(val):
                    issues.append(f"Non-finite metric: {name}={value}")
                elif "loss" in name.lower() and val > 100:
                    issues.append(f"Diverging loss: {name}={val} (>100)")
            except ValueError:
                pass

    return "; ".join(issues) if issues else None


@dataclass(frozen=True)
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_sec: float
    metrics: dict[str, object]
    timed_out: bool = False


class SandboxProtocol(Protocol):
    """Structural type for sandbox backends (ExperimentSandbox, DockerSandbox)."""

    def run(self, code: str, *, timeout_sec: int = 300) -> SandboxResult: ...

    def run_project(
        self,
        project_dir: Path,
        *,
        entry_point: str = "main.py",
        timeout_sec: int = 300,
        args: list[str] | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> SandboxResult: ...


class ExperimentSandbox:
    def __init__(self, config: SandboxConfig, workdir: Path) -> None:
        self.config: SandboxConfig = config
        self.workdir: Path = workdir.resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._run_counter: int = 0

    def run(self, code: str, *, timeout_sec: int = 300) -> SandboxResult:
        script_path = self._next_script_path()
        self._write_script(script_path, code)

        start = time.monotonic()
        command = self._build_command(script_path)
        logger.debug("Running sandbox command: %s", command)

        result: SandboxResult
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                cwd=self.workdir,
                env=env,
                check=False,
            )
            result = self._result_from_completed(
                completed, elapsed_sec=time.monotonic() - start
            )
        except subprocess.TimeoutExpired as exc:
            result = self._result_from_timeout(
                exc, timeout_sec=timeout_sec, elapsed_sec=time.monotonic() - start
            )
        except Exception as exc:  # noqa: BLE001
            result = self._result_from_exception(
                exc, elapsed_sec=time.monotonic() - start
            )

        if self._should_cleanup(result):
            self._cleanup_script(script_path)

        return result

    def run_project(
        self,
        project_dir: Path,
        *,
        entry_point: str = "main.py",
        timeout_sec: int = 300,
        args: list[str] | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> SandboxResult:
        """Run a multi-file experiment project in the sandbox.

        Copies all ``.py`` files from *project_dir* into the sandbox work
        directory and executes *entry_point*.
        """
        import shutil

        # BUG-DA8-06: Use unique dir name to prevent races under concurrent calls
        self._run_counter += 1
        sandbox_project = self.workdir / f"_project_{self._run_counter}"
        if sandbox_project.exists():
            shutil.rmtree(sandbox_project)
        sandbox_project.mkdir(parents=True, exist_ok=True)

        # Pre-copy syntax validation — fail fast before any I/O
        err = validate_entry_point(entry_point)
        if err:
            return SandboxResult(
                returncode=-1, stdout="", stderr=err,
                elapsed_sec=0.0, metrics={},
            )

        # R5-4: Inject immutable experiment harness before copying project files
        self._inject_harness(sandbox_project)

        # Copy all project files (will NOT overwrite harness — harness name is unique)
        for src_file in project_dir.iterdir():
            if src_file.is_file():
                dest = sandbox_project / src_file.name
                # Do not allow project to overwrite the harness
                if dest.name == "experiment_harness.py":
                    logger.warning("Project contains experiment_harness.py — skipping (immutable)")
                    continue
                dest.write_bytes(src_file.read_bytes())
            elif src_file.is_dir() and not src_file.name.startswith("."):
                import shutil as _shutil_proj
                dest_dir = sandbox_project / src_file.name
                _shutil_proj.copytree(src_file, dest_dir, dirs_exist_ok=True)

        # Post-copy resolve check — catches symlink-based escapes
        err = validate_entry_point_resolved(sandbox_project, entry_point)
        if err:
            return SandboxResult(
                returncode=-1, stdout="", stderr=err,
                elapsed_sec=0.0, metrics={},
            )

        entry = sandbox_project / entry_point
        if not entry.exists():
            return SandboxResult(
                returncode=-1,
                stdout="",
                stderr=f"Entry point {entry_point} not found in project",
                elapsed_sec=0.0,
                metrics={},
            )

        start = time.monotonic()
        command = self._build_command(entry, args=args)
        logger.debug("Running project sandbox command: %s (cwd=%s)", command, sandbox_project)

        result: SandboxResult
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            if env_overrides:
                env.update(env_overrides)
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                cwd=sandbox_project,
                env=env,
                check=False,
            )
            result = self._result_from_completed(
                completed, elapsed_sec=time.monotonic() - start
            )
            # Fallback: if metrics empty but results.json exists, synthesise SUMMARY lines
            if not result.metrics:
                result = _augment_from_results_json(result, sandbox_project)
        except subprocess.TimeoutExpired as exc:
            result = self._result_from_timeout(
                exc, timeout_sec=timeout_sec, elapsed_sec=time.monotonic() - start
            )
        except Exception as exc:  # noqa: BLE001
            result = self._result_from_exception(
                exc, elapsed_sec=time.monotonic() - start
            )

        return result

    @staticmethod
    def _inject_harness(target_dir: Path) -> None:
        """Copy the immutable experiment harness into the target directory."""
        harness_src = Path(__file__).parent / "harness_template.py"
        if harness_src.exists():
            dest = target_dir / "experiment_harness.py"
            dest.write_text(harness_src.read_text(encoding="utf-8"), encoding="utf-8")
            logger.debug("Injected experiment harness into %s", target_dir)
        else:
            logger.warning("Harness template not found at %s", harness_src)

    def _next_script_path(self) -> Path:
        self._run_counter += 1
        return self.workdir / f"_experiment_{self._run_counter}.py"

    @staticmethod
    def _write_script(script_path: Path, code: str) -> None:
        _ = script_path.write_text(code, encoding="utf-8")

    def _build_command(
        self,
        script_path: Path,
        *,
        args: list[str] | None = None,
    ) -> list[str]:
        # Convert relative python_path to absolute WITHOUT resolving symlinks.
        # Using .resolve() would follow venv symlinks to the system Python binary,
        # which loses the venv context (site-packages like numpy become unavailable).
        python = self.config.python_path
        python_path = Path(python)
        if not python_path.is_absolute() and python != "python":
            python_path = Path.cwd() / python_path
        # -u: unbuffered stdout/stderr so subprocess.run captures all output
        command = [str(python_path), "-u", str(script_path)]
        if args:
            command.extend(args)
        return command

    @staticmethod
    def _result_from_completed(
        completed: subprocess.CompletedProcess[str], *, elapsed_sec: float
    ) -> SandboxResult:
        metrics = parse_metrics(completed.stdout)
        return SandboxResult(
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            elapsed_sec=elapsed_sec,
            metrics={key: value for key, value in metrics.items()},
        )

    @staticmethod
    def _result_from_timeout(
        exc: subprocess.TimeoutExpired,
        *,
        timeout_sec: int,
        elapsed_sec: float,
    ) -> SandboxResult:
        stdout = _to_text(exc.stdout)
        stderr = _to_text(exc.stderr)
        metrics = parse_metrics(stdout)
        logger.warning("Sandbox execution timed out after %ss", timeout_sec)
        return SandboxResult(
            returncode=-1,
            stdout=stdout,
            stderr=stderr,
            elapsed_sec=elapsed_sec,
            metrics={key: value for key, value in metrics.items()},
            timed_out=True,
        )

    @staticmethod
    def _result_from_exception(exc: Exception, *, elapsed_sec: float) -> SandboxResult:
        logger.exception("Sandbox execution failed: %s", exc)
        return SandboxResult(
            returncode=-1,
            stdout="",
            stderr=str(exc),
            elapsed_sec=elapsed_sec,
            metrics={},
        )

    @staticmethod
    def _should_cleanup(result: SandboxResult) -> bool:
        return result.returncode == 0 and not result.timed_out

    @staticmethod
    def _cleanup_script(script_path: Path) -> None:
        try:
            script_path.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to delete temporary file: %s", script_path)
