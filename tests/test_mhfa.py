from researchclaw.config import RCConfig
from researchclaw.pipeline.mhfa import (
    ROUTE_DESIGN_REFINE,
    ROUTE_METHOD_REFINE,
    determine_route,
    format_code_generation_repair_context,
    format_experiment_design_repair_context,
)


def _config() -> RCConfig:
    return RCConfig.from_dict(
        {
            "project": {"name": "demo", "mode": "full-auto"},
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
                "metric_direction": "maximize",
            },
            "mhfa": {
                "enabled": True,
                "critic": {
                    "criticality_thresholds": {
                        "pivot": 0.8,
                        "refine": 0.5,
                        "proceed": 0.4,
                    }
                },
            },
        }
    )


def test_mhfa_config_parses() -> None:
    cfg = _config()
    assert cfg.mhfa.enabled is True
    assert cfg.mhfa.critic.thresholds.pivot == 0.8
    assert cfg.mhfa.generation.n_suspicions_min == 3


def test_mhfa_routes_method_refine_to_stage10() -> None:
    route = determine_route(
        [
            {
                "id": "S1",
                "description": "Implementation does not realize the method.",
                "category": "method",
                "fix_proposal": "Rewrite the implementation.",
                "evidence_support": ["flat trajectory"],
            }
        ],
        {
            "ranked_suspicions": [
                {
                    "id": "S1",
                    "criticality": 0.7,
                    "category_confirmed": "method",
                    "criticality_rationale": "Method-level flaw is severe.",
                }
            ],
            "most_lethal_id": "S1",
        },
        _config(),
    )
    assert route.routing_decision == ROUTE_METHOD_REFINE
    assert route.to_stage == 10
    assert route.stage15_decision == "method_refine"
    report = {"route": route.to_dict()}
    assert "METHOD IMPLEMENTATION REPAIR" in format_code_generation_repair_context(report)


def test_mhfa_routes_design_refine_to_stage9() -> None:
    route = determine_route(
        [
            {
                "id": "S1",
                "description": "Metric is insensitive to the claimed effect.",
                "category": "experimental_design",
                "fix_proposal": "Add a sensitivity metric.",
                "evidence_support": ["null metric gap"],
            }
        ],
        {
            "ranked_suspicions": [
                {
                    "id": "S1",
                    "criticality": 0.65,
                    "category_confirmed": "experimental_design",
                    "criticality_rationale": "Design issue blocks detection.",
                }
            ],
            "most_lethal_id": "S1",
        },
        _config(),
    )
    assert route.routing_decision == ROUTE_DESIGN_REFINE
    assert route.to_stage == 9
    assert route.stage15_decision == "design_refine"
    report = {"route": route.to_dict()}
    assert "EXPERIMENTAL DESIGN REPAIR" in format_experiment_design_repair_context(report)
