# SAGE Architecture

This document describes how **SAGE** recovers from failed experiments and how its
pieces map to the code. For the high-level pitch and results, see the
[README](../README.md).

<p align="center">
  <img src="../image/figure2_overview.png" width="95%" alt="Overview of SAGE">
</p>

## Pipeline

SAGE runs eight phases, **A (scoping) → H (finalization)**. The self-correction
logic lives at the **Analysis** phase: after an experiment finishes, SAGE
decides whether the run failed at the *implementation*, *design*, or *hypothesis*
level, and routes the repair accordingly.

```
scoping → literature → synthesis → design → execution → ANALYSIS → writing → finalization
                                                            │
                                          ┌─────────────────┴─────────────────┐
                                   zero-metric failure                structural failure
                                   → execution repair                 → MHFA (below)
```

## Multi-Hypothesis Failure Attribution (MHFA)

When a run produces measured-but-weak or anomalous results, MHFA diagnoses the
cause in three stages, then a deterministic rule chooses the intervention.

| Stage | Role | LLM | Code |
|---|---|---|---|
| **Trajectory features** | Slope, plateau, volatility, gap-to-target for the primary metric | no | `researchclaw/pipeline/trajpivot.py` |
| **Divergent generation** | Propose *K* distinct, evidence-grounded failure hypotheses (senior-researcher persona, high temperature) | yes | `researchclaw/pipeline/mhfa.py` |
| **Severity critic** | Independently score each hypothesis for criticality and validate its category (skeptical persona) | yes | `researchclaw/pipeline/mhfa.py` |
| **Data-sufficiency verdict** | Decide whether the data is a genuine failure or a valid-but-weak result | yes (T=0) | `researchclaw/pipeline/mhfa.py` |
| **Deterministic router** | Map the top verified cause to an action | no | `researchclaw/pipeline/mhfa.py` |
| **Distinctness gate** | On a pivot, keep new hypotheses away from archived failed directions | yes | `researchclaw/pipeline/trajpivot.py` |

### Routing rule

The router `π(c*, s*)` takes the verified category `c*` and criticality `s*`
and is fully deterministic, so the same diagnosis always yields the same action.

| Criticality `s*` | Category `c*` | Action | Target level |
|---|---|---|---|
| `[0.0, 0.4)` | any | Proceed | none |
| `[0.4, 0.5)` | any | Local-Refine | implementation |
| `[0.5, 0.8)` | Method | Method-Refine | method |
| `[0.5, 0.8)` | Design | Design-Refine | design |
| `[0.8, 1.0]` | Method | Pivot | hypothesis |
| `[0.8, 1.0]` | Design | Design-Pivot | design |

**Verdict clamp.** Before a hypothesis-discarding action (Pivot / Design-Pivot)
is executed, the data-sufficiency verdict can downgrade it to its non-discarding
refinement equivalent when the data is a confident *valid-but-weak* result
(confidence floor `0.6`). This protects honest negative findings from being
thrown away. A separate loop cap, `MAX_DECISION_PIVOTS = 2` (in
`researchclaw/pipeline/stages.py`), bounds the number of structural pivots; once
exhausted, the pipeline proceeds with the best measured result or abstains.

## Grounded reporting

Numeric tables in the generated paper are constrained to measured values.

- **Proactive manifest** (`researchclaw/pipeline/verified_registry.py`) builds a
  whitelist of metrics, per-condition numbers, and permitted contrasts from the
  best experiment summary, and injects it into the drafting prompt.
- **Reactive sanitizer** (`researchclaw/pipeline/paper_verifier.py`) checks every
  numeric table cell against a registry of measured values (1% tolerance) and
  redacts anything it cannot verify.

This grounds *numbers*; verifying that prose-level method claims match the
executed code (the **method-provenance gap**) is left as an open problem.

## Configuration

Key knobs (see `config.example.yaml`):

- `mhfa.generation` — number of hypotheses `K`, temperature, model.
- `mhfa.critic` — critic model and temperature.
- Router thresholds live in `mhfa.critic.thresholds` (`proceed/local 0.4`,
  `refine 0.5`, `pivot 0.8`); the verdict-clamp confidence floor is `0.6`. The
  structural pivot cap is the code constant `MAX_DECISION_PIVOTS = 2`.
- `llm.base_url`, `llm.api_key_env` — point SAGE at your LLM endpoint; keys are
  read from environment variables, never stored in the config.

## Where to look in the code

```
researchclaw/pipeline/
├── mhfa.py               # divergent generator, critic, verdict clamp, router π
├── trajpivot.py          # trajectory features + distinctness gate
├── verified_registry.py  # grounding manifest (measured-value whitelist)
├── paper_verifier.py     # reactive sanitizer for numeric tables
└── stage_impls/          # the eight host pipeline phases
researchclaw/prompts/     # per-domain module prompts
```
