English | [简体中文](README.zh-CN.md)

# specs/

The contract-facing specs live here. This is not a documentation directory: `docs/` holds tutorials, references and investigation records, while `specs/` holds only **contracts enforced by CI**. The spec bodies are written in Chinese.

## What specs cover

Only the **contract surface**:

- config structure (which sections exist, which keys each section accepts)
- artifact formats (columns, dtypes, required fields)
- interfaces between stages (who depends on which file of whom)
- numeric semantics of operators and evaluation

**Specs do not cover experiment parameter values.** The many sweep configs under `packages/model-bench/configs/experiment/` are essentially one-off experiments; a strong schema on parameter values would cost more than it returns.

## What a spec looks like

YAML frontmatter + body:

```markdown
---
id: SPEC-0001
title: 实验配置的结构契约
status: active          # draft | active | superseded
version: 1.0.0
owner: model-bench
implementation:         # where the source of truth lives
  - packages/model-bench/src/model_bench/core/config_spec.py
verification:           # acceptance tests
  - packages/model-bench/tests/test_config_spec.py
reconciliation: []      # reconciliation baselines for numeric-semantics specs, see below
supersedes: []
---
```

The fields are enforced by `packages/model-bench/tests/test_spec_registry.py`: `id` must match the file name prefix, `status` must be in the enum, `owner` must be the package name of a workspace member (`project.name` in `packages/*/pyproject.toml`, that is, the package responsible for the contract, which the spec follows when packages are split), and the paths in `implementation` and `verification` must exist.

## Three hard rules

**1. Specs never copy their source of truth.**

For many contracts in this repository the source of truth is the code itself (the fields of `FactorEvaluationPolicy`, the models in `config_spec.py`, the operator table in `operators.DEFAULT_OPERATOR_REGISTRY`). A spec **must not** copy these; copies always drift. A spec writes down only what the code cannot:

- why this contract, and which alternatives were ruled out
- change rules: which changes are breaking, and what process they go through
- boundaries: what this contract is **not** responsible for, and who is

When a readable field listing is needed, generate it from the code (see `scripts/build_operator_registry_doc.py`) and keep it current with a CI drift check.

**2. A spec with `status: active` must have a test.**

At least one file in `verification`, containing at least one test marked `@pytest.mark.spec("SPEC-000N")`. A spec without a test drops to `draft`. Enforced by `packages/model-bench/tests/test_spec_registry.py`.

**3. Structural and semantic validation stay in separate layers, and rules never move across them.**

- **Structural layer**: which fields, what types. It must be free of filesystem side effects and non-intrusive, so it can run on every resolution and in CI's full sweep.
- **Semantic layer**: cross-field rules, existence checks, numeric consistency. Owned by the layer that can act on them.

Example: the structural contract of configs is in `core/config_spec.py`, the semantic contract in `training/config.py` / `evaluation/config.py`. Merging a semantic rule into the structural layer would make CI's full validation sweep unusable, because semantic checks read the filesystem.

## Extra requirements for numeric-semantics specs

Many specs in quantitative engineering are not about "what a function returns" but about numeric semantics (NaN propagation, `min_periods`, look-ahead boundaries). For these, unit tests are not enough: they must carry a **reconciliation baseline**, a point-by-point comparison on real data.

See `docs/reference/operator_semantic_mappings.md` for the right shape:

> 2026-08-12 CSI300: 241,909 common keys, 0 value diff / 0 NaN diff

The `reconciliation` field points at such a baseline (a fixture path or the location of the reconciliation record).

## Change process

1. Before changing the contract surface, read the corresponding spec.
2. If the contract changes, change the spec and the implementation in **the same PR**, and write `Spec: SPEC-000N` in the PR description.
3. Breaking changes: mark the old spec `status: superseded`, point back to it from the new spec's `supersedes`; do not rewrite it in place.
4. A PR that changes only the implementation, not the contract, writes `Spec: N/A`.

## Current specs

| ID | Title | Status |
|---|---|---|
| [SPEC-0001](SPEC-0001-experiment-config.md) | Structural contract of experiment configs | active |
| [SPEC-0002](SPEC-0002-feature-panel-artifact.md) | Feature panel artifact | active |
| [SPEC-0003](SPEC-0003-prediction-frame.md) | Prediction frame artifact | active |
| [SPEC-0004](SPEC-0004-stage-contracts.md) | Input/output contracts between stages | active |
| [SPEC-0005](SPEC-0005-factor-evaluation-policy.md) | Factor evaluation policy | active |
| [SPEC-0006](SPEC-0006-factor-library-artifacts.md) | JSON Schemas for factor library artifacts | active |
| [SPEC-0007](SPEC-0007-factor-neutralization.md) | Numeric and audit contract of cross-sectional factor neutralization | active |
| [SPEC-0008](SPEC-0008-dataset-catalog.md) | Canonical dataset catalog | active |
| [SPEC-0009](SPEC-0009-portfolio-execution-contracts.md) | Portfolio backtest execution scheduling and audit contract | superseded |
| [SPEC-0019](SPEC-0019-kernel-capabilities.md) | Kernel public facade, capability declaration (kernel_capabilities/v1) and registry fingerprint | active |
| [SPEC-0020](SPEC-0020-portfolio-daily-accounting.md) | Daily portfolio accounting and execution audit contract | active |

SPEC-0010 to SPEC-0015 and SPEC-0018 covered the high-frequency minute pipeline. They were removed together with that pipeline (internal #466); their last version is in the internal tag `highfreq-final`, which is not part of the public repository. The IDs are not reused.
