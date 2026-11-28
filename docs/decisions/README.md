# Design decisions

Each page records one decision that shaped a contract: the problem, the options that
were ruled out, what was decided, what it costs, and which spec now holds the
contract. The specs in [`specs/`](../../specs/README.md) say *what* the contract is;
these pages say *why* it is that and not something else.

The discussions behind these decisions happened in an internal tracker before the
repository was public. Where a page names its origin it writes `internal #NNN`; those
references are for provenance only and are not reachable from here.

| # | Decision | Spec |
|---|---|---|
| [0001](0001-dataset-connector.md) | Consumers ask for datasets, not sources: one catalog, one read shape | SPEC-0008 |
| [0002](0002-qlib-reconciliation-metrics.md) | Gaps against Qlib were metric conventions, not the engine; add a Qlib-compatible metric block | SPEC-0009 |
| [0003](0003-selection-ties.md) | Ties at a TopK cut are reported, not reordered to imitate Qlib | SPEC-0009 |
| [0004](0004-periodic-rebalancing.md) | Periodic rebalancing joins the request contract; Qlib's backend refuses it | SPEC-0009 |
| [0005](0005-daily-reference-status.md) | Trading states and price limits come from a per-instrument, per-day reference | SPEC-0008, SPEC-0009 |
| [0006](0006-causal-open-gate.md) | Open-price execution is gated on what is known at the open | SPEC-0009 |
| [0007](0007-factor-neutralization.md) | Neutralization is a daily cross-sectional OLS residual inside the eval stage | SPEC-0007 |
| [0008](0008-industry-and-benchmark-fields.md) | Industry and benchmark fields are supplied by the caller; industry factors are evaluated on the whole market | SPEC-0005 |

## Adding a page

Write a page when a change settles a contract question that a future contributor would
otherwise reopen: a rejected alternative that looks attractive, a default that looks
arbitrary, or a limitation that is deliberate. Number pages in order, keep one decision
per page, and use the same sections:

- **Context**: the problem, with the evidence that made it a problem.
- **Options considered**: each alternative and why it was not chosen.
- **Decision**: what was chosen, stated as the rule a reader can check.
- **Consequences**: what it costs, what it does not cover, what stays open.
- **Contract**: the spec and code that now enforce it.

A page is not rewritten when the decision changes; a new page supersedes it and says so.
