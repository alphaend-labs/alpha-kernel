English | [简体中文](CONTRIBUTING.zh-CN.md)

# Contributing

Thanks for helping. This repository is an uv workspace with three members:
`factor-kernel` (the factor computation, evaluation and backtest kernel),
`data-connector` (the dataset catalog and connectors) and `model-bench` (the
config-driven model benchmark). Issues and pull requests are welcome for all of them.

## Issues

- **Bugs must be reproducible without private data.** Use synthetic data (a small
  pandas frame is usually enough) or the public Qlib CN data used by the
  [factor-kernel quickstart](packages/factor-kernel/README.md). A report that needs a
  private data source, a private server or private files cannot be acted on here.
- Say what you expected, what happened, and which versions you ran (`uv pip list`
  or the package versions, Python, OS).
- For a change to a contract (config structure, artifact formats, stage interfaces,
  operator or evaluation semantics), open an issue first and describe the change;
  the pull request follows the discussion.

## Development setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pre-commit install
```

Before opening a pull request:

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Pull requests

- **Contracts live in `specs/`.** Read [`specs/README.md`](specs/README.md) before
  changing a contract. A contract change updates the spec and the implementation in
  the same pull request, and the description carries `Spec: SPEC-00NN`
  (`Spec: N/A` otherwise).
- **Add tests with the change.** A new config key is declared in
  `packages/model-bench/src/model_bench/core/config_spec.py` in the same pull request;
  a new artifact column updates its writer and its validator together.
- **Reference only issues and pull requests of this repository.** Describe any
  other context in words.
- **Describe how you verified the change** with commands anyone can run (`uv run
  pytest`, a public-data run); do not depend on private machines or data.

## Documentation in two languages

User-facing documents come in English (`X.md`) and Simplified Chinese
(`X.zh-CN.md`), each starting with a language switch line. The list of these
documents is in `packages/model-bench/tests/test_bilingual_docs.py`, which checks
that both versions exist and keep the same headings, code blocks and links.

- When you change such a document, **change both languages in the same pull
  request.** Commands, code and numbers are identical in both versions; only the
  prose is translated.
- If you can only write one of the languages, open the pull request anyway and say
  so in the description; a maintainer will add the other version before merging.
- The bodies of `specs/` are written in Chinese and are not translated.

## Sign your commits (DCO)

Contributions are accepted under the [Developer Certificate of Origin](https://developercertificate.org/).
Add a `Signed-off-by` line to every commit, matching the commit author:

```bash
git commit -s -m "Your message"
```

The line certifies that you wrote the change, or otherwise have the right to submit
it under this project's license. To sign commits you already made, run
`git rebase --signoff main` and force-push the branch. CI checks every commit of a
pull request for the sign-off, using the check as it is on the base branch;
Dependabot's pull requests are exempt.

## License

The repository is licensed under the [Apache License 2.0](LICENSE). By contributing
you agree that your contributions are licensed under the same terms. Third-party code
shipped in this repository is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
