## Project layout

uv workspace rooted at the repository root.

- Root project `evals`: `src/evals_lib/` and dev tooling (`ruff`, `pytest`,
  `mypy`, `ty`, `isort`) in the `dev` group.
- Evaluations are members: `evaluations/<name>/` with a `pyproject.toml` and
  their own dependencies.
- Members use shared code via `"evals"` and
  `[tool.uv.sources] evals = { workspace = true }`.
- Run from the repo root with `uv run --package <name>`; add `--group dev` for
  tests and lint.
- `evals_lib` stays stdlib-only.
