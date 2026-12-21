# Contributing

```bash
just validate
```

checks the lock, formats, lints and tests. It fails on any uv warning, because uv ignores a `[tool.uv]` table it cannot read with only a warning.

The tests run with the pyciam-dike-km2 engine, the default environment. `just test-engine regional-scc` runs them in an environment with another engine, `.venv-regional-scc`: a test that calls pyCIAM itself runs only with the engines of its project.

## Changes

- Note what a user would notice under Unreleased in CHANGELOG.md.
- After editing dependencies, run `just lock` and commit `uv.lock` with the change.

## Releases

Change `version` in `pyproject.toml` and `__version__` in `src/pyciam_hpc/__init__.py` together, run `just lock`, which writes the version into `uv.lock`, move the Unreleased entries under the new version, and tag the commit `vX.Y.Z`.

A version without `dev` runs only from a clean clone, so the commit after a tag sets the next `.dev0` version.
