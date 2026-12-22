# pyciam-hpc-projections

Per-capita coastal damages for the regional SCC and coastal costs for the inequality paper, from pyCIAM, on the RCC Midway3 cluster (SLURM, Apptainer). It adapts the workflow of [bolliger32/inequality-dscim-coastal](https://github.com/bolliger32/inequality-dscim-coastal) through the fork [C1587S/inequality-dscim-coastal](https://github.com/C1587S/inequality-dscim-coastal).

- `config/`: sites, projects, subsets, scenario names and pyCIAM engines.
- `container/`: the Apptainer image definition, its build script and the image check.
- `data/`: the price deflator, and the numbers by country the IR store is built on.
- `docs/`: documentation.
- `notebooks/`: each project on its smoke subset, stage by stage, and `run.py`, which runs a notebook in an engine's environment.
- `scripts/`: the uv wrapper the justfile uses.
- `src/pyciam_hpc/`: the package and its CLI.
- `tests/`: unit tests, run on a laptop.
- `workflow/`: the Snakefile that makes the runs of `config/runs.toml`, its profile for the RCC, the okasa specs of the projects and `record.py`, which writes a run's okasa plan and record.

## Installation

```bash
git clone git@github.com:C1587S/pyciam-hpc-projections.git
cd pyciam-hpc-projections
uv sync
```

## Usage

```bash
uv run pyciam-hpc plan --site rcc --project inequality
uv run pyciam-hpc resolve --site rcc --project inequality
uv run pyciam-hpc run --site rcc --project inequality sliiders:income-local
uv run pyciam-hpc probe --site rcc --project inequality refa:income-local
uv run pyciam-hpc jobs --site rcc --project inequality
```

`plan` prints what each step reads and writes, `resolve` the resolved config and its hash. `run` runs one step, `probe` counts its unfinished tasks, and `jobs` writes the SLURM jobs of the steps that can run. `stage` runs a stage's steps, which is what the jobs of `workflow/Snakefile` call.

## Compute

Median seconds of a task in the run records. An `adapt` task is a segment with 588 trajectories in smoke-scc and 14,936 in stratified (two regions at the median).

| step | smoke-scc, cil | stratified local, amd | stratified global, amd | inequality stratified, cil |
|---|---|---|---|---|
| `refa` | 12 | 22 | 20 | 24 |
| `calc` | | | | 80 |
| `optimize` | | | | 2 |
| `adapt` | 55 | 2,079 | 1,491 | |
| `aggregate` | under 1 | 12 | 6 | 46 |
| `percapita` | under 1 | 21 | 16 | |

| full run | tasks x seconds | core hours |
|---|---|---|
| regional-scc `adapt`, local pass | 19,714 regions x 14.936 thousand trajectories x 70 s (2,079 s / 2 regions / 14.936) | 5,725 |
| regional-scc `adapt`, global pass | 19,714 regions x 14.936 thousand trajectories x 50 s (1,491 s / 2 regions / 14.936) | 4,090 |
| inequality `calc`, one scenario of three | 98,570 x 80 s | 2,190 |
| inequality `refa` | 6,070 x 24 s | 40 |
| inequality `optimize`, one scenario of three | 19,714 x 2 s | 11 |

## Documentation

See `docs/`: [configuration](docs/configuration.md), [running steps](docs/running.md) and [runtime image](docs/container.md). Development is in [CONTRIBUTING.md](CONTRIBUTING.md), changes and what each version reproduces in [CHANGELOG.md](CHANGELOG.md).
