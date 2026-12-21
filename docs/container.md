# Runtime image

One Apptainer image per pyCIAM engine, with Python and the engine's locked environment. The package runs from the clone, so code changes need no rebuild.

## Build

On an RCC login node, from a clean clone, with conda deactivated:

```bash
module load apptainer
export APPTAINER_CACHEDIR=/scratch/midway3/$USER/apptainer-cache
export APPTAINER_TMPDIR=/scratch/midway3/$USER/apptainer-tmp
container/build.sh inequality /project/cil/coastal/pyciam/containers
```

It writes `pyciam-hpc-<version>-<engine>.sif`, where the version gets `+g<commit>` unless the commit is a release tag, and next to it the sha256, the build record (`.json`), pyCIAM's `RECORD` and the build log. An image is published only if its check passes, and never overwritten.

`build.sh` mirrors the git sources in `uv.lock` with the login node's ssh keys, and `container/install-env.sh` installs from the mirrors, so no key enters the image.

## Check

```bash
apptainer exec --cleanenv --bind $PWD $IMG python container/check_image.py inequality
```

It fails if an installed package differs from `uv.lock`, if pyCIAM is not at the pinned commit, or if an entry of the engine file does not import.

## Engines

| engine | pyCIAM |
|---|---|
| inequality | GitLab coastal/projects/pyciam, branch inequality, 93e7435 |
| regional-scc | GitHub ClimateImpactLab/pyCIAM, v1.5.0, 057a3d4 |
| pyciam-dike-km2 | GitHub C1587S/pyCIAM, branch fix-dike-land-units, 3b5bb5a: v1.5.0 with the land under a dike in km2 |

An engine is a dependency group in `pyproject.toml` with its pin in `tool.uv.sources`, plus `config/engines/<name>.toml`, the pyCIAM entries the stages use. The file names under `projects` the projects whose stages call that pyCIAM, and a run with other stages refuses the engine. A run takes another engine than its project's with `--set engine=pyciam-dike-km2`. An environment holds one engine. `just sync` installs inequality; for the other:

```bash
uv sync --no-default-groups --group dev --group regional-scc
```

## Base image

The full `python:3.12.14-trixie` image, pinned by digest. To move it:

```bash
just base-digest python:3.12.15-trixie
```

Put the digest on the `From:` line of `container/pyciam.def`, the tag on its `# base:` line, and the Python version in `.python-version`.
