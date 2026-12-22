# uv through a wrapper that fails on any warning
uv := justfile_directory() / "scripts/uv-strict"

# An active conda or other environment would make uv warn that it is ignored
export VIRTUAL_ENV := ""

# Install dev tools and the default pyCIAM engine (pyciam-dike-km2)
sync:
    {{ uv }} sync

# Update uv.lock after editing pyproject.toml
lock:
    {{ uv }} lock

# Check that uv.lock matches pyproject.toml and uv reads all its settings
check-lock:
    {{ uv }} lock --check

# Format project code
format:
    {{ uv }} run ruff format

# Lint project code, auto-fix if possible
lint:
    {{ uv }} run ruff check --fix

# Run automated tests
test:
    {{ uv }} run pytest --verbose --color=yes tests

# Run the tests in another engine's environment, kept in .venv-<engine>
test-engine engine:
    UV_PROJECT_ENVIRONMENT=.venv-{{ engine }} {{ uv }} run --no-default-groups --group dev --group {{ engine }} pytest --verbose --color=yes tests

# Check the lock, format, lint, and test project; fails on any uv warning
validate: check-lock format lint test

# Make the runs of config/runs.toml with Snakemake; the arguments go to snakemake
snakemake *args:
    uvx --python 3.12 --from snakemake==9.27.2 --with snakemake-executor-plugin-slurm==2.8.0 --with "okasa[data]==1.0.0" snakemake --snakefile workflow/Snakefile {{ args }}

# Print the digest to pin a new base image tag in container/pyciam.def
base-digest tag:
    container/base-digest.sh {{ tag }}

# Build the runtime image for an engine (RCC login node, conda deactivated)
build-image engine outdir="/project/cil/coastal/pyciam/containers":
    container/build.sh {{ engine }} {{ outdir }}

# Check that an image can run an engine's stages
check-image image engine="pyciam-dike-km2":
    apptainer exec --cleanenv --bind {{ justfile_directory() }} {{ image }} python container/check_image.py {{ engine }}
